//! GossipSub Hot-Delta Ring Buffer, progressive per-domain Hashcash, and MND1 framing.

use std::collections::HashMap;

use meridian_compress::crypto::blake2b;

const MND1_MAGIC: &[u8; 4] = b"MND1";
const MND1_VERSION: u8 = 1;
const MND1_HEADER_LEN: usize = 53;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleSubmission {
    pub submission_id: u64,
    pub domain_id: u64,
    pub peer_id: u64,
    pub subnet_prefix: u64,
    pub pow_seconds: f64,
}

#[inline]
pub fn required_publish_pow_seconds(
    base_pow_s: f64,
    exponent: f64,
    domain_update_index: usize,
) -> f64 {
    let exp = domain_update_index.min(16) as i32;
    base_pow_s * exponent.powi(exp)
}

#[inline]
fn blake2b_submission_tie(submission_id: u64) -> u64 {
    // Format integer as ASCII decimal on the stack to match Python str(submission_id).encode()
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    let mut n = submission_id;
    if n == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while n > 0 {
            pos -= 1;
            buf[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    let d = blake2b(&buf[pos..], 8);
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// Filter hot-delta capsules via ascending PoW ordering + progressive per-domain Hashcash
/// + `/16` subnet round-robin fair-share quotas.
pub fn admit_delta_capsules(
    submissions: &[CapsuleSubmission],
    capacity: usize,
    base_pow_s: f64,
    exponent: f64,
    max_per_domain: usize,
    max_per_subnet: usize,
) -> Vec<u64> {
    if capacity == 0 || submissions.is_empty() {
        return Vec::new();
    }

    let mut ordered: Vec<&CapsuleSubmission> = submissions
        .iter()
        .filter(|s| s.pow_seconds.is_finite() && s.pow_seconds >= 0.0)
        .collect();
    ordered.sort_by(|a, b| {
        a.pow_seconds
            .total_cmp(&b.pow_seconds)
            .then_with(|| a.submission_id.cmp(&b.submission_id))
    });

    let max_dom = max_per_domain.max(1);
    let mut dom_valid_cnt: HashMap<u64, usize> = HashMap::new();
    let mut pow_qualified: Vec<(usize, u64, &CapsuleSubmission)> = Vec::with_capacity(ordered.len());

    for sub in ordered {
        let cur_dom_cnt = *dom_valid_cnt.get(&sub.domain_id).unwrap_or(&0);
        if cur_dom_cnt >= max_dom {
            continue;
        }
        let req_pow = required_publish_pow_seconds(base_pow_s, exponent, cur_dom_cnt);
        if sub.pow_seconds + 1e-9 < req_pow {
            continue;
        }
        let tie = blake2b_submission_tie(sub.submission_id);
        pow_qualified.push((cur_dom_cnt, tie, sub));
        dom_valid_cnt.insert(sub.domain_id, cur_dom_cnt + 1);
    }

    pow_qualified.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let max_sub = max_per_subnet.max(1);
    let mut sub_cnt: HashMap<u64, usize> = HashMap::new();
    let mut fair_candidates: Vec<(usize, usize, u64, u64)> =
        Vec::with_capacity(pow_qualified.len());

    for (dom_rank, tie, sub) in pow_qualified {
        let s_rank = *sub_cnt.get(&sub.subnet_prefix).unwrap_or(&0);
        if s_rank >= max_sub {
            continue;
        }
        sub_cnt.insert(sub.subnet_prefix, s_rank + 1);
        fair_candidates.push((s_rank, dom_rank, tie, sub.submission_id));
    }

    fair_candidates.sort();
    fair_candidates
        .into_iter()
        .take(capacity)
        .map(|item| item.3)
        .collect()
}

/// Wire-serializable GossipSub hot-delta capsule (`MND1` v1).
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaCapsuleFrame {
    pub submission: CapsuleSubmission,
    pub epoch: u32,
    pub payload: Vec<u8>,
}

impl DeltaCapsuleFrame {
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MND1_HEADER_LEN + self.payload.len());
        out.extend_from_slice(MND1_MAGIC);
        out.push(MND1_VERSION);
        out.extend_from_slice(&self.submission.submission_id.to_le_bytes());
        out.extend_from_slice(&self.submission.domain_id.to_le_bytes());
        out.extend_from_slice(&self.submission.peer_id.to_le_bytes());
        out.extend_from_slice(&self.submission.subnet_prefix.to_le_bytes());
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.submission.pow_seconds.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn deserialize(blob: &[u8]) -> Result<Self, String> {
        if blob.len() < MND1_HEADER_LEN {
            return Err("MND1 frame shorter than 53-byte header".into());
        }
        if &blob[0..4] != MND1_MAGIC {
            return Err("Invalid MND1 magic".into());
        }
        if blob[4] != MND1_VERSION {
            return Err(format!("Unsupported MND1 version: {}", blob[4]));
        }
        let submission_id = u64::from_le_bytes(blob[5..13].try_into().unwrap());
        let domain_id = u64::from_le_bytes(blob[13..21].try_into().unwrap());
        let peer_id = u64::from_le_bytes(blob[21..29].try_into().unwrap());
        let subnet_prefix = u64::from_le_bytes(blob[29..37].try_into().unwrap());
        let epoch = u32::from_le_bytes(blob[37..41].try_into().unwrap());
        let pow_seconds = f64::from_le_bytes(blob[41..49].try_into().unwrap());
        let payload_len = u32::from_le_bytes(blob[49..53].try_into().unwrap()) as usize;
        if blob.len() != MND1_HEADER_LEN + payload_len {
            return Err("MND1 payload length mismatch".into());
        }
        Ok(Self {
            submission: CapsuleSubmission {
                submission_id,
                domain_id,
                peer_id,
                subnet_prefix,
                pow_seconds,
            },
            epoch,
            payload: blob[MND1_HEADER_LEN..].to_vec(),
        })
    }
}

/// Bounded per-cell LSM Hot-Delta Ring Buffer.
#[derive(Debug, Clone)]
pub struct DeltaRingBuffer {
    pub capacity: usize,
    pub base_pow_s: f64,
    pub exponent: f64,
    pub max_per_domain: usize,
    pub max_per_subnet: usize,
    entries: Vec<DeltaCapsuleFrame>,
}

impl DeltaRingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            base_pow_s: 2.0,
            exponent: 2.0,
            max_per_domain: 4,
            max_per_subnet: 8,
            entries: Vec::new(),
        }
    }

    pub fn ingest_epoch(&mut self, epoch: u32, frames: Vec<DeltaCapsuleFrame>) -> usize {
        let epoch_subs: Vec<CapsuleSubmission> = frames
            .iter()
            .filter(|f| f.epoch == epoch)
            .map(|f| f.submission)
            .collect();
        let admitted_ids = admit_delta_capsules(
            &epoch_subs,
            self.capacity,
            self.base_pow_s,
            self.exponent,
            self.max_per_domain,
            self.max_per_subnet,
        );
        let by_id: HashMap<u64, DeltaCapsuleFrame> = frames
            .into_iter()
            .filter(|f| f.epoch == epoch)
            .map(|f| (f.submission.submission_id, f))
            .collect();

        let mut admitted = 0usize;
        for sid in admitted_ids {
            if let Some(frame) = by_id.get(&sid) {
                if self.entries.len() >= self.capacity && self.capacity > 0 {
                    self.entries.remove(0);
                }
                if self.capacity > 0 {
                    self.entries.push(frame.clone());
                    admitted += 1;
                }
            }
        }
        admitted
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn drain_for_compaction(&mut self) -> Vec<DeltaCapsuleFrame> {
        std::mem::take(&mut self.entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_order_honest_pow_admitted_while_single_subnet_flood_capped() {
        // Out-of-order honest domain updates: [4.0s arrives before 2.0s]
        let mut subs = vec![
            CapsuleSubmission {
                submission_id: 2,
                domain_id: 7,
                peer_id: 11,
                subnet_prefix: 50,
                pow_seconds: 4.0,
            },
            CapsuleSubmission {
                submission_id: 1,
                domain_id: 7,
                peer_id: 11,
                subnet_prefix: 50,
                pow_seconds: 2.0,
            },
        ];
        // Flood from 100 spam domains sitting inside subnet 999
        for i in 0..100u64 {
            subs.push(CapsuleSubmission {
                submission_id: 100 + i,
                domain_id: 1_000 + i,
                peer_id: 5_000 + (i % 5),
                subnet_prefix: 999,
                pow_seconds: 2.0,
            });
        }
        let admitted = admit_delta_capsules(&subs, 100, 2.0, 2.0, 4, 8);
        assert!(admitted.contains(&1), "early 2s update was dropped!");
        assert!(admitted.contains(&2), "second 4s update was dropped!");
        let spam_cnt = admitted.iter().filter(|&&sid| sid >= 100).count();
        assert_eq!(spam_cnt, 8, "subnet flood exceeded max_per_subnet=8");
    }

    #[test]
    fn mnd1_frame_roundtrip_and_ring_buffer_bounded() {
        let frame = DeltaCapsuleFrame {
            submission: CapsuleSubmission {
                submission_id: 42,
                domain_id: 9,
                peer_id: 77,
                subnet_prefix: 123,
                pow_seconds: 2.0,
            },
            epoch: 3,
            payload: b"hello-capsule".to_vec(),
        };
        let bytes = frame.serialize();
        assert_eq!(&bytes[0..4], b"MND1");
        let back = DeltaCapsuleFrame::deserialize(&bytes).unwrap();
        assert_eq!(frame, back);

        let mut ring = DeltaRingBuffer::new(3);
        let frames: Vec<DeltaCapsuleFrame> = (0..6u64)
            .map(|i| DeltaCapsuleFrame {
                submission: CapsuleSubmission {
                    submission_id: i,
                    domain_id: i,
                    peer_id: 10 + i,
                    subnet_prefix: 100 + i,
                    pow_seconds: 2.0,
                },
                epoch: 1,
                payload: vec![i as u8; 8],
            })
            .collect();
        let added = ring.ingest_epoch(1, frames);
        assert_eq!(added, 3);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.drain_for_compaction().len(), 3);
        assert!(ring.is_empty());
    }
}
