//! Subnet-First Rendezvous Hashing (HRW) and 2-of-3 Distinct-Subnet Crawl Quorum.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

pub const CELL_SALT_OUTER: u64 = 0x0A11_CE01;
pub const CELL_SALT_INNER: u64 = 0x0BEE_F001;
pub const CRAWL_SALT_OUTER: u64 = 0x0C4A_0101;
pub const CRAWL_SALT_INNER: u64 = 0x0D03_A101;

/// Canonical SplitMix64 rendezvous hash mapping `(a, b, salt)` -> `u64`.
#[inline(always)]
pub fn hrw_hash_u64(a: u64, b: u64, salt: u64) -> u64 {
    let x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let y = b.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut z = x ^ y ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn cmp_sub_candidate(a: &(u64, usize), b: &(u64, usize)) -> Ordering {
    // Higher hash first; on exact ties, smaller index first (matches NumPy mergesort).
    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

#[allow(clippy::too_many_arguments)]
fn select_bucket_subnet_first(
    bucket_id: u64,
    u_subs: &[u64],
    starts: &[usize],
    ends: &[usize],
    s_peers: &[u64],
    k_eff: usize,
    salt_outer: u64,
    salt_inner: u64,
    out_row: &mut [i64],
) {
    let pack_idx_mask = s_peers.len() < (1 << 20);
    // Maintain sorted top-k_eff outer subnet candidates descending by score.
    let mut top: Vec<(u64, usize)> = Vec::with_capacity(k_eff + 1);
    for (s_i, &sub) in u_subs.iter().enumerate() {
        let score = hrw_hash_u64(sub, bucket_id, salt_outer);
        if top.len() < k_eff {
            top.push((score, s_i));
            if top.len() == k_eff {
                top.sort_by(cmp_sub_candidate);
            }
        } else {
            let last = top[k_eff - 1];
            if cmp_sub_candidate(&(score, s_i), &last) == Ordering::Less {
                top[k_eff - 1] = (score, s_i);
                top.sort_by(cmp_sub_candidate);
            }
        }
    }
    if top.len() < k_eff {
        top.sort_by(cmp_sub_candidate);
    }

    for (slot, &(_, s_i)) in top.iter().enumerate() {
        let st = starts[s_i];
        let en = ends[s_i];
        let mut best_key = 0u64;
        let mut best_pos = st;
        let mut first = true;
        for (offset, &pid) in s_peers[st..en].iter().enumerate() {
            let pos = st + offset;
            let raw = hrw_hash_u64(pid, bucket_id, salt_inner);
            let key = if pack_idx_mask {
                (raw & 0xFFFF_FFFF_FFF0_0000) | (pos as u64)
            } else {
                raw
            };
            if first || key > best_key {
                best_key = key;
                best_pos = pos;
                first = false;
            }
        }
        out_row[slot] = s_peers[best_pos] as i64;
    }
}

/// Select up to `k` peers per bucket via Subnet-First HRW or peer-ID HRW fallback.
/// Returns a row-major `Vec<i64>` of length `bucket_ids.len() * k` padded with `-1`.
#[allow(clippy::too_many_arguments)]
pub fn hrw_select_k(
    peer_ids: &[u64],
    subnet_prefixes: &[u64],
    pow_bits: &[i32],
    bucket_ids: &[u64],
    k: usize,
    min_pow_bits: i32,
    subnet_first: bool,
    max_per_subnet: usize,
    salt_outer: u64,
    salt_inner: u64,
) -> Vec<i64> {
    let n_buckets = bucket_ids.len();
    let mut out = vec![-1i64; n_buckets.saturating_mul(k)];
    if k == 0 || n_buckets == 0 || peer_ids.is_empty() {
        return out;
    }
    assert_eq!(peer_ids.len(), subnet_prefixes.len());
    assert_eq!(peer_ids.len(), pow_bits.len());

    let mut elig: Vec<(u64, u64, usize)> = Vec::with_capacity(peer_ids.len());
    for i in 0..peer_ids.len() {
        if pow_bits[i] >= min_pow_bits {
            elig.push((subnet_prefixes[i], peer_ids[i], i));
        }
    }
    if elig.is_empty() {
        return out;
    }

    if subnet_first {
        // Stable sort by /16 subnet prefix while preserving arrival order inside each subnet.
        elig.sort_by_key(|&(sub, _, orig)| (sub, orig));
        let m_elig = elig.len();
        let mut s_peers = Vec::with_capacity(m_elig);
        let mut u_subs = Vec::new();
        let mut starts = Vec::new();
        let mut ends = Vec::new();

        let mut cur_sub = elig[0].0;
        u_subs.push(cur_sub);
        starts.push(0);
        for (pos, &(sub, pid, _)) in elig.iter().enumerate() {
            s_peers.push(pid);
            if sub != cur_sub {
                ends.push(pos);
                cur_sub = sub;
                u_subs.push(cur_sub);
                starts.push(pos);
            }
        }
        ends.push(m_elig);

        let k_eff = k.min(u_subs.len());
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);

        if workers > 1 && n_buckets >= 32 && u_subs.len() >= 64 {
            let buckets_per_chunk = n_buckets.div_ceil(workers);
            std::thread::scope(|scope| {
                for (c_idx, out_chunk) in out.chunks_mut(buckets_per_chunk * k).enumerate() {
                    let b_start = c_idx * buckets_per_chunk;
                    let b_count = out_chunk.len() / k;
                    let b_slice = &bucket_ids[b_start..b_start + b_count];
                    let u_subs_r = &u_subs;
                    let starts_r = &starts;
                    let ends_r = &ends;
                    let s_peers_r = &s_peers;
                    scope.spawn(move || {
                        for (loc_i, &bid) in b_slice.iter().enumerate() {
                            select_bucket_subnet_first(
                                bid,
                                u_subs_r,
                                starts_r,
                                ends_r,
                                s_peers_r,
                                k_eff,
                                salt_outer,
                                salt_inner,
                                &mut out_chunk[loc_i * k..(loc_i + 1) * k],
                            );
                        }
                    });
                }
            });
        } else {
            for (b_i, &bid) in bucket_ids.iter().enumerate() {
                select_bucket_subnet_first(
                    bid,
                    &u_subs,
                    &starts,
                    &ends,
                    &s_peers,
                    k_eff,
                    salt_outer,
                    salt_inner,
                    &mut out[b_i * k..(b_i + 1) * k],
                );
            }
        }
        return out;
    }

    // Peer-ID HRW fallback (optionally bounded by max_per_subnet)
    let max_sub = max_per_subnet.max(1);
    let k_eff = k.min(elig.len());
    let mut scored: Vec<(u64, usize, u64, u64)> = Vec::with_capacity(elig.len());
    let mut sub_cnt: HashMap<u64, usize> = HashMap::new();

    for (b_i, &bid) in bucket_ids.iter().enumerate() {
        scored.clear();
        sub_cnt.clear();
        for (pos, &(sub, pid, _)) in elig.iter().enumerate() {
            let s = hrw_hash_u64(pid, bid, salt_inner);
            scored.push((s, pos, pid, sub));
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut picked = 0usize;
        for &(_, _, pid, sub) in &scored {
            let entry = sub_cnt.entry(sub).or_insert(0);
            if *entry >= max_sub {
                continue;
            }
            *entry += 1;
            out[b_i * k + picked] = pid as i64;
            picked += 1;
            if picked >= k_eff {
                break;
            }
        }
    }
    out
}

/// Assign `r_replicas` online peers to every Semantic Cell `0..num_cells`.
pub fn assign_cell_replicas(
    peer_ids: &[u64],
    subnet_prefixes: &[u64],
    pow_bits: &[i32],
    num_cells: usize,
    r_replicas: usize,
    min_pow_bits: i32,
    subnet_first: bool,
    max_per_subnet: usize,
) -> Vec<i64> {
    let cell_ids: Vec<u64> = (0..num_cells as u64).collect();
    hrw_select_k(
        peer_ids,
        subnet_prefixes,
        pow_bits,
        &cell_ids,
        r_replicas,
        min_pow_bits,
        subnet_first,
        max_per_subnet,
        CELL_SALT_OUTER,
        CELL_SALT_INNER,
    )
}

/// Deterministically assign `k` Rendezvous crawl lease holders per domain ID.
pub fn select_crawl_lease_holders(
    peer_ids: &[u64],
    subnet_prefixes: &[u64],
    pow_bits: &[i32],
    domain_ids: &[u64],
    k: usize,
    min_pow_bits: i32,
    subnet_first: bool,
    max_per_subnet: usize,
) -> Vec<i64> {
    hrw_select_k(
        peer_ids,
        subnet_prefixes,
        pow_bits,
        domain_ids,
        k,
        min_pow_bits,
        subnet_first,
        max_per_subnet,
        CRAWL_SALT_OUTER,
        CRAWL_SALT_INNER,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrawlProposal {
    pub peer_id: u64,
    pub subnet_prefix: u64,
    pub content_digest: i64,
}

/// Accept a crawl update only with k-of-n distinct-`/16`-subnet lease agreement.
pub fn admit_crawl_update(
    proposals: &[CrawlProposal],
    lease_holders: &[u64],
    threshold: usize,
) -> Option<i64> {
    if proposals.is_empty() || lease_holders.is_empty() || threshold == 0 {
        return None;
    }
    let lease_set: HashSet<u64> = lease_holders.iter().copied().collect();
    let mut seen_lease_subs: HashSet<u64> = HashSet::with_capacity(lease_holders.len());
    let mut digest_subnets: HashMap<i64, HashSet<u64>> = HashMap::new();

    for prop in proposals {
        if !lease_set.contains(&prop.peer_id) {
            continue;
        }
        if !seen_lease_subs.insert(prop.subnet_prefix) {
            continue;
        }
        let s_set = digest_subnets.entry(prop.content_digest).or_default();
        s_set.insert(prop.subnet_prefix);
        if s_set.len() >= threshold {
            return Some(prop.content_digest);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hrw_hash_known_vectors() {
        assert_eq!(hrw_hash_u64(0, 0, 0), 0);
        assert_eq!(
            hrw_hash_u64(1001, 42, CELL_SALT_INNER),
            hrw_hash_u64(1001, 42, CELL_SALT_INNER)
        );
        assert_ne!(
            hrw_hash_u64(1001, 42, CELL_SALT_OUTER),
            hrw_hash_u64(1001, 42, CELL_SALT_INNER)
        );
    }

    #[test]
    fn subnet_first_hrw_enforces_distinct_subnets_against_sybil_cluster() {
        let mut peer_ids = Vec::new();
        let mut subnets = Vec::new();
        let mut pows = Vec::new();
        // 50 honest peers across 50 unique /16s
        for i in 0..50u64 {
            peer_ids.push(10_000 + i);
            subnets.push(1_000 + i);
            pows.push(18);
        }
        // 200 Sybil peers packed into 2 /16s
        for i in 0..200u64 {
            peer_ids.push(90_000 + i);
            subnets.push(9_000 + (i % 2));
            pows.push(18);
        }
        let assigned = assign_cell_replicas(&peer_ids, &subnets, &pows, 32, 11, 18, true, 1);
        for c in 0..32 {
            let row = &assigned[c * 11..(c + 1) * 11];
            let mut chosen_subs = HashSet::new();
            let mut sybils_in_cell = 0usize;
            for &pid in row {
                assert!(pid >= 0);
                let idx = peer_ids.iter().position(|&p| p == pid as u64).unwrap();
                assert!(chosen_subs.insert(subnets[idx]));
                if subnets[idx] >= 9_000 {
                    sybils_in_cell += 1;
                }
            }
            assert!(sybils_in_cell <= 2);
        }
    }

    #[test]
    fn crawl_quorum_rejects_unsolicited_spoofer_and_single_subnet_votes() {
        let leases = vec![101, 102, 103];
        let proposals = vec![
            // Spoofed external submission tries to race ahead
            CrawlProposal {
                peer_id: 999,
                subnet_prefix: 77,
                content_digest: 666,
            },
            // Legitimate lease holder #1 and #2 in SAME subnet -> counts only once!
            CrawlProposal {
                peer_id: 101,
                subnet_prefix: 10,
                content_digest: 666,
            },
            CrawlProposal {
                peer_id: 102,
                subnet_prefix: 10,
                content_digest: 666,
            },
        ];
        assert_eq!(admit_crawl_update(&proposals, &leases, 2), None);

        let good = vec![
            CrawlProposal {
                peer_id: 999,
                subnet_prefix: 77,
                content_digest: 666,
            },
            CrawlProposal {
                peer_id: 101,
                subnet_prefix: 10,
                content_digest: 4242,
            },
            CrawlProposal {
                peer_id: 102,
                subnet_prefix: 11,
                content_digest: 4242,
            },
        ];
        assert_eq!(admit_crawl_update(&good, &leases, 2), Some(4242));
    }
}
