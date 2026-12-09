//! 2-of-3 Quorum & zkTLS Crawl Attestation with Byzantine equivocation pinning (`Attestation.tla`).

use std::collections::{BTreeSet, HashSet};

use meridian_compress::crypto::blake2b;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZkTlsProof {
    pub domain_id: u64,
    pub epoch: u64,
    pub content_digest: [u8; 32],
    pub notary_id: u64,
    pub mac_tag: [u8; 16],
}

fn compute_zktls_tag(
    notary_key: &[u8; 32],
    domain_id: u64,
    epoch: u64,
    content_digest: &[u8; 32],
    notary_id: u64,
) -> [u8; 16] {
    let mut buf = Vec::with_capacity(32 + 5 + 8 + 8 + 32 + 8);
    buf.extend_from_slice(notary_key);
    buf.extend_from_slice(b"ZKTLS");
    buf.extend_from_slice(&domain_id.to_le_bytes());
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(content_digest);
    buf.extend_from_slice(&notary_id.to_le_bytes());
    let d = blake2b(&buf, 16);
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&d);
    tag
}

impl ZkTlsProof {
    pub fn issue(
        notary_key: &[u8; 32],
        domain_id: u64,
        epoch: u64,
        content_digest: [u8; 32],
        notary_id: u64,
    ) -> Self {
        let mac_tag = compute_zktls_tag(notary_key, domain_id, epoch, &content_digest, notary_id);
        Self {
            domain_id,
            epoch,
            content_digest,
            notary_id,
            mac_tag,
        }
    }

    pub fn verify(&self, notary_key: &[u8; 32]) -> bool {
        let expected = compute_zktls_tag(
            notary_key,
            self.domain_id,
            self.epoch,
            &self.content_digest,
            self.notary_id,
        );
        let mut diff = 0u8;
        for i in 0..16 {
            diff |= self.mac_tag[i] ^ expected[i];
        }
        diff == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuorumVote {
    pub epoch: u64,
    pub signer_id: usize,
    pub subnet_prefix: u64,
    pub content_digest: u64,
}

#[derive(Debug, Clone)]
pub struct AttestationLedger {
    pub quorum_threshold: usize,
    pub deduplicate_signer_subnet: bool,
    pub committed_epoch: u64,
    pub committed_digest: u64,
    pub votes: BTreeSet<QuorumVote>,
    pub banned_signers: BTreeSet<usize>,
    pub bad_monotonic: bool,
}

impl AttestationLedger {
    pub fn new(quorum_threshold: usize, deduplicate_signer_subnet: bool) -> Self {
        Self {
            quorum_threshold: quorum_threshold.max(1),
            deduplicate_signer_subnet,
            committed_epoch: 0,
            committed_digest: 0,
            votes: BTreeSet::new(),
            banned_signers: BTreeSet::new(),
            bad_monotonic: false,
        }
    }

    pub fn submit_vote(&mut self, vote: QuorumVote) {
        if self.deduplicate_signer_subnet {
            let conflict = self
                .votes
                .iter()
                .any(|v| v.epoch == vote.epoch && v.signer_id == vote.signer_id && v.content_digest != vote.content_digest);
            if conflict {
                self.banned_signers.insert(vote.signer_id);
            }
        }
        self.votes.insert(vote);
    }

    pub fn try_commit_quorum(&mut self, epoch: u64, digest: u64) -> bool {
        if epoch <= self.committed_epoch {
            return false;
        }
        let mut valid_signers = HashSet::new();
        let mut valid_subnets = HashSet::new();
        for v in &self.votes {
            if v.epoch != epoch || v.content_digest != digest {
                continue;
            }
            if self.deduplicate_signer_subnet {
                if self.banned_signers.contains(&v.signer_id) {
                    continue;
                }
                if !valid_subnets.insert(v.subnet_prefix) {
                    continue;
                }
            }
            valid_signers.insert(v.signer_id);
        }
        if valid_signers.len() >= self.quorum_threshold {
            if epoch <= self.committed_epoch {
                self.bad_monotonic = true;
            }
            self.committed_epoch = epoch;
            self.committed_digest = digest;
            return true;
        }
        false
    }

    pub fn try_commit_zktls(
        &mut self,
        proof: &ZkTlsProof,
        notary_key: &[u8; 32],
        digest_id: u64,
    ) -> bool {
        if proof.epoch <= self.committed_epoch || !proof.verify(notary_key) {
            return false;
        }
        self.committed_epoch = proof.epoch;
        self.committed_digest = digest_id;
        true
    }

    pub fn check_invariants(&self, poison_digest: u64) -> Result<(), &'static str> {
        if self.committed_digest == poison_digest {
            return Err("NoForgedCommit");
        }
        if self.bad_monotonic {
            return Err("MonotonicEpochCommit");
        }
        if self.committed_epoch > 0 && self.committed_digest != self.committed_epoch {
            return Err("ValidProvenance");
        }
        Ok(())
    }
}

/// Randomized Byzantine equivocation & forged zkTLS fuzzer.
pub fn fuzz_attestation(trials: usize, steps_per_trial: usize, seed: u64) -> (usize, usize) {
    let mut rng = seed ^ 0xA77E_57A7_1001_0001;
    let mut next_u64 = || {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let notary_key = [0x5Au8; 32];
    let poison_digest = 999u64;
    let mut total_steps = 0usize;
    let mut failures = 0usize;

    for _ in 0..trials {
        let mut origin_ep = 1u64;
        let mut ledger = AttestationLedger::new(2, true);
        for _ in 0..steps_per_trial {
            total_steps += 1;
            let op = (next_u64() as usize) % 6;
            match op {
                0 if origin_ep < 4 => origin_ep += 1,
                1 => {
                    let signer = (next_u64() as usize) % 2;
                    ledger.submit_vote(QuorumVote {
                        epoch: origin_ep,
                        signer_id: signer,
                        subnet_prefix: 100 + signer as u64,
                        content_digest: origin_ep,
                    });
                }
                2 => {
                    // Byzantine signer 2 equivocates / tries POISON or replay
                    let ep = 1 + (next_u64() % 4);
                    let dig = if next_u64() % 2 == 0 {
                        poison_digest
                    } else {
                        ep
                    };
                    ledger.submit_vote(QuorumVote {
                        epoch: ep,
                        signer_id: 2,
                        subnet_prefix: 999,
                        content_digest: dig,
                    });
                }
                3 => {
                    // Forged zkTLS with wrong notary key must NEVER commit
                    let bad_key = [0x01u8; 32];
                    let forged = ZkTlsProof::issue(&bad_key, 1, origin_ep, [0x77u8; 32], 1);
                    let _ = ledger.try_commit_zktls(&forged, &notary_key, poison_digest);
                }
                4 => {
                    let valid =
                        ZkTlsProof::issue(&notary_key, 1, origin_ep, [origin_ep as u8; 32], 1);
                    let _ = ledger.try_commit_zktls(&valid, &notary_key, origin_ep);
                }
                _ => {
                    for dig in [origin_ep, poison_digest] {
                        if ledger.try_commit_quorum(origin_ep, dig) {
                            break;
                        }
                    }
                }
            }
            if ledger.check_invariants(poison_digest).is_err() {
                failures += 1;
                break;
            }
        }
    }

    (total_steps, failures)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byzantine_equivocation_and_forged_zktls_blocked() {
        let notary_key = [0x77u8; 32];
        let mut ledger = AttestationLedger::new(2, true);

        // Byzantine signer 2 attempts equivocation across POISON and epoch 1
        ledger.submit_vote(QuorumVote {
            epoch: 1,
            signer_id: 2,
            subnet_prefix: 500,
            content_digest: 999,
        });
        ledger.submit_vote(QuorumVote {
            epoch: 1,
            signer_id: 2,
            subnet_prefix: 500,
            content_digest: 1,
        });
        assert!(ledger.banned_signers.contains(&2));
        // Forged zkTLS proof fails verification
        let forged = ZkTlsProof::issue(&[0x11u8; 32], 7, 1, [0x01u8; 32], 1);
        assert!(!ledger.try_commit_zktls(&forged, &notary_key, 999));

        // 2 distinct honest subnets commit cleanly
        ledger.submit_vote(QuorumVote {
            epoch: 1,
            signer_id: 0,
            subnet_prefix: 10,
            content_digest: 1,
        });
        ledger.submit_vote(QuorumVote {
            epoch: 1,
            signer_id: 1,
            subnet_prefix: 20,
            content_digest: 1,
        });
        assert!(ledger.try_commit_quorum(1, 1));
        assert!(ledger.check_invariants(999).is_ok());

        // Stale epoch 1 replay after valid epoch 2 commit is rejected
        let p2 = ZkTlsProof::issue(&notary_key, 7, 2, [0x02u8; 32], 1);
        assert!(ledger.try_commit_zktls(&p2, &notary_key, 2));
        assert!(!ledger.try_commit_quorum(1, 1));
    }

    #[test]
    fn scaled_attestation_chaos_fuzzer_zero_failures() {
        let (steps, failures) = fuzz_attestation(200, 40, 42);
        assert_eq!(steps, 8_000);
        assert_eq!(failures, 0);
    }
}
