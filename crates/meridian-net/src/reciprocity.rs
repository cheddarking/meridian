//! Bilateral BitTorrent Tit-for-Tat Reciprocity + `/16`-bounded Mobile Free Tier.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandwidthRequest {
    pub peer_id: u64,
    pub subnet_prefix: u64,
    pub demand_units: f64,
    pub reciprocity_credit: f64,
}

/// Allocate epoch bandwidth capacity with `80%` reciprocity + `20%` `/16`-bounded free tier.
/// Enforces strict capacity conservation (`sum(out) <= total_capacity`).
pub fn allocate_bandwidth(
    requests: &[BandwidthRequest],
    total_capacity: f64,
    free_tier_frac: f64,
    per_peer_cap: f64,
    per_subnet_cap: f64,
) -> Vec<f64> {
    let n = requests.len();
    let mut alloc = vec![0.0f64; n];
    if n == 0 || total_capacity <= 0.0 || !total_capacity.is_finite() {
        return alloc;
    }

    let free_frac = free_tier_frac.clamp(0.0, 1.0);
    let free_cap = free_frac * total_capacity;
    let recip_cap = (total_capacity - free_cap).max(0.0);

    let mut total_recip_demand = 0.0f64;
    let mut recip_cnt = 0usize;
    let mut free_sub_counts: HashMap<u64, usize> = HashMap::new();

    for req in requests {
        if req.demand_units > 0.0 {
            if req.reciprocity_credit > 0.0 {
                total_recip_demand += req.demand_units;
                recip_cnt += 1;
            } else {
                *free_sub_counts.entry(req.subnet_prefix).or_insert(0) += 1;
            }
        }
    }

    // 1. Reciprocity pool
    if recip_cnt > 0 && recip_cap > 0.0 {
        if total_recip_demand <= recip_cap {
            for (i, req) in requests.iter().enumerate() {
                if req.reciprocity_credit > 0.0 && req.demand_units > 0.0 {
                    alloc[i] = req.demand_units;
                }
            }
        } else {
            let mut w_sum = 0.0f64;
            for req in requests {
                if req.reciprocity_credit > 0.0 && req.demand_units > 0.0 {
                    w_sum += req.demand_units * req.reciprocity_credit.max(1e-6);
                }
            }
            let denom = w_sum.max(1e-12);
            for (i, req) in requests.iter().enumerate() {
                if req.reciprocity_credit > 0.0 && req.demand_units > 0.0 {
                    let w = req.demand_units * req.reciprocity_credit.max(1e-6);
                    alloc[i] = req.demand_units.min(recip_cap * (w / denom));
                }
            }
        }
    }

    // 2. Asymmetric `/16`-bounded free tier for mobile / low-resource nodes
    if !free_sub_counts.is_empty() && free_cap > 0.0 {
        let peer_cap = per_peer_cap.max(0.0);
        let sub_cap = per_subnet_cap.max(0.0);
        let mut total_prelim = 0.0f64;

        for (i, req) in requests.iter().enumerate() {
            if req.reciprocity_credit <= 0.0 && req.demand_units > 0.0 {
                let s_cnt = (*free_sub_counts.get(&req.subnet_prefix).unwrap_or(&1)).max(1);
                let peer_lim = req.demand_units.min(peer_cap);
                let sub_fair = sub_cap / (s_cnt as f64);
                let prelim = peer_lim.min(sub_fair);
                alloc[i] = prelim;
                total_prelim += prelim;
            }
        }
        let scale = if total_prelim > 0.0 {
            (free_cap / total_prelim).min(1.0)
        } else {
            0.0
        };
        for (i, req) in requests.iter().enumerate() {
            if req.reciprocity_credit <= 0.0 && req.demand_units > 0.0 {
                alloc[i] *= scale;
            }
        }
    }

    alloc
}

/// Stateful bilateral reciprocity ledger for live node accounting across epochs.
#[derive(Debug, Clone)]
pub struct ReciprocityLedger {
    decay: f64,
    credits: HashMap<u64, f64>,
}

impl ReciprocityLedger {
    pub fn new(decay: f64) -> Self {
        Self {
            decay: decay.clamp(0.0, 1.0),
            credits: HashMap::new(),
        }
    }

    pub fn record_exchange(&mut self, peer_id: u64, bytes_from_peer: f64, bytes_to_peer: f64) {
        let entry = self.credits.entry(peer_id).or_insert(0.0);
        *entry = (*entry + bytes_from_peer - bytes_to_peer).max(0.0);
    }

    pub fn credit_for(&self, peer_id: u64) -> f64 {
        self.credits.get(&peer_id).copied().unwrap_or(0.0)
    }

    pub fn advance_epoch(&mut self) {
        for v in self.credits.values_mut() {
            *v *= self.decay;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_conserved_and_whitewash_sybil_subnet_bounded() {
        let mut reqs = Vec::new();
        // 100 honest full nodes with credit 1.0
        for i in 0..100u64 {
            reqs.push(BandwidthRequest {
                peer_id: i,
                subnet_prefix: 1000 + i,
                demand_units: 1.0,
                reciprocity_credit: 1.0,
            });
        }
        // 20 mobile free-tier nodes in unique subnets
        for i in 0..20u64 {
            reqs.push(BandwidthRequest {
                peer_id: 2000 + i,
                subnet_prefix: 3000 + i,
                demand_units: 0.8,
                reciprocity_credit: 0.0,
            });
        }
        // 100 whitewash Sybil identities packed into 2 subnets asking for huge bandwidth
        for i in 0..100u64 {
            reqs.push(BandwidthRequest {
                peer_id: 90_000 + i,
                subnet_prefix: 9_000 + (i % 2),
                demand_units: 10.0,
                reciprocity_credit: 0.0,
            });
        }

        let alloc = allocate_bandwidth(&reqs, 200.0, 0.20, 1.0, 2.5);
        let sum: f64 = alloc.iter().sum();
        assert!(sum <= 200.0 + 1e-9);
        // All 100 honest full peers receive 100% of their 1.0 demand
        for &v in &alloc[..100] {
            assert!((v - 1.0).abs() < 1e-9);
        }
        // Honest mobile peers stay well served while Sybil cluster stays < 15% of capacity
        let mob_got: f64 = alloc[100..120].iter().sum();
        let syb_got: f64 = alloc[120..].iter().sum();
        assert!(mob_got / (20.0 * 0.8) > 0.90);
        assert!(syb_got / sum < 0.05);
    }
}
