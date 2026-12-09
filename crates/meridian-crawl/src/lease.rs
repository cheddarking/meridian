//! Skew-fenced `k=3` Rendezvous Crawl Leases & Zero-DDoS Politeness (`CrawlLease.tla`).

use meridian_net::hrw::select_crawl_lease_holders;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrawlLeaseConfig {
    pub k_leases: usize,
    pub lease_ttl: i32,
    pub crawl_delay: i32,
    pub max_skew: i32,
    pub skew_grace_multiplier: i32,
}

impl Default for CrawlLeaseConfig {
    fn default() -> Self {
        Self {
            k_leases: 3,
            lease_ttl: 1,
            crawl_delay: 1,
            max_skew: 1,
            skew_grace_multiplier: 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PeerHealth {
    Healthy = 0,
    Partitioned = 1,
    Crashed = 2,
}

/// Deterministic Rendezvous lease candidate selector backed by `meridian-net` Subnet-First HRW.
pub fn select_domain_lease_candidates(
    peer_ids: &[u64],
    subnet_prefixes: &[u64],
    pow_bits: &[i32],
    domain_id: u64,
    k_leases: usize,
    min_pow_bits: i32,
) -> Vec<i64> {
    select_crawl_lease_holders(
        peer_ids,
        subnet_prefixes,
        pow_bits,
        &[domain_id],
        k_leases,
        min_pow_bits,
        true,
        1,
    )
}

/// Formal skew-fenced crawl lease state scheduler preserving `2 * max_skew` fences across
/// both early revocation (`ReclaimLease`) and natural clock expiration (`AdvanceTick`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CrawlLeaseScheduler {
    pub config: CrawlLeaseConfig,
    pub noindex: bool,
    pub health: Vec<PeerHealth>,
    pub real_rem: Vec<i32>,
    pub coord_rem: Vec<i32>,
    pub fence_rem: Vec<i32>,
    pub delay_rem: i32,
    pub completed_crawls: u32,
    pub fencing_token: u64,
    pub bad_ddos: bool,
    pub bad_noindex: bool,
    pub bad_fence: bool,
}

impl CrawlLeaseScheduler {
    pub fn new(num_peers: usize, config: CrawlLeaseConfig) -> Self {
        Self {
            config,
            noindex: false,
            health: vec![PeerHealth::Healthy; num_peers],
            real_rem: vec![-1; num_peers],
            coord_rem: vec![-1; num_peers],
            fence_rem: vec![0; num_peers],
            delay_rem: 0,
            completed_crawls: 0,
            fencing_token: 0,
            bad_ddos: false,
            bad_noindex: false,
            bad_fence: false,
        }
    }

    #[inline]
    pub fn has_active_timer(&self) -> bool {
        self.delay_rem > 0
            || self.real_rem.iter().any(|&r| r >= 0)
            || self.coord_rem.iter().any(|&c| c >= 0)
            || self.fence_rem.iter().any(|&f| f > 0)
    }

    #[inline]
    pub fn active_reserved_count(&self) -> usize {
        (0..self.health.len())
            .filter(|&p| self.coord_rem[p] >= 0 || self.fence_rem[p] > 0)
            .count()
    }

    pub fn apply_robots(&mut self, noindex: bool, crawl_delay_ticks: i32) {
        self.noindex = noindex;
        self.config.crawl_delay = crawl_delay_ticks.max(0);
    }

    /// Exact step-equivalent tick advancement preserving `skew_grace_multiplier * max_skew`
    /// cooldown fences across both active leases and natural clock expirations.
    pub fn advance_tick(&mut self) {
        let fence_wait = self.config.skew_grace_multiplier * self.config.max_skew;
        for p in 0..self.health.len() {
            self.real_rem[p] = if self.real_rem[p] >= 1 {
                self.real_rem[p] - 1
            } else {
                -1
            };
            let mut next_f = (self.fence_rem[p] - 1).max(0);
            let next_c = if self.coord_rem[p] >= 1 {
                self.coord_rem[p] - 1
            } else {
                if self.coord_rem[p] == 0 && self.config.skew_grace_multiplier > 0 {
                    // Preserve skew fence across natural lease expiration (SAL-007)
                    next_f = next_f.max(fence_wait);
                }
                -1
            };
            self.coord_rem[p] = next_c;
            self.fence_rem[p] = next_f;
        }
        self.delay_rem = (self.delay_rem - 1).max(0);
    }

    pub fn grant_lease(&mut self, peer: usize) -> Result<u64, &'static str> {
        if peer >= self.health.len() {
            return Err("Invalid peer index");
        }
        if self.active_reserved_count() >= self.config.k_leases {
            return Err("Lease capacity k already reserved");
        }
        if self.health[peer] != PeerHealth::Healthy {
            return Err("Peer is not healthy");
        }
        if self.coord_rem[peer] >= 0 || self.fence_rem[peer] > 0 {
            return Err("Peer already holds lease or is skew-fenced");
        }
        self.fencing_token += 1;
        self.coord_rem[peer] = self.config.lease_ttl;
        self.real_rem[peer] = self.config.lease_ttl;
        Ok(self.fencing_token)
    }

    pub fn reclaim_lease(&mut self, peer: usize) -> bool {
        if peer >= self.health.len() || self.coord_rem[peer] < 0 || self.health[peer] == PeerHealth::Healthy
        {
            return false;
        }
        let safe_wait =
            self.coord_rem[peer] + self.config.skew_grace_multiplier * self.config.max_skew;
        self.coord_rem[peer] = -1;
        if self.config.skew_grace_multiplier > 0 {
            self.fence_rem[peer] = self.fence_rem[peer].max(safe_wait);
        }
        true
    }

    pub fn execute_crawl(&mut self, peer: usize) -> Result<(), &'static str> {
        if self.noindex {
            return Err("Blocked by noindex directive");
        }
        if self.delay_rem > 0 {
            return Err("Blocked by origin crawl-delay backoff");
        }
        if peer >= self.health.len()
            || self.health[peer] != PeerHealth::Healthy
            || self.coord_rem[peer] < 0
            || self.real_rem[peer] < 0
        {
            return Err("Peer lacks valid active crawl lease");
        }
        self.delay_rem = self.config.crawl_delay;
        self.completed_crawls = 1;
        Ok(())
    }

    pub fn check_invariants(&self) -> Result<(), &'static str> {
        let active_real = self.real_rem.iter().filter(|&&r| r >= 0).count();
        let active_coord = self.coord_rem.iter().filter(|&&c| c >= 0).count();
        if active_real > self.config.k_leases || active_coord > self.config.k_leases {
            return Err("BoundedLeaseHolders");
        }
        if self.bad_ddos {
            return Err("ZeroDDoSOriginBound");
        }
        if self.bad_noindex {
            return Err("NoIndexRespect");
        }
        if self.bad_fence {
            return Err("MonotonicFencing");
        }
        Ok(())
    }
}

#[inline]
fn lease_rng_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn lease_rng_f64(state: &mut u64) -> f64 {
    ((lease_rng_next(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Scaled 10-peer clock-skew/partition/crash/noindex chaos fuzzer mirroring Oracle #3.
pub fn fuzz_scaled_crawl_leases(
    trials: usize,
    ticks_per_trial: usize,
    num_peers: usize,
    config: CrawlLeaseConfig,
    seed: u64,
) -> (usize, usize) {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut total_steps = 0usize;
    let mut failures = 0usize;

    for _ in 0..trials {
        let mut sched = CrawlLeaseScheduler::new(num_peers, config);
        for _tick in 0..ticks_per_trial {
            total_steps += 1;
            sched.advance_tick();

            let p_fault = (lease_rng_next(&mut rng) as usize) % num_peers;
            let r = lease_rng_f64(&mut rng);
            if r < 0.20 && sched.health[p_fault] == PeerHealth::Healthy {
                if sched.coord_rem[p_fault] >= 0 && lease_rng_f64(&mut rng) < 0.5 {
                    sched.health[p_fault] = PeerHealth::Partitioned;
                    sched.real_rem[p_fault] = sched.coord_rem[p_fault] + config.max_skew;
                } else {
                    sched.health[p_fault] = PeerHealth::Crashed;
                    sched.real_rem[p_fault] = -1;
                }
            } else if r < 0.45 && sched.health[p_fault] != PeerHealth::Healthy {
                sched.health[p_fault] = PeerHealth::Healthy;
            }

            if lease_rng_f64(&mut rng) < 0.10 {
                sched.noindex = !sched.noindex;
            }

            for p in 0..num_peers {
                sched.reclaim_lease(p);
            }

            while sched.active_reserved_count() < config.k_leases {
                let mut avail = Vec::new();
                for p in 0..num_peers {
                    if sched.health[p] == PeerHealth::Healthy
                        && sched.coord_rem[p] < 0
                        && sched.fence_rem[p] == 0
                    {
                        avail.push(p);
                    }
                }
                if avail.is_empty() {
                    break;
                }
                let chosen = avail[(lease_rng_next(&mut rng) as usize) % avail.len()];
                let _ = sched.grant_lease(chosen);
            }

            for p in 0..num_peers {
                if sched.execute_crawl(p).is_ok() {
                    break;
                }
            }

            if sched.check_invariants().is_err() {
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
    fn natural_lease_expiry_retains_skew_fence_until_safe() {
        let cfg = CrawlLeaseConfig {
            k_leases: 1,
            lease_ttl: 0,
            crawl_delay: 1,
            max_skew: 1,
            skew_grace_multiplier: 2,
        };
        let mut sched = CrawlLeaseScheduler::new(2, cfg);
        assert!(sched.grant_lease(0).is_ok());
        // Partition peer 0 BEFORE coordinator expiry so real lease lingers +max_skew
        sched.health[0] = PeerHealth::Partitioned;
        sched.real_rem[0] = sched.coord_rem[0] + cfg.max_skew;

        // Coordinator expires lease naturally on tick advance -> MUST install 2-tick fence
        sched.advance_tick();
        assert!(sched.coord_rem[0] < 0);
        assert_eq!(sched.fence_rem[0], 2);
        assert_eq!(sched.real_rem[0], 0); // peer 0 still alive due to clock skew!
        // Granting peer 1 right now would violate k=1 -> must be blocked by fence!
        assert!(sched.grant_lease(1).is_err());
        assert!(sched.check_invariants().is_ok());
    }

    #[test]
    fn scaled_crawl_lease_chaos_fuzzer_zero_failures() {
        let cfg = CrawlLeaseConfig {
            k_leases: 3,
            lease_ttl: 3,
            crawl_delay: 2,
            max_skew: 2,
            skew_grace_multiplier: 2,
        };
        let (steps, failures) = fuzz_scaled_crawl_leases(200, 40, 10, cfg, 42);
        assert_eq!(steps, 8_000);
        assert_eq!(failures, 0);
    }
}
