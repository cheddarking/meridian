//! Production Rust networking, privacy routing, anti-flood, trust-lens,
//! and bandwidth reciprocity engine for Meridian (`RFC-002`).

pub mod ffi;
pub mod gossip_delta;
pub mod hrw;
pub mod node;
pub mod onion;
pub mod reciprocity;
pub mod transport;
pub mod trust;

/// Protocol hyperparameters matching `RFC-002` and `oracle2/protocol.py::ProtocolParams`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProtocolParams {
    pub r_replicas: usize,
    pub max_per_subnet: usize,
    pub subnet_first_hrw: bool,
    pub pow_bits: i32,
    pub ppr_alpha: f64,
    pub ppr_iters: usize,
    pub crawl_quorum_k: usize,
    pub crawl_quorum_threshold: usize,
    pub base_publish_pow_s: f64,
    pub progressive_pow_exponent: f64,
    pub max_capsules_per_subnet_per_epoch: usize,
    pub max_capsules_per_domain_per_epoch: usize,
    pub relay_hops: usize,
    pub subnet_diverse_relays: bool,
    pub fixed_frame_padding: bool,
    pub mix_jitter_ms: f64,
    pub decoy_cells_per_query: usize,
    pub free_tier_capacity_frac: f64,
    pub free_tier_per_peer_cap: f64,
    pub free_tier_per_subnet_cap: f64,
}

impl Default for ProtocolParams {
    fn default() -> Self {
        Self {
            r_replicas: 11,
            max_per_subnet: 1,
            subnet_first_hrw: true,
            pow_bits: 18,
            ppr_alpha: 0.65,
            ppr_iters: 25,
            crawl_quorum_k: 3,
            crawl_quorum_threshold: 2,
            base_publish_pow_s: 2.0,
            progressive_pow_exponent: 2.0,
            max_capsules_per_subnet_per_epoch: 8,
            max_capsules_per_domain_per_epoch: 4,
            relay_hops: 2,
            subnet_diverse_relays: true,
            fixed_frame_padding: true,
            mix_jitter_ms: 18.0,
            decoy_cells_per_query: 1,
            free_tier_capacity_frac: 0.20,
            free_tier_per_peer_cap: 1.0,
            free_tier_per_subnet_cap: 2.5,
        }
    }
}
