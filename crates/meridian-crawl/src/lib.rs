//! Production Rust `/.well-known/webindex` capsules, Hashcash PoW, `robots.txt`
//! politeness, skew-fenced `k=3` crawl leases, 2-of-3 & zkTLS attestation,
//! double-buffered crash-safe LSM storage, `256-d` Procrustes `Vec2Vec` bridge,
//! and exhaustive Oracle #3 formal state-machine verification (`RFC-003`).

pub mod attestation;
pub mod capsule;
pub mod ffi;
pub mod lease;
pub mod lsm;
pub mod model_check;
pub mod robots;
pub mod vec2vec;
