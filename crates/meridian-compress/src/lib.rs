//! Production Rust implementation of Meridian's `MRD1` compressed Stage-0 index.

pub mod crypto;
pub mod ffi;
pub mod index;
pub mod tokenize;
pub mod zlib_ffi;

pub use index::{CrawlDoc, IndexParams, MeridianIndex};
