//! Panic-safe C-ABI exports (`libmeridian_net.so`) for Oracle #2 verification.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::gossip_delta::{admit_delta_capsules, required_publish_pow_seconds, CapsuleSubmission};
use crate::hrw::{admit_crawl_update, hrw_select_k, CrawlProposal};
use crate::onion::plan_oblivious_routes_batch;
use crate::reciprocity::{allocate_bandwidth, BandwidthRequest};
use crate::trust::compute_trust_lens;

#[no_mangle]
pub unsafe extern "C" fn meridian_net_hrw_select_k(
    peer_ids_ptr: *const u64,
    subnet_prefixes_ptr: *const u64,
    pow_bits_ptr: *const i32,
    num_peers: usize,
    bucket_ids_ptr: *const u64,
    num_buckets: usize,
    k: usize,
    min_pow_bits: i32,
    subnet_first: u8,
    max_per_subnet: usize,
    salt_outer: u64,
    salt_inner: u64,
    out_ptr: *mut i64,
    out_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_buckets == 0 || k == 0 {
            return 0;
        }
        if out_ptr.is_null() || out_len < num_buckets * k || bucket_ids_ptr.is_null() {
            return -1;
        }
        let buckets = std::slice::from_raw_parts(bucket_ids_ptr, num_buckets);
        let out_slice = std::slice::from_raw_parts_mut(out_ptr, num_buckets * k);
        if num_peers == 0 {
            out_slice.fill(-1);
            return 0;
        }
        if peer_ids_ptr.is_null() || subnet_prefixes_ptr.is_null() || pow_bits_ptr.is_null() {
            return -1;
        }
        let peer_ids = std::slice::from_raw_parts(peer_ids_ptr, num_peers);
        let subnets = std::slice::from_raw_parts(subnet_prefixes_ptr, num_peers);
        let pows = std::slice::from_raw_parts(pow_bits_ptr, num_peers);

        let res = hrw_select_k(
            peer_ids,
            subnets,
            pows,
            buckets,
            k,
            min_pow_bits,
            subnet_first != 0,
            max_per_subnet,
            salt_outer,
            salt_inner,
        );
        out_slice.copy_from_slice(&res);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_net_compute_trust_lens(
    num_domains: usize,
    edge_src_ptr: *const i32,
    edge_dst_ptr: *const i32,
    num_edges: usize,
    seed_domains_ptr: *const i32,
    num_seeds: usize,
    alpha: f64,
    iters: usize,
    out_ptr: *mut f64,
    out_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_domains == 0 {
            return 0;
        }
        if out_ptr.is_null() || out_len < num_domains {
            return -1;
        }
        let edge_src = if num_edges == 0 {
            &[]
        } else {
            if edge_src_ptr.is_null() {
                return -1;
            }
            std::slice::from_raw_parts(edge_src_ptr, num_edges)
        };
        let edge_dst = if num_edges == 0 {
            &[]
        } else {
            if edge_dst_ptr.is_null() {
                return -1;
            }
            std::slice::from_raw_parts(edge_dst_ptr, num_edges)
        };
        let seeds = if num_seeds == 0 {
            &[]
        } else {
            if seed_domains_ptr.is_null() {
                return -1;
            }
            std::slice::from_raw_parts(seed_domains_ptr, num_seeds)
        };
        let res = compute_trust_lens(num_domains, edge_src, edge_dst, seeds, alpha, iters);
        let out_slice = std::slice::from_raw_parts_mut(out_ptr, num_domains);
        out_slice.copy_from_slice(&res);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_net_admit_crawl_update(
    prop_peer_ids_ptr: *const u64,
    prop_subnets_ptr: *const u64,
    prop_digests_ptr: *const i64,
    num_proposals: usize,
    lease_holders_ptr: *const u64,
    num_leases: usize,
    threshold: usize,
    out_has_digest: *mut u8,
    out_digest: *mut i64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_has_digest.is_null() || out_digest.is_null() {
            return -1;
        }
        *out_has_digest = 0;
        *out_digest = 0;
        if num_proposals == 0 || num_leases == 0 {
            return 0;
        }
        if prop_peer_ids_ptr.is_null()
            || prop_subnets_ptr.is_null()
            || prop_digests_ptr.is_null()
            || lease_holders_ptr.is_null()
        {
            return -1;
        }
        let pids = std::slice::from_raw_parts(prop_peer_ids_ptr, num_proposals);
        let subs = std::slice::from_raw_parts(prop_subnets_ptr, num_proposals);
        let digs = std::slice::from_raw_parts(prop_digests_ptr, num_proposals);
        let leases = std::slice::from_raw_parts(lease_holders_ptr, num_leases);

        let mut props = Vec::with_capacity(num_proposals);
        for i in 0..num_proposals {
            props.push(CrawlProposal {
                peer_id: pids[i],
                subnet_prefix: subs[i],
                content_digest: digs[i],
            });
        }
        if let Some(d) = admit_crawl_update(&props, leases, threshold) {
            *out_has_digest = 1;
            *out_digest = d;
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn meridian_net_required_publish_pow_seconds(
    base_pow_s: f64,
    exponent: f64,
    domain_update_index: usize,
) -> f64 {
    catch_unwind(|| required_publish_pow_seconds(base_pow_s, exponent, domain_update_index))
        .unwrap_or(base_pow_s)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_net_admit_delta_capsules(
    sub_ids_ptr: *const u64,
    dom_ids_ptr: *const u64,
    peer_ids_ptr: *const u64,
    subnets_ptr: *const u64,
    pow_seconds_ptr: *const f64,
    num_subs: usize,
    capacity: usize,
    base_pow_s: f64,
    exponent: f64,
    max_per_domain: usize,
    max_per_subnet: usize,
    out_ids_ptr: *mut u64,
    out_cap: usize,
    out_count: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_count.is_null() {
            return -1;
        }
        *out_count = 0;
        if num_subs == 0 || capacity == 0 || out_cap == 0 {
            return 0;
        }
        if sub_ids_ptr.is_null()
            || dom_ids_ptr.is_null()
            || peer_ids_ptr.is_null()
            || subnets_ptr.is_null()
            || pow_seconds_ptr.is_null()
            || out_ids_ptr.is_null()
        {
            return -1;
        }
        let sids = std::slice::from_raw_parts(sub_ids_ptr, num_subs);
        let dids = std::slice::from_raw_parts(dom_ids_ptr, num_subs);
        let pids = std::slice::from_raw_parts(peer_ids_ptr, num_subs);
        let subs = std::slice::from_raw_parts(subnets_ptr, num_subs);
        let pows = std::slice::from_raw_parts(pow_seconds_ptr, num_subs);

        let mut list = Vec::with_capacity(num_subs);
        for i in 0..num_subs {
            list.push(CapsuleSubmission {
                submission_id: sids[i],
                domain_id: dids[i],
                peer_id: pids[i],
                subnet_prefix: subs[i],
                pow_seconds: pows[i],
            });
        }
        let res = admit_delta_capsules(
            &list,
            capacity,
            base_pow_s,
            exponent,
            max_per_domain,
            max_per_subnet,
        );
        let write_n = res.len().min(out_cap);
        let out_slice = std::slice::from_raw_parts_mut(out_ids_ptr, write_n);
        out_slice.copy_from_slice(&res[..write_n]);
        *out_count = write_n;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_net_plan_oblivious_routes_batch(
    online_peers_ptr: *const i64,
    num_online: usize,
    peer_subnets_ptr: *const u64,
    num_total_peers: usize,
    num_cells: usize,
    user_peers_ptr: *const i64,
    query_targets_ptr: *const i64,
    num_queries: usize,
    k_real: usize,
    relay_hops: usize,
    subnet_diverse: u8,
    decoy_cells: usize,
    seed: u64,
    out_hops_ptr: *mut i64,
    out_fetch_ptr: *mut i64,
    out_is_real_ptr: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_queries == 0 {
            return 0;
        }
        if peer_subnets_ptr.is_null()
            || user_peers_ptr.is_null()
            || query_targets_ptr.is_null()
            || out_fetch_ptr.is_null()
            || out_is_real_ptr.is_null()
        {
            return -1;
        }
        if relay_hops > 0 && (online_peers_ptr.is_null() || out_hops_ptr.is_null()) {
            return -1;
        }
        let online = if num_online == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(online_peers_ptr, num_online)
        };
        let subnets = std::slice::from_raw_parts(peer_subnets_ptr, num_total_peers);
        let users = std::slice::from_raw_parts(user_peers_ptr, num_queries);
        let targets = std::slice::from_raw_parts(query_targets_ptr, num_queries * k_real);

        let (hops, fetch, is_real) = plan_oblivious_routes_batch(
            online,
            subnets,
            num_cells,
            users,
            targets,
            k_real,
            relay_hops,
            subnet_diverse != 0,
            decoy_cells,
            seed,
        );
        if relay_hops > 0 {
            let out_h = std::slice::from_raw_parts_mut(out_hops_ptr, hops.len());
            out_h.copy_from_slice(&hops);
        }
        let out_f = std::slice::from_raw_parts_mut(out_fetch_ptr, fetch.len());
        out_f.copy_from_slice(&fetch);
        let out_r = std::slice::from_raw_parts_mut(out_is_real_ptr, is_real.len());
        out_r.copy_from_slice(&is_real);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_net_allocate_bandwidth(
    peer_ids_ptr: *const u64,
    subnets_ptr: *const u64,
    demands_ptr: *const f64,
    credits_ptr: *const f64,
    num_reqs: usize,
    total_capacity: f64,
    free_tier_frac: f64,
    per_peer_cap: f64,
    per_subnet_cap: f64,
    out_alloc_ptr: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_reqs == 0 {
            return 0;
        }
        if peer_ids_ptr.is_null()
            || subnets_ptr.is_null()
            || demands_ptr.is_null()
            || credits_ptr.is_null()
            || out_alloc_ptr.is_null()
        {
            return -1;
        }
        let pids = std::slice::from_raw_parts(peer_ids_ptr, num_reqs);
        let subs = std::slice::from_raw_parts(subnets_ptr, num_reqs);
        let dems = std::slice::from_raw_parts(demands_ptr, num_reqs);
        let creds = std::slice::from_raw_parts(credits_ptr, num_reqs);

        let mut reqs = Vec::with_capacity(num_reqs);
        for i in 0..num_reqs {
            reqs.push(BandwidthRequest {
                peer_id: pids[i],
                subnet_prefix: subs[i],
                demand_units: dems[i],
                reciprocity_credit: creds[i],
            });
        }
        let res = allocate_bandwidth(&reqs, total_capacity, free_tier_frac, per_peer_cap, per_subnet_cap);
        let out_slice = std::slice::from_raw_parts_mut(out_alloc_ptr, num_reqs);
        out_slice.copy_from_slice(&res);
        0
    }))
    .unwrap_or(-1)
}
