//! Panic-safe C-ABI exports (`libmeridian_net.so`) for Oracle #2 verification.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::gossip_delta::{admit_delta_capsules, required_publish_pow_seconds, CapsuleSubmission};
use crate::hrw::{admit_crawl_update, hrw_select_k, CrawlProposal};
use crate::node::{
    execute_onion_delta_ingest, execute_onion_ping, execute_onion_shard_search, ShardSearchError,
};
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

unsafe fn unpack_packed_strings<'a>(
    data_ptr: *const u8,
    offsets_ptr: *const u64,
    count: usize,
) -> Result<Vec<&'a str>, i32> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if offsets_ptr.is_null() {
        return Err(-1);
    }
    let offsets = std::slice::from_raw_parts(offsets_ptr, count + 1);
    let total = offsets[count] as usize;
    let data = if total == 0 {
        &[]
    } else {
        if data_ptr.is_null() {
            return Err(-1);
        }
        std::slice::from_raw_parts(data_ptr, total)
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let s = offsets[i] as usize;
        let e = offsets[i + 1] as usize;
        if s > e || e > total {
            return Err(-1);
        }
        let text = std::str::from_utf8(&data[s..e]).map_err(|_| -1)?;
        out.push(text);
    }
    Ok(out)
}

unsafe fn unpack_hops(
    num_hops: usize,
    hop_addrs_data_ptr: *const u8,
    hop_addr_offsets_ptr: *const u64,
    hop_keys_ptr: *const u8,
) -> Result<Vec<(String, [u8; 32])>, i32> {
    if num_hops == 0 {
        return Ok(Vec::new());
    }
    if hop_keys_ptr.is_null() {
        return Err(-1);
    }
    let addrs = unpack_packed_strings(hop_addrs_data_ptr, hop_addr_offsets_ptr, num_hops)?;
    let keys_raw = std::slice::from_raw_parts(hop_keys_ptr, num_hops * 32);
    let mut hops = Vec::with_capacity(num_hops);
    for i in 0..num_hops {
        let mut k = [0u8; 32];
        k.copy_from_slice(&keys_raw[i * 32..(i + 1) * 32]);
        hops.push((addrs[i].to_string(), k));
    }
    Ok(hops)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn meridian_net_onion_shard_search(
    entry_addr_ptr: *const u8,
    entry_addr_len: usize,
    circuit_id: u64,
    num_hops: usize,
    hop_addrs_data_ptr: *const u8,
    hop_addr_offsets_ptr: *const u64,
    hop_keys_ptr: *const u8,
    host_key_ptr: *const u8,
    shard_id: u16,
    query_vec_ptr: *const f32,
    dim: usize,
    tokens_data_ptr: *const u8,
    tokens_offsets_ptr: *const u64,
    num_tokens: usize,
    top_k: u16,
    seed: u64,
    timeout_ms: u64,
    out_doc_ids_ptr: *mut u32,
    out_cap: usize,
    out_count: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_count.is_null() {
            return -1;
        }
        *out_count = 0;
        if entry_addr_ptr.is_null()
            || entry_addr_len == 0
            || host_key_ptr.is_null()
            || query_vec_ptr.is_null()
            || dim == 0
        {
            return -1;
        }
        let entry_slice = std::slice::from_raw_parts(entry_addr_ptr, entry_addr_len);
        let Ok(entry_addr) = std::str::from_utf8(entry_slice) else {
            return -1;
        };
        let Ok(hops_owned) = unpack_hops(
            num_hops,
            hop_addrs_data_ptr,
            hop_addr_offsets_ptr,
            hop_keys_ptr,
        ) else {
            return -1;
        };
        let hop_refs: Vec<(&str, [u8; 32])> = hops_owned
            .iter()
            .map(|(addr, k)| (addr.as_str(), *k))
            .collect();

        let host_slice = std::slice::from_raw_parts(host_key_ptr, 32);
        let mut host_key = [0u8; 32];
        host_key.copy_from_slice(host_slice);

        let q_vec = std::slice::from_raw_parts(query_vec_ptr, dim);
        let Ok(tokens) = unpack_packed_strings(tokens_data_ptr, tokens_offsets_ptr, num_tokens)
        else {
            return -1;
        };

        match execute_onion_shard_search(
            entry_addr,
            circuit_id,
            &hop_refs,
            &host_key,
            shard_id,
            q_vec,
            &tokens,
            top_k,
            seed,
            timeout_ms,
        ) {
            Ok(doc_ids) => {
                let write_n = doc_ids.len().min(out_cap);
                if write_n > 0 {
                    if out_doc_ids_ptr.is_null() {
                        return -1;
                    }
                    let out_slice = std::slice::from_raw_parts_mut(out_doc_ids_ptr, write_n);
                    out_slice.copy_from_slice(&doc_ids[..write_n]);
                }
                *out_count = write_n;
                0
            }
            Err(ShardSearchError::NotHosted(_)) => -2,
            Err(ShardSearchError::Network(_)) => -3,
            Err(ShardSearchError::Protocol(_)) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn meridian_net_onion_ping(
    entry_addr_ptr: *const u8,
    entry_addr_len: usize,
    circuit_id: u64,
    num_hops: usize,
    hop_addrs_data_ptr: *const u8,
    hop_addr_offsets_ptr: *const u64,
    hop_keys_ptr: *const u8,
    host_key_ptr: *const u8,
    seed: u64,
    timeout_ms: u64,
    out_peer_id: *mut u64,
    out_shards_loaded: *mut u16,
    out_queries_served: *mut u64,
    out_frames_relayed: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if entry_addr_ptr.is_null()
            || entry_addr_len == 0
            || host_key_ptr.is_null()
            || out_peer_id.is_null()
            || out_shards_loaded.is_null()
            || out_queries_served.is_null()
            || out_frames_relayed.is_null()
        {
            return -1;
        }
        let entry_slice = std::slice::from_raw_parts(entry_addr_ptr, entry_addr_len);
        let Ok(entry_addr) = std::str::from_utf8(entry_slice) else {
            return -1;
        };
        let Ok(hops_owned) = unpack_hops(
            num_hops,
            hop_addrs_data_ptr,
            hop_addr_offsets_ptr,
            hop_keys_ptr,
        ) else {
            return -1;
        };
        let hop_refs: Vec<(&str, [u8; 32])> = hops_owned
            .iter()
            .map(|(addr, k)| (addr.as_str(), *k))
            .collect();

        let host_slice = std::slice::from_raw_parts(host_key_ptr, 32);
        let mut host_key = [0u8; 32];
        host_key.copy_from_slice(host_slice);

        match execute_onion_ping(entry_addr, circuit_id, &hop_refs, &host_key, seed, timeout_ms) {
            Ok(st) => {
                *out_peer_id = st.peer_id;
                *out_shards_loaded = st.shards_loaded;
                *out_queries_served = st.queries_served;
                *out_frames_relayed = st.frames_relayed;
                0
            }
            Err(msg) if msg.starts_with("Network error:") => -3,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn meridian_net_onion_delta_ingest(
    entry_addr_ptr: *const u8,
    entry_addr_len: usize,
    circuit_id: u64,
    num_hops: usize,
    hop_addrs_data_ptr: *const u8,
    hop_addr_offsets_ptr: *const u64,
    hop_keys_ptr: *const u8,
    host_key_ptr: *const u8,
    shard_id: u16,
    doc_id: u32,
    published_ts: u64,
    authority: f32,
    mdl: f32,
    vec_ptr: *const f32,
    dim: usize,
    tokens_data_ptr: *const u8,
    tokens_offsets_ptr: *const u64,
    num_tokens: usize,
    seed: u64,
    timeout_ms: u64,
    out_shard_delta_count: *mut u32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if entry_addr_ptr.is_null()
            || entry_addr_len == 0
            || host_key_ptr.is_null()
            || vec_ptr.is_null()
            || dim == 0
            || out_shard_delta_count.is_null()
        {
            return -1;
        }
        *out_shard_delta_count = 0;

        let entry_slice = std::slice::from_raw_parts(entry_addr_ptr, entry_addr_len);
        let Ok(entry_addr) = std::str::from_utf8(entry_slice) else {
            return -1;
        };
        let Ok(hops_owned) = unpack_hops(
            num_hops,
            hop_addrs_data_ptr,
            hop_addr_offsets_ptr,
            hop_keys_ptr,
        ) else {
            return -1;
        };
        let hop_refs: Vec<(&str, [u8; 32])> = hops_owned
            .iter()
            .map(|(addr, k)| (addr.as_str(), *k))
            .collect();

        let host_slice = std::slice::from_raw_parts(host_key_ptr, 32);
        let mut host_key = [0u8; 32];
        host_key.copy_from_slice(host_slice);

        let emb = std::slice::from_raw_parts(vec_ptr, dim);
        let Ok(tokens) = unpack_packed_strings(tokens_data_ptr, tokens_offsets_ptr, num_tokens)
        else {
            return -1;
        };

        match execute_onion_delta_ingest(
            entry_addr,
            circuit_id,
            &hop_refs,
            &host_key,
            shard_id,
            doc_id,
            published_ts,
            authority,
            mdl,
            emb,
            &tokens,
            seed,
            timeout_ms,
        ) {
            Ok(cnt) => {
                *out_shard_delta_count = cnt;
                0
            }
            Err(ShardSearchError::NotHosted(_)) => -2,
            Err(ShardSearchError::Network(_)) => -3,
            Err(ShardSearchError::Protocol(_)) => -1,
        }
    }))
    .unwrap_or(-1)
}
