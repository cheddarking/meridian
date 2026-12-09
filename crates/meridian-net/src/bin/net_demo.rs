//! Standalone Rust loopback 2-hop onion demo and Oracle #2 scale benchmark.

use std::sync::Arc;
use std::time::Instant;

use meridian_compress::index::{CrawlDoc, MeridianIndex};
use meridian_net::gossip_delta::{admit_delta_capsules, CapsuleSubmission};
use meridian_net::hrw::assign_cell_replicas;
use meridian_net::onion::{plan_oblivious_routes_batch, ONION_FRAME_LEN};
use meridian_net::reciprocity::{allocate_bandwidth, BandwidthRequest};
use meridian_net::transport::{execute_onion_search, LocalCellHostServer, LocalRelayServer};
use meridian_net::trust::compute_trust_lens;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn main() {
    // 1. Live localhost TCP 2-hop onion search against a real MRD1 compressed index
    let dim = 256usize;
    let n_docs = 250usize;
    let mut rng = 2026u64;
    let mut rows = Vec::with_capacity(n_docs);
    for i in 0..n_docs {
        let topic = i % 8;
        let mut emb = vec![0.0f32; dim];
        for (j, slot) in emb.iter_mut().enumerate() {
            let r = ((splitmix(&mut rng) >> 40) as f32) / 16777216.0 - 0.5;
            *slot = r + if (j % 8) == topic { 1.4 } else { 0.0 };
        }
        let text = format!(
            "t{topic}_alpha_{i} t{topic}_beta_{i} t{topic}_gamma_{i} t{topic}_delta_{i} t{topic}_rare_{i}"
        );
        let dom = format!("site{i}.org");
        let url = format!("https://{dom}/article/{i}");
        rows.push((i as u32, url, dom, 0.0f32, text, emb));
    }
    let docs: Vec<CrawlDoc<'_>> = rows
        .iter()
        .map(|r| CrawlDoc {
            doc_id: r.0,
            url: &r.1,
            domain: &r.2,
            authority: r.3,
            text: &r.4,
            embedding: &r.5,
        })
        .collect();
    let idx = MeridianIndex::build(&docs, dim, None).expect("build index");
    let blob = idx.serialize().expect("serialize MRD1");
    let reloaded = Arc::new(MeridianIndex::deserialize(&blob).expect("deserialize MRD1"));

    let qv = &rows[0].5;
    let qtoks = ["t0_beta_0", "t0_rare_0"];
    let direct_res = reloaded.search(qv, &qtoks, 10);

    let k_r1 = [0x11u8; 32];
    let k_r2 = [0x22u8; 32];
    let k_host = [0x33u8; 32];

    let host_srv = LocalCellHostServer::spawn(Arc::clone(&reloaded), k_host, 1).unwrap();
    let r2_srv = LocalRelayServer::spawn(k_r2, 5, 1).unwrap();
    let r1_srv = LocalRelayServer::spawn(k_r1, 5, 1).unwrap();

    let t_onion0 = Instant::now();
    let onion_res = execute_onion_search(
        &r1_srv.addr,
        42,
        &[(&r2_srv.addr, k_r1), (&host_srv.addr, k_r2)],
        &k_host,
        qv,
        &qtoks,
        10,
        999,
    )
    .expect("2-hop onion search");
    let onion_ms = t_onion0.elapsed().as_secs_f64() * 1000.0;

    let st1 = r1_srv.join_and_stats();
    let st2 = r2_srv.join_and_stats();
    let _ = host_srv.join_and_count();
    assert_eq!(onion_res, direct_res);

    // 2. Full Oracle #2 Scale Kernel Benchmark (11,000 peers, 256 cells, 7,000 domains, 21k deltas, 2k queries)
    let n_peers = 11_000usize;
    let mut pids = Vec::with_capacity(n_peers);
    let mut subs = Vec::with_capacity(n_peers);
    let mut pows = vec![18i32; n_peers];
    let mut reqs = Vec::with_capacity(n_peers);
    let mut online_idx = Vec::with_capacity(n_peers);
    for i in 0..n_peers {
        let pid = 1_000_000 + splitmix(&mut rng) % 100_000_000;
        let sub = 10_000 + (i as u64 % 2_500);
        pids.push(pid);
        subs.push(sub);
        online_idx.push(i as i64);
        reqs.push(BandwidthRequest {
            peer_id: pid,
            subnet_prefix: sub,
            demand_units: if i < 2_000 { 0.8 } else { 1.0 },
            reciprocity_credit: if i < 2_000 { 0.0 } else { 1.0 },
        });
    }

    let t_hrw = Instant::now();
    let replicas = assign_cell_replicas(&pids, &subs, &pows, 256, 11, 18, true, 1);
    let hrw_ms = t_hrw.elapsed().as_secs_f64() * 1000.0;

    let n_dom = 7_000usize;
    let mut esrc = Vec::with_capacity(n_dom * 10);
    let mut edst = Vec::with_capacity(n_dom * 10);
    for d in 0..n_dom {
        for off in 1..=10 {
            esrc.push(d as i32);
            edst.push(((d + off * 13) % n_dom) as i32);
        }
    }
    let seeds: Vec<i32> = (0..20).collect();
    let t_ppr = Instant::now();
    let pi = compute_trust_lens(n_dom, &esrc, &edst, &seeds, 0.65, 25);
    let ppr_ms = t_ppr.elapsed().as_secs_f64() * 1000.0;

    let delta_subs: Vec<CapsuleSubmission> = (0..21_000u64)
        .map(|i| CapsuleSubmission {
            submission_id: i,
            domain_id: i % 5_000,
            peer_id: pids[(i as usize) % n_peers],
            subnet_prefix: subs[(i as usize) % n_peers],
            pow_seconds: 2.0,
        })
        .collect();
    let t_delta = Instant::now();
    let admitted = admit_delta_capsules(&delta_subs, 2_500, 2.0, 2.0, 4, 8);
    let delta_ms = t_delta.elapsed().as_secs_f64() * 1000.0;

    let q_users: Vec<i64> = (0..2_000i64).collect();
    let q_targets: Vec<i64> = (0..2_000 * 3).map(|i| (i % 256) as i64).collect();
    let t_route = Instant::now();
    let (hops, _, _) = plan_oblivious_routes_batch(&online_idx, &subs, 256, &q_users, &q_targets, 3, 2, true, 1, 42);
    let route_ms = t_route.elapsed().as_secs_f64() * 1000.0;

    let t_bw = Instant::now();
    let bw = allocate_bandwidth(&reqs, 12_000.0, 0.20, 1.0, 2.5);
    let bw_ms = t_bw.elapsed().as_secs_f64() * 1000.0;

    pows[0] = 18;
    println!(
        "{{\"live_2hop_onion_search\": {{\"matched_direct_mrd1\": {}, \"frame_bytes\": {}, \"relay1_2048\": {}, \"relay2_2048\": {}, \"roundtrip_ms\": {:.3}}}, \"bench_11k_peers\": {{\"hrw_256cells_ms\": {:.3}, \"replicas_len\": {}, \"ppr_7k_doms_25iters_ms\": {:.3}, \"ppr_mass\": {:.6}, \"delta_21k_ms\": {:.3}, \"delta_admitted\": {}, \"routes_2k_ms\": {:.3}, \"routes_len\": {}, \"bw_11k_ms\": {:.3}, \"bw_allocated\": {:.2}}}}}",
        onion_res == direct_res,
        ONION_FRAME_LEN,
        st1.all_frames_fixed_2048,
        st2.all_frames_fixed_2048,
        onion_ms,
        hrw_ms,
        replicas.len(),
        ppr_ms,
        pi.iter().sum::<f64>(),
        delta_ms,
        admitted.len(),
        route_ms,
        hops.len(),
        bw_ms,
        bw.iter().sum::<f64>(),
    );
}
