//! Standalone Rust verifier/benchmark for `crates/meridian-crawl` (`RFC-003`).

use std::fs;
use std::time::Instant;

use meridian_crawl::attestation::fuzz_attestation;
use meridian_crawl::capsule::WebIndexCapsule;
use meridian_crawl::lease::{fuzz_scaled_crawl_leases, CrawlLeaseConfig};
use meridian_crawl::lsm::{fuzz_scaled_lsm, CompactionPhase, LsmDeltaStore};
use meridian_crawl::model_check::verify_all_four_bfs;
use meridian_crawl::robots::{has_html_noindex, RobotsPolicy};
use meridian_crawl::vec2vec::verify_vec2vec_numerical_bridge;

fn main() {
    // 1. Robots politeness + MWI1 capsule + 16-bit Hashcash micro-PoW roundtrip
    let robots = RobotsPolicy::parse(
        "User-agent: MeridianBot\nDisallow: /private/\nCrawl-delay: 2\n",
        "MeridianBot",
    );
    let robots_ok = !robots.is_allowed("/private/draft.html")
        && robots.is_allowed("/posts/notes.html")
        && has_html_noindex(r#"<meta name="robots" content="noindex">"#);

    let secret = [0x42u8; 32];
    let t_cap = Instant::now();
    let (cap, pow_tries) = WebIndexCapsule::build_and_sign(
        "indie.example.org".into(),
        "https://indie.example.org/posts/kernel-notes".into(),
        1,
        1_765_000_000,
        vec![
            "Empirical kernel page-cache measurements on local NVMe.".into(),
            "Tail latency holds near 14 microseconds across steady load.".into(),
        ],
        16,
        &secret,
    )
    .expect("capsule build");
    let wire = cap.serialize().expect("serialize MWI1");
    let decoded = WebIndexCapsule::deserialize(&wire).expect("deserialize MWI1");
    let cap_valid = decoded.verify_integrity(16, &secret).is_ok() && decoded == cap;
    let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;

    // 2. Exhaustive BFS over all 4 Oracle #3 state machines
    let t_bfs0 = Instant::now();
    let bfs = verify_all_four_bfs();
    let bfs_total_ms = t_bfs0.elapsed().as_secs_f64() * 1000.0;
    let total_states: usize = bfs.iter().map(|s| s.states_explored).sum();
    let total_transitions: usize = bfs.iter().map(|s| s.transitions_explored).sum();
    let bfs_all_passed = bfs.iter().all(|s| s.all_passed);

    // 3. Chaos fuzzing + real disk-backed LSM mid-staged crash recovery
    let (lsm_steps, lsm_fail) = fuzz_scaled_lsm(200, 50, 20, 42);
    let (lease_steps, lease_fail) = fuzz_scaled_crawl_leases(
        200,
        40,
        10,
        CrawlLeaseConfig {
            k_leases: 3,
            lease_ttl: 3,
            crawl_delay: 2,
            max_skew: 2,
            skew_grace_multiplier: 2,
        },
        42,
    );
    let (att_steps, att_fail) = fuzz_attestation(200, 40, 42);

    let crash_dir = std::env::temp_dir().join(format!("meridian_crawl_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&crash_dir);
    let crash_ok = {
        {
            let mut st = LsmDeltaStore::open_dir(&crash_dir).unwrap();
            st.put(b"doc1".to_vec(), b"v1".to_vec()).unwrap();
            st.begin_compact().unwrap();
            st.build_snapshot().unwrap();
            st.put(b"doc2".to_vec(), b"concurrent".to_vec()).unwrap();
            drop(st);
        }
        let rec = LsmDeltaStore::open_dir(&crash_dir).unwrap();
        rec.phase == CompactionPhase::Frozen
            && rec.verify_merkle_integrity()
            && rec.get(b"doc1") == Some(b"v1".as_slice())
            && rec.get(b"doc2") == Some(b"concurrent".as_slice())
    };
    let _ = fs::remove_dir_all(&crash_dir);

    // 4. 256-d Orthogonal Procrustes Vec2Vec bridge
    let vec_res = verify_vec2vec_numerical_bridge(256, 1_500, 500, 42);

    println!(
        "{{\"robots_ok\": {}, \"capsule\": {{\"wire_bytes\": {}, \"pow_bits\": 16, \"hashes_tried\": {}, \"valid\": {}, \"ms\": {:.2}}}, \"bfs\": {{\"total_states\": {}, \"total_transitions\": {}, \"all_passed\": {}, \"total_ms\": {:.2}, \"per_machine\": {{\"{}\": {}, \"{}\": {}, \"{}\": {}, \"{}\": {}}}}}, \"chaos_fuzzers\": {{\"lsm_steps\": {}, \"lsm_failures\": {}, \"lease_steps\": {}, \"lease_failures\": {}, \"attestation_steps\": {}, \"attestation_failures\": {}, \"disk_crash_recovery_ok\": {}}}, \"vec2vec_256d\": {{\"one_hop_mean_cosine\": {:.4}, \"three_hop_uncalibrated_cosine\": {:.4}, \"max_ortho_error\": {:.2e}, \"solve_ms\": {:.2}, \"passed\": {}}}}}",
        robots_ok,
        wire.len(),
        pow_tries,
        cap_valid,
        cap_ms,
        total_states,
        total_transitions,
        bfs_all_passed,
        bfs_total_ms,
        bfs[0].machine_name,
        bfs[0].states_explored,
        bfs[1].machine_name,
        bfs[1].states_explored,
        bfs[2].machine_name,
        bfs[2].states_explored,
        bfs[3].machine_name,
        bfs[3].states_explored,
        lsm_steps,
        lsm_fail,
        lease_steps,
        lease_fail,
        att_steps,
        att_fail,
        crash_ok,
        vec_res.one_hop_mean_cosine,
        vec_res.three_hop_uncalibrated_cosine,
        vec_res.max_ortho_error,
        vec_res.solve_ms,
        vec_res.passed,
    );
}
