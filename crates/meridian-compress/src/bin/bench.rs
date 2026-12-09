//! Standalone Rust self-benchmark for `meridian-compress` (4,000 docs, 100 queries).

use std::time::Instant;

use meridian_compress::{CrawlDoc, MeridianIndex};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn main() {
    let n = 4000usize;
    let dim = 256usize;
    let q_n = 100usize;
    let mut rng = 1337u64;

    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut emb = vec![0.0f32; dim];
        let topic = i % 32;
        for j in 0..dim {
            let r = ((splitmix64(&mut rng) >> 40) as f32) / 16777216.0 - 0.5;
            emb[j] = r + if (j % 32) == topic { 1.35 } else { 0.0 };
        }
        let is_slop = i % 2 == 1;
        let dom = if is_slop {
            format!("seo-hub-{}.com", i % 15)
        } else {
            format!("indie-{}.org", i)
        };
        let url = format!("https://{dom}/article-{i}");
        let text = if is_slop {
            "in todays rapidly evolving digital landscape understanding key strategies unlocks scalable outcomes"
                .to_string()
        } else {
            format!("t{topic}_kernel_{i} t{topic}_trace_{i} t{topic}_bench_{i} t{topic}_proto_{i} tok_{i}")
        };
        let auth = if is_slop { 0.8 } else { 0.0 };
        rows.push((i as u32, url, dom, auth, text, emb));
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

    let t_b0 = Instant::now();
    let idx = MeridianIndex::build(&docs, dim, None).expect("build failed");
    let blob = idx.serialize().expect("serialize failed");
    let build_ms = t_b0.elapsed().as_secs_f64() * 1000.0;
    let bytes_per_page = (blob.len() as f64) / (n as f64);
    drop(idx);

    let t_d0 = Instant::now();
    let reloaded = MeridianIndex::deserialize(&blob).expect("deserialize failed");
    let deserialize_ms = t_d0.elapsed().as_secs_f64() * 1000.0;

    let mut latencies_ms = Vec::with_capacity(q_n);
    for qi in 0..q_n {
        let qv = &rows[qi * 2].5;
        let q_tok = format!("tok_{}", qi * 2);
        let t_q0 = Instant::now();
        let res = reloaded.search(qv, &[q_tok.as_str(), "kernel"], 20);
        latencies_ms.push(t_q0.elapsed().as_secs_f64() * 1000.0);
        assert!(!res.is_empty());
    }
    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let p95_query_ms = latencies_ms[((q_n as f64) * 0.95) as usize];

    println!(
        "{{\"docs\": {n}, \"dim\": {dim}, \"total_bytes\": {}, \"bytes_per_page\": {bytes_per_page:.3}, \"build_ms\": {build_ms:.2}, \"deserialize_ms\": {deserialize_ms:.2}, \"p95_query_ms\": {p95_query_ms:.3}}}",
        blob.len()
    );
}
