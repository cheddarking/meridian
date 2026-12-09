//! Local Personalized PageRank (Trust Lenses) rooted strictly in user seed domains.

/// Compute local Personalized PageRank anchored strictly to `seed_domains`.
pub fn compute_trust_lens(
    num_domains: usize,
    edge_src: &[i32],
    edge_dst: &[i32],
    seed_domains: &[i32],
    alpha: f64,
    iters: usize,
) -> Vec<f64> {
    if num_domains == 0 {
        return Vec::new();
    }
    assert_eq!(edge_src.len(), edge_dst.len());

    let mut teleport = vec![0.0f64; num_domains];
    let mut valid_seed_cnt = 0usize;
    for &s in seed_domains {
        if s >= 0 && (s as usize) < num_domains {
            valid_seed_cnt += 1;
        }
    }
    if valid_seed_cnt > 0 {
        let w = 1.0 / (valid_seed_cnt as f64);
        for &s in seed_domains {
            if s >= 0 && (s as usize) < num_domains {
                teleport[s as usize] = w;
            }
        }
    } else {
        teleport.fill(1.0 / (num_domains as f64));
    }

    let mut out_deg = vec![0u32; num_domains];
    for &src in edge_src {
        if src >= 0 && (src as usize) < num_domains {
            out_deg[src as usize] += 1;
        }
    }

    let eff_alpha = alpha.clamp(0.0, 0.99);
    let one_minus_alpha = 1.0 - eff_alpha;

    let mut pi = teleport.clone();
    let mut nxt = vec![0.0f64; num_domains];
    let mut scaled = vec![0.0f64; num_domains];
    let n_iters = iters.max(1);

    for _ in 0..n_iters {
        nxt.fill(0.0);
        let mut dangling_mass = 0.0f64;
        for i in 0..num_domains {
            let deg = out_deg[i];
            if deg == 0 {
                dangling_mass += pi[i];
                scaled[i] = 0.0;
            } else {
                scaled[i] = pi[i] / (deg as f64);
            }
        }

        for (&src, &dst) in edge_src.iter().zip(edge_dst.iter()) {
            if src >= 0
                && dst >= 0
                && (src as usize) < num_domains
                && (dst as usize) < num_domains
            {
                nxt[dst as usize] += scaled[src as usize];
            }
        }

        let seed_coeff = one_minus_alpha + eff_alpha * dangling_mass;
        for i in 0..num_domains {
            pi[i] = seed_coeff * teleport[i] + eff_alpha * nxt[i];
        }
    }
    pi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sybil_ring_with_single_attack_edge_receives_negligible_mass() {
        // Domains 0..20 = honest core; domains 20..50 = dense 30-node Sybil ring
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for i in 0..20i32 {
            for off in 1..=4i32 {
                src.push(i);
                dst.push((i + off) % 20);
            }
        }
        // Dense Sybil clique on 20..50
        for i in 20..50i32 {
            for j in 20..50i32 {
                if i != j {
                    src.push(i);
                    dst.push(j);
                }
            }
        }
        // Single attack edge from honest node 5 -> Sybil node 20
        src.push(5);
        dst.push(20);

        let pi = compute_trust_lens(50, &src, &dst, &[0, 1, 2], 0.65, 25);
        let total: f64 = pi.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
        let sybil_mass: f64 = pi[20..].iter().sum();
        assert!(sybil_mass < 0.05, "sybil mass too high: {sybil_mass}");
    }
}
