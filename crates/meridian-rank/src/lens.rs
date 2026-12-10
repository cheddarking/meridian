//! Engine 1: Composable Local Personalized PageRank Trust Lenses & Grassroots Bookmark Flywheel.

use meridian_net::trust::compute_trust_lens;

#[derive(Debug, Clone, PartialEq)]
pub struct TrustLensSpec {
    pub name: String,
    pub seed_domains: Vec<i32>,
    pub weight: f64,
    pub alpha: f64,
    pub iters: usize,
}

#[derive(Debug, Clone)]
pub struct ComposableTrustEngine {
    pub num_domains: usize,
    pub edge_src: Vec<i32>,
    pub edge_dst: Vec<i32>,
    pub lenses: Vec<TrustLensSpec>,
}

impl ComposableTrustEngine {
    pub fn new(num_domains: usize, edge_src: Vec<i32>, edge_dst: Vec<i32>) -> Self {
        assert_eq!(edge_src.len(), edge_dst.len());
        Self {
            num_domains,
            edge_src,
            edge_dst,
            lenses: Vec::new(),
        }
    }

    pub fn add_lens(&mut self, lens: TrustLensSpec) {
        self.lenses.push(lens);
    }

    /// Blend weighted local Trust Lenses into a unified `[0, 1]` sum-to-1 domain trust distribution.
    pub fn compose(&self) -> Vec<f64> {
        if self.num_domains == 0 {
            return Vec::new();
        }
        let mut combined = vec![0.0f64; self.num_domains];
        let mut total_weight = 0.0f64;

        for lens in &self.lenses {
            if !lens.weight.is_finite() || lens.weight <= 0.0 {
                continue;
            }
            let dist = compute_trust_lens(
                self.num_domains,
                &self.edge_src,
                &self.edge_dst,
                &lens.seed_domains,
                lens.alpha,
                lens.iters,
            );
            for (acc, &val) in combined.iter_mut().zip(dist.iter()) {
                *acc += lens.weight * val;
            }
            total_weight += lens.weight;
        }

        if total_weight > 0.0 {
            let inv = 1.0 / total_weight;
            for v in &mut combined {
                *v *= inv;
            }
            return combined;
        }

        // Uniform fallback when zero valid weighted lenses exist
        combined.fill(1.0 / (self.num_domains as f64));
        combined
    }

    /// Grassroots Discovery Flywheel: promote a Track B indie domain into the named lens seeds.
    pub fn bookmark_domain(&mut self, lens_name: &str, domain_id: i32) -> bool {
        if domain_id < 0 || (domain_id as usize) >= self.num_domains {
            return false;
        }
        if let Some(lens) = self.lenses.iter_mut().find(|l| l.name == lens_name) {
            if !lens.seed_domains.contains(&domain_id) {
                lens.seed_domains.push(domain_id);
                return true;
            }
            return false;
        }
        self.lenses.push(TrustLensSpec {
            name: lens_name.to_string(),
            seed_domains: vec![domain_id],
            weight: 1.0,
            alpha: 0.65,
            iters: 25,
        });
        true
    }

    /// Map probability mass into `[0.0, 1.0]` ranking authority while preserving exact zeros.
    pub fn normalize_for_ranking(scores: &[f64]) -> Vec<f32> {
        let max_s = scores.iter().copied().fold(0.0f64, f64::max);
        if max_s <= 1e-18 {
            return vec![0.0f32; scores.len()];
        }
        let inv = 1.0 / max_s;
        scores.iter().map(|&s| (s * inv).clamp(0.0, 1.0) as f32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composable_lenses_suppress_sybil_and_flywheel_lifts_indie_gem() {
        // Domains 0..30 = honest web; 30 = zero-inlink indie gem; 31..60 = dense Sybil funnel ring
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for i in 0..30i32 {
            for off in 1..=5i32 {
                src.push(i);
                dst.push((i + off) % 30);
            }
        }
        // Indie gem links out to honest sites but has zero incoming backlinks
        src.push(30);
        dst.push(0);
        src.push(30);
        dst.push(1);
        // Sybil cartel clique
        for i in 31..60i32 {
            for j in 31..60i32 {
                if i != j {
                    src.push(i);
                    dst.push(j);
                }
            }
        }
        // 1 attack bridge from honest 4 -> Sybil 31
        src.push(4);
        dst.push(31);

        let mut eng = ComposableTrustEngine::new(60, src, dst);
        eng.add_lens(TrustLensSpec {
            name: "personal".into(),
            seed_domains: vec![0, 1, 2],
            weight: 0.7,
            alpha: 0.65,
            iters: 25,
        });
        eng.add_lens(TrustLensSpec {
            name: "indie_science".into(),
            seed_domains: vec![10, 11, 12],
            weight: 0.3,
            alpha: 0.65,
            iters: 25,
        });

        let before = eng.compose();
        assert!((before.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(before[30], 0.0); // cold-start indie gem has 0 trust prior before discovery
        let sybil_mass_before: f64 = before[31..].iter().sum();
        assert!(sybil_mass_before < 0.02);

        // User discovers domain 30 via Track B and bookmarks it!
        assert!(eng.bookmark_domain("personal", 30));
        let after = eng.compose();
        assert!(after[30] > 0.05, "bookmarked indie domain not lifted: {}", after[30]);
        let sybil_mass_after: f64 = after[31..].iter().sum();
        assert!(sybil_mass_after < 0.02);
    }
}
