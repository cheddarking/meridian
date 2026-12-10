//! Meridian Unified CI Gatekeeper CLI (`meridian-eval`).

use std::process::ExitCode;

use meridian_eval::run_all_gates;

fn main() -> ExitCode {
    let as_json = std::env::args().any(|a| a == "--json");
    let report = run_all_gates();

    if as_json {
        println!("{}", report.to_json());
    } else {
        println!(
            "meridian-eval | B/page={:.1} R@20={:.4} SlopRej={:.4} | Eclipse={:.4} Onion2048={} | BFS={}s ChaosFail={} Vec2Vec={:.4} | LensSup={:.4} | all_passed={} ({:.1}ms)",
            report.bytes_per_page,
            report.recall_at_20,
            report.slop_rejection_rate,
            report.eclipse_resistance_rate,
            report.live_onion_2048_match,
            report.bfs_total_states,
            report.chaos_total_failures,
            report.vec2vec_one_hop_cos,
            report.sybil_lens_suppression,
            report.all_passed,
            report.total_ms,
        );
    }

    if report.all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
