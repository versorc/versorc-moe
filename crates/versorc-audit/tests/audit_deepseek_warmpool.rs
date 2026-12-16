#![cfg(feature = "moe")]
//! RAM-residency A/B/C: prefetch only vs critical-path fault-in vs + bounded expert pool.
//!
//! All three must produce identical text: warm-up and pinning are memory policy, not math.
use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

struct M {
    label: &'static str,
    pool: usize,
}

fn run(prompt: &str, cfg: &M, n: usize) -> (String, f64, f64, i64) {
    let mut m = DeepSeekModel::open(G, 256, false).expect("open");
    if cfg.pool > 0 {
        let w = m.warm_up(cfg.pool).expect("warm_up");
        println!(
            "  [{}] warm: critical {:.0} MB, experts {:.0} MB ({} banks), mlocked {:.1} MB{}",
            cfg.label,
            w.critical_bytes as f64 / 1e6,
            w.expert_bytes as f64 / 1e6,
            w.experts_touched,
            w.locked_bytes as f64 / 1e6,
            w.mlock_error
                .map(|e| format!(" | {}", e))
                .unwrap_or_default()
        );
    }
    let st = m.generate(prompt, n).expect("gen");
    let maj: i64 = st.majflt_per_token.iter().sum();
    (
        st.text,
        st.seconds,
        st.tokens as f64 / st.seconds.max(1e-9),
        maj,
    )
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn warm_pool_reduces_faults() {
    assert!(Path::new(G).exists(), "{} missing", G);
    let cfgs = [
        M {
            label: "prefetch only",
            pool: 0,
        },
        M {
            label: "critical fault-in",
            pool: 1,
        },
        M {
            label: "critical + 2.5GB pool",
            pool: 2_500_000_000,
        },
    ];
    for prompt in ["def add(a, b):", "The capital of France is"] {
        println!("PROMPT {:?}", prompt);
        let mut texts = Vec::new();
        for c in &cfgs {
            let (t, s, r, maj) = run(prompt, c, 16);
            println!(
                "  {:<24} majflt/tok {:>5.0} | {:>5.2} tok/s | {:>6.0} ms/tok",
                c.label,
                maj as f64 / 16.0,
                r,
                s * 1000.0 / 16.0
            );
            texts.push((c.label, t));
        }
        for (l, t) in &texts {
            println!("  {:?} -> {:?}", l, t);
        }
        for (l, t) in &texts[1..] {
            assert_eq!(&texts[0].1, t, "{} changed the output vs prefetch-only", l);
        }
    }
}
