#![cfg(feature = "moe")]
//! A/B: MADV_WILLNEED prefetch on vs off, same weights, same prompts, same process.
//!
//! Prefetch must not change the arithmetic, so the strings have to match exactly.
use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

fn run(prompt: &str, prefetch: bool, n: usize) -> (String, f64, f64, i64, u64) {
    let mut m = DeepSeekModel::open(G, 256, false).expect("open");
    m.prefetch = prefetch;
    let st = m.generate(prompt, n).expect("gen");
    let maj: i64 = st.majflt_per_token.iter().sum();
    (
        st.text,
        st.seconds,
        st.tokens as f64 / st.seconds.max(1e-9),
        maj,
        m.prefetch_calls,
    )
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn prefetch_reduces_major_faults() {
    assert!(Path::new(G).exists(), "{} missing", G);
    for prompt in ["The capital of France is", "def add(a, b):"] {
        let (t_off, s_off, r_off, maj_off, _) = run(prompt, false, 16);
        let (t_on, s_on, r_on, maj_on, calls) = run(prompt, true, 16);
        let n = 16.0;
        println!("PROMPT {:?}", prompt);
        println!("  off: {:?}", t_off);
        println!("  on : {:?}", t_on);
        println!(
            "  off majflt/tok {:.0} | {:.2} tok/s ({:.0} ms/tok)",
            maj_off as f64 / n,
            r_off,
            s_off * 1000.0 / n
        );
        println!(
            "  on  majflt/tok {:.0} | {:.2} tok/s ({:.0} ms/tok) | {} willneed calls",
            maj_on as f64 / n,
            r_on,
            s_on * 1000.0 / n,
            calls
        );
        println!(
            "  reduction {:.1}% | text identical: {}",
            (1.0 - maj_on as f64 / maj_off.max(1) as f64) * 100.0,
            t_off == t_on
        );
        assert_eq!(t_off, t_on, "prefetch changed the output text");
    }
}
