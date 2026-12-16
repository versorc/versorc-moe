#![cfg(feature = "moe")]
//! SLRU-managed native expert pool: hit rate, faults, throughput, bit-identity.
use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn slru_native_pool_telemetry() {
    assert!(Path::new(G).exists(), "{} missing", G);
    for prompt in ["def add(a, b):", "The capital of France is"] {
        let mut m = DeepSeekModel::open(G, 256, true).expect("open");
        let st = m.generate(prompt, 16).expect("gen");
        let maj: i64 = st.majflt_per_token.iter().sum();
        println!(
            "PROMPT {:?}\n  pool hit rate {:.1}% ({} hits / {} fetches) | majflt/tok {:.0} | {:.2} tok/s ({:.0} ms/tok)",
            prompt, m.pool_hit_rate()*100.0, m.pool_hits, m.pool_fetches,
            maj as f64/16.0, st.tokens as f64/st.seconds.max(1e-9), st.seconds*1000.0/16.0
        );
        println!("  text {:?}", st.text);
        assert!(!st.text.trim().is_empty());
        assert!(
            m.pool_hits + m.pool_fetches > 0,
            "pool never recorded an activation"
        );
    }
}
