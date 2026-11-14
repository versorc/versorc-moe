#![cfg(feature = "moe")]
//! Chat-template vs raw continuation: the GGUF carries a ChatML template, so raw text
//! continuation may be out of distribution rather than a runtime defect.
use std::path::Path;
use versorc_runtime::deepseek::DeepSeekModel;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

#[test]
#[ignore = "diagnostic: 4 generations on a 10.85 GB model, minutes of page-cache work"]
fn deepseek_template_vs_raw() {
    if !Path::new(G).exists() {
        eprintln!("SKIP");
        return;
    }
    let tmpl = "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n";
    for q in ["def add(a, b):", "The capital of France is"] {
        for (label, prompt) in [("raw", q.to_string()), ("chatml", tmpl.replace("{q}", q))] {
            let mut m = DeepSeekModel::open(G, 256, false).expect("open");
            let st = m.generate(&prompt, 24).expect("gen");
            let ascii = st.text.chars().filter(|c| c.is_ascii()).count();
            println!("[{:6}] {:?}", label, q);
            println!("   {:?}", st.text);
            println!(
                "   {:.2} tok/s | ascii {}/{}",
                st.tokens as f64 / st.seconds.max(1e-9),
                ascii,
                st.text.chars().count()
            );
        }
    }
}
