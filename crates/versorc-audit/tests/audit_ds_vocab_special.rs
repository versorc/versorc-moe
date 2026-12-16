#![cfg(feature = "moe")]
use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn dump_special_tokens() {
    assert!(Path::new(G).exists(), "{} missing", G);
    let m = DeepSeekModel::open(G, 32, false).expect("open");
    let tok = &m.tokenizer;
    println!("vocab_size = {}", tok.vocab_size());
    // every id from 99_990 up, and a scan for role/EOT/FIM-looking strings
    let mut interesting = Vec::new();
    for id in 99_990..tok.vocab_size() {
        let s = tok.decode(&[id as u32]);
        let low = s.to_lowercase();
        if low.contains("user")
            || low.contains("assistant")
            || low.contains("eot")
            || low.contains("im_")
            || low.contains("｜")
            || low.contains("|")
            || low.contains("fim")
            || low.contains("begin")
            || low.contains("end")
            || low.contains("</")
            || low.contains("<｜")
            || low.contains("<|")
            || id == 100000
            || id == 100001
            || id >= 102_000
        {
            interesting.push((id, s));
        }
    }
    println!("=== special/role tokens ===");
    for (id, s) in &interesting {
        println!("{:>6}  {:?}", id, s);
    }
    println!(
        "bos {:?}  eos {:?}",
        tok.decode(&[100000]),
        tok.decode(&[100001])
    );
    // a few contiguous windows around bos/eos
    for base in [99_995u32, 100_000, 100_005, 102_390] {
        let mut s = String::new();
        for id in base..(base + 5).min(tok.vocab_size() as u32) {
            s.push_str(&format!("[{}={:?}] ", id, tok.decode(&[id])));
        }
        println!("window {}: {}", base, s);
    }
}
