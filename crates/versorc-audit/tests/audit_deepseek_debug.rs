#![cfg(feature = "moe")]
use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn deepseek_logit_diagnostics() {
    assert!(Path::new(G).exists(), "{} missing", G);
    let mut m = DeepSeekModel::open(G, 256, false).expect("open");
    // (A) same token 185 fed after a SHORT prompt  (B) a different token after the long one
    for (probe, feed) in [
        ("The capital of France is", 185u32),
        ("def add(a, b):", 207u32),
        ("def add(a, b):", 185u32),
    ] {
        let mut m2 = DeepSeekModel::open(G, 256, false).expect("open");
        let pid = m2.tokenizer.encode(probe);
        let mut p = 0;
        for &t in &pid {
            m2.forward(t, p).unwrap();
            p += 1;
        }
        let mut ord: Vec<usize> = (0..m2.logits.len()).collect();
        ord.sort_by(|a, b| m2.logits[*b].partial_cmp(&m2.logits[*a]).unwrap());
        let top: Vec<(u32, f32)> = ord[..4]
            .iter()
            .map(|i| (*i as u32, m2.logits[*i]))
            .collect();
        let txt: Vec<String> = top
            .iter()
            .map(|(i, _)| m2.tokenizer.decode(&[*i]))
            .collect();
        println!("PROBE {:?} feed {} -> {:?} | {:?}", probe, feed, top, txt);
        // second step: feed a chosen token and look again
        let nxt = feed;
        m2.forward(nxt, p).unwrap();
        let mut o2: Vec<usize> = (0..m2.logits.len()).collect();
        o2.sort_by(|a, b| m2.logits[*b].partial_cmp(&m2.logits[*a]).unwrap());
        let t2: Vec<(u32, f32)> = o2[..4].iter().map(|i| (*i as u32, m2.logits[*i])).collect();
        println!(
            "  step2 -> {:?} | {:?}",
            t2,
            t2.iter()
                .map(|(i, _)| m2.tokenizer.decode(&[*i]))
                .collect::<Vec<_>>()
        );
    }
    let ids = m.tokenizer.encode("def add(a, b):");
    println!("prompt ids = {:?}", ids);
    println!("prompt text back = {:?}", m.tokenizer.decode(&ids));
    let mut pos = 0;
    for &t in &ids {
        m.forward(t, pos).unwrap();
        pos += 1;
    }
    for step in 0..6 {
        let mut order: Vec<usize> = (0..m.logits.len()).collect();
        order.sort_by(|a, b| m.logits[*b].partial_cmp(&m.logits[*a]).unwrap());
        let top: Vec<(u32, f32)> = order[..5]
            .iter()
            .map(|i| (*i as u32, m.logits[*i]))
            .collect();
        let decoded: Vec<String> = top.iter().map(|(i, _)| m.tokenizer.decode(&[*i])).collect();
        println!("step {} top5 = {:?} | as text {:?}", step, top, decoded);
        let next = top[0].0;
        m.forward(next, pos).unwrap();
        pos += 1;
    }
}
