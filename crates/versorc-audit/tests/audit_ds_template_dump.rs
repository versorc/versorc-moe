use versorc_moe::core::gguf::GgufMmapTensorReader;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";
#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn dump_chat_template() {
    assert!(std::path::Path::new(G).exists(), "{} missing", G);
    let r = GgufMmapTensorReader::open(G).expect("open");
    let mut keys: Vec<&String> = r
        .metadata
        .keys()
        .filter(|k| {
            k.contains("chat")
                || k.contains("tokenizer.ggml.tokens")
                || k.contains("bos")
                || k.contains("eos")
                || k.contains("add_bos")
                || k.contains("special")
        })
        .collect();
    keys.sort();
    for k in keys {
        let v = r.metadata.get(k).unwrap();
        let s = format!("{:?}", v);
        if s.len() > 3000 {
            println!("{} = <{} bytes, omitted>", k, s.len());
        } else {
            println!("{} = {}", k, s);
        }
    }
}
