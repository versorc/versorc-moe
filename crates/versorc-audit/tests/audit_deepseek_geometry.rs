use versorc_moe::core::gguf::GgufMmapTensorReader;
const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";
#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn deepseek_moe_geometry() {
    assert!(std::path::Path::new(G).exists(), "{} missing", G);
    let r = GgufMmapTensorReader::open(G).expect("open");
    let arch = r.get_architecture().unwrap_or_default();
    println!("arch = {}", arch);
    let mut keys: Vec<&String> = r
        .metadata
        .keys()
        .filter(|k| {
            k.contains("expert")
                || k.contains("head")
                || k.contains("rope")
                || k.contains("embedding")
                || k.contains("block")
        })
        .collect();
    keys.sort();
    for k in keys {
        println!("meta {:<44} = {:?}", k, r.metadata.get(k).unwrap());
    }
    for l in [0usize, 1] {
        let mut names: Vec<&String> = r
            .tensors
            .keys()
            .filter(|k| k.starts_with(&format!("blk.{}.", l)))
            .collect();
        names.sort();
        println!("--- blk.{} ---", l);
        for n in names {
            let i = &r.tensors[n];
            println!(
                "  {:<32} type={:<3} dims={:?} bytes={}",
                n, i.tensor_type, i.dims, i.size_bytes
            );
        }
    }
}
