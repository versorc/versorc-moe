//! Phase 0/1 reconnaissance: qwen3moe routing semantics and per-layer tensor map.
use versorc_moe::core::gguf::GgufMmapTensorReader;

const GGUF: &str = "../../models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf";

#[test]
#[ignore = "requires local weights: Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf"]
fn qwen3moe_metadata_and_layer0_tensors() {
    assert!(std::path::Path::new(GGUF).exists(), "{} missing", GGUF);
    let r = GgufMmapTensorReader::open(GGUF).expect("open moe gguf");
    let arch = r.get_architecture().unwrap_or_default();
    println!("arch = {}", arch);

    // ---- routing-relevant metadata ----
    let mut keys: Vec<&String> = r
        .metadata
        .keys()
        .filter(|k| {
            k.contains("expert")
                || k.contains("norm")
                || k.contains("rope")
                || k.contains("head")
                || k.contains("eos")
                || k.contains("bos")
        })
        .collect();
    keys.sort();
    for k in keys {
        println!("meta  {:<46} = {:?}", k, r.metadata.get(k).unwrap());
    }

    // ---- layer 0 tensor inventory ----
    let mut names: Vec<&String> = r
        .tensors
        .keys()
        .filter(|k| k.starts_with("blk.0."))
        .collect();
    names.sort();
    for n in names {
        let i = &r.tensors[n];
        println!(
            "tensor {:<34} type={:<3} dims={:?}",
            n, i.tensor_type, i.dims
        );
    }

    // ---- layer 3 tensor inventory ----
    let mut names3: Vec<&String> = r
        .tensors
        .keys()
        .filter(|k| k.starts_with("blk.3."))
        .collect();
    names3.sort();
    println!("--- LAYER 3 (Attention Layer) ---");
    for n in names3 {
        let i = &r.tensors[n];
        println!(
            "tensor {:<34} type={:<3} dims={:?}",
            n, i.tensor_type, i.dims
        );
    }

    // ---- non-blk tensors ----
    let mut globals: Vec<&String> = r
        .tensors
        .keys()
        .filter(|k| !k.starts_with("blk."))
        .collect();
    globals.sort();
    println!("--- GLOBAL TENSORS ---");
    for n in globals {
        let i = &r.tensors[n];
        println!(
            "tensor {:<34} type={:<3} dims={:?}",
            n, i.tensor_type, i.dims
        );
    }

    // ---- structural assertions for the router ----
    let d_model = r
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .unwrap() as usize;
    let n_experts = r.get_u32_meta(&format!("{}.expert_count", arch)).unwrap() as usize;
    let inp = r
        .tensors
        .get("blk.0.ffn_gate_inp.weight")
        .expect("router tensor present");
    println!(
        "router dims = {:?} (expect [{}, {}])",
        inp.dims, d_model, n_experts
    );
    assert_eq!(inp.dims[0] as usize, d_model, "router in_dims");
    assert_eq!(inp.dims[1] as usize, n_experts, "router out_dims == E");
}
