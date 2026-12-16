#![cfg(feature = "moe")]
//! Co-design measurements: early-draft Recall@6, its effect on faults/latency, and
//! LRU vs SLRU residency on the real DeepSeek routing trace.
use std::collections::BTreeMap;
use std::path::Path;
use versorc_moe::core::gguf::GgufMmapTensorReader;
use versorc_moe::runtime::deepseek::DeepSeekModel;
use versorc_moe::runtime::expert_placement::{
    ExpertKey, PlacementConfig, PlacementEngine, Policy, Segment,
};
use versorc_moe::runtime::expert_tier::route_topk;

const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn early_draft_recall_and_slru() {
    assert!(Path::new(G).exists(), "{} missing", G);

    // ---- Task 1: draft recall + faults + latency
    for prompt in ["def add(a, b):", "The capital of France is"] {
        let mut m = DeepSeekModel::open(G, 256, false).expect("open");
        m.prefetch = true;
        let st = m.generate(prompt, 16).expect("gen");
        let (hits, total) = m.draft_recall();
        let maj: i64 = st.majflt_per_token.iter().sum();
        println!(
            "PROMPT {:?}: recall@6 {}/{} = {:.1}% | majflt/tok {:.0} | {:.2} tok/s | {:.0} ms/tok",
            prompt,
            hits,
            total,
            100.0 * hits as f64 / total.max(1) as f64,
            maj as f64 / 16.0,
            st.tokens as f64 / st.seconds.max(1e-9),
            st.seconds * 1000.0 / 16.0
        );
        println!("  text {:?}", st.text);
        let per = m.draft_recall_per_layer();
        let mut s = String::new();
        for (l, h, t) in per.iter().filter(|(l, _, _)| *l >= 1 && *l <= 27) {
            if *t > 0 {
                s.push_str(&format!("L{}={:.0}% ", l, 100.0 * *h as f64 / *t as f64));
            }
        }
        println!("  per-layer: {}", s);
    }

    // ---- Task 2: LRU vs SLRU on the real routing trace
    let r = GgufMmapTensorReader::open(G).expect("open");
    let arch = r.get_architecture().unwrap_or_default();
    let d_model = r
        .get_u32_meta(&format!("{}.embedding_length", arch))
        .unwrap() as usize;
    let n_experts = r.get_u32_meta(&format!("{}.expert_count", arch)).unwrap() as usize;
    let top_k = r
        .get_u32_meta(&format!("{}.expert_used_count", arch))
        .unwrap() as usize;
    let n_layers = r.get_u32_meta(&format!("{}.block_count", arch)).unwrap() as usize;
    let dense = r
        .get_u32_meta(&format!("{}.leading_dense_block_count", arch))
        .unwrap_or(1) as usize;
    let per_expert = {
        let mut t = 0usize;
        for w in ["gate", "up", "down"] {
            let i = r
                .tensors
                .get(&format!("blk.1.ffn_{}_exps.weight", w))
                .unwrap();
            t += i.size_bytes / i.dims[2] as usize;
        }
        t
    };

    let mut routers: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for l in dense..n_layers {
        let name = format!("blk.{}.ffn_gate_inp.weight", l);
        let raw = r.get_tensor_data(&name).expect("router");
        let rows: &[f32] =
            unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, n_experts * d_model) };
        routers.insert(l, rows.to_vec());
    }
    // Pre-compute the trace once so both policies see identical input.
    let mut seed = 0xDEAD_BEEF_1234_5678u64;
    let mut x: Vec<f32> = (0..d_model).map(|_| lcg(&mut seed)).collect();
    let mut trace: Vec<Vec<(usize, usize)>> = Vec::new(); // per token: (layer, expert)
    for _ in 0..128 {
        for v in x.iter_mut() {
            *v = (*v * 0.997 + lcg(&mut seed) * 0.03).clamp(-4.0, 4.0);
        }
        let mut row = Vec::new();
        for (l, rows) in routers.iter() {
            let sel = route_topk(rows, n_experts, d_model, &x, top_k).unwrap();
            for (e, _) in sel {
                row.push((*l, e));
            }
        }
        trace.push(row);
    }
    let mut distinct: std::collections::BTreeSet<(usize, usize)> = Default::default();
    for row in &trace {
        for k in row {
            distinct.insert(*k);
        }
    }
    println!(
        "\nTRACE: {} tokens, {} activations, {} distinct experts (of {})",
        trace.len(),
        trace.len() * routers.len() * top_k,
        distinct.len(),
        routers.len() * n_experts
    );

    for budget in [700_000_000usize, 1_000_000_000usize] {
        for policy in [Policy::Lru, Policy::Slru] {
            let mut e = PlacementEngine::new(PlacementConfig {
                hot_budget_bytes: budget,
                window_tokens: 256,
                promote_min_hits: 2,
                policy,
            });
            for l in routers.keys() {
                for ex in 0..n_experts {
                    e.register(ExpertKey::new(*l, ex), per_expert);
                }
            }
            let mut evicts = 0usize;
            for row in &trace {
                let token = e.begin_token();
                let mut per_layer: BTreeMap<usize, Vec<(ExpertKey, f32)>> = BTreeMap::new();
                for (l, ex) in row {
                    per_layer
                        .entry(*l)
                        .or_default()
                        .push((ExpertKey::new(*l, *ex), 1.0 / top_k as f32));
                }
                for (_, sel) in per_layer {
                    evicts += e.plan_and_record(token, &sel).evict.len();
                }
            }
            let protected = e
                .hot_set()
                .iter()
                .filter(|k| e.segment(**k) == Some(Segment::Protected))
                .count();
            println!(
                "  {:>3.1} GB {:?}: hit {:.1}% | resident {} | protected {} | evictions {}",
                budget as f64 / 1e9,
                policy,
                e.hit_rate() * 100.0,
                e.hot_set().len(),
                protected,
                evicts
            );
        }
    }
}
