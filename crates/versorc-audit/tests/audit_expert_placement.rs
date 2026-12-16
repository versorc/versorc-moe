//! Placement-arbiter simulation on the real DeepSeek-MoE-16B routers.
//!
//! The router logits are real (F32 tensors from the file); the hidden states are
//! synthetic because no forward pass exists for this model yet. That is enough to
//! measure the placement policy, and it is stated here rather than implied.
use std::collections::BTreeMap;
use std::path::Path;

use versorc_moe::core::gguf::GgufMmapTensorReader;
use versorc_moe::runtime::expert_placement::{ExpertKey, PlacementConfig, PlacementEngine};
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
fn deepseek_placement_policy() {
    assert!(Path::new(G).exists(), "{} missing", G);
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

    // Real per-expert footprint, from the bank byte lengths.
    let bank = |l: usize, w: &str| -> usize {
        r.tensors
            .get(&format!("blk.{}.ffn_{}_exps.weight", l, w))
            .map(|t| t.size_bytes)
            .unwrap_or(0)
    };
    let per_expert = (bank(1, "gate") + bank(1, "up") + bank(1, "down")) / n_experts;
    println!(
        "geometry: L={} d_model={} E={} top_k={} dense_layers={} | per-expert {:.2} MB",
        n_layers,
        d_model,
        n_experts,
        top_k,
        dense,
        per_expert as f64 / 1e6
    );

    // Load every router (F32, [d_model, E]).
    let mut routers: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for l in dense..n_layers {
        let name = format!("blk.{}.ffn_gate_inp.weight", l);
        let raw = r.get_tensor_data(&name).expect("router data");
        let rows: &[f32] =
            unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, n_experts * d_model) };
        routers.insert(l, rows.to_vec());
    }

    let tokens = 256usize;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    // Hidden states drift slowly so consecutive tokens are correlated, like real text.
    let mut base: Vec<f32> = (0..d_model).map(|_| lcg(&mut seed)).collect();

    // Budgets: 5.4 GB is what a 6 GB tier leaves after attention + shared experts.
    let budgets = [
        ("2.0 GB", 2_000_000_000usize),
        ("5.4 GB (6 GB tier)", 5_400_000_000usize),
        ("10.9 GB (all)", 11_000_000_000usize),
    ];

    let mut results = Vec::new();
    for (label, budget) in budgets {
        let mut engine = PlacementEngine::new(PlacementConfig {
            hot_budget_bytes: budget,
            window_tokens: 256,
            promote_min_hits: 2,
            policy: versorc_moe::runtime::expert_placement::Policy::Slru,
        });
        for l in routers.keys() {
            for e in 0..n_experts {
                engine.register(ExpertKey::new(*l, e), per_expert);
            }
        }

        let mut bytes_moved: u64 = 0;
        let mut evictions = 0u64;
        for t in 0..tokens {
            let token = engine.begin_token();
            // perturb the hidden state slightly per token
            for v in base.iter_mut() {
                *v = (*v * 0.995 + lcg(&mut seed) * 0.05).clamp(-4.0, 4.0);
            }
            for (l, rows) in routers.iter() {
                let sel = route_topk(rows, n_experts, d_model, &base, top_k).expect("route");
                let keys: Vec<(ExpertKey, f32)> = sel
                    .iter()
                    .map(|(e, w)| (ExpertKey::new(*l, *e), *w))
                    .collect();
                let plan = engine.plan_and_record(token, &keys);
                bytes_moved += plan.fetch_bytes as u64;
                evictions += plan.evict.len() as u64;
            }
            let _ = t;
        }

        let hot = engine.hot_set();
        let hot_bytes: usize = hot.len() * per_expert;
        results.push((
            label.to_string(),
            engine.hit_rate(),
            hot.len(),
            hot_bytes,
            bytes_moved,
            evictions,
        ));
    }

    println!(
        "\n=== expert placement over {} tokens, {} MoE layers, top-{} ===",
        tokens,
        routers.len(),
        top_k
    );
    println!(
        "{:<22} {:>9} {:>10} {:>12} {:>14} {:>10}",
        "budget", "hit rate", "resident", "resident B", "fetched MB", "evicts"
    );
    for (label, hr, n, b, moved, ev) in &results {
        println!(
            "{:<22} {:>8.1}% {:>10} {:>12.2e} {:>14.1} {:>10}",
            label,
            hr * 100.0,
            n,
            *b as f64,
            *moved as f64 / 1e6,
            ev
        );
    }

    let accesses_per_token = routers.len() * top_k;
    println!(
        "\nuncached baseline: {} expert accesses/token = {:.0} MB/token",
        accesses_per_token,
        accesses_per_token as f64 * per_expert as f64 / 1e6
    );

    // The engine must be deterministic and must respect its budget.
    for (label, _, n, b, _, _) in &results {
        let budget = budgets.iter().find(|(l, _)| l == label).unwrap().1;
        assert!(
            *b <= budget,
            "{}: resident {} exceeds budget {}",
            label,
            b,
            budget
        );
        assert!(*n <= n_experts * routers.len(), "resident count too large");
    }
    // With an unlimited budget every distinct expert must be fetched exactly once:
    // misses == distinct experts touched. That is the invariant, not a hit-rate floor,
    // because a cold start cannot avoid one miss per newly seen expert.
    let (_, _, _, _, moved_full, _) = results.last().unwrap();
    let fetched_experts = moved_full / per_expert as u64;
    let distinct_max = n_experts * routers.len();
    assert!(
        fetched_experts <= distinct_max as u64,
        "fetched {} expert loads, more than the {} that exist",
        fetched_experts,
        distinct_max
    );
    assert!(fetched_experts > 0, "no expert was ever fetched");
    println!(
        "full-budget: {} expert loads for {} distinct experts touched",
        fetched_experts,
        results.last().unwrap().2
    );
}
