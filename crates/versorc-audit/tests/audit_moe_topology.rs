//! MoE topology audit: every GGUF in `models/` is parsed and its expert
//! structure reported. A file is only treated as MoE when it actually carries
//! `*_exps.weight` banks — there is no name-based guessing.
use std::path::PathBuf;
use versorc_moe::core::gguf::GgufMmapTensorReader;
use versorc_moe::runtime::transformer::TransformerConfig;

fn models() -> Vec<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

#[test]
#[ignore = "requires local weights: *.gguf in models/"]
fn every_gguf_reports_a_consistent_topology() {
    let files = models();
    assert!(!files.is_empty(), "no GGUF files in models/");
    let mut moe_seen = 0usize;

    for path in &files {
        let reader = match GgufMmapTensorReader::open(&path.to_string_lossy()) {
            Ok(r) => r,
            Err(e) => {
                println!("{}: OPEN FAILED ({})", path.display(), e);
                continue;
            }
        };
        let cfg = TransformerConfig::from_gguf(&reader);
        let banks = reader.expert_tensors();
        println!(
            "{}: arch d_model={} d_ff={} L={} | E={} top_k={} shared={} d_ff_exp={} | banks={} | is_moe={}",
            path.file_name().unwrap().to_string_lossy(),
            cfg.d_model, cfg.d_ff, cfg.n_layers,
            cfg.n_experts, cfg.expert_used, cfg.expert_shared, cfg.d_ff_expert,
            banks.len(), cfg.is_moe()
        );

        // Consistency: the claim must match the tensors actually present.
        if cfg.is_moe() {
            moe_seen += 1;
            assert!(
                !banks.is_empty(),
                "{} claims {} experts but has no bank",
                path.display(),
                cfg.n_experts
            );
            assert!(
                cfg.expert_used >= 1 && cfg.expert_used <= cfg.n_experts,
                "top-k {} outside 1..={}",
                cfg.expert_used,
                cfg.n_experts
            );
            assert!(
                cfg.d_ff_expert > 0,
                "MoE without expert_feed_forward_length"
            );
            use versorc_moe::core::gguf::{expert_kind, ExpertKind};
            for (name, (in_dims, out_dims, ne)) in &banks {
                assert_eq!(*ne, cfg.n_experts, "{}: expert count mismatch", name);
                // Orientation is per-kind: gate/up are [d_model, d_ff_exp],
                // down is [d_ff_exp, d_model].
                match expert_kind(name).expect("bank without a kind") {
                    ExpertKind::Gate | ExpertKind::Up => {
                        assert_eq!(*in_dims, cfg.d_model, "{}: in_dims != d_model", name);
                        assert_eq!(*out_dims, cfg.d_ff_expert, "{}: out_dims != d_ff_exp", name);
                    }
                    ExpertKind::Down => {
                        assert_eq!(*in_dims, cfg.d_ff_expert, "{}: in_dims != d_ff_exp", name);
                        assert_eq!(*out_dims, cfg.d_model, "{}: out_dims != d_model", name);
                    }
                }
            }
            // 3 matrices (gate/up/down) per MoE layer
            assert!(
                banks.len() >= 3,
                "expected >=3 expert banks, found {}",
                banks.len()
            );
        } else {
            assert!(
                banks.is_empty(),
                "{} carries expert banks but reports no experts",
                path.display()
            );
            assert_eq!(cfg.n_experts, 0);
        }
    }

    if moe_seen == 0 {
        println!(
            "NOT_RUN: no MoE GGUF present on this host; MoE path exercised only by \
                  the consistency branch above. Add a model with blk.N.ffn_*_exps.weight \
                  to run the positive case."
        );
    }
}
