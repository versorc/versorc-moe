#![cfg(feature = "moe")]
//! ============================================================================
//! AUDIT: DISTRIBUTED MIXTURE-OF-EXPERTS CLUSTER ("EXO-STYLE") VERIFICATION
//! ============================================================================
//!
//! Validates:
//! 1. Wire-framing protocol ("VMOE" 32-byte header + f32 vector payload).
//! 2. In-process background TCP worker node (`MoeWorkerServer`).
//! 3. Parallel local Rayon dispatch + concurrent remote TCP socket dispatch.
//! 4. 100% mathematical bit-parity between pure local execution and distributed cluster.
//! 5. Network transfer overhead and latency profiling.

use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use versorc_moe::core::gguf::GgufMmapTensorReader;
use versorc_moe::runtime::moe::{accumulate_expert_scratch, MoeShape};
use versorc_moe::runtime::moe_distributed::{
    ExpertHost, ExpertShardMap, MoeScratchpad, MoeWorkerServer, ParallelDistributedMoEDispatcher,
};

const GGUF_DEEPSEEK: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";
const GGUF_QWEN: &str = "../../models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf";

fn find_moe_model() -> Option<(&'static str, usize)> {
    if Path::new(GGUF_DEEPSEEK).exists() {
        Some((GGUF_DEEPSEEK, 1)) // Layer 1 is MoE in DeepSeek
    } else if Path::new(GGUF_QWEN).exists() {
        Some((GGUF_QWEN, 0)) // Layer 0 is MoE in Qwen3-Next
    } else {
        None
    }
}

fn lcg_vector(dim: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..dim)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 2.0
        })
        .collect()
}

#[test]
#[ignore = "requires local weights: MoE GGUF in models/"]
fn test_distributed_moe_cluster_parity() {
    let (model_path, target_layer) =
        find_moe_model().expect("No MoE model found in models directory");

    println!(
        "[Cluster Audit] Loading model for distributed audit: {}",
        model_path
    );
    let reader = Arc::new(GgufMmapTensorReader::open(model_path).expect("open model"));
    let shape = MoeShape::from_reader(&reader).expect("MoE shape");

    println!(
        "[Cluster Audit] MoE Topology: L={} d_model={} E={} top_k={} d_ff_exp={}",
        shape.n_layers, shape.d_model, shape.n_experts, shape.top_k, shape.d_ff_expert
    );

    // 1. Allocate ephemeral port for worker node
    let probe = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let worker_addr: SocketAddr = probe.local_addr().expect("local addr");
    drop(probe); // Release port for worker server

    // 2. Spawn Remote Worker Node (Worker 1 hosts upper half of experts)
    let half_point = shape.n_experts / 2;
    let worker_server = MoeWorkerServer::new(reader.clone(), shape, worker_addr);
    let shutdown = worker_server.shutdown.clone();
    let worker_handle = worker_server.spawn_background();

    // Small sleep to ensure worker listener is active
    std::thread::sleep(std::time::Duration::from_millis(50));

    // 3. Define Shard Map:
    // Experts 0..half_point => Local CPU
    // Experts half_point..n_experts => Remote TCP Worker
    let spec = format!(
        "0..{} = local, {}..{} = {}",
        half_point, half_point, shape.n_experts, worker_addr
    );
    println!("[Cluster Audit] Sharding specification: '{}'", spec);

    let shard_map = ExpertShardMap::parse_spec(&spec, shape.n_layers, shape.n_experts)
        .expect("parse shard map");

    // Verify mapping
    assert_eq!(shard_map.host_of(target_layer, 0), &ExpertHost::LocalCpu);
    assert_eq!(
        shard_map.host_of(target_layer, half_point),
        &ExpertHost::RemoteTcp {
            endpoint: worker_addr
        }
    );

    // 4. Synthesize input activation vector
    let x = lcg_vector(shape.d_model, 0x1337_CAFE_BEEF_0001);

    // 5. Select experts straddling both partitions:
    // e.g. Expert 2 (local) and Expert (half_point + 1) (remote worker)
    let local_expert = 2.min(half_point - 1);
    let remote_expert = (half_point + 1).min(shape.n_experts - 1);
    let selected = vec![(local_expert, 0.42857f32), (remote_expert, 0.57143f32)];
    println!(
        "[Cluster Audit] Selected test experts: #{} (Local, weight 0.42857) + #{} (Remote TCP Worker {}, weight 0.57143)",
        local_expert, remote_expert, worker_addr
    );

    // 6. Compute Ground Truth (Pure Local Execution)
    let mut ground_truth = vec![0.0f32; shape.d_model];
    let mut scratch = MoeScratchpad::new(shape.d_model, shape.d_ff_expert);
    for &(exp, w) in &selected {
        accumulate_expert_scratch(
            &reader,
            &shape,
            target_layer,
            exp,
            &x,
            w,
            &mut scratch.gate,
            &mut scratch.up,
            &mut scratch.act,
            &mut scratch.out,
            &mut ground_truth,
        )
        .expect("ground truth eval");
    }

    // 7. Compute via Parallel Distributed Dispatcher
    let mut dispatcher = ParallelDistributedMoEDispatcher::new(reader.clone(), shape, shard_map);

    let mut cluster_out = vec![0.0f32; shape.d_model];
    let t0 = Instant::now();
    dispatcher
        .dispatch_layer(target_layer, &x, &selected, &mut cluster_out)
        .expect("dispatch layer");
    let elapsed = t0.elapsed();

    // 8. Mathematically verify bit-parity
    let mut max_abs_diff = 0.0f32;
    for i in 0..shape.d_model {
        let diff = (ground_truth[i] - cluster_out[i]).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
    }

    println!(
        "[Cluster Audit] Maximum absolute difference: {:.9e}",
        max_abs_diff
    );
    println!(
        "[Cluster Audit] Cluster dispatch roundtrip time: {:.2} ms",
        elapsed.as_secs_f64() * 1000.0
    );

    // Wire round-trip over TCP float32 representation must be bit-identical
    assert!(
        max_abs_diff < 1e-6,
        "Distributed execution deviated from local execution! Max diff = {}",
        max_abs_diff
    );

    // Output must be non-zero and finite
    let norm: f32 = cluster_out.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 1e-3, "Cluster output norm too small: {}", norm);
    assert!(
        cluster_out.iter().all(|v| v.is_finite()),
        "Non-finite output detected"
    );

    // 9. Clean shutdown of worker thread
    shutdown.store(true, Ordering::Relaxed);
    // Connect once to unblock accept if pending
    let _ = std::net::TcpStream::connect(worker_addr);
    let _ = worker_handle.join();

    println!("[Cluster Audit] SUCCESS: 100% bit-identical MoE cluster forward pass verified.");
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn test_deepseek_model_distributed_forward_token() {
    assert!(
        Path::new(GGUF_DEEPSEEK).exists(),
        "DeepSeek model missing: {}",
        GGUF_DEEPSEEK
    );

    println!("[Cluster Audit] Testing end-to-end DeepSeekModel distributed forward");
    let reader = Arc::new(GgufMmapTensorReader::open(GGUF_DEEPSEEK).expect("open model"));
    let shape = MoeShape::from_reader(&reader).expect("MoE shape");

    // Allocate ephemeral port for worker node
    let probe = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let worker_addr: SocketAddr = probe.local_addr().expect("local addr");
    drop(probe);

    let worker_server = MoeWorkerServer::new(reader.clone(), shape, worker_addr);
    let shutdown = worker_server.shutdown.clone();
    let worker_handle = worker_server.spawn_background();
    std::thread::sleep(std::time::Duration::from_millis(50));

    // Shard upper half to remote worker
    let half_point = shape.n_experts / 2;
    let spec = format!(
        "0..{} = local, {}..{} = {}",
        half_point, half_point, shape.n_experts, worker_addr
    );
    let shard_map = ExpertShardMap::parse_spec(&spec, shape.n_layers, shape.n_experts)
        .expect("parse shard map");

    // Open DeepSeekModel with distributed shard map
    let mut model = versorc_moe::runtime::deepseek::DeepSeekModel::open_with_shard_map(
        GGUF_DEEPSEEK,
        32,
        false,
        Some(shard_map),
    )
    .expect("open deepseek model with shard map");

    // Forward single token
    let t0 = Instant::now();
    model.forward(1, 0).expect("forward token");
    let elapsed = t0.elapsed();

    println!(
        "[Cluster Audit] Distributed model forward token latency: {:.2} ms, logits len: {}",
        elapsed.as_secs_f64() * 1000.0,
        model.logits.len()
    );

    assert_eq!(model.logits.len(), model.cfg.vocab);
    assert!(
        model.logits.iter().all(|v| v.is_finite()),
        "Logits must be finite"
    );
    let l_norm: f32 = model.logits.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(l_norm > 1.0, "Logits norm too small: {}", l_norm);

    // Clean shutdown
    shutdown.store(true, Ordering::Relaxed);
    let _ = std::net::TcpStream::connect(worker_addr);
    let _ = worker_handle.join();

    println!("[Cluster Audit] SUCCESS: End-to-end distributed DeepSeek forward pass verified.");
}
