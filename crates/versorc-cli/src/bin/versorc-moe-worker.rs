//! ============================================================================
//! VERSORC-MOE: DISTRIBUTED EXPERT WORKER DAEMON (EXO-STYLE)
//! Pure Rust zero-copy network worker node for distributed MoE inference.
//! ============================================================================

#[cfg(feature = "moe")]
fn main() {
    use std::env;
    use std::net::SocketAddr;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use versorc_core::gguf::GgufMmapTensorReader;
    use versorc_runtime::moe::MoeShape;
    use versorc_runtime::moe_distributed::MoeWorkerServer;

    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: versorc-moe-worker --model <path.gguf|.vrc> [options]");
        println!("Options:");
        println!("  --model, -m <path>        Path to MoE GGUF or autonomous .vrc v6 model");
        println!("  --bind,  -b <addr:port>   TCP VDAT v2.0 listen address (default: 0.0.0.0:8089)");
        println!("  --ipc       <channel>     Optional iceoryx2 zero-copy IPC channel (e.g. /versorc/worker0)");
        println!("  --help,  -h               Show this help message");
        return;
    }

    let explicit_model = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .or_else(|| {
            env::var("VERSORC_MODEL_PATH")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });

    let model_path = match explicit_model {
        Some(p) => p,
        None => {
            use versorc_cli::resolver::{ModelFormat, ModelResolver};
            ModelResolver::scan_all_models()
                .into_iter()
                .filter(|m| m.format == ModelFormat::Gguf)
                .find_map(|m| {
                    let p_str = m.path.to_string_lossy().into_owned();
                    let r = GgufMmapTensorReader::open(&p_str).ok()?;
                    MoeShape::from_reader(&r).map(|_| p_str)
                })
                .unwrap_or_else(|| {
                    eprintln!(
                        "[Worker] Error: no --model provided and no MoE GGUF found automatically."
                    );
                    eprintln!("Usage: versorc-moe-worker --model <path.gguf> [--bind <addr:port>]");
                    std::process::exit(1);
                })
        }
    };

    let bind_str = args
        .iter()
        .position(|a| a == "--bind" || a == "-b")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or("0.0.0.0:8089");

    let ipc_channel = args
        .iter()
        .position(|a| a == "--ipc")
        .and_then(|i| args.get(i + 1))
        .cloned();

    let bind_addr: SocketAddr = match bind_str.parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[Worker] Invalid bind address '{}': {}", bind_str, e);
            std::process::exit(1);
        }
    };

    if !Path::new(&model_path).exists() {
        eprintln!("[Worker] Error: Model file not found at '{}'", model_path);
        std::process::exit(1);
    }

    println!("\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  VERSORC-MOE: DISTRIBUTED EXPERT WORKER DAEMON (VDAT v2.0 / LIBDIS)          ║\x1b[0m");
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");

    println!("  * Model:          {}", model_path);
    println!("  * Bind Address:   {}", bind_addr);
    if let Some(ref ch) = ipc_channel {
        println!("  * IPC Channel:    {} (iceoryx2 zero-copy SHM)", ch);
    }

    let (shutdown, handle) = if let Ok(vrc_auto) =
        versorc_core::vrc::VrcAutonomousModel::open(&model_path)
    {
        let h = vrc_auto.header;
        let codec_name = h.codec_display_name();
        println!("  * Container:      Autonomous .vrc v6 ({})", codec_name);
        println!(
            "  * MoE Topology:   L={} | d_model={} | E={} | top_k={} | d_ff_exp={}",
            h.n_layers, h.d_model, h.n_experts, h.n_experts_active, h.moe_expert_dim
        );
        println!(
            "  * Wire Protocol:  VDAT v2.0 (64B aligned header, endpoint 0x0200, {} KB activation payload)",
            (h.d_model as usize * 4) / 1024
        );
        println!("\n\x1b[32m[Worker] Daemon initialized. Listening for remote expert GEMV requests...\x1b[0m\n");
        let mut server = MoeWorkerServer::new_autonomous(Arc::new(vrc_auto), bind_addr);
        if let Some(ch) = ipc_channel {
            server = server.with_ipc_channel(ch);
        }
        let s = server.shutdown.clone();
        (s, server.spawn_background())
    } else {
        let reader = match GgufMmapTensorReader::open(&model_path) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[Worker] Failed to mmap model: {}", e);
                std::process::exit(1);
            }
        };

        let shape = match MoeShape::from_reader(&reader) {
            Some(s) => s,
            None => {
                eprintln!("[Worker] Failed to parse MoE shape from model metadata");
                std::process::exit(1);
            }
        };

        println!(
            "  * MoE Topology:   L={} | d_model={} | E={} | top_k={} | d_ff_exp={}",
            shape.n_layers, shape.d_model, shape.n_experts, shape.top_k, shape.d_ff_expert
        );
        println!(
            "  * Wire Protocol:  VDAT v2.0 (64B aligned header, endpoint 0x0200, {} KB activation payload)",
            (shape.d_model * 4) / 1024
        );
        println!("\n\x1b[32m[Worker] Daemon initialized. Listening for remote expert GEMV requests...\x1b[0m\n");

        let mut server = MoeWorkerServer::new(reader, shape, bind_addr);
        if let Some(ch) = ipc_channel {
            server = server.with_ipc_channel(ch);
        }
        let s = server.shutdown.clone();
        (s, server.spawn_background())
    };

    // Listen for Ctrl+C
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    let _ = ctrlc::set_handler(move || {
        println!("\n[Worker] Received shutdown signal, stopping...");
        r.store(false, Ordering::SeqCst);
    });

    while running.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    shutdown.store(true, Ordering::Relaxed);
    let _ = std::net::TcpStream::connect(bind_addr);
    let _ = handle.join();
    println!("[Worker] Daemon terminated cleanly.");
}

#[cfg(not(feature = "moe"))]
fn main() {
    eprintln!("Error: versorc-moe-worker requires the 'moe' feature.");
    eprintln!("Recompile with: cargo build --features moe --bin versorc-moe-worker");
    std::process::exit(1);
}
