//! ============================================================================
//! VERSORC-MOE: DISTRIBUTED EXPERT WORKER DAEMON
//! ============================================================================

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: versorc-moe-worker --model <path.gguf|.vrc> [options]");
        println!("Options:");
        println!("  --model, -m <path>        Path to MoE GGUF or autonomous .vrc v6 model");
        println!("  --bind,  -b <addr:port>   TCP listen address (default: 0.0.0.0:8089)");
        println!("  --ipc       <channel>     Optional IPC shared-memory channel");
        println!("  --help,  -h               Show this help message");
        println!();
        println!("Note: Standalone builds run single-node multi-tier execution (dGPU + iGPU + CPU + NVMe).");
        println!("      Multi-node P2P worker transport requires an external distributed transport backend.");
        return;
    }

    eprintln!(
        "[Worker] Remote P2P worker transport is unavailable in single-node standalone builds."
    );
    eprintln!("[Worker] Run single-node inference via: versorc-moe serve -m <model.vrc> or versorc-moe tui -m <model.vrc>");
    std::process::exit(1);
}
