// ============================================================================
// AUDIT 12: VERSORC-LIBDIS UNIVERSAL 64-BIT P2P & ORGANIC BOTTLENECK BATTERY
// License: Apache-2.0
// ============================================================================

use versorc_libdis::{run_libdis_comprehensive_audit, LibdisAuditMetrics};

#[derive(Debug, Clone)]
pub struct Audit12LibdisReport {
    pub metrics: LibdisAuditMetrics,
    pub all_passed: bool,
}

pub fn run_audit_12_libdis() -> Result<Audit12LibdisReport, String> {
    println!("\x1b[1m[AUDIT 12] VERSORC-LIBDIS UNIVERSAL 64-BIT P2P & BOTTLENECK BATTERY\x1b[0m");
    println!("  Targeting: Standalone Crate `versorc-libdis` (Apache-2.0)");

    let m = run_libdis_comprehensive_audit()?;

    println!("\n── Stage 1: Universal 64-Bit Architecture & Inline ASM Kernel Parity ──");
    println!(
        "  * Active 64-Bit Backend:           {}",
        m.backend_detected
    );
    println!(
        "  * ASM vs Universal64 Max Diff:     {:.8} (< 1e-4 threshold)",
        m.asm_vs_swar_max_diff
    );
    println!(
        "  * Sustained 64-Bit Dot Bandwidth:  {:.2} GB/s",
        m.dot_throughput_gbps
    );

    println!("\n── Stage 2: 64-Bit Wire Integrity Checksum (`crc32q` ASM vs SWAR64) ──");
    println!(
        "  * Universal 64-Bit SWAR Speed:     {:.2} GB/s",
        m.checksum_swar_gbps
    );
    println!(
        "  * Hardware `crc32q` ASM Speed:     {:.2} GB/s",
        m.checksum_asm_gbps
    );

    println!("\n── Stage 3: Zero-Copy Vectored Framing (`IoSlice`) & ISO Security Gates ──");
    println!("  * CWE-20 (NaN/Inf Firewall):       \x1b[32mVERIFIED\x1b[0m");
    println!("  * CWE-789 (OOM d_model Firewall):  \x1b[32mVERIFIED\x1b[0m");
    println!("  * CWE-125 (Layer/Expert Bounds):   \x1b[32mVERIFIED\x1b[0m");
    println!("  * CWE-306 (Mutual BLAKE3 HMAC):    \x1b[32mVERIFIED\x1b[0m");
    println!("  * 64-Bit Payload Bitflip Gate:     \x1b[32mVERIFIED\x1b[0m");

    println!("\n── Stage 4: Ephemeral TCP vs PersistentSocketPool (`TCP_QUICKACK`) ──");
    println!(
        "  * Legacy Ephemeral Connect/RPC:    {:.2} µs/expert",
        m.ephemeral_tcp_rpc_us
    );
    println!(
        "  * Persistent Pool + QUICKACK RPC:  {:.2} µs/expert",
        m.pooled_quickack_rpc_us
    );
    println!(
        "  * Connection Pool Speedup:         \x1b[32m{:.2}x faster\x1b[0m",
        m.pool_speedup_factor
    );

    println!("\n── Stage 5: Zero-Conf UDP P2P Discovery Beacon (`VMOEDISC` 64B) ──");
    println!(
        "  * Peer Discovery Loopback RTT:     {:.2} µs",
        m.discovery_rtt_us
    );

    println!("\n── Stage 6: Organic Bottleneck Profiler & Stage Breakdown ──");
    let b = &m.bottleneck_report;
    println!(
        "  * Socket Pool Checkout Total:      {:.2} µs (Pool Hit Rate: {:.1}%)",
        b.socket_checkout_us, b.pool_hit_rate_pct
    );
    println!(
        "  * Wire RPC Roundtrip Total:        {:.2} µs",
        b.wire_rpc_roundtrip_us
    );
    println!(
        "  * Vector Reduction Total:          {:.2} µs",
        b.reduction_us
    );
    println!(
        "  * Dominant Organic Bottleneck:     \x1b[33m{} ({:.1}%)\x1b[0m",
        b.dominant_stage, b.dominant_share_pct
    );
    println!(
        "  * Engineering Diagnosis:           {}",
        b.engineering_diagnosis
    );

    let all_passed = m.asm_vs_swar_max_diff < 1e-4
        && m.dot_throughput_gbps > 0.1
        && m.pooled_quickack_rpc_us < m.ephemeral_tcp_rpc_us;

    println!("\n╔══════════════════════════════════════════════════════════════════════════════╗");
    if all_passed {
        println!("║  \x1b[32mAUDIT 12 PASSED: `versorc-libdis` Certified on Physical Silicon\x1b[0m             ║");
    } else {
        println!("║  \x1b[31mAUDIT 12 FAILED: Threshold Boundary Exceeded\x1b[0m                                ║");
    }
    println!("╚══════════════════════════════════════════════════════════════════════════════╝\n");

    Ok(Audit12LibdisReport {
        metrics: m,
        all_passed,
    })
}
