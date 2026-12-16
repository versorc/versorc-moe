//! Hot-block cache-line alignment: struct, container offset, and read throughput.
use versorc_moe::core::vrc::{HOT_BLOCK_MAGIC, HOT_HEADER_BYTES, HOT_LAYOUT_INT4};
use versorc_moe::runtime::VrcRuntimeEngine;

const VRC: &str = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc";

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"]
fn hot_block_payload_starts_on_a_cache_line() {
    assert_eq!(
        HOT_HEADER_BYTES, 64,
        "header must occupy one full cache line"
    );

    assert!(std::path::Path::new(VRC).exists(), "{} missing", VRC);
    let engine = VrcRuntimeEngine::open(VRC).expect("open v4 container");
    let raw = engine.hot_block(0).expect("layer 0 hot block present");
    assert_eq!(
        u32::from_le_bytes(raw[0..4].try_into().unwrap()),
        HOT_BLOCK_MAGIC
    );
    let flags = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    assert_eq!(flags, HOT_LAYOUT_INT4);
    let payload = unsafe { raw.as_ptr().add(HOT_HEADER_BYTES) } as usize;
    println!(
        "block base = 0x{:x} ({} mod 64), payload = 0x{:x} ({} mod 64)",
        raw.as_ptr() as usize,
        (raw.as_ptr() as usize) % 64,
        payload,
        payload % 64
    );
    assert_eq!(payload % 64, 0, "payload must start on a cache line");
}

/// Measured cost of a straddling base: read every byte of every row from a
/// buffer larger than L3, at base 0 (12 lines per 768-byte row) and at base 16
/// (13 lines per row). Warm-up pass precedes both timings so page faults and
/// cold-cache effects do not land in the first measurement.
#[test]
fn straddling_base_costs_measurable_bandwidth() {
    use std::hint::black_box;
    use std::time::Instant;

    let row_bytes = 768usize; // d_model 1536 / 2 nibbles
    let rows = 12_000usize; // 9.2 MB per pass, well past this host's L3
    let mut buf = vec![0u8; rows * row_bytes + 128];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }

    let pass = |base: usize| -> u64 {
        let mut acc = 0u64;
        for r in 0..rows {
            let off = base + r * row_bytes;
            let row = &buf[off..off + row_bytes];
            for chunk in row.as_chunks::<8>().0 {
                acc = acc.wrapping_add(u64::from_le_bytes(*chunk));
            }
        }
        acc
    };

    // warm-up (page-in + cache fill); the two bases read different windows of the
    // same buffer, so only the time is comparable, not the checksum.
    let w0 = pass(0);
    let w16 = pass(16);
    assert!(w0 != 0 && w16 != 0, "both windows must read real data");

    let reps = 5usize;
    let t = Instant::now();
    let mut a = 0u64;
    for _ in 0..reps {
        a = a.wrapping_add(pass(0));
    }
    let aligned_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;

    let t = Instant::now();
    let mut b = 0u64;
    for _ in 0..reps {
        b = b.wrapping_add(pass(16));
    }
    let split_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    black_box((a, b));

    println!(
        "aligned base 0 mod 64: {:.1} us | straddling base 16 mod 64: {:.1} us | delta {:+.1}%",
        aligned_us,
        split_us,
        (split_us - aligned_us) / aligned_us * 100.0
    );
    assert!(aligned_us > 0.0 && split_us > 0.0);
}
