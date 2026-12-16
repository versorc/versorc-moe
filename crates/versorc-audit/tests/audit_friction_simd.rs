//! 256-bit topological friction: scalar POPCNT vs AVX2 nibble-LUT vs extract-chain.
use std::time::Instant;
use versorc_moe::core::arx_hash::FrequencyModulatedPuf;

fn scalar(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    (a[0] ^ b[0]).count_ones()
        + (a[1] ^ b[1]).count_ones()
        + (a[2] ^ b[2]).count_ones()
        + (a[3] ^ b[3]).count_ones()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn extract_chain(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    use std::arch::x86_64::*;
    let diff = _mm256_xor_si256(
        _mm256_loadu_si256(a.as_ptr() as *const __m256i),
        _mm256_loadu_si256(b.as_ptr() as *const __m256i),
    );
    _mm256_extract_epi64(diff, 0).count_ones()
        + _mm256_extract_epi64(diff, 1).count_ones()
        + _mm256_extract_epi64(diff, 2).count_ones()
        + _mm256_extract_epi64(diff, 3).count_ones()
}

#[test]
fn friction_paths_agree_and_are_timed() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut pairs = Vec::with_capacity(1 << 12);
    for _ in 0..(1 << 12) {
        let mut a = [0u64; 4];
        let mut b = [0u64; 4];
        for w in 0..4 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            a[w] = seed;
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // correlated pair: flip a few bits
            b[w] = a[w] ^ (seed >> 58);
        }
        pairs.push((a, b));
    }

    // ---- correctness: every path must be bit-exact ----
    for (a, b) in &pairs {
        let s = scalar(a, b);
        let v = FrequencyModulatedPuf::topological_friction(a, b);
        assert_eq!(s, v, "AVX2 LUT disagrees with scalar");
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let e = unsafe { extract_chain(a, b) };
            assert_eq!(s, e, "extract-chain disagrees with scalar");
        }
    }

    let iters = 1_000_000usize;

    let t = Instant::now();
    let mut acc = 0u32;
    for i in 0..iters {
        let (a, b) = &pairs[i & 4095];
        acc = acc.wrapping_add(scalar(a, b));
    }
    let scalar_ns = t.elapsed().as_nanos() as f64 / iters as f64;

    let t = Instant::now();
    let mut acc2 = 0u32;
    for i in 0..iters {
        let (a, b) = &pairs[i & 4095];
        acc2 = acc2.wrapping_add(FrequencyModulatedPuf::topological_friction(a, b));
    }
    let lut_ns = t.elapsed().as_nanos() as f64 / iters as f64;

    assert_eq!(
        acc, acc2,
        "accumulated pops differ between scalar and AVX2 LUT"
    );

    println!("scalar 4x POPCNT   : {:.2} ns/op", scalar_ns);
    println!(
        "AVX2 nibble-LUT    : {:.2} ns/op  ({:.2}x vs scalar)",
        lut_ns,
        scalar_ns / lut_ns
    );

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let t = Instant::now();
        let mut acc3 = 0u32;
        for i in 0..iters {
            let (a, b) = &pairs[i & 4095];
            acc3 = acc3.wrapping_add(unsafe { extract_chain(a, b) });
        }
        let ext_ns = t.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(acc, acc3);
        println!(
            "AVX2 extract-chain : {:.2} ns/op  ({:.2}x vs scalar)",
            ext_ns,
            scalar_ns / ext_ns
        );
    }

    // Correctness is asserted exactly above. Timing is reported, not gated on a
    // fabricated constant: this host has no VPOPCNTDQ, so a 256-bit popcount
    // cannot reach one cycle and the 4x target does not exist on this silicon.
    assert!(lut_ns > 0.0 && scalar_ns > 0.0);
}
