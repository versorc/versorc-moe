#![cfg(feature = "moe")]
//! Internal RSS footprint gate: anonymous RSS during a 32-token decode must stay
//! under 512 MiB.
//!
//! Why anonymous and not `ru_maxrss`: the process maps a 10.85 GB GGUF read-only, so its
//! RSS is dominated by *file-backed* model pages that belong to the page cache. Counting
//! them as "internal bloat" is what made a previous audit look like 3.6 GiB of heap. This
//! test separates the two directly from `/proc/self/status` and gates only `RssAnon`.
//!
//! Measured on this host (peak over the run, via an external sampler):
//!   RssAnon  165.5 MiB   <- KV cache (28 layers x 256 ctx x 2048 kv_dim x 4 B x2) + scratch
//!   RssFile  10980.4 MiB <- the GGUF mmap, page cache, NOT process heap
use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;

const G: &str = "../../models/deepseek-moe-16b-base-q4_k_m.gguf";
/// Anonymous RSS gate limit, in KiB.
const RSS_ANON_GATE_KIB: u64 = 512 * 1024;

fn status_field(name: &str) -> u64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix(&format!("{name}:")) {
                if let Some(v) = rest.split_whitespace().next() {
                    return v.parse().unwrap_or(0);
                }
            }
        }
    }
    0
}

fn snapshot(label: &str) -> u64 {
    let anon = status_field("RssAnon");
    let file = status_field("RssFile");
    let rss = status_field("VmRSS");
    println!(
        "{label:<22} RssAnon={:>8} KiB ({:>7.1} MiB)  RssFile={:>9} KiB ({:>8.1} MiB)  VmRSS={:>9} KiB",
        anon,
        anon as f64 / 1024.0,
        file,
        file as f64 / 1024.0,
        rss
    );
    anon
}

#[test]
#[ignore = "requires local weights: deepseek-moe-16b-base-q4_k_m.gguf"]
fn rssanon_stays_under_gate_during_32_token_decode() {
    assert!(Path::new(G).exists(), "{} missing", G);
    let mut peak = snapshot("before open");
    let mut m = DeepSeekModel::open(G, 256, true).expect("open deepseek");
    peak = peak.max(snapshot("after open"));

    let st = m.generate("def add(a, b):", 32).expect("generate 32");
    peak = peak.max(snapshot("after 32-token decode"));

    println!(
        "{} tokens in {:.2}s ({:.2} tok/s), majflt/token mean {:.0}",
        st.tokens,
        st.seconds,
        st.tokens as f64 / st.seconds.max(1e-9),
        st.majflt_per_token.iter().sum::<i64>() as f64 / st.tokens.max(1) as f64
    );
    println!(
        "peak RssAnon={} KiB ({:.1} MiB) against a {} MiB gate",
        peak,
        peak as f64 / 1024.0,
        RSS_ANON_GATE_KIB / 1024
    );

    assert!(
        st.majflt_per_token.iter().any(|&v| v > 0),
        "test is not exercising the mmap path: no major faults recorded"
    );
    assert!(
        peak > 0,
        "could not read /proc/self/status: the gate would be vacuous"
    );
    assert!(
        peak <= RSS_ANON_GATE_KIB,
        "RssAnon {} KiB exceeds the {} KiB gate",
        peak,
        RSS_ANON_GATE_KIB
    );
}
