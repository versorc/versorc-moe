#!/usr/bin/env python3
"""Run one DeepSeek decode at a fixed rayon thread count, or summarise a matrix of runs.

Two modes:

  run        execute the model-backed decode test with RAYON_NUM_THREADS=<n> and emit one
             JSON record: wall time, getrusage(RUSAGE_CHILDREN) faults, parsed tok/s and
             per-token major faults, the generated text, and the host thread context.
  summarize  read every *.json in a directory, verify determinism across runs, apply the
             fault/determinism gates, and print a markdown table.

Why a separate process per thread count: rayon sizes its global pool at first use from
RAYON_NUM_THREADS, so the variable must be set before the process starts. Re-running the
decode inside one process would silently reuse the first pool size.

Everything reported comes from the child process itself (getrusage) and from the runtime's
own instrumentation; nothing is synthesised.
"""
import argparse
import glob
import json
import os
import re
import resource
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE = os.path.join(REPO, "crates", "versorc-audit")
TEST = "deepseek_generates_coherent_python"
BINARY_NAME = "audit_deepseek_generate"


def find_binary(explicit=None):
    if explicit:
        return explicit if os.path.exists(explicit) else None
    cands = []
    for target in ("target-hpc", "target", "target-moe"):
        cands += glob.glob(os.path.join(REPO, target, "release", "deps", BINARY_NAME + "-*"))
    cands = [c for c in cands if not c.endswith(".d") and os.access(c, os.X_OK)]
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def meminfo(keys=("MemTotal", "MemAvailable", "Cached", "AnonPages")):
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in keys:
                    out[k] = int(v.split()[0])
    except OSError:
        pass
    return out


def parse(text):
    d = {}
    m = re.search(r"(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)", text)
    if m:
        d["tokens"] = int(m.group(1))
        d["seconds"] = float(m.group(2))
        d["tok_s"] = float(m.group(3))
        d["ms_per_token"] = float(m.group(2)) * 1000.0 / max(int(m.group(1)), 1)
    # libtest glues the program's first line onto "test <name> ... ", so no ^ anchor
    m = re.search(r"TEXT: (.*)$", text, re.M)
    if m:
        raw = m.group(1).strip()
        try:
            d["text"] = json.loads(raw)
        except Exception:
            d["text"] = raw.strip('"')
    m = re.search(r"majflt/token \[([^\]]*)\]", text)
    if m:
        vals = [int(x) for x in m.group(1).split(",") if x.strip()]
        if vals:
            d["majflt_per_token"] = sum(vals) / len(vals)
            d["majflt_per_token_list"] = vals
            d["majflt_total"] = sum(vals)
    m = re.search(r"majflt/token mean ([\d.]+)", text)
    if m and "majflt_per_token" not in d:
        d["majflt_per_token"] = float(m.group(1))
    m = re.search(r"experts (\d+)", text)
    if m:
        d["distinct_experts"] = int(m.group(1))
    return d


def cmd_run(a):
    binary = find_binary(a.binary)
    if not binary:
        print(f"FATAL: no {BINARY_NAME} test binary found under target*/release/deps.\n"
              f"Build it first:\n"
              f"  RUSTFLAGS=\"-C target-cpu=native -C opt-level=3\" CARGO_TARGET_DIR=target-hpc \\\n"
              f"    cargo test --release --workspace --features moe --no-run",
              file=sys.stderr)
        return 70
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(a.threads)
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    proc = subprocess.run([binary, a.test, "--nocapture", "--exact", "--test-threads=1"],
                          cwd=CRATE, env=env, capture_output=True, text=True, timeout=a.timeout)
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    parsed = parse(proc.stdout + "\n" + proc.stderr)

    rec = {
        "threads_requested": a.threads,
        "nproc": os.cpu_count(),
        "oversubscribed": a.threads > (os.cpu_count() or 1),
        "test": a.test,
        "binary": binary,
        "exit_code": proc.returncode,
        "wall_s": round(wall, 2),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rusage": {
            "majflt": r1.ru_majflt - r0.ru_majflt,
            "minflt": r1.ru_minflt - r0.ru_minflt,
            "maxrss_kb": r1.ru_maxrss,
            "stime_s": round(r1.ru_stime - r0.ru_stime, 3),
            "utime_s": round(r1.ru_utime - r0.ru_utime, 3),
        },
        "host": {"meminfo": meminfo(), "cpu_model": cpu_model(), "flags": simd_flags()},
        "parsed": parsed,
    }
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=2)
    print(json.dumps({k: v for k, v in rec.items() if k != "host"}, sort_keys=True))
    return 0 if proc.returncode == 0 else 1


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def simd_flags():
    want = ("avx2", "avx512f", "avx512vnni", "avx512_bf16", "f16c")
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    have = set(line.split(":", 1)[1].split())
                    return {w: w in have for w in want}
    except OSError:
        pass
    return {w: None for w in want}


def cmd_summarize(a):
    recs = []
    for path in sorted(glob.glob(os.path.join(a.summarize, "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        if "parsed" in rec and "tok_s" in rec["parsed"]:
            rec["_file"] = os.path.basename(path)
            recs.append(rec)
    if not recs:
        print(f"no run records in {a.summarize}", file=sys.stderr)
        return 66
    recs.sort(key=lambda r: r["threads_requested"])

    texts = {r["parsed"].get("text") for r in recs}
    deterministic = len(texts) == 1 and None not in texts
    host = recs[0]["host"]

    print(f"# HPC decode matrix — {host['cpu_model']}, nproc={recs[0]['nproc']}")
    print(f"# SIMD: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in host["flags"].items()))
    print(f"# MemTotal {host['meminfo'].get('MemTotal', 0) // 1048576} GiB, "
          f"MemAvailable {host['meminfo'].get('MemAvailable', 0) // 1048576} GiB")
    print()
    print("| threads | tok/s | ms/token | majflt/token | ru_majflt | ru_minflt | "
          "utime s | stime s | maxRSS MiB | wall s |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in recs:
        p = r["parsed"]
        u = r["rusage"]
        flag = " (oversubscribed)" if r.get("oversubscribed") else ""
        print(f"| {r['threads_requested']}{flag} | {p.get('tok_s', 0):.3f} | "
              f"{p.get('ms_per_token', 0):.1f} | {p.get('majflt_per_token', 0):.0f} | "
              f"{u['majflt']} | {u['minflt']} | {u['utime_s']:.1f} | {u['stime_s']:.1f} | "
              f"{u['maxrss_kb'] / 1024:.0f} | {r['wall_s']:.1f} |")

    base = recs[0]
    print()
    print("## scaling vs the lowest thread count")
    for r in recs[1:]:
        ratio = r["parsed"]["tok_s"] / base["parsed"]["tok_s"] if base["parsed"]["tok_s"] else 0
        print(f"- {r['threads_requested']}T: {ratio:.2f}x throughput of "
              f"{base['threads_requested']}T")

    print()
    print("## gates")
    print(f"- bit-identical output across all runs: {'PASS' if deterministic else 'FAIL'}")
    if deterministic:
        print(f"  text: {texts.pop()!r}")
    worst = max(r["parsed"].get("majflt_per_token", 0) for r in recs)
    zero = all(r["parsed"].get("majflt_per_token", 1) == 0 for r in recs)
    print(f"- 0 major faults/token (full residency): {'PASS' if zero else 'FAIL'} "
          f"(worst run: {worst:.0f}/token)")
    if not zero:
        total_kib = host["meminfo"].get("MemTotal", 0)
        print(f"  the model did not fit in {total_kib // 1048576} GiB: expect faults. "
              f"Full residency for the 10.85 GB DeepSeek MoE needs roughly 13 GiB of "
              f"page cache on top of the working set.")
    return 0 if deterministic else 1


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--threads", type=int)
    ap.add_argument("--test", default=TEST)
    ap.add_argument("--binary")
    ap.add_argument("--out")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--summarize", metavar="DIR")
    a = ap.parse_args()
    if a.summarize:
        return cmd_summarize(a)
    if not a.threads:
        ap.error("--threads is required unless --summarize is used")
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
