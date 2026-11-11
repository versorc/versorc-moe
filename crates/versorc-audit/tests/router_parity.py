"""Gate 1 independent reference: NumPy re-implementation of the qwen3next router.

Reads the exact router bytes the Rust test used and recomputes top-k + softmax.
Compares against ../../target/moe_gate1/rust.jsonl.
"""
import json, sys
import numpy as np

D = "target/moe_gate1"
LAYERS, K = 48, 10

xs = np.fromfile(f"{D}/inputs.f32", dtype=np.float32).reshape(8, 2048)
rows = [json.loads(l) for l in open(f"{D}/rust.jsonl")]

idx_ok = idx_bad = 0
max_w = 0.0
worst = None
for r in rows:
    layer, xi = r["layer"], r["x"]
    router = np.fromfile(f"{D}/router_{layer:02}.f32", dtype=np.float32).reshape(512, 2048)
    logits = router @ xs[xi]                       # (512,)
    order = np.argsort(-logits, kind="stable")[:K]  # descending, ties -> lower id
    sel = logits[order]
    e = np.exp(sel - sel.max())
    w = e / e.sum()
    if list(order) == list(r["ids"]):
        idx_ok += 1
        d = np.max(np.abs(w - np.array(r["w"], dtype=np.float32)))
        if d > max_w:
            max_w, worst = float(d), (layer, xi)
    else:
        idx_bad += 1
        if idx_bad <= 3:
            print(f"MISMATCH layer={layer} x={xi}\n  np={list(order)}\n  rs={r['ids']}")

print(f"cases={len(rows)} | index sets identical={idx_ok} | mismatched={idx_bad}")
print(f"max |w_np - w_rs| = {max_w:.3e} (worst layer/x: {worst})")
sys.exit(0 if (idx_bad == 0 and max_w < 1e-6) else 1)
