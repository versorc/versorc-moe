# Update 02b — 4-Way Forensic Coherence Audit & 3 Root-Cause Fixes

**Date:** 2026-11-22  
**Trigger:** When testing `granite-3.1-3b-a800m-instruct-autonomous.vrc` in the TUI (`versorc-moe tui`) with the prompt `"hi, can you tell me what is the color of the sunset ?"`, the model produced incoherent tokens (`15.9 (s) 40 / 15.8 (d) / (a)}-32`) despite initial synthetic Phase 2 parity tests reporting `cosine = 1.0000000`.

---

## 1. Forensic Audit Design (`crates/versorc-audit/tests/audit_end_to_end_coherence_forensics.rs`)

An end-to-end verification battery was built inside `versorc-audit` comparing physical `.gguf` and `.vrc` v6 weights across four diagnostic stages:
1. **Header & hyperparameters (`GGUF` vs `VRC6`):** `embedding_scale`, `residual_scale`, `attention_scale`, `logit_scale`, `rope_theta`, `eps`, `norm_topk_prob`, `bos_id`, `eos_id`.
2. **Tokenizer roundtrip:** exact token ID parity and `decode(encode(prompt))`.
3. **4-way logit parity matrix:**
   - **(A)** Reference GGUF on CPU (*ground truth*)
   - **(B)** `.vrc` v6 on CPU
   - **(C)** `.vrc` v6 on GPU Sequential (`M = 1`)
   - **(D)** `.vrc` v6 on GPU Batched (`forward_prefill_chunk`, `B > 1`)
4. **Top-5 logits and 24-token greedy generation** on the exact prompt under investigation.

---

## 2. Empirically Identified Root Causes

1. **Critical scaling bug in `forward_prefill_chunk` (`crates/versorc-tiering/src/vram_full_model.rs`):**
   - `MoeRouterTopkPushConstants.routed_scale` was passed `self.cfg.routed_scale` without multiplying by `self.cfg.residual_scale` (unlike `forward_full_token`, which properly multiplied `routed_scale * residual_scale`).
   - Synthetic 4-layer test fixtures had `residual_scale == 1.0`, masking the bug; on **Granite (`residual_scale = 0.22`)**, the MoE FFN contribution was amplified `4.55x` per layer across all 32 layers during batched prefill, collapsing `C vs D` parity to **`cosine = -0.117956` (`max_diff = 17.59`)**.
2. **Missing Granite chat template in the TUI (`crates/versorc-cli/src/dop_tui.rs`):**
   - `dop_tui.rs` only distinguished `is_base` and `is_olmoe`, wrapping Granite prompts in ChatML (`<|im_start|>user\n...`) rather than `<|start_of_role|>user<|end_of_role|>...<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>`, and omitted `<|end_of_text|>` and `<|start_of_role|>` as stop tokens.
3. **Dropped `eos_token_id == 0` in the `VRC6` tokenizer loader (`crates/versorc-runtime/src/tokenizer.rs`):**
   - Granite uses token ID `0` for `<|end_of_text|>`, which `if tok_header.eos_token_id > 0` discarded as `None`, preventing clean EOS termination.

---

## 3. Post-Fix Verification on Silicon (`RTX 4050 Laptop GPU`)

All checks exited `0` under strict assertions (`cosine(C, D) >= 0.9999`, `argmax(C) == argmax(D)`, `cosine(A, D) >= 0.97`):

| Real Model (`VRC6` 100% VRAM) | `A (GGUF)` vs `D (GPU Batched)` | `C (GPU Seq)` vs `D (GPU Batched)` | 64-tok Prefill (`Seq` -> `Batched`) | Speedup | Greedy Output (Prompt: *"what is the color of the sunset ?"*) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Granite-3.1-3B-A800M** (`Asym64`, `2.0 GB`) | `cosine=0.985023` (`eos=Some(0)`) | **`cosine=1.000000`** (`max_diff=0.00819`) | `113.9` -> **`190.5 tok/s`** | **`1.67x`** | `"The color of the sunset is typically a vibrant shade of orange, pink, and purple."` |
| **OLMoE-1B-7B-0924** (`Asym64`, `4.0 GB`) | `cosine=0.989065` | **`cosine=1.000000`** (`max_diff=0.00162`) | `100.3` -> **`152.3 tok/s`** | **`1.52x`** | `"The color of a sunset can vary depending on a number of factors, including the time of day, atmospheric conditions, and"` |

**Architectural Takeaway:** Every kernel or graph optimization must always be validated against **real production checkpoints with `residual_scale != 1.0` and against reference GGUF weights** via `audit_end_to_end_coherence_forensics`, never solely on unit-scale synthetic fixtures.
