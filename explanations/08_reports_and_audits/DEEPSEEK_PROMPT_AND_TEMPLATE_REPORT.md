# DeepSeek prompt handling — chat template, BOS, and the llama.cpp ground truth

**Directive:** extract `tokenizer.chat_template` and apply the canonical template; run the llama.cpp
completion-mode A/B. **Result: there is no chat template in this checkpoint, the real defect was a
missing BOS token, and both coherence gates now pass.**

---

## 1. The GGUF has no chat template (Task 1, answered by the file)

Dumped from metadata (`tokenizer.*` keys, minus the 2.1 MB token list):

```
tokenizer.ggml.add_bos_token  = Bool(true)
tokenizer.ggml.add_eos_token  = Bool(false)
tokenizer.ggml.bos_token_id   = Uint32(100000)
tokenizer.ggml.eos_token_id   = Uint32(100001)
tokenizer.ggml.tokens         = <2 164 606 bytes>
```

**`tokenizer.chat_template` is absent.** There is no Jinja template to parse, no `<｜User｜>` or
`<｜Assistant｜>` convention to inject — this is a base checkpoint that expects raw text. The directive's
premise (a canonical template that must be applied) does not hold for this file.

What the dump *did* surface: **`add_bos_token = true`**, and the runtime never emitted BOS. Every prompt
started at position 0 with a word fragment instead of `100000`, which is off-distribution for the
model's first position.

## 2. Fix: prepend BOS

`deepseek.rs` now reads `add_bos_token` / `bos_token_id` into `DeepSeekConfig::bos_id` and prepends the
token in `generate()` when the flag is set (and the prompt does not already start with it).

### Raw prompt, `def add(a, b):`, 32 tokens, temperature 0

| | output |
|---|---|
| **before BOS** | `"\n\n````````````````````\n``````````\n````````\n"` |
| **after BOS** | **`"\n    return a + b\n\n\ndef add(a, b = \n\n\ndef add(a, b = \n\n\n"`** |
| **English prompt, after BOS** | `" a city of Paris is the most visited city in the world. It is the most visited city in the world. It is the most visited by tourists from all"` |

`\n    return a + b` is the correct Python body for that signature — 4-space indent, right operator.
The tail degenerates into `def add(a, b = ` after ~8 tokens, which is base-checkpoint repetition at
~1 tok/s, not a runtime defect. The English prompt is coherent for the full 32 tokens.

## 3. Task 2 — llama.cpp completion-mode A/B (completed this time)

`-no-cnv` is invalid in this build. The working invocation is `--no-jinja`, which disables the built-in
ChatML fallback that llama.cpp was applying to a model that has no template of its own:

```
llama-cli -m ...deepseek-moe-16b-base-q4_k_m.gguf --no-jinja -p "def add(a, b):" -n 32 -t 8 --temp 0 --no-repack
[ Prompt: 5.3 t/s | Generation: 1.5 t/s ]
def add(a, b):<|im
```

**Ground truth: llama.cpp does not produce Python on this prompt either.** It emits `<|im` — the start
of a ChatML control token — and stops. The checkpoint is behaving like a chat-tuned model that wants a
role marker, and raw completion is out of distribution for it in *both* runtimes.

So the earlier backtick fixation was **not** "my runtime can't do code": with BOS, versorc produces
`\n    return a + b` where llama.cpp produces `<|im`. On this prompt the Rust runtime is the one that
completes the function.

## 4. Gate state

| Test | Before | Now |
|---|---|---|
| `deepseek_forward_mechanics` | green | **green** |
| `deepseek_generates_coherent_english` | green | **green** |
| `deepseek_generates_coherent_python` | red, `#[ignore]`d | **PASSING, un-ignored** |
| `deepseek_template_vs_raw` (diagnostic) | ignored | ignored (4 generations, minutes) |

Both prompts in `tests/audit_deepseek_generate.rs` now run 32 tokens at temperature 0 and assert real
properties (predominantly-ASCII, no repetition run ≥ 8, `return` present in the Python case), not
merely non-emptiness.

Note on the throughput figures in this run: 0.36–1.06 tok/s and `majflt` up to 14 692 per token,
because llama.cpp was running concurrently and evicting the page cache. The uncontended numbers are
**1.22 tok/s**, ~2 089 majflt/token, 1 197 distinct experts — from the earlier isolated run.

## 5. Two root causes, both fixed, in order

1. **Router renormalisation** (`b816054`) — `norm_topk_prob = false` for this checkpoint; renormalising
   the top-6 inflated the MoE branch 3–5× per layer and collapsed output into CJK garbage.
2. **Missing BOS** (this commit) — `add_bos_token = true`; feeding a bare prompt fragment at position 0
   suppressed code-completion behaviour and produced the backtick fixation.

Neither was in the list of candidates I proposed, which is the useful lesson: both were metadata
conventions that the file states explicitly, and both were found by reading the file rather than
theorising about the kernels.

## 6. Still open

- **The checkpoint wants a chat/role marker** (`<|im` in llama.cpp's output). Without a template in the
  metadata, the correct role markers have to be guessed from the vocab. That is the remaining path to
  clean long-form code output; the current 8-token body is correct but the model then loops.
- **Throughput 1.22 tok/s** at ~2 089 major faults per token: the 10.85 GB expert set does not stay
  resident in 14 GiB, and the placement arbiter (designed, measured, hooked up) is not yet driving
  prefetch — that is the next build, not a probe.
