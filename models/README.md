# VersorC MoE - Models Directory

This directory serves as the local workspace repository for large model weights (`.gguf`) and compiled ahead-of-time containers (`.vrc`).

## Why is this directory empty?

Model weights (such as the ~46 GB / 64 GB active footprint **Qwen3-Coder-Next** and **DeepSeek-MoE 16B**) are multi-gigabyte binary files. They are excluded from the Git repository via `.gitignore` to keep the codebase lightweight, fast to clone, and free of binary bloat.

## How to Add Models

1. **Direct Download:**
   Place any standard HuggingFace GGUF file directly in this folder:
   ```bash
   # Example: Download or move your GGUF model here
   cp /path/to/deepseek-moe-16b-base-q4_k_m.gguf ./models/
   ```

2. **Automatic Store Discovery:**
   You do not strictly need to copy models here if you already have them installed in standard stores. `versorc-moe` automatically discovers models across:
   - `./models/` (Local workspace)
   - `~/.local/share/versorc/models` (XDG user store)
   - `~/.ollama/models/blobs` (Ollama local store)
   - `~/.cache/huggingface/hub` (HuggingFace Hub cache)

3. **Check Discovered Models:**
   ```bash
   versorc-moe models
   ```

4. **Compile GGUF to 64-Byte Aligned `.vrc` Container:**
   ```bash
   versorc-moe compile -i ./models/deepseek-moe-16b-base-q4_k_m.gguf -o ./models/deepseek-moe-16b-base-q4_k_m.vrc
   ```
