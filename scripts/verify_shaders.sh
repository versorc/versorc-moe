#!/usr/bin/env bash
set -euo pipefail

# Verify shader source/binary lockstep, SPIR-V validity, and single pipeline factory invariant.
SHADERS_DIR="crates/versorc-moe/shaders"
MANIFEST="${SHADERS_DIR}/manifest.sha256"

if [[ ! -f "${MANIFEST}" ]]; then
    echo "ERROR: missing ${MANIFEST}" >&2
    exit 1
fi

(cd "${SHADERS_DIR}" && sha256sum -c --quiet manifest.sha256)
echo "[OK] Shader manifest SHA-256 verified ($(wc -l < "${MANIFEST}") entries)."

if command -v spirv-val >/dev/null 2>&1; then
    count=0
    for spv in "${SHADERS_DIR}"/*.spv; do
        spirv-val --target-env vulkan1.3 "${spv}"
        count=$((count + 1))
    done
    echo "[OK] spirv-val passed on ${count} SPIR-V binaries (vulkan1.3)."
else
    echo "ERROR: spirv-val not found in PATH" >&2
    exit 1
fi

# Enforce single compute-pipeline creation entrypoint inside vram_ash.rs.
if grep -rn '\.create_compute_pipelines(' crates/versorc-moe/src/ | grep -v 'tiering/vram_ash.rs:'; then
    echo "ERROR: direct create_compute_pipelines call outside tiering/vram_ash.rs" >&2
    exit 1
fi
echo "[OK] Single Vulkan pipeline factory invariant verified."

# Enforce zero raw libc::dlopen("libvulkan.so.1") outside ash.
if grep -rn 'dlopen.*libvulkan' crates/versorc-moe/src/; then
    echo "ERROR: raw libc::dlopen libvulkan call found; use ash via tiering::vram_ash" >&2
    exit 1
fi
echo "[OK] Single Vulkan loader (ash) invariant verified."
