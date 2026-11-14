# Plan Integral de Saneamiento — `versorc-moe` + `versorc-math`

> **Principio rector:** Conservar íntegramente tanto los avances de ingeniería de sistemas construidos en [`Cargo.toml`](../Cargo.toml) (`02_versorc-moe`: ejecución Vulkan single-submit Path A, `VrcAsym64` INT4, multi-stratum `PhysicalTierStore` Path B, P2P `versorc-libdis`, servidor OpenAI/Ollama + `llguidance`) como la tesis central de reducción de complejidad por álgebra geométrica consolidada en `00_versorc-math` (`v0.1.2`, commit `652e0ac`, `tag: v0.1.2`: `Clifford3` / `DyadicWalshVersor`), archivando exclusivamente los prototipos empíricamente refutados, los duplicados entre crates y los contratos rotos.

---

## 0. Estado actual sincronizado (`00_versorc-math` v0.1.2 $\leftrightarrow$ `02_versorc-moe`)

- **`../00_versorc-math` ya completó su saneamiento y release base (`v0.1.2`, `652e0ac`, sincronizado con `origin/main`):**
  - [`00_versorc-math/Cargo.toml`](../../00_versorc-math/Cargo.toml) usa `version = "0.1.2"`, `rust-version = "1.87"`, `default = []` y **eliminó la feature `std`** (solo quedan `serde`, `vulkan`, `python`).
  - `src/kernels/clifford_3bit_avx2.rs` ya incorporó lectura segura sin UB para slices no alineados a 64B (`Clifford3BitCacheLine64::slice_from_bytes` + `matvec_rows_unaligned_bytes_avx2`) y la función reutilizable `matvec_clifford_3bit_with_scratch_avx2`.
  - `shaders/hot_stratum_e8.{comp,spv}` ya fueron retirados en `00_versorc-math`, y su CI (`.github/workflows/ci.yml`, `release.yml`, `release-pypi.yml`) ya valida `rustfmt`, `clippy -D warnings`, `spirv-val`, matriz de features y tests PyO3/NumPy.
- **Ruptura inmediata detectada en `02_versorc-moe` al actualizar `versorc-math`:**
  - [`Cargo.toml`](../Cargo.toml#L29) en `02_versorc-moe` aún declara `versorc-math = { path = "../00_versorc-math", version = "0.1.1", default-features = false, features = ["std"] }`, por lo que `cargo check --workspace --offline` falla actualmente al pedir la feature inexistente `std` y versión `^0.1.1` frente a `0.1.2`. Corregir esa línea es el **Paso 1 obligatorio** al retomar cambios sobre `02_versorc-moe`.

---

## 1. Matriz de clasificación objetiva (5 Cubetas)

Ningún módulo se elimina o archiva por “parecer desconectado” de un único benchmark local. La clasificación separa explícitamente referencias en **`src/` de producción** frente a **`tests/`, `bin/` experimentales y `versorc-audit`**, combinada con la evidencia empírica de [`crates/versorc-core/src/archive_legacy/mod.rs`](../crates/versorc-core/src/archive_legacy/mod.rs) y [`explanations/README.md`](../explanations/README.md#L102-L123).

### Cubeta A — Núcleo activo en producción (Mantener y endurecer)
- **Contenedor autónomo `.vrc` v6 y escalas dinámicas (Cap. 12):** [`crates/versorc-core/src/vrc/autonomous.rs`](../crates/versorc-core/src/vrc/autonomous.rs), [`crates/versorc-compiler/src/autonomous_compiler.rs`](../crates/versorc-compiler/src/autonomous_compiler.rs).
- **Motor MoE Path A (100% VRAM single-submit Vulkan + KV FP16):** [`crates/versorc-tiering/src/vram_full_model.rs`](../crates/versorc-tiering/src/vram_full_model.rs), [`vram_fused_moe.rs`](../crates/versorc-tiering/src/vram_fused_moe.rs), [`vram_kv_cache.rs`](../crates/versorc-tiering/src/vram_kv_cache.rs), [`vulkan_dense.rs`](../crates/versorc-tiering/src/vulkan_dense.rs), [`crates/versorc-runtime/src/deepseek.rs`](../crates/versorc-runtime/src/deepseek.rs).
- **Lectura GGUF mmap y cuantización `VrcAsym64` INT4:** [`crates/versorc-core/src/gguf/mod.rs`](../crates/versorc-core/src/gguf/mod.rs), [`crates/versorc-core/src/hal/simd.rs`](../crates/versorc-core/src/hal/simd.rs), [`crates/versorc-core/src/hal/vulkan.rs`](../crates/versorc-core/src/hal/vulkan.rs).
- **CLI, Servidor OpenAI/Ollama, Tokenizador, Sampler y Gramática (`llguidance`):** [`crates/versorc-cli/src/lib.rs`](../crates/versorc-cli/src/lib.rs), [`serve.rs`](../crates/versorc-cli/src/serve.rs), [`agent.rs`](../crates/versorc-cli/src/agent.rs), [`chat.rs`](../crates/versorc-cli/src/chat.rs), [`dop_tui.rs`](../crates/versorc-cli/src/dop_tui.rs), [`resolver.rs`](../crates/versorc-cli/src/resolver.rs), [`hardware_telemetry.rs`](../crates/versorc-cli/src/hardware_telemetry.rs), [`model_meta.rs`](../crates/versorc-cli/src/model_meta.rs), [`crates/versorc-runtime/src/lib.rs`](../crates/versorc-runtime/src/lib.rs).

### Cubeta B — Ejes arquitectónicos esenciales aunque parezcan desacoplados (PRESERVAR)
Estos módulos implementan capacidades planificadas que no siempre se disparan en pruebas locales de una sola GPU sobre OLMoE:
- **Path B Out-of-Core > VRAM (DeepSeek-MoE 16B / Qwen3-Next 46 GB):** [`crates/versorc-tiering/src/store.rs`](../crates/versorc-tiering/src/store.rs) (`PhysicalTierStore`, `IoUringNvmeDirectReader`), [`tri_attractor.rs`](../crates/versorc-tiering/src/tri_attractor.rs), [`cooling.rs`](../crates/versorc-tiering/src/cooling.rs), [`budget_policy.rs`](../crates/versorc-tiering/src/budget_policy.rs), [`thread_gov.rs`](../crates/versorc-tiering/src/thread_gov.rs), [`crates/versorc-runtime/src/qwen3next.rs`](../crates/versorc-runtime/src/qwen3next.rs), [`expert_placement.rs`](../crates/versorc-runtime/src/expert_placement.rs), [`expert_tier.rs`](../crates/versorc-runtime/src/expert_tier.rs).
- **Arquitecturas híbridas SSM / Gated DeltaNet y Atención GQA:** [`crates/versorc-runtime/src/mamba.rs`](../crates/versorc-runtime/src/mamba.rs), [`architecture.rs`](../crates/versorc-runtime/src/architecture.rs), [`attention.rs`](../crates/versorc-runtime/src/attention.rs), [`kv_cache.rs`](../crates/versorc-runtime/src/kv_cache.rs).
- **Topología Multi-GPU heterogénea y UMA Zero-Copy:** [`crates/versorc-tiering/src/vram_ash.rs`](../crates/versorc-tiering/src/vram_ash.rs) (`DualGpuVulkanContext`, `UmaExternalHostArena`).
- **Eje distribuido P2P:** [`crates/versorc-libdis/src/lib.rs`](../crates/versorc-libdis/src/lib.rs), [`crates/versorc-runtime/src/moe_distributed.rs`](../crates/versorc-runtime/src/moe_distributed.rs), [`crates/versorc-cli/src/bin/versorc-moe-worker.rs`](../crates/versorc-cli/src/bin/versorc-moe-worker.rs), [`crates/versorc-tiering/src/lib.rs`](../crates/versorc-tiering/src/lib.rs) (`arena`, `slot_pool`, `id`).
- **Motor Denso INT4 v4 e Interoperabilidad C / Python:** [`crates/versorc-runtime/src/transformer.rs`](../crates/versorc-runtime/src/transformer.rs), [`engine.rs`](../crates/versorc-runtime/src/engine.rs), [`crates/versorc-bridge-ffi/src/lib.rs`](../crates/versorc-bridge-ffi/src/lib.rs), [`crates/versorc-py/src/lib.rs`](../crates/versorc-py/src/lib.rs).

### Cubeta C — Núcleo estratégico de Álgebra Geométrica (`00_versorc-math` v0.1.2 + `Clifford3`) (PRESERVAR Y CONECTAR)
- **Capacidades ya listas en `versorc-math` `v0.1.2`:**
  - `DyadicWalshVersor` (`src/versor/dyadic.rs`: FWHT en $O(N \log N)$ sumas/restas, $R^T R = I$), `Clifford3BitCacheLine64` (`src/quantization/clifford_3bit.rs`: centroides Lloyd-Max 3-bit, `4.00 bpw` vs `4.50 bpw` = `-11.11%` bytes) y `clifford_3bit_avx2` (`matvec_clifford_3bit_bytes_prerotated_avx2` con lectura segura unaligned + `matvec_clifford_3bit_with_scratch_avx2`).
- **Brechas pendientes dentro de `02_versorc-moe` (Fase 2 / Hito Geométrico):**
  1. Ajustar la dependencia en [`Cargo.toml`](../Cargo.toml#L29) a `versorc-math` `0.1.2` sin `features = ["std"]`.
  2. Implementar soporte `Clifford3` en `dense_ffn()` y `shared_experts()` de [`crates/versorc-runtime/src/deepseek.rs`](../crates/versorc-runtime/src/deepseek.rs#L1606-L1693) (hoy solo decodifican `VrcAsym64`, pese a que [`autonomous_compiler.rs`](../crates/versorc-compiler/src/autonomous_compiler.rs#L479-L483) sí cuantiza `shexp_payload` en `Clifford3`).
  3. Adoptar `matvec_clifford_3bit_with_scratch_avx2` y pre-construir `DyadicWalshVersor` al cargar el modelo en lugar de instanciar y clonar vectores en cada capa/experto (`deepseek.rs:1736,1776,2273,2387`).
  4. Reemplazar `assert_eq!(cols % 128, 0)` en [`autonomous_compiler.rs`](../crates/versorc-compiler/src/autonomous_compiler.rs#L43) por error tipado o padding seguro compatible con la regla Módulo-64, y guardar la semilla de rotación en cabecera `.vrc` / constante única compartida (corrigiendo también el log de compilación que aún imprime `VrcAsym64`).
  5. Evaluar perplejidad / KL / Top-K frente a `Asym64` y `FP16` con prompts idénticos.
  6. Diseñar e integrar shaders Vulkan SPIR-V de FWHT + GEMV/MoE `Clifford3` en `00_versorc-math/src/gpu/` + `versorc-tiering` para habilitar la ruta GPU VRAM también en `Clifford3`.

### Cubeta D — Duplicación entre crates (Consolidar en Fase 3)
Fuera de `versorc-sys` y `versorc-audit`, el único consumo en producción son **`ThermalHardwareGovernor`** y **`ExecutionTarget`** (`versorc-cli/src/lib.rs`, `dop_tui.rs`). Los módulos activos restantes de `versorc-sys` duplican implementaciones ya existentes en `versorc-core` o `versorc-tiering`:
- `gguf_mmap_reader.rs` $\leftrightarrow$ `versorc-core/src/gguf/reader.rs`
- `vmm_elastic.rs` $\leftrightarrow$ `versorc-core/src/vmm/vmm_elastic.rs`
- `jagged_cluster_pool.rs` (hardcoded `EMBED_DIM=5120`, `NUM_LAYERS=48`) $\leftrightarrow$ `versorc-core/src/math/jagged_cluster_pool.rs`
- `neuron_residence_table.rs` $\leftrightarrow$ `versorc-core/src/shm/neuron_residence_table.rs`
- `direct_io_streamer.rs` $\leftrightarrow$ `versorc-core/src/vmm/direct_io.rs`
- `memory_hierarchy_profiler.rs` $\leftrightarrow$ `versorc-core/src/profiler/hardware_profiler.rs` / `versorc-tiering/src/cooling.rs`

### Cubeta E — Prototipos refutados / código sin callers (Mover a cuarentena Legacy en Fase 3)
- Ya refutados / marcados `deprecated`: [`crates/versorc-core/src/clifford/mod.rs`](../crates/versorc-core/src/clifford/mod.rs) (`DualRotor2Bit` `0.7936`, `Polar1Bit`, `Ternary1_58Bit`), [`quant.rs`](../crates/versorc-core/src/quant.rs#L49) (`MOCK / RESEARCH ARTIFACT`), [`ridge.rs`](../crates/versorc-compiler/src/ridge.rs), `access_collapse.rs`, shaders `crates/versorc-core/shaders/hot_stratum_e8.{comp,spv}` (ya retirados en `00_versorc-math`), y los 18 módulos + 19 binarios bajo `experimental_sys_prototypes` en [`crates/versorc-sys/Cargo.toml`](../crates/versorc-sys/Cargo.toml#L44-L155).
- Sin callers actuales en producción (`src/`) a confirmar antes de mover:
  - [`crates/versorc-runtime/src/nco_router.rs`](../crates/versorc-runtime/src/nco_router.rs) (`PufNcoRouter`), [`crates/versorc-arx-hash/src/lib.rs`](../crates/versorc-arx-hash/src/lib.rs) (solo usado en `src/` por [`vrc_compiler.rs`](../crates/versorc-compiler/src/vrc_compiler.rs#L939)),
  - [`crates/versorc-core/src/profiler/hardware_profiler.rs`](../crates/versorc-core/src/profiler/hardware_profiler.rs), [`crates/versorc-core/src/hal/transport.rs`](../crates/versorc-core/src/hal/transport.rs) + `shm/neuron_residence_table.rs`,
  - `versorc-core/src/math/{e8_lattice_decoder, lsh_router, lut_gemm_avx2, avx2_bcsr_gemm, jagged_cluster_pool}.rs` (verificar dependencias de Denso v4 / benchmarks antes de mover),
  - [`crates/versorc-tiering/src/lib.rs`](../crates/versorc-tiering/src/lib.rs) (`quota`, `tick`, `compiler_router`, `cache_topo`, `vram_dense_layer` — manteniendo intactos `vulkan_dense.rs` y `vram_kv_cache.rs` usados por `VramFullModelPipeline`).

---

## 2. Flujo de ejecución actualizado en 5 fases

### Fase 1 — Línea base, desbloqueo `versorc-math v0.1.2` e higiene del repositorio (COMPLETADA)
**Objetivo:** Restaurar la compilación del workspace contra `versorc-math v0.1.2`, limpiar el árbol y dejar CI/packaging reproducibles.
- [x] Quitar miembro accidental `random-number-generator` de [`Cargo.toml`](../Cargo.toml), regenerar [`Cargo.lock`](../Cargo.lock) y borrar el directorio vacío `random-number-generator/`.
- [x] Limpiar la ruta personal local de usuario en el test de [`crates/versorc-cli/src/serve.rs`](../crates/versorc-cli/src/serve.rs#L3595-L3599) y mantener `audit/` ignorado en [`.gitignore`](../.gitignore#L52-L54).
- [x] `00_versorc-math` commiteado, etiquetado (`v0.1.2` en `652e0ac`) y sincronizado con `origin/main` (ya con `default = []` y sin `std`).
- [x] **Paso 1.1:** [`Cargo.toml`](../Cargo.toml#L29) actualizado a `versorc-math = { version = "0.1.2", default-features = false }` (sin `std` ni ruta local huérfana) y [`Cargo.lock`](../Cargo.lock) bloqueado contra crates.io `0.1.2`.
- [x] **Paso 1.2:** Árbol previo cerrado en commits lógicos (`40411c2`, `bd36f78`, más este commit de cierre Fase 1).
- [x] **Paso 1.3:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) y [`scripts/publish_crates.sh`](../scripts/publish_crates.sh) alineados con `rustfmt`, `clippy -D warnings`, `spirv-val --target-env vulkan1.3`, verificación C-ABI y packaging `--locked`.

### Fase 2 — Reparar contratos rotos (Compilación, FFI, CLI, Defaults, Servidor y `Clifford3`) (COMPLETADA)
- [x] **Feature flag por defecto:** cambiado `default = ["experimental_sparsity"]` $\to$ `default = []` en [`crates/versorc-runtime/Cargo.toml`](../crates/versorc-runtime/Cargo.toml#L19).
- [x] **C-ABI y header C:** declarado `VERSORC_SHM_FALLBACK` en [`tools/versorc_client.h`](../tools/versorc_client.h#L18-L20); restaurado `crate-type = ["cdylib", "staticlib", "rlib"]` en [`crates/versorc-bridge-ffi/Cargo.toml`](../crates/versorc-bridge-ffi/Cargo.toml#L14-L15).
- [x] **Defaults CLI y compilador:** default `--hot-ratio` a `1.0` en [`crates/versorc-cli/src/lib.rs`](../crates/versorc-cli/src/lib.rs); retirado `DualRotor2Bit` y `hot_ratio: 0.12` de `VrcCompilerOptions::default()`; separadas banderas v4 vs `--autonomous` v6; serializados explícitamente `arch`, `norm_topk_prob`, `Clifford3` flag y `versor_seed` en cabecera `.vrc` v6 (`autonomous.rs` / `autonomous_compiler.rs`).
- [x] **Endurecimiento `serve.rs`:** activado `llguidance` en `tool_choice == "auto"` (`from_tools_schema_auto`); desactivadas por defecto mutaciones implícitas (`resolve_fresh_filename` y bloques markdown a `write_file`, habilitables bajo `--allow-implicit-tool-mutations` / `VERSORC_ALLOW_IMPLICIT_TOOL_MUTATIONS`); timestamps ISO-8601 reales (`model_meta.rs`) en lugar de epochs fijos/falsos.
- [x] **Endurecimiento `Clifford3` (`deepseek.rs` + `autonomous_compiler.rs` sobre `versorc-math v0.1.2`):**
  - Soportado `VRC_EXPERT_FORMAT_CLIFFORD3` / `VRC_TENSOR_FORMAT_CLIFFORD3` en `dense_ffn()` y `shared_experts()` mediante helper unificado `eval_packed_swiglu_vrc` de `deepseek.rs`.
  - Pre-construidos los `DyadicWalshVersor` al abrir el modelo (`open_autonomous` y `open_with_vrc_and_strata_budgets`) reutilizando rotación única sobre `Q/K/V` y `gate/up` vía `matvec_clifford_3bit_bytes_prerotated_avx2`.
  - Reemplazado `assert_eq!(cols % 128, 0)` por validación tipada `Result` + padding seguro Módulo-64 compatible con `DyadicWalshVersor`, corrigiendo logs a `Clifford3` y serializando `versor_seed` en `.vrc` v6 (benchmark comparativo de perplejidad/KL en Fase 4).
- [x] **Alinear `versorc-py`, scripts y packaging:** `VrcEngine` en [`crates/versorc-py/src/lib.rs`](../crates/versorc-py/src/lib.rs) conectado a `InferenceBackend` + `format_chat_prompt` (soportando Dense INT4 y `.vrc` v6 autónomo); actualizados [`run_chat.sh`](../run_chat.sh), [`run_serve.sh`](../run_serve.sh), [`run_tui.sh`](../run_tui.sh) y [`versorc-moe-worker.rs`](../crates/versorc-cli/src/bin/versorc-moe-worker.rs).

### Fase 3 — Cuarentena en Legacy y desduplicación sin pérdida de ejes (COMPLETADA)
- [x] Extraer toda la **Cubeta E** refutada (`DualRotor2Bit` en [`archive_legacy/clifford.rs`](../crates/versorc-core/src/archive_legacy/clifford.rs), `access_collapse.rs`, `nco_router.rs`, rutas Bit2/E8 cold shader `hot_stratum_e8.{comp,spv}` de `hal/vulkan.rs`) a cuarentena conservando [`RETIRED`](../crates/versorc-core/src/archive_legacy/mod.rs) y retirando los `#![allow(deprecated)]` globales en `quant.rs`, `vrc/mod.rs`, `vrc_compiler.rs` y `crucible/kernels.rs`.
- [x] Consolidar **Cubeta D** (`versorc-sys` $\leftrightarrow$ `versorc-core`): adelgazado `versorc-sys` al micro-crate térmico (`ThermalHardwareGovernor` + `ExecutionTarget`), eliminados 7 módulos duplicados, movidos los 18 prototipos + 25 binarios a `archive_legacy/versorc-sys/` y limpiado [`crates/versorc-sys/Cargo.toml`](../crates/versorc-sys/Cargo.toml) (`default = []`, `moe = []`) para que `--all-features` ([`packaging/PKGBUILD`](../packaging/PKGBUILD)) compile limpio.
- [x] Evaluadas caso a caso las pilas activas sin caller único (`AnalyticRidgeSolver::fit` consumido por `vrc_compiler.rs` y `crucible_pareto_test.rs`; `core/math/{avx2_bcsr_gemm, jagged_cluster_pool, lsh_router, e8_lattice_decoder, lut_gemm_avx2, ip_rht}` y `tiering/{tick, quota, compiler_router, cache_topo, vram_dense_layer}` conservados e intactos como bloques constructivos activos/testados).

### Fase 4 — Suite de pruebas honesta (Cero `SKIP` silenciosos)
- [x] Reemplazar los ~37 tests en `crates/versorc-audit/tests/` y ~8 de `core/runtime/cli` que retornan `ok` tras imprimir `SKIP` por `#[ignore = "requires local weights: <modelo>"]`, manteniendo verdes los tests sintéticos deterministas en `cargo test` estándar.
- [x] Actualizar nombres/magic obsoletos (`-fp16.vrc`, `b"VRCC"` $\to$ `Q4_K_M` / `VRC6`).
- [x] Incorporar pruebas reales de: `cc -fsyntax-only tools/versorc_client.h`, carga `cdylib` de `versorc-bridge-ffi`, `versorc-py`, `tool_choice: "auto"` + `llguidance`, Path B (`PhysicalTierStore` > VRAM), `versorc-libdis` P2P y benchmark comparativo `FP16`/`Asym64`/`Clifford3`.

### Fase 5 — Sincronización documental y extensión GPU de `Clifford3`
- [x] Actualizar [`README.md`](../README.md), [`CITATION.cff`](../CITATION.cff), [`.zenodo.json`](../.zenodo.json), [`explanations/README.md`](../explanations/README.md), [`packaging/PKGBUILD`](../packaging/PKGBUILD) y [`services/versorc.service`](../services/versorc.service) (manteniendo `../00_versorc-math` en modo lectura a `v0.1.2`).
- [x] Implementar shaders SPIR-V de FWHT + GEMV/MoE `Clifford3` en `crates/versorc-tiering/shaders/` + integración en `versorc-tiering` y `versorc-runtime` para desbloquear `Clifford3` en Vulkan GPU.

---

## 3. Criterios de aceptación ("100% Operativo") — 7 Gates

El saneamiento concluye únicamente cuando pasen **todos** estos gates tras la última edición:

1. **Higiene Git y portabilidad:** `git status` limpio y CI reproducible en checkout fresco (`versorc-math` `v0.1.2` resuelta vía registry, tag Git o checkout dual explícito en CI sin ruta local huérfana).
2. **Cero warnings, formato y clippy en ambas matrices:** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` y `RUSTFLAGS="-D warnings" cargo check --workspace --all-targets` verdes tanto sin features (`default = []`, sin `experimental_sparsity`) como con `--features moe`, junto con `cargo test --manifest-path ../00_versorc-math/Cargo.toml --release` y validación `spirv-val`.
3. **Empaquetado íntegro:** `./scripts/publish_crates.sh check` verde cubriendo los crates productivos y publicables del workspace.
4. **Contrato C-ABI/FFI/Python:** `cc -fsyntax-only -x c tools/versorc_client.h` verde, `cdylib` de `versorc-bridge-ffi` cargable por FFI y test de humo de `versorc-py`.
5. **Suite determinista sin autoengaño:** `cargo test --workspace --release` verde con `0` `SKIP` silenciosos (pruebas con pesos físicos marcadas con `#[ignore]` explícito).
6. **Validación por eje en hardware real:** `versorc-moe discover`, `compile` $\to$ `inspect` $\to$ `bench`/`serve` verdes en Denso v4, MoE Path A GPU, MoE Path B Out-of-core, P2P `versorc-moe-worker` (`libdis`) y `Clifford3`.
7. **Distribución y servicio:** `packaging/PKGBUILD` y [`services/versorc.service`](../services/versorc.service) consistentes con los binarios y features finales.
