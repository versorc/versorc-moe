# VersorC MoE — Roadmap Updates & Engineering Changelog

This section maintains a chronological, auditable, empirical engineering log of milestones delivered across `versorc-moe` (and its integration with `00_versorc-math` and `03_versorc-libdis`), recording:

- Exact code and SPIR-V shader modifications (paths and symbols).
- Architecture decisions aligned with universal model generalization and physical silicon verification.
- Reproducible test and benchmark measurements on target hardware (`RTX 4050 Laptop GPU`, `AMD Radeon 680M`, `x86_64 AVX2`) before and after each optimization.

## Updates Index

| # | Phase / Milestone | Document | Status |
| :--- | :--- | :--- | :--- |
| 01 | Phase 1: CLI hygiene, `-d auto` device telemetry fix & Audit 20 strictness | [`01_phase1_hygiene_cli_and_audit_fixes.md`](01_phase1_hygiene_cli_and_audit_fixes.md) | **Completed and verified** |
| 02 | Phase 2: Batched Prefill in Vulkan 1.3 (`VramFullModelPipeline`) | [`02_phase2_vulkan_batched_prefill.md`](02_phase2_vulkan_batched_prefill.md) | **Completed and verified** |
| 02b | 4-Way Forensic Coherence Audit (GGUF vs VRC6 vs GPU Seq/Batched) & 3 root-cause fixes | [`02b_forensic_coherence_audit_and_fixes.md`](02b_forensic_coherence_audit_and_fixes.md) | **Completed and verified** |
| 03 | Hermes `systemd --user` service, `Clifford3` (`versorc-math` vs GPU) analysis & release guide | [`03_hermes_systemd_service_and_clifford3_gpu_analysis.md`](03_hermes_systemd_service_and_clifford3_gpu_analysis.md) | **Completed and verified** |
| 04 | Phase 4: Algebraic `Clifford3` GPU acceleration (`59.3 -> 102.4 tok/s`, surpasses `Asym64`) & Hermes E2E audit | [`04_phase4_clifford3_algebraic_gpu_acceleration_and_hermes_audit.md`](04_phase4_clifford3_algebraic_gpu_acceleration_and_hermes_audit.md) | **Completed and verified** |
| 05 | Phase 5: Hybrid MoE (VRAM + CPU AVX2) + `versorc-libdis` distributed sharding | *Upcoming* | Planned |
