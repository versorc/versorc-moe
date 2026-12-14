#!/usr/bin/env python3
"""
VersorC MoE Dynamics Analytics & Visualization Pipeline
======================================================
Ingests empirical JSON results from Audit 13 (MoE Dynamic Routing & Expert Permanence),
processes multi-dimensional metrics via NumPy, and generates publication-grade visualizations
using Matplotlib.

Designed for standalone execution and forward-compatible with future PyO3 bindings.
"""

import os
import sys
import json
import argparse
from typing import Dict, Any, Tuple, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless backend for terminal/server execution
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


class MoEDynamicsAnalytics:
    """Processes, analyzes, and visualizes MoE dynamic routing metrics."""

    def __init__(self, data: Dict[str, Any]):
        self.raw_data = data
        self._parse_and_vectorize()

    @classmethod
    def from_json_file(cls, path: str) -> "MoEDynamicsAnalytics":
        """Loads data from audit_13_moe_dynamics_results.json."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audit results file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data)

    def _parse_and_vectorize(self):
        """Converts raw JSON structures into NumPy ndarrays."""
        self.timestamp = self.raw_data.get("timestamp", "N/A")
        self.model_name = self.raw_data.get("model_name", "Unknown MoE")
        self.total_layers = self.raw_data.get("total_layers", 0)
        self.routed_layers = self.raw_data.get("routed_layers", 0)
        self.experts_per_layer = self.raw_data.get("experts_per_layer", 0)
        self.total_expert_pool = self.raw_data.get("total_expert_pool", 0)
        self.top_k = self.raw_data.get("top_k", 0)
        self.elapsed_total_secs = self.raw_data.get("elapsed_total_secs", 0.0)
        self.cumulative_unique_experts = self.raw_data.get("cumulative_unique_experts", 0)
        self.global_expert_coverage_pct = self.raw_data.get("global_expert_coverage_pct", 0.0)
        self.slru_pool_hit_rate_pct = self.raw_data.get("slru_pool_hit_rate_pct", 0.0)
        self.total_slru_hits = self.raw_data.get("total_slru_hits", 0)
        self.total_slru_fetches = self.raw_data.get("total_slru_fetches", 0)
        self.total_major_page_faults = self.raw_data.get("total_major_page_faults", 0)
        self.detected_bottlenecks = self.raw_data.get("detected_bottlenecks", [])

        # Domain names
        self.domain_names = self.raw_data.get("domain_names", [])
        self.n_domains = len(self.domain_names)

        # 2D NumPy Jaccard Overlap Matrix
        raw_jaccard = self.raw_data.get("jaccard_matrix", [])
        if raw_jaccard:
            self.jaccard_matrix = np.array(raw_jaccard, dtype=np.float64) * 100.0  # Percentage
        else:
            self.jaccard_matrix = np.zeros((self.n_domains, self.n_domains), dtype=np.float64)

        # Domain vector metrics
        summaries = self.raw_data.get("domain_summaries", [])
        self.unique_experts = np.array([d.get("unique_experts", 0) for d in summaries], dtype=np.int64)
        self.domain_coverage_pct = np.array([d.get("domain_coverage_pct", 0.0) for d in summaries], dtype=np.float64)
        self.avg_retention_pct = np.array([d.get("avg_retention_pct", 0.0) for d in summaries], dtype=np.float64)
        self.pool_hit_rate_pct = np.array([d.get("pool_hit_rate_pct", 0.0) for d in summaries], dtype=np.float64)
        self.avg_tok_per_sec = np.array([d.get("avg_tok_per_sec", 0.0) for d in summaries], dtype=np.float64)

    def print_statistical_summary(self):
        """Prints statistical metrics computed via NumPy."""
        print("=" * 80)
        print("  VERSORC MoE DYNAMICS — EMPIRICAL NUMPY ANALYSIS")
        print("=" * 80)
        print(f"  Target Checkpoint:        {self.model_name}")
        print(f"  Total Expert Pool:        {self.total_expert_pool} (L={self.total_layers}, Routed={self.routed_layers}, E={self.experts_per_layer}, top_k={self.top_k})")
        print(f"  Cumulative Unique Recruits: {self.cumulative_unique_experts} / {self.total_expert_pool} ({self.global_expert_coverage_pct:.2f}% coverage)")
        print(f"  SLRU Hot-Pool Residency:  {self.slru_pool_hit_rate_pct:.2f}% hit rate ({self.total_slru_hits} hits / {self.total_slru_fetches} cold fetches)")
        print(f"  Total Major Page Faults:  {self.total_major_page_faults:,}")

        if self.n_domains > 1:
            # Mask diagonal (100% self-similarity) to calculate cross-domain overlap
            mask = ~np.eye(self.n_domains, dtype=bool)
            cross_jaccard = self.jaccard_matrix[mask]
            print("\n  Cross-Domain Jaccard Overlap (NumPy):")
            print(f"    - Mean Overlap:         {np.mean(cross_jaccard):.2f}%")
            print(f"    - Median Overlap:       {np.median(cross_jaccard):.2f}%")
            print(f"    - Std Deviation:        {np.std(cross_jaccard):.2f}%")
            print(f"    - Min Overlap:          {np.min(cross_jaccard):.2f}%")
            print(f"    - Max Overlap:          {np.max(cross_jaccard):.2f}%")

            # Identify highest and lowest overlap domain pairs
            off_diag = np.copy(self.jaccard_matrix)
            np.fill_diagonal(off_diag, -1.0)
            max_idx = np.unravel_index(np.argmax(off_diag), off_diag.shape)
            np.fill_diagonal(off_diag, 999.0)
            min_idx = np.unravel_index(np.argmin(off_diag), off_diag.shape)

            print(f"    - Highest Overlap Pair: {self.domain_names[max_idx[0]]} <-> {self.domain_names[max_idx[1]]} ({self.jaccard_matrix[max_idx]:.2f}%)")
            print(f"    - Lowest Overlap Pair:  {self.domain_names[min_idx[0]]} <-> {self.domain_names[min_idx[1]]} ({self.jaccard_matrix[min_idx]:.2f}%)")

        print("\n  Expert Retention / Permanence (NumPy):")
        print(f"    - Mean Step Retention:  {np.mean(self.avg_retention_pct):.2f}%")
        print(f"    - Min Step Retention:   {np.min(self.avg_retention_pct):.2f}% ({self.domain_names[np.argmin(self.avg_retention_pct)]})")
        print(f"    - Max Step Retention:   {np.max(self.avg_retention_pct):.2f}% ({self.domain_names[np.argmax(self.avg_retention_pct)]})")
        print("=" * 80)

    def plot_jaccard_heatmap(self, output_path: str):
        """Generates a high-resolution heatmap of the pairwise domain Jaccard matrix."""
        fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

        # Truncate domain names for clean labeling
        short_labels = [name.replace("_", " ") for name in self.domain_names]

        # Dynamic color scaling based on minimum off-diagonal or overall value
        min_val = float(np.min(self.jaccard_matrix))
        vmin = max(0.0, np.floor(min_val / 10.0) * 10.0)
        im = ax.imshow(self.jaccard_matrix, cmap="magma", vmin=vmin, vmax=100.0)

        # Colorbar with percentage label
        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Pairwise Jaccard Overlap (%)", rotation=-90, va="bottom", fontsize=11, fontweight="bold")

        # Ticks and labels
        ax.set_xticks(np.arange(self.n_domains))
        ax.set_yticks(np.arange(self.n_domains))
        ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=9, fontweight="medium")
        ax.set_yticklabels(short_labels, fontsize=9, fontweight="medium")

        # Annotate cell values
        midpoint = vmin + (100.0 - vmin) * 0.45
        for i in range(self.n_domains):
            for j in range(self.n_domains):
                val = self.jaccard_matrix[i, j]
                color = "white" if val < midpoint else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=8, fontweight="bold")

        ax.set_title(
            f"MoE Cross-Domain Expert Overlap Matrix (Jaccard Index)\nModel: {self.model_name} (top_k={self.top_k}, Total Pool={self.total_expert_pool})",
            fontsize=12, fontweight="bold", pad=15
        )
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  [SAVED] Jaccard Heatmap -> {output_path}")

    def plot_domain_metrics(self, output_path: str):
        """Generates a grouped bar chart of Domain Coverage vs Step-to-Step Retention."""
        fig, ax1 = plt.subplots(figsize=(12, 6), dpi=300)

        x = np.arange(self.n_domains)
        width = 0.38
        clean_labels = [name.replace("_", " ") for name in self.domain_names]

        color1 = "#1f77b4"  # Blue for coverage
        color2 = "#2ca02c"  # Green for retention

        bars1 = ax1.bar(x - width / 2, self.domain_coverage_pct, width, label="Domain Coverage (%)", color=color1, alpha=0.85, edgecolor="black")
        bars2 = ax1.bar(x + width / 2, self.avg_retention_pct, width, label="Step Retention / Permanence (%)", color=color2, alpha=0.85, edgecolor="black")

        ax1.set_xlabel("Cognitive Domain", fontsize=11, fontweight="bold", labelpad=10)
        ax1.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
        ax1.set_title(f"MoE Domain Coverage vs. Step Retention (Permanence)\nModel: {self.model_name}", fontsize=12, fontweight="bold", pad=15)
        ax1.set_xticks(x)
        ax1.set_xticklabels(clean_labels, rotation=40, ha="right", fontsize=9)
        ax1.set_ylim(0, max(100.0, np.max(self.domain_coverage_pct) * 1.15))
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right", framealpha=0.9)

        # Annotate bars with values
        for bar in bars1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)
        for bar in bars2:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)

        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  [SAVED] Domain Metrics Bar Chart -> {output_path}")

    def plot_full_dashboard(self, output_path: str):
        """Generates a publication-grade 4-panel dashboard containing all key diagnostics."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
        clean_labels = [name.replace("_", " ") for name in self.domain_names]

        # ---------------- Panel 1: Jaccard Heatmap ----------------
        ax_heat = axes[0, 0]
        min_val = float(np.min(self.jaccard_matrix))
        vmin = max(0.0, np.floor(min_val / 10.0) * 10.0)
        im = ax_heat.imshow(self.jaccard_matrix, cmap="inferno", vmin=vmin, vmax=100.0)
        cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Jaccard Overlap (%)", rotation=-90, va="bottom", fontsize=9)
        ax_heat.set_xticks(np.arange(self.n_domains))
        ax_heat.set_yticks(np.arange(self.n_domains))
        ax_heat.set_xticklabels(clean_labels, rotation=45, ha="right", fontsize=7.5)
        ax_heat.set_yticklabels(clean_labels, fontsize=7.5)
        ax_heat.set_title("A. Cross-Domain Expert Activation Overlap", fontsize=11, fontweight="bold")

        # ---------------- Panel 2: Unique Experts Activated per Domain ----------------
        ax_exp = axes[0, 1]
        x = np.arange(self.n_domains)
        bars = ax_exp.bar(x, self.unique_experts, color="#4c72b0", edgecolor="black", alpha=0.85)
        ax_exp.axhline(self.total_expert_pool, color="red", linestyle="--", linewidth=1.5, label=f"Total Expert Pool ({self.total_expert_pool})")
        ax_exp.set_ylabel("Unique Experts Activated", fontsize=10, fontweight="bold")
        ax_exp.set_title("B. Cognitive Domain Expert Allocation Volume", fontsize=11, fontweight="bold")
        ax_exp.set_xticks(x)
        ax_exp.set_xticklabels(clean_labels, rotation=45, ha="right", fontsize=7.5)
        ax_exp.grid(axis="y", linestyle="--", alpha=0.5)
        ax_exp.legend(loc="upper right", fontsize=8.5)
        for b in bars:
            h = b.get_height()
            ax_exp.text(b.get_x() + b.get_width() / 2, h + 15, f"{int(h)}", ha="center", va="bottom", fontsize=7.5)

        # ---------------- Panel 3: Step-to-Step Retention / Permanence ----------------
        ax_ret = axes[1, 0]
        ax_ret.barh(clean_labels, self.avg_retention_pct, color="#55a868", edgecolor="black", alpha=0.85)
        ax_ret.set_xlabel("Mean Step-to-Step Expert Retention (%)", fontsize=10, fontweight="bold")
        ax_ret.set_title("C. Expert Permanence / Cache Dwell Retention", fontsize=11, fontweight="bold")
        ax_ret.set_xlim(0, 35)
        ax_ret.grid(axis="x", linestyle="--", alpha=0.5)
        for i, v in enumerate(self.avg_retention_pct):
            ax_ret.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold")

        # ---------------- Panel 4: System Telemetry & Strata Diagnostics ----------------
        ax_info = axes[1, 1]
        ax_info.axis("off")

        summary_text = (
            f"AUDIT 13: MoE DYNAMICS & BOTTLENECK AUDIT\n"
            f"─────────────────────────────────────────────────────────────\n"
            f"• Target Model:            {self.model_name}\n"
            f"• Topology:                L={self.total_layers} (Routed={self.routed_layers}), E={self.experts_per_layer}, top_k={self.top_k}\n"
            f"• Total Expert Pool:       {self.total_expert_pool} experts\n"
            f"• Unique Recruited:        {self.cumulative_unique_experts} / {self.total_expert_pool} ({self.global_expert_coverage_pct:.1f}% global coverage)\n"
            f"• Total Generation Time:   {self.elapsed_total_secs:.1f} s across {self.n_domains} cognitive domains\n\n"
            f"MEMORY STRATA & BOTTLENECK FINDINGS:\n"
            f"─────────────────────────────────────────────────────────────\n"
            f"• SLRU Hot-Pool Hit Rate:  {self.slru_pool_hit_rate_pct:.1f}% ({self.total_slru_hits} hits / {self.total_slru_fetches} cold fetches)\n"
            f"• Major Page Faults (I/O): {self.total_major_page_faults:,} faults (NVMe cold stalls)\n"
            f"• Cross-Domain Overlap:    Mean = {np.mean(self.jaccard_matrix[~np.eye(self.n_domains, dtype=bool)]):.1f}%\n\n"
            f"ARCHITECTURAL BOTTLENECK DIAGNOSIS:\n"
            f"─────────────────────────────────────────────────────────────\n"
        )
        for b in self.detected_bottlenecks:
            summary_text += f"[WARN] {b}\n"

        ax_info.text(
            0.02, 0.95, summary_text,
            transform=ax_info.transAxes,
            fontsize=9.5,
            family="monospace",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.9)
        )

        fig.suptitle(f"VersorC MoE Dynamic Routing & Hardware Strata Characterization\nCheckpoint: {self.model_name}", fontsize=14, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  [SAVED] Full Dashboard Multi-Panel -> {output_path}")


def plot_history_comparison(history_path: str, output_path: str):
    """Generates a cross-model and multi-run comparison chart from the cumulative history index."""
    if not os.path.exists(history_path):
        print(f"  [SKIP] History file not found: {history_path}")
        return

    with open(history_path, "r", encoding="utf-8") as f:
        runs = json.load(f)

    if not isinstance(runs, list) or len(runs) == 0:
        print("  [SKIP] History is empty.")
        return

    print(f"\n[HISTORY] Generating comparative chart across {len(runs)} historical audit runs...")

    run_labels = []
    coverages = []
    pool_hits = []
    unique_exp = []
    models = []

    for i, r in enumerate(runs):
        m_name = r.get("model_name", "MoE")
        short_m = m_name.replace(".gguf", "").replace("-abliterated", "")
        if "qwen3" in short_m.lower():
            short_m = "Qwen3-Next-46GB"
        elif "deepseek" in short_m.lower():
            short_m = "DeepSeek-16B"
        ts = r.get("timestamp", "")
        time_tag = ts[11:19] if len(ts) >= 19 else f"Run #{i+1}"
        run_labels.append(f"{short_m}\n({time_tag})")
        models.append(short_m)
        coverages.append(r.get("global_expert_coverage_pct", 0.0))
        pool_hits.append(r.get("slru_pool_hit_rate_pct", 0.0))
        unique_exp.append(r.get("cumulative_unique_experts", 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    x = np.arange(len(runs))
    width = 0.35

    # Left: Coverage & Pool Hit Rate
    ax1.bar(x - width/2, coverages, width, label="Global Expert Coverage (%)", color="#1f77b4", alpha=0.85, edgecolor="black")
    ax1.bar(x + width/2, pool_hits, width, label="Hot-Pool Hit Rate (%)", color="#2ca02c", alpha=0.85, edgecolor="black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(run_labels, fontsize=9)
    ax1.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Multi-Run & Multi-Model Coverage & Hit Rate", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5)

    for i in range(len(runs)):
        ax1.text(x[i] - width/2, coverages[i] + 1.5, f"{coverages[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax1.text(x[i] + width/2, pool_hits[i] + 1.5, f"{pool_hits[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")

    # Right: Unique Experts Recruited
    bars = ax2.bar(x, unique_exp, width=0.5, color="#ff7f0e", alpha=0.85, edgecolor="black")
    ax2.set_xticks(x)
    ax2.set_xticklabels(run_labels, fontsize=9)
    ax2.set_ylabel("Unique Experts Activated", fontsize=10, fontweight="bold")
    ax2.set_title("B. Unique Experts Recruited per Run", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 15, f"{int(h)}", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle("VersorC MoE Historical Benchmark & Model Comparison Index", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [SAVED] History Comparison Plot -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="VersorC MoE Dynamics Analytics & Visualization Pipeline")
    parser.add_argument(
        "--input", "-i",
        default="crates/versorc-audit/data/audit_13_moe_dynamics_results.json",
        help="Path to audit_13_moe_dynamics_results.json"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="crates/versorc-audit/data/plots",
        help="Directory to save generated charts"
    )
    args = parser.parse_args()

    # Resolve workspace paths if relative
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.abspath(os.path.join(script_dir, ".."))
    input_path = args.input if os.path.isabs(args.input) else os.path.join(workspace_root, args.input)
    output_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(workspace_root, args.output_dir)

    print(f"[INIT] Loading MoE Dynamics Audit data from: {input_path}")
    analytics = MoEDynamicsAnalytics.from_json_file(input_path)

    analytics.print_statistical_summary()

    heatmap_path = os.path.join(output_dir, "moe_dynamics_jaccard_heatmap.png")
    bar_path = os.path.join(output_dir, "moe_dynamics_domain_metrics.png")
    dashboard_path = os.path.join(output_dir, "moe_dynamics_dashboard.png")
    comparison_path = os.path.join(output_dir, "moe_dynamics_model_comparison.png")
    history_path = os.path.join(os.path.dirname(input_path), "audit_13_moe_dynamics_history.json")

    print("\n[PLOTTING] Generating Matplotlib figures...")
    analytics.plot_jaccard_heatmap(heatmap_path)
    analytics.plot_domain_metrics(bar_path)
    analytics.plot_full_dashboard(dashboard_path)
    plot_history_comparison(history_path, comparison_path)
    print(f"\n[DONE] All visualizations generated successfully in: {output_dir}\n")


if __name__ == "__main__":
    main()
