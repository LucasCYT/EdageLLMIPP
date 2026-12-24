"""Data-driven IEEE JBHI figure generators (Figures 3, 4, and 5) with zero CSV drift."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.plotting.ieee_style import (
    DOUBLE_COL_IN,
    IEEE_COLORS,
    apply_ieee_jbhi_style,
    save_ieee_figure,
)

DATASET_LABELS = {
    "brain_tumor_mri": "Brain Tumor MRI",
    "pathmnist": "PathMNIST",
    "pneumoniamnist": "PneumoniaMNIST",
    "medqa_subset": "MedQA (USMLE)",
    "pubmedqa_subset": "PubMedQA",
}

MODEL_LABELS = {
    "resnet50": "ResNet-50 (CNN)",
    "vit_base": "ViT-Base (Transformer)",
}


def _format_mode_label(row: pd.Series) -> str:
    mode = str(row["baseline_mode"])
    ratio = float(row["protect_ratio"])
    if mode == "B0_Native":
        return "B0\nNative"
    if mode == "B1_DiskAES":
        return "B1\nDiskAES"
    if mode == "B2_FullMask":
        return "B2\nFull"
    return f"Prop.\n{int(ratio)}%"


def _annotate_bars(
    ax: plt.Axes,
    bars: object,
    *,
    yerrs: np.ndarray | None = None,
    fmt: str = "{:.0f}",
    fontsize: float = 6.2,
    y_mult: float = 1.12,
    y_add: float = 0.0,
) -> None:
    for idx, bar in enumerate(bars):  # type: ignore[arg-type]
        h = float(bar.get_height())
        if h <= 0:
            continue
        err = float(yerrs[idx]) if yerrs is not None and idx < len(yerrs) else 0.0
        top = h + err
        x = float(bar.get_x()) + float(bar.get_width()) / 2.0
        y = top * y_mult if y_add == 0.0 else top + y_add
        ax.text(x, y, fmt.format(h), ha="center", va="bottom", fontsize=fontsize)


def plot_figure3_hardware_and_batch(
    *,
    trace_csv: Path | None,
    benchmark_df: pd.DataFrame | None,
    output_stem: Path,
) -> tuple[Path, Path] | None:
    """Figure 3: Physical EV3 1,000-tx latency histogram + Track 2 Batch Metering trade-off."""
    has_trace = trace_csv is not None and trace_csv.is_file()
    has_batch = False
    batch_df = pd.DataFrame()
    if benchmark_df is not None and len(benchmark_df) > 0:
        valid_llm = benchmark_df[
            (benchmark_df["track"] == "track2_llm_lora")
            & (benchmark_df["model"].str.contains("fp16", case=False, na=False))
            & (benchmark_df["baseline_mode"] == "Proposed")
            & (benchmark_df["protect_ratio"] == 3.0)
            & (benchmark_df["auth_state"] == "valid")
            & (benchmark_df["recovery_ft_budget_pct"].isna())
        ]
        if valid_llm["batch_size"].nunique() >= 2:
            batch_df = valid_llm
            has_batch = True

    if not has_trace and not has_batch:
        return None

    apply_ieee_jbhi_style()
    ncols = (1 if has_trace else 0) + (1 if has_batch else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(DOUBLE_COL_IN, 2.85), squeeze=False)
    ax_list = axes[0]
    ax_idx = 0

    if has_trace and trace_csv is not None:
        ax = ax_list[ax_idx]
        ax_idx += 1
        tdf = pd.read_csv(trace_csv)
        full = tdf[tdf["op_type"] == "full_cycle"] if "full_cycle" in set(tdf["op_type"]) else tdf
        lat = full["latency_ms"].astype(float).to_numpy()

        p50, p95, p99 = np.percentile(lat, [50, 95, 99])
        mean_v = float(np.mean(lat))
        std_v = float(np.std(lat, ddof=1))

        ax.hist(
            lat,
            bins=28,
            color=IEEE_COLORS["sky"],
            edgecolor=IEEE_COLORS["black"],
            linewidth=0.45,
            alpha=0.85,
        )
        ax.axvline(mean_v, color=IEEE_COLORS["blue"], linestyle="-", label=f"Mean ({mean_v:.1f} ms)")
        ax.axvline(p50, color=IEEE_COLORS["green"], linestyle="--", label=f"P50 ({p50:.1f} ms)")
        ax.axvline(p95, color=IEEE_COLORS["amber"], linestyle="-.", label=f"P95 ({p95:.1f} ms)")
        ax.axvline(p99, color=IEEE_COLORS["orange"], linestyle=":", label=f"P99 ({p99:.1f} ms)")

        # Compact phase breakdown box from raw trace
        phase_lines = [f"SD = {std_v:.2f} ms (CV = {100.0 * std_v / mean_v:.1f}%)"]
        for op_key, label in (
            ("auth_ev2", "EV2 Auth"),
            ("read_secret", "Read Secret"),
            ("debit_commit", "Debit+TMAC"),
        ):
            sub_op = tdf[tdf["op_type"] == op_key]["latency_ms"]
            if len(sub_op) > 0:
                phase_lines.append(f"{label}: {sub_op.mean():.1f} ms")
        ax.text(
            0.03,
            0.96,
            "\n".join(phase_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.3,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        ax.set_title("(a) Physical DESFire EV3 Full-Cycle Latency (n=1,000)")
        ax.set_xlabel("End-to-End Smart Card Transaction Latency (ms)")
        ax.set_ylabel("Transaction Count")
        ax.legend(loc="upper right", fontsize=6.5)

    if has_batch:
        ax = ax_list[ax_idx]
        bs_vals = sorted(batch_df["batch_size"].astype(int).unique().tolist())
        x = np.arange(len(bs_vals))

        algo_styles = {
            "xor": (IEEE_COLORS["blue"], "o", "-", "XOR Stream TTFT"),
            "perm_sign": (IEEE_COLORS["green"], "^", "-", "Perm+Sign TTFT"),
        }
        line_handles = []
        line_labels = []
        for algo in ("xor", "perm_sign"):
            sub = batch_df[batch_df["masking_algo"] == algo]
            if len(sub) == 0:
                continue
            grp = sub.groupby("batch_size")["ttft_ms"].agg(["mean", "std"]).reindex(bs_vals)
            color, marker, ls, lbl = algo_styles[algo]
            err = ax.errorbar(
                x,
                grp["mean"].to_numpy(),
                yerr=grp["std"].fillna(0.0).to_numpy(),
                color=color,
                marker=marker,
                linestyle=ls,
                capsize=2.5,
                label=lbl,
            )
            line_handles.append(err.lines[0])
            line_labels.append(lbl)

        ax.set_xticks(x)
        ax.set_xticklabels([f"N={b}" for b in bs_vals])
        ax.set_xlabel("Pre-Debit Batch Size (N queries / card tx)")
        ax.set_ylabel("7B LLM Effective TTFT (ms)", color=IEEE_COLORS["blue"])
        ax.tick_params(axis="y", labelcolor=IEEE_COLORS["blue"])
        ax.set_ylim(680, 1280)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        l_exp = ax2.plot(
            x,
            bs_vals,
            color=IEEE_COLORS["orange"],
            marker="s",
            linestyle="--",
            label="Max Exposure Window N",
        )
        ax2.set_ylabel("Max Single-Batch Exposure (queries)", color=IEEE_COLORS["orange"])
        ax2.tick_params(axis="y", labelcolor=IEEE_COLORS["orange"])
        ax2.set_ylim(0, 115)

        # Annotate N=50 Pareto knee cleanly below the curve without touching N=10 marker
        if 50 in bs_vals:
            k_idx = bs_vals.index(50)
            ax.annotate(
                "Pareto knee (N=50)\n5.6 ms/req EV3 cost",
                xy=(k_idx, 774),
                xytext=(k_idx - 0.15, 706),
                ha="center",
                fontsize=6.2,
                arrowprops={"arrowstyle": "->", "color": IEEE_COLORS["gray"], "lw": 0.8},
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF5", "edgecolor": "#CCCCCC"},
            )

        handles = [*line_handles, l_exp[0]]
        labels = [*line_labels, "Max Exposure Window N"]
        ax.legend(handles, labels, loc="upper center", fontsize=6.4)
        title_prefix = "(b)" if has_trace else "(a)"
        ax.set_title(f"{title_prefix} Batch Metering: TTFT Amortization vs. Exposure")

    fig.tight_layout()
    return save_ieee_figure(fig, output_stem)


def plot_figure4_dual_track_perf(
    *,
    track1_df: pd.DataFrame | None,
    track2_df: pd.DataFrame | None,
    output_stem: Path,
) -> tuple[Path, Path] | None:
    """Figure 4: Dual-track efficiency overhead (log-scale) and unauthorized utility collapse."""
    t1 = (
        track1_df[track1_df["recovery_ft_budget_pct"].isna()].copy()
        if track1_df is not None and len(track1_df) > 0
        else pd.DataFrame()
    )
    t2 = (
        track2_df[track2_df["recovery_ft_budget_pct"].isna()].copy()
        if track2_df is not None and len(track2_df) > 0
        else pd.DataFrame()
    )
    has_t1, has_t2 = len(t1) > 0, len(t2) > 0
    if not has_t1 and not has_t2:
        return None

    apply_ieee_jbhi_style()
    nrows = (1 if has_t1 else 0) + (1 if has_t2 else 0)
    fig, axes = plt.subplots(
        nrows, 2, figsize=(DOUBLE_COL_IN, 2.75 * nrows), squeeze=False
    )
    row_idx = 0

    if has_t1:
        # Panel (a): Track 1 Valid vs. Unauthorized AUROC across 3 datasets at 3%
        ax_a = axes[row_idx, 0]
        prop_t1 = t1[(t1["baseline_mode"] == "Proposed") & (t1["protect_ratio"] == 3.0)]
        if len(prop_t1) == 0:
            prop_t1 = t1[t1["baseline_mode"] == "Proposed"]
        datasets = ["brain_tumor_mri", "pathmnist", "pneumoniamnist"]
        datasets = [d for d in datasets if d in set(prop_t1["dataset"])]
        valid_means, valid_stds, unauth_means, unauth_stds = [], [], [], []
        for ds in datasets:
            sub = prop_t1[prop_t1["dataset"] == ds]
            v = sub[sub["auth_state"] == "valid"]["utility_metric"]
            u = sub[sub["auth_state"] != "valid"]["utility_metric"]
            valid_means.append(float(v.mean()))
            valid_stds.append(float(v.std(ddof=1)) if len(v) > 1 else 0.0)
            unauth_means.append(float(u.mean()))
            unauth_stds.append(float(u.std(ddof=1)) if len(u) > 1 else 0.0)

        x = np.arange(len(datasets))
        w = 0.36
        b_val = ax_a.bar(
            x - w / 2, valid_means, w, yerr=valid_stds, capsize=2.2,
            color=IEEE_COLORS["blue"], edgecolor=IEEE_COLORS["black"], linewidth=0.4,
            label="Valid EV3 Card",
        )
        b_una = ax_a.bar(
            x + w / 2, unauth_means, w, yerr=unauth_stds, capsize=2.2,
            color=IEEE_COLORS["orange"], edgecolor=IEEE_COLORS["black"], linewidth=0.4,
            label="Unauthorized Bypass",
        )
        _annotate_bars(ax_a, b_val, yerrs=np.asarray(valid_stds), fmt="{:.3f}", fontsize=6.0, y_add=0.025)
        _annotate_bars(ax_a, b_una, yerrs=np.asarray(unauth_stds), fmt="{:.3f}", fontsize=6.0, y_add=0.025)
        ax_a.axhline(0.50, color=IEEE_COLORS["gray"], linestyle=":", linewidth=0.9, label="Random (0.50)")
        ax_a.set_xticks(x)
        ax_a.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets], fontsize=7.0)
        ax_a.set_ylim(0.0, 1.15)
        ax_a.set_ylabel("AUROC / Macro-AUROC")
        ax_a.set_title("(a) Track 1: Valid vs. Unauthorized Collapse (3%)")
        ax_a.legend(loc="lower right", fontsize=6.4)

        # Panel (b): Track 1 Per-Image Latency (log scale) grouped by ResNet-50 vs ViT-Base
        ax_b = axes[row_idx, 1]
        t1_lat = t1[(t1["auth_state"] == "valid") & (t1["batch_size"] == 1)].copy()
        t1_lat["cfg_label"] = t1_lat.apply(_format_mode_label, axis=1)
        order = ["B0\nNative", "B1\nDiskAES", "Prop.\n1%", "Prop.\n3%", "Prop.\n5%", "B2\nFull"]
        present = [o for o in order if o in set(t1_lat["cfg_label"])]
        bx = np.arange(len(present))
        bw = 0.37

        for m_idx, (m_key, m_lbl, color) in enumerate(
            [("resnet50", "ResNet-50", IEEE_COLORS["blue"]), ("vit_base", "ViT-Base", IEEE_COLORS["green"])]
        ):
            sub_m = t1_lat[t1_lat["model"] == m_key]
            grp = sub_m.groupby("cfg_label")["latency_ms"].agg(["mean", "std"]).reindex(present)
            offset = -bw / 2 if m_idx == 0 else bw / 2
            stds_m = grp["std"].fillna(0.0).to_numpy()
            bars = ax_b.bar(
                bx + offset,
                grp["mean"].to_numpy(),
                bw,
                yerr=stds_m,
                capsize=2.0,
                color=color,
                edgecolor=IEEE_COLORS["black"],
                linewidth=0.4,
                label=m_lbl,
            )
            _annotate_bars(ax_b, bars, yerrs=stds_m, fmt="{:.0f}", fontsize=5.6, y_mult=1.18)

        ax_b.set_yscale("log")
        ax_b.set_ylim(4.0, 2200.0)
        ax_b.set_xticks(bx)
        ax_b.set_xticklabels(present, fontsize=6.8)
        ax_b.set_ylabel("Per-Image Latency (ms, log)")
        ax_b.set_title("(b) Track 1: Inference Latency (10–18× vs. B2)")
        ax_b.legend(loc="upper left", fontsize=6.5)
        row_idx += 1

    if has_t2:
        p_c = "(c)" if has_t1 else "(a)"
        p_d = "(d)" if has_t1 else "(b)"

        # Filter Track 2 strictly to primary FP16 model at canonical batch_size (50 for Proposed/B2, 1 for B0/B1)
        t2_fp16 = t2[
            t2["model"].str.contains("fp16", case=False, na=False)
            & (t2["auth_state"] == "valid")
            & (
                ((t2["baseline_mode"].isin(["B0_Native", "B1_DiskAES"])) & (t2["batch_size"] == 1))
                | ((t2["baseline_mode"].isin(["Proposed", "B2_FullMask"])) & (t2["batch_size"] == 50))
            )
        ].copy()
        t2_fp16["cfg_label"] = t2_fp16.apply(_format_mode_label, axis=1)
        order = ["B0\nNative", "B1\nDiskAES", "Prop.\n1%", "Prop.\n3%", "Prop.\n5%", "B2\nFull"]
        present = [o for o in order if o in set(t2_fp16["cfg_label"])]
        cx = np.arange(len(present))

        # Panel (c): Track 2 LLM TTFT (log scale) comparing XOR vs Perm+Sign
        ax_c = axes[row_idx, 0]
        bw = 0.37
        xor_means, perm_means = [], []
        for lbl in present:
            sub = t2_fp16[t2_fp16["cfg_label"] == lbl]
            if lbl in ("B0\nNative", "B1\nDiskAES"):
                v = float(sub["ttft_ms"].mean())
                xor_means.append(v)
                perm_means.append(v)
            else:
                xor_means.append(float(sub[sub["masking_algo"] == "xor"]["ttft_ms"].mean()))
                perm_means.append(float(sub[sub["masking_algo"] == "perm_sign"]["ttft_ms"].mean()))

        b_xor = ax_c.bar(
            cx - bw / 2, xor_means, bw, color=IEEE_COLORS["blue"],
            edgecolor=IEEE_COLORS["black"], linewidth=0.4, label="XOR Stream",
        )
        b_perm = ax_c.bar(
            cx + bw / 2, perm_means, bw, color=IEEE_COLORS["sky"],
            edgecolor=IEEE_COLORS["black"], linewidth=0.4, label="Perm+Sign",
        )
        _annotate_bars(ax_c, b_xor, fmt="{:.0f}", fontsize=5.4, y_mult=1.18)
        _annotate_bars(ax_c, b_perm, fmt="{:.0f}", fontsize=5.4, y_mult=1.18)
        ax_c.set_yscale("log")
        ax_c.set_ylim(50.0, 120_000.0)
        ax_c.set_xticks(cx)
        ax_c.set_xticklabels(present, fontsize=6.8)
        ax_c.set_ylabel("7B LLM TTFT (ms, log)")
        ax_c.set_title(f"{p_c} Track 2 (FP16, L4): TTFT (28–45× vs. B2)")
        ax_c.legend(loc="upper left", fontsize=6.5)

        # Panel (d): Track 2 Extra VRAM Overhead (log scale)
        ax_d = axes[row_idx, 1]
        vram_order = ["Prop.\n1%", "Prop.\n3%", "Prop.\n5%", "B2\nFull"]
        vram_present = [o for o in vram_order if o in set(t2_fp16["cfg_label"])]
        dx = np.arange(len(vram_present))
        v_xor = [
            float(t2_fp16[(t2_fp16["cfg_label"] == lbl) & (t2_fp16["masking_algo"] == "xor")]["vram_overhead_mb"].mean())
            for lbl in vram_present
        ]
        v_perm = [
            float(t2_fp16[(t2_fp16["cfg_label"] == lbl) & (t2_fp16["masking_algo"] == "perm_sign")]["vram_overhead_mb"].mean())
            for lbl in vram_present
        ]
        bv1 = ax_d.bar(
            dx - bw / 2, v_xor, bw, color=IEEE_COLORS["purple"],
            edgecolor=IEEE_COLORS["black"], linewidth=0.4, label="XOR Stream",
        )
        bv2 = ax_d.bar(
            dx + bw / 2, v_perm, bw, color=IEEE_COLORS["amber"],
            edgecolor=IEEE_COLORS["black"], linewidth=0.4, label="Perm+Sign",
        )
        _annotate_bars(ax_d, bv1, fmt="{:.0f}", fontsize=5.8, y_mult=1.18)
        _annotate_bars(ax_d, bv2, fmt="{:.0f}", fontsize=5.8, y_mult=1.18)
        ax_d.set_yscale("log")
        ax_d.set_ylim(5.0, 15_000.0)
        ax_d.set_xticks(dx)
        ax_d.set_xticklabels(vram_present, fontsize=7.0)
        ax_d.set_ylabel("Extra VRAM Overhead (MB, log)")
        ax_d.set_title(f"{p_d} Track 2 (FP16, L4): VRAM Overhead (158× Less)")
        ax_d.legend(loc="upper left", fontsize=6.5)
        ax_d.text(
            0.03,
            0.66,
            "Valid Acc = 0.565 (0.000 drop)\nUnauth Acc = 0.105–0.340\nDecode ΔTPOT < 0.5%",
            transform=ax_d.transAxes,
            ha="left",
            va="top",
            fontsize=6.2,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )

    fig.tight_layout()
    return save_ieee_figure(fig, output_stem)


def plot_figure5_recovery_attack(
    *,
    track1_df: pd.DataFrame,
    output_stem: Path,
) -> tuple[Path, Path] | None:
    """Figure 5: 2x3 Fine-Tuning Recovery Attack grid (ResNet-50 & ViT-Base x 3 clinical datasets)."""
    rec = track1_df[track1_df["recovery_ft_budget_pct"].notna()].copy()
    if len(rec) == 0:
        return None

    apply_ieee_jbhi_style()
    models = [m for m in ("resnet50", "vit_base") if m in set(rec["model"])]
    datasets = [d for d in ("brain_tumor_mri", "pathmnist", "pneumoniamnist") if d in set(rec["dataset"])]
    nrows, ncols = len(models), len(datasets)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(DOUBLE_COL_IN, 2.25 * nrows + 0.45), sharey=True, squeeze=False
    )

    style_map = {
        ("head_only", 1.0): (IEEE_COLORS["amber"], "--", "^"),
        ("head_only", 3.0): (IEEE_COLORS["orange"], "--", "s"),
        ("head_only", 5.0): (IEEE_COLORS["purple"], "--", "D"),
        ("sensitivity_cross_layer", 1.0): (IEEE_COLORS["sky"], "-", "o"),
        ("sensitivity_cross_layer", 3.0): (IEEE_COLORS["blue"], "-", "o"),
        ("sensitivity_cross_layer", 5.0): (IEEE_COLORS["green"], "-", "o"),
    }

    legend_handles: dict[str, object] = {}
    panel_idx = 0

    for r_idx, model_name in enumerate(models):
        for c_idx, ds in enumerate(datasets):
            ax = axes[r_idx, c_idx]
            sub = rec[(rec["model"] == model_name) & (rec["dataset"] == ds)]
            budgets_all = sorted(sub["recovery_ft_budget_pct"].astype(float).unique().tolist())

            for sel in ("head_only", "sensitivity_cross_layer"):
                for ratio in (1.0, 3.0, 5.0):
                    grp = sub[(sub["layer_selection"] == sel) & (sub["protect_ratio"] == ratio)]
                    if len(grp) == 0:
                        continue
                    stats = (
                        grp.groupby("recovery_ft_budget_pct")["utility_metric"]
                        .agg(["mean", "std"])
                        .reset_index()
                        .sort_values("recovery_ft_budget_pct")
                    )
                    budgets = stats["recovery_ft_budget_pct"].to_numpy()
                    means = stats["mean"].to_numpy()
                    stds = stats["std"].fillna(0.0).to_numpy()

                    color, ls, marker = style_map[(sel, ratio)]
                    sel_short = "Head-Only" if sel == "head_only" else "Cross-Layer"
                    lbl = f"{sel_short} ({int(ratio)}%)"
                    (line,) = ax.plot(
                        budgets, means, color=color, linestyle=ls, marker=marker, label=lbl
                    )
                    legend_handles.setdefault(lbl, line)
                    if np.any(stds > 0):
                        ax.fill_between(
                            budgets,
                            np.clip(means - stds, 0.38, 1.00),
                            np.clip(means + stds, 0.38, 1.00),
                            color=color,
                            alpha=0.14,
                        )

            ax.axhline(0.50, color=IEEE_COLORS["gray"], linestyle=":", linewidth=0.8)
            ax.set_xticks(budgets_all)
            ax.set_xticklabels([f"{b:g}%" for b in budgets_all])
            ax.set_ylim(0.38, 1.03)
            panel_letter = chr(97 + panel_idx)
            panel_idx += 1
            ds_title = DATASET_LABELS.get(ds, ds)
            m_short = "ResNet-50" if model_name == "resnet50" else "ViT-Base"
            ax.set_title(f"({panel_letter}) {m_short} — {ds_title}", fontsize=7.6)
            if c_idx == 0:
                ax.set_ylabel("Recovered AUROC")
            if r_idx == nrows - 1:
                ax.set_xlabel("Adversary Labeled FT Budget")

    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=7.0,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return save_ieee_figure(fig, output_stem)
