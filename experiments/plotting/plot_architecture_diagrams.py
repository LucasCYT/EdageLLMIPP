"""Render publication-grade English IEEE JBHI vector diagrams for Fig. 1 and Fig. 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from experiments.plotting.ieee_style import (
    DOUBLE_COL_IN,
    apply_ieee_jbhi_style,
    save_ieee_figure,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fc: str = "#F4F8FC",
    ec: str = "#1B365D",
    lw: float = 1.1,
    title_color: str = "#1B365D",
    title_size: float = 7.3,
    body_size: float = 6.1,
) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(rect)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.76,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.35,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#222222",
            linespacing=1.28,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    *,
    color: str = "#334E68",
    ls: str = "-",
    lx_off: float = 0.0,
    ly_off: float = 0.025,
    bi: bool = False,
) -> None:
    style = "<|-|>" if bi else "-|>"
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": style, "color": color, "lw": 1.1, "linestyle": ls},
    )
    if label:
        ax.text(
            (x1 + x2) / 2 + lx_off,
            (y1 + y2) / 2 + ly_off,
            label,
            ha="center",
            va="center",
            fontsize=5.8,
            color=color,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        )


def plot_figure1_system_architecture(output_stem: Path) -> tuple[Path, Path]:
    """Render IEEE JBHI double-column Figure 1 (System Architecture) in vector PDF + 300 DPI PNG."""
    apply_ieee_jbhi_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 3.65))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Off-host Hardware Root of Trust container
    hw_bg = mpatches.FancyBboxPatch(
        (0.012, 0.04),
        0.245,
        0.92,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#FFF8EC",
        edgecolor="#D55E00",
        linewidth=1.25,
    )
    ax.add_patch(hw_bg)
    ax.text(
        0.135,
        0.925,
        "Off-Host Hardware RoT (USD 2–4)",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color="#9A3412",
    )

    _box(
        ax,
        0.027,
        0.46,
        0.215,
        0.41,
        "Ref.: DESFire EV3 (EAL5+)",
        "• ISO/IEC 14443-4 / 7816-4\n• Zero custom firmware\n• EV2 AES-128 FULL channel\n• Key 1: 32B Unlock Secret\n• Key 2: Irreversible Debit\n• Hardware TMC + 8B TMV",
        fc="#FFFDF7",
        ec="#B45309",
        title_color="#9A3412",
        title_size=7.0,
        body_size=5.8,
    )

    _box(
        ax,
        0.027,
        0.08,
        0.215,
        0.31,
        "Vendor-Neutral Interface",
        "HardwareAnchor 3-Primitive\nContract — Drop-in Support:\n• GlobalPlatform Java Card 3.1\n• ISO/IEC 11889 TPM 2.0 NV\n• OPTIGA Trust M / SE050",
        fc="#FEF3C7",
        ec="#D55E00",
        lw=0.95,
        title_color="#9A3412",
        title_size=6.8,
        body_size=5.7,
    )

    # Untrusted TEE-less Clinical Edge Host container
    host_bg = mpatches.FancyBboxPatch(
        (0.305, 0.04),
        0.683,
        0.92,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#F8FAFC",
        edgecolor="#0072B2",
        linewidth=1.25,
    )
    ax.add_patch(host_bg)
    ax.text(
        0.646,
        0.925,
        "Untrusted TEE-less Edge Host (In-Scope: Theft, Cloning, VM Rollback, Replay, FT Recovery)",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color="#004C77",
    )

    # Middle column: FSM, Key Envelope, Fail-Closed Guard
    _box(
        ax,
        0.326,
        0.55,
        0.278,
        0.32,
        "Dual-Mode Anti-Rollback FSM",
        "• Strict Mode (N=1): Medical Imaging\n• Batch Mode (N=50): 7B Clinical LLM\n  Pre-Debit + SHA-256 Audit Chain\n• Enforces TMC == last_TMC + 1\n  & Hardware Balance Invariant",
        fc="#EFF6FF",
        ec="#0072B2",
        title_color="#004C77",
        title_size=7.0,
        body_size=5.8,
    )

    _box(
        ax,
        0.326,
        0.275,
        0.278,
        0.205,
        "AES-256-GCM Key Envelope",
        "Unwraps K_mask via HKDF(UnlockSecret)\nAAD binds model_id, algo & ratio\nImmediate memory zeroization",
        fc="#F0FDF4",
        ec="#009E73",
        title_color="#00664B",
        title_size=6.9,
        body_size=5.8,
    )

    _box(
        ax,
        0.326,
        0.075,
        0.278,
        0.135,
        "Fail-Closed Clinical Guard",
        "Absent / Wrong Key / Balance=0 / Rollback\n-> Abort Inference (No Silent Misdiagnosis)",
        fc="#FEF2F2",
        ec="#B91C1C",
        title_color="#991B1B",
        title_size=6.8,
        body_size=5.7,
    )

    # Right column: Crypto-Agile Masking + Dual-Track Model
    _box(
        ax,
        0.654,
        0.55,
        0.314,
        0.32,
        "Crypto-Agile Masking T(W, K)",
        "[Public Open-Core Baselines]\n• Bitwise XOR Stream (Bit-Exact L∞=0)\n• Sign-Flip + Row/Ch Perm (Bit-Exact)\n[Pluggable / Private Extensions]\n• LWE / Fused CUDA Kernels (Isolated)",
        fc="#F5F3FF",
        ec="#6D28D9",
        title_color="#4C1D95",
        title_size=7.0,
        body_size=5.8,
    )

    _box(
        ax,
        0.654,
        0.075,
        0.314,
        0.405,
        "Selective Critical-Layer Model (L4)",
        "95%–99% Plaintext Backbone (Zero Overhead)\n• Track 1: ResNet-50 / ViT-Base\n• Track 2: Qwen2.5-7B-Instruct + Med LoRA\n──────────────────────\n1%–5% Sensitivity Cross-Layer Masked\n• Shallow/Mid/Deep + LoRA / Projections\n• In-Place Unmask -> Forward -> Re-Mask",
        fc="#ECFDF5",
        ec="#009E73",
        title_color="#00664B",
        title_size=6.9,
        body_size=5.6,
    )

    # Connectors
    _arrow(ax, 0.244, 0.69, 0.324, 0.69, "PC/SC NFC\nEV2 FULL", color="#B45309", ly_off=0.056, bi=True)
    _arrow(ax, 0.465, 0.546, 0.465, 0.484, "Unwrap K_mask", color="#00664B", lx_off=0.068, ly_off=0.0)
    _arrow(ax, 0.465, 0.271, 0.465, 0.214, "Auth/TMC Fault", color="#991B1B", lx_off=0.068, ly_off=0.0)
    _arrow(ax, 0.606, 0.70, 0.652, 0.70, "Ephemeral\nK_mask", color="#4C1D95", ly_off=0.054)
    _arrow(ax, 0.811, 0.546, 0.811, 0.484, "Bit-Exact Unmask/Re-Mask", color="#00664B", lx_off=0.072, ly_off=0.0)

    return save_ieee_figure(fig, output_stem)


def plot_figure2_dual_mode_protocol(output_stem: Path) -> tuple[Path, Path]:
    """Render IEEE JBHI double-column Figure 2 (Dual-Mode Protocol Sequence) in vector PDF + 300 DPI PNG."""
    apply_ieee_jbhi_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 4.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    actors = [
        (0.10, "Clinical Edge\nApplication", "#E0F2FE", "#0072B2"),
        (0.30, "Dual-Mode FSM\n(Host)", "#EFF6FF", "#1D4ED8"),
        (0.50, "Key Envelope\n(AES-GCM)", "#F0FDF4", "#009E73"),
        (0.70, "Off-Host SE\n(DESFire EV3)", "#FFF7ED", "#D55E00"),
        (0.90, "Sealed Model\n(1%–5% W')", "#F5F3FF", "#6D28D9"),
    ]

    top_y = 0.885
    bot_y = 0.035
    for x, lbl, fc, ec in actors:
        rect = mpatches.FancyBboxPatch(
            (x - 0.078, top_y),
            0.156,
            0.082,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.1,
        )
        ax.add_patch(rect)
        ax.text(x, top_y + 0.041, lbl, ha="center", va="center", fontsize=6.7, fontweight="bold", color=ec)
        ax.plot([x, x], [top_y, bot_y], color="#94A3B8", linestyle="--", linewidth=0.85, zorder=0)

    def step(y: float, x1: float, x2: float, text: str, color: str = "#1E293B", ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x2, y),
            xytext=(x1, y),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.05, "linestyle": ls},
        )
        ax.text(
            (x1 + x2) / 2,
            y + 0.015,
            text,
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=color,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        )

    step(0.825, 0.10, 0.30, "1. Inference Request (nonce)", "#0072B2")
    step(0.765, 0.30, 0.70, "2. Select AID + EV2 AES-128 Mutual Auth (Key 1 / Key 2)", "#D55E00")
    step(0.705, 0.70, 0.30, "3. EV2 FULL Secure Messaging Established (TI, KSesENC, KSesMAC)", "#D55E00", "--")
    step(0.645, 0.30, 0.70, "4. ReadSecret(File 0) + Irreversible Debit(N) + CommitTransaction(0x01)", "#D55E00")

    fail_box = mpatches.FancyBboxPatch(
        (0.035, 0.530),
        0.73,
        0.078,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor="#FEF2F2",
        edgecolor="#DC2626",
        linewidth=0.95,
        linestyle="--",
    )
    ax.add_patch(fail_box)
    ax.text(
        0.40,
        0.569,
        "[Fail-Closed Clinical Guard] On Card Absent / Wrong Key / Balance = 0 / Discontinuous TMC Jump (VM Rollback):\n"
        "Zeroize volatile buffers and abort inference immediately with clinical fault code (10/10 live rollback attacks blocked).",
        ha="center",
        va="center",
        fontsize=5.9,
        color="#991B1B",
        linespacing=1.30,
    )

    step(0.468, 0.70, 0.30, "5. Return UnlockSecret + Monotonic TMC (4B) + Hardware TMV (8B) + Balance", "#00664B", "--")
    step(0.408, 0.30, 0.50, "6. Verify TMC/Balance -> HKDF Unwrap", "#00664B")
    step(0.348, 0.50, 0.30, "7. Ephemeral K_mask (Zeroize UnlockSecret)", "#00664B", "--")

    loop_box = mpatches.FancyBboxPatch(
        (0.045, 0.055),
        0.91,
        0.252,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor="#F8FAFC",
        edgecolor="#6D28D9",
        linewidth=1.0,
    )
    ax.add_patch(loop_box)
    ax.text(
        0.062,
        0.285,
        "Loop k = 1 .. N  (Track 1 Imaging: Strict N = 1; Track 2 7B LLM: Batch N = 50 -> 5.64 ms/req amortized EV3 cost)",
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="#4C1D95",
    )

    step(0.228, 0.30, 0.90, "8. Advance Audit Chain h_k = SHA256(h_{k-1} || k || nonce) -> In-Place Unmask 1%–5% W' -> W", "#4C1D95")
    step(0.162, 0.90, 0.10, "9. Bit-Exact Clinical Prediction / Tokens + Non-Repudiable AuditSubToken(TMC, TMV, h_k)", "#0072B2", "--")
    step(0.096, 0.30, 0.90, "10. Immediate In-Place Re-Mask W -> W' & Zeroize Ephemeral K_mask (Purge Batch Cache at k = N)", "#334155")

    return save_ieee_figure(fig, output_stem)


def main() -> None:
    figs = REPO_ROOT / "results" / "figures"
    p1 = plot_figure1_system_architecture(figs / "fig1_system_architecture")
    p2 = plot_figure2_dual_mode_protocol(figs / "fig2_dual_mode_protocol")
    print("[M6] Generated English IEEE JBHI Fig. 1 & Fig. 2:", p1, p2)


if __name__ == "__main__":
    main()
