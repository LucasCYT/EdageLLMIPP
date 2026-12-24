"""IEEE JBHI publication typography, dimensions (3.5 in / 7.16 in), and colorblind-safe palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for CI, local macOS, and Colab

import matplotlib.pyplot as plt

SINGLE_COL_IN = 3.5
DOUBLE_COL_IN = 7.16
PUBLICATION_DPI = 300

# Okabe-Ito colorblind-safe academic palette
IEEE_COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "gray": "#595959",
    "black": "#1A1A1A",
}


def apply_ieee_jbhi_style() -> None:
    """Configure matplotlib rcParams to match IEEE JBHI double-column typesetting standards."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.45,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.2,
            "figure.dpi": PUBLICATION_DPI,
            "savefig.dpi": PUBLICATION_DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,  # TrueType embedding required by IEEE PDF eXpress
            "ps.fonttype": 42,
        }
    )


def save_ieee_figure(fig: plt.Figure, output_stem: Path) -> tuple[Path, Path]:
    """Save both vector PDF (submission) and 300 DPI PNG (inspection) without clipping."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=PUBLICATION_DPI)
    plt.close(fig)
    return pdf_path, png_path
