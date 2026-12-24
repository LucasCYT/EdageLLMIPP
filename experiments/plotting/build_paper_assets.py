"""One-click M6 builder: renders IEEE JBHI Figures 3-5 (PDF + 300 DPI PNG) and Table 2 from CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.plotting.generate_tables import generate_table2
from experiments.plotting.plot_figures import (
    plot_figure3_hardware_and_batch,
    plot_figure4_dual_track_perf,
    plot_figure5_recovery_attack,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_all_paper_assets(
    *,
    trace_csv: Path | None,
    track1_csv: Path | None,
    track2_csv: Path | None,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, list[str]]:
    """Incrementally render every figure and table whose raw CSV inputs are present."""
    t1_df = pd.read_csv(track1_csv) if track1_csv and track1_csv.is_file() else None
    t2_df = pd.read_csv(track2_csv) if track2_csv and track2_csv.is_file() else None

    combined_for_batch: pd.DataFrame | None = None
    avail = [df for df in (t1_df, t2_df) if df is not None and len(df) > 0]
    if avail:
        combined_for_batch = pd.concat(avail, ignore_index=True)

    generated: dict[str, list[str]] = {}

    fig3 = plot_figure3_hardware_and_batch(
        trace_csv=trace_csv,
        benchmark_df=combined_for_batch,
        output_stem=figures_dir / "fig3_hardware_latency_batch_tradeoff",
    )
    if fig3:
        generated["figure3"] = [str(p) for p in fig3]

    fig4 = plot_figure4_dual_track_perf(
        track1_df=t1_df,
        track2_df=t2_df,
        output_stem=figures_dir / "fig4_dual_track_perf_and_collapse",
    )
    if fig4:
        generated["figure4"] = [str(p) for p in fig4]

    if t1_df is not None:
        fig5 = plot_figure5_recovery_attack(
            track1_df=t1_df,
            output_stem=figures_dir / "fig5_recovery_attack_curves",
        )
        if fig5:
            generated["figure5"] = [str(p) for p in fig5]

    table2 = generate_table2(track1_df=t1_df, track2_df=t2_df, output_dir=tables_dir)
    if table2:
        generated["table2"] = [str(p) for p in table2]

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IEEE JBHI Figures 3-5 and Table 2 from CSVs.")
    parser.add_argument(
        "--trace-csv",
        type=Path,
        default=REPO_ROOT / "hardware_bench" / "traces" / "ev3_1000tx_raw.csv",
    )
    parser.add_argument(
        "--track1-csv",
        type=Path,
        default=REPO_ROOT / "results" / "raw" / "track1_medimg_benchmark.csv",
    )
    parser.add_argument(
        "--track2-csv",
        type=Path,
        default=REPO_ROOT / "results" / "raw" / "track2_llm_lora_benchmark.csv",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPO_ROOT / "results" / "figures",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPO_ROOT / "paper_assets",
    )
    args = parser.parse_args()

    out = build_all_paper_assets(
        trace_csv=args.trace_csv,
        track1_csv=args.track1_csv,
        track2_csv=args.track2_csv,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
    )
    if not out:
        print("[M6] No raw CSV inputs found yet. Run M2/M4/M5 first.")
        return
    for key, paths in out.items():
        print(f"[M6] Generated {key}: {', '.join(paths)}")


if __name__ == "__main__":
    main()
