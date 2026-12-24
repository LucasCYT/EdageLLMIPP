"""M6 verification suite: IEEE JBHI vector figures, LaTeX/MD tables, and zero-drift regeneration."""

from __future__ import annotations

from pathlib import Path

from experiments.plotting.build_paper_assets import build_all_paper_assets

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "results" / "figures"
PAPER_ASSETS_DIR = REPO_ROOT / "paper_assets"
TRACE_CSV = REPO_ROOT / "hardware_bench" / "traces" / "ev3_1000tx_raw.csv"
TRACK1_CSV = REPO_ROOT / "results" / "raw" / "track1_medimg_benchmark.csv"
TRACK2_CSV = REPO_ROOT / "results" / "raw" / "track2_llm_lora_benchmark.csv"


def test_ieee_jbhi_vector_and_raster_figures_exist() -> None:
    expected_stems = (
        "fig3_hardware_latency_batch_tradeoff",
        "fig4_dual_track_perf_and_collapse",
        "fig5_recovery_attack_curves",
    )
    for stem in expected_stems:
        pdf_path = FIGURES_DIR / f"{stem}.pdf"
        png_path = FIGURES_DIR / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000, f"Missing/empty {pdf_path}"
        assert png_path.is_file() and png_path.stat().st_size > 50_000, f"Missing/empty {png_path}"
        assert pdf_path.read_bytes()[:5] == b"%PDF-"
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_latex_tables_and_mermaid_diagrams_clean() -> None:
    for mmd in ("fig1_system_architecture.mmd", "fig2_dual_mode_protocol.mmd"):
        p = PAPER_ASSETS_DIR / mmd
        assert p.is_file() and p.stat().st_size > 200

    for tex in (
        "table1_threat_model_matrix.tex",
        "table2_dual_track_results.tex",
        "table2b_batch_sweep.tex",
        "table3_related_work_hardware.tex",
    ):
        p = PAPER_ASSETS_DIR / tex
        text = p.read_text(encoding="utf-8")
        assert "\\begin{table" in text
        assert "\\toprule" in text
        assert "\\bottomrule" in text
        assert "NaN" not in text
        assert "TBD" not in text

    md_text = (PAPER_ASSETS_DIR / "table2_dual_track_results.md").read_text(encoding="utf-8")
    assert "Brain Tumor MRI" in md_text
    assert "MedQA (USMLE)" in md_text
    assert "PubMedQA" in md_text
    assert "NaN" not in md_text


def test_m6_pipeline_regenerates_deterministically(tmp_path: Path) -> None:
    out_figs = tmp_path / "figs"
    out_tabs = tmp_path / "tabs"
    generated = build_all_paper_assets(
        trace_csv=TRACE_CSV,
        track1_csv=TRACK1_CSV,
        track2_csv=TRACK2_CSV,
        figures_dir=out_figs,
        tables_dir=out_tabs,
    )
    assert set(generated.keys()) == {"figure3", "figure4", "figure5", "table2"}
    assert (out_tabs / "table2_dual_track_results.tex").read_text(encoding="utf-8") == (
        PAPER_ASSETS_DIR / "table2_dual_track_results.tex"
    ).read_text(encoding="utf-8")
    assert (out_tabs / "table2b_batch_sweep.tex").read_text(encoding="utf-8") == (
        PAPER_ASSETS_DIR / "table2b_batch_sweep.tex"
    ).read_text(encoding="utf-8")
