"""Unified CLI runner for Track 2 (7B Clinical LLM + LoRA): L4 FP16/4-bit & A100 Baseline 2."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from core_framework import (
    BaselineMode,
    append_benchmark_records,
    load_experiment_config,
)
from experiments.track2_llm_lora.llm_evaluator import (
    evaluate_llm_b0_and_b1,
    evaluate_llm_protected_config,
)
from experiments.track2_llm_lora.llm_loader import load_clinical_llm
from experiments.track2_llm_lora.qa_loaders import load_track2_qa_items

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_completed_keys(csv_path: Path) -> set[tuple[str, ...]]:
    if not csv_path.is_file():
        return set()
    completed: set[tuple[str, ...]] = set()
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            completed.add(
                (
                    row["model"],
                    row["dataset"],
                    row["masking_algo"],
                    row["layer_selection"],
                    row["baseline_mode"],
                    row["protect_ratio"],
                    row["batch_size"],
                )
            )
    return completed


def _has_key(completed: set[tuple[str, ...]], *parts: Any) -> bool:
    return tuple(str(p) for p in parts) in completed


def run_track2_pipeline(
    *,
    config_path: Path,
    datasets_filter: list[str] | None = None,
    precision_override: str | None = None,
    output_csv: Path | None = None,
    only_b2_fullmask: bool = False,
    allow_b2_on_current_gpu: bool = False,
    smoke_test: bool = False,
    seed: int = 42,
    resume: bool = True,
) -> Path:
    """Execute Track 2 LLM benchmarks with automatic GPU-tier guardrails and resume safety."""
    cfg = load_experiment_config(config_path)
    out_path = output_csv or (
        REPO_ROOT / cfg.get("output_csv", "results/raw/track2_llm_lora_benchmark.csv")
    )

    model_cfg = cfg["models"]["smoke_model"] if smoke_test else cfg["models"]["primary"]
    model_name = model_cfg["name"]
    base_model_id = model_cfg["base_model_id"]
    lora_id = model_cfg.get("lora_adapter_id")
    lora_fallbacks = list(model_cfg.get("lora_fallback_ids", []))

    runtime = load_clinical_llm(
        base_model_id=base_model_id,
        lora_adapter_id=lora_id,
        lora_fallback_ids=lora_fallbacks,
        config=cfg,
        precision_override=precision_override or model_cfg.get("precision_override"),
    )
    model_tag = f"{model_name}_{runtime.precision}"
    print(
        f"[Track 2] Model={model_tag} | Adapter={runtime.adapter_source} | "
        f"GPU={runtime.gpu_plan.gpu_name} ({runtime.gpu_plan.vram_gb:.1f}GB, tier={runtime.gpu_plan.tier}) | "
        f"ColdStart={runtime.cold_start_s:.2f}s"
    )

    can_run_b2 = (
        allow_b2_on_current_gpu
        or smoke_test
        or runtime.precision == "4bit"
        or runtime.gpu_plan.allow_b2_full_mask_fp16
    )
    if only_b2_fullmask and not can_run_b2:
        raise RuntimeError(
            f"Baseline 2 (100% Full-Model FP16 Mask) requires A100 (>=38GB VRAM) to avoid OOM; "
            f"detected {runtime.gpu_plan.gpu_name} ({runtime.gpu_plan.vram_gb:.1f}GB). "
            f"Switch Colab runtime to A100 or pass --allow-b2-on-current-gpu to force."
        )

    all_ds = [d["name"] for d in cfg["datasets"]]
    selected_datasets = datasets_filter or (["medqa_subset"] if smoke_test else all_ds)
    gen_cfg = cfg.get("generation", {})
    max_new_tokens = 16 if smoke_test else int(gen_cfg.get("max_new_tokens", 64))
    probe_count = 3 if smoke_test else int(gen_cfg.get("latency_probe_prompts", 10))
    max_samples = 12 if smoke_test else None

    algos = ["xor"] if smoke_test else list(cfg["evaluation_matrix"]["masking_algos"])
    ratios = [3.0] if smoke_test else [1.0, 3.0, 5.0]
    default_bs = int(cfg["metering"].get("default_batch_size", 50))
    batch_sweep = [1, 10] if smoke_test else list(cfg["metering"].get("batch_sweep", [1, 10, 50, 100]))

    completed = _load_completed_keys(out_path) if resume else set()

    for ds_name in selected_datasets:
        print(f"\n=== Track 2 Dataset: {ds_name} (seed={seed}) ===")
        qa_items = load_track2_qa_items(ds_name, cfg, max_samples=max_samples, seed=seed)
        print(f"  Loaded {len(qa_items)} clinical QA items.")

        # Always compute baseline VRAM reference (lightweight when B0 already logged)
        b0, b1, baseline_vram = evaluate_llm_b0_and_b1(
            runtime=runtime,
            model_name=model_name,
            dataset_name=ds_name,
            qa_items=qa_items,
            max_new_tokens=max_new_tokens,
            probe_count=probe_count,
        )
        if not only_b2_fullmask:
            if not _has_key(completed, model_tag, ds_name, "none", "none", BaselineMode.B0_NATIVE.value, 0.0, 1):
                append_benchmark_records(out_path, [b0])
            if not _has_key(
                completed, model_tag, ds_name, "none", "full_model", BaselineMode.B1_DISK_AES.value, 100.0, 1
            ):
                append_benchmark_records(out_path, [b1])
            print(
                f"  [B0_Native] acc={b0.utility_metric:.4f} | TTFT={b0.ttft_ms:.1f}ms | "
                f"TPOT={b0.tpot_ms:.2f}ms | cold={b0.cold_start_s:.2f}s"
            )
            print(f"  [B1_DiskAES] cold={b1.cold_start_s:.2f}s (AES disk decryption included)")

        # Baseline 2: 100% Full-Model Mask (runs on A100 for FP16, or on L4/T4 for 4-bit / smoke)
        if can_run_b2:
            for algo in algos:
                if not _has_key(
                    completed,
                    model_tag,
                    ds_name,
                    algo,
                    "full_model",
                    BaselineMode.B2_FULL_MASK.value,
                    100.0,
                    default_bs,
                ):
                    b2_recs = evaluate_llm_protected_config(
                        runtime=runtime,
                        model_name=model_name,
                        dataset_name=ds_name,
                        qa_items=qa_items,
                        config=cfg,
                        baseline_vram_mb=baseline_vram,
                        masking_algo=algo,
                        layer_selection="sensitivity_cross_layer",
                        protect_ratio=100.0,
                        batch_size=default_bs,
                        baseline_mode=BaselineMode.B2_FULL_MASK.value,
                        max_new_tokens=max_new_tokens,
                        probe_count=probe_count,
                        seed=seed,
                        evaluate_unauthorized=True,
                    )
                    append_benchmark_records(out_path, b2_recs)
                    print(
                        f"  [B2_FullMask:{algo}] valid_acc={b2_recs[0].utility_metric:.4f} | "
                        f"unauth_acc={b2_recs[1].utility_metric:.4f} | TTFT={b2_recs[0].ttft_ms:.1f}ms | "
                        f"VRAM+={b2_recs[0].vram_overhead_mb:.1f}MB"
                    )
        else:
            print(
                f"  [Skip B2_FullMask FP16] Detected {runtime.gpu_plan.tier.upper()}; "
                "run with `--only-b2-fullmask` on Colab A100 to collect 100% FP16 baseline."
            )

        if only_b2_fullmask:
            continue

        # Proposed: Selective 1% / 3% / 5% critical layers (LoRA + lm_head + cross-layer projections)
        for algo in algos:
            for ratio in ratios:
                if not _has_key(
                    completed,
                    model_tag,
                    ds_name,
                    algo,
                    "sensitivity_cross_layer",
                    BaselineMode.PROPOSED.value,
                    float(ratio),
                    default_bs,
                ):
                    prop_recs = evaluate_llm_protected_config(
                        runtime=runtime,
                        model_name=model_name,
                        dataset_name=ds_name,
                        qa_items=qa_items,
                        config=cfg,
                        baseline_vram_mb=baseline_vram,
                        masking_algo=algo,
                        layer_selection="sensitivity_cross_layer",
                        protect_ratio=float(ratio),
                        batch_size=default_bs,
                        baseline_mode=BaselineMode.PROPOSED.value,
                        max_new_tokens=max_new_tokens,
                        probe_count=probe_count,
                        seed=seed,
                        evaluate_unauthorized=True,
                    )
                    append_benchmark_records(out_path, prop_recs)
                    print(
                        f"  [Proposed:{algo}@{ratio}%|bs={default_bs}] valid_acc={prop_recs[0].utility_metric:.4f} | "
                        f"unauth_acc={prop_recs[1].utility_metric:.4f} | TTFT={prop_recs[0].ttft_ms:.1f}ms | "
                        f"TPOT={prop_recs[0].tpot_ms:.2f}ms | VRAM+={prop_recs[0].vram_overhead_mb:.1f}MB"
                    )

            # Batch-size sweep at 3% protection for Figure 3 & Figure 4 tradeoff curves
            for bs in batch_sweep:
                if bs == default_bs:
                    continue
                if not _has_key(
                    completed,
                    model_tag,
                    ds_name,
                    algo,
                    "sensitivity_cross_layer",
                    BaselineMode.PROPOSED.value,
                    3.0,
                    bs,
                ):
                    bs_recs = evaluate_llm_protected_config(
                        runtime=runtime,
                        model_name=model_name,
                        dataset_name=ds_name,
                        qa_items=qa_items,
                        config=cfg,
                        baseline_vram_mb=baseline_vram,
                        masking_algo=algo,
                        layer_selection="sensitivity_cross_layer",
                        protect_ratio=3.0,
                        batch_size=bs,
                        baseline_mode=BaselineMode.PROPOSED.value,
                        max_new_tokens=max_new_tokens,
                        probe_count=probe_count,
                        seed=seed,
                        evaluate_unauthorized=False,
                    )
                    append_benchmark_records(out_path, bs_recs)
                    print(
                        f"  [BatchSweep:{algo}@3%|bs={bs}] TTFT={bs_recs[0].ttft_ms:.1f}ms | "
                        f"TPOT={bs_recs[0].tpot_ms:.2f}ms"
                    )

    print(f"\n[Track 2] Complete. Results saved to: {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 2 Clinical 7B LLM benchmarks.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "track2_llm_lora.yaml",
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--precision", choices=["fp16", "bf16", "4bit"], default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--only-b2-fullmask", action="store_true")
    parser.add_argument("--allow-b2-on-current-gpu", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    run_track2_pipeline(
        config_path=args.config,
        datasets_filter=args.datasets,
        precision_override=args.precision,
        output_csv=args.output_csv,
        only_b2_fullmask=args.only_b2_fullmask,
        allow_b2_on_current_gpu=args.allow_b2_on_current_gpu,
        smoke_test=args.smoke_test,
        seed=args.seed,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
