"""Unified CLI runner for Track 1 (Medical Imaging): B0-B2, Proposed (1%-5%), & Recovery Attack."""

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
from experiments.track1_medimg.baselines import (
    evaluate_b0_native,
    evaluate_b1_disk_aes,
    evaluate_protected_configuration,
)
from experiments.track1_medimg.data_loaders import load_track1_dataset
from experiments.track1_medimg.recovery_attack import run_recovery_attack_matrix
from experiments.track1_medimg.trainer import (
    compute_parameter_sensitivity,
    train_or_load_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_completed_keys(csv_path: Path) -> set[tuple[str, ...]]:
    """Read already-completed experiment keys from an existing CSV for safe Colab resume."""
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
                    row["recovery_ft_budget_pct"],
                )
            )
    return completed


def _has_key(completed: set[tuple[str, ...]], *parts: Any) -> bool:
    return tuple("" if p is None else str(p) for p in parts) in completed


def run_track1_pipeline(
    *,
    config_path: Path,
    datasets_filter: list[str] | None = None,
    models_filter: list[str] | None = None,
    seeds: list[int] | None = None,
    output_csv: Path | None = None,
    checkpoint_dir: Path | None = None,
    smoke_test: bool = False,
    skip_recovery: bool = False,
    only_recovery: bool = False,
    resume: bool = True,
) -> Path:
    """Execute the full Track 1 evaluation matrix and stream validated rows to CSV."""
    import torch  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    cfg = load_experiment_config(config_path)
    out_path = output_csv or (REPO_ROOT / cfg.get("output_csv", "results/raw/track1_medimg_benchmark.csv"))
    train_cfg = cfg.get("training", {})
    ckpt_root = checkpoint_dir or (REPO_ROOT / train_cfg.get("checkpoint_dir", "checkpoints/track1_medimg"))

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    print(f"[Track 1] Device={device} | SmokeTest={smoke_test} | Output={out_path}")

    all_datasets = ["pneumoniamnist", "pathmnist", cfg["datasets"]["high_res_clinical"]["active_dataset"]]
    selected_datasets = datasets_filter or all_datasets
    model_specs = [
        m for m in cfg["models"] if models_filter is None or m["name"] in models_filter
    ]
    run_seeds = seeds or ([42] if smoke_test else list(cfg["project"]["seeds"]))

    completed = _load_completed_keys(out_path) if resume else set()

    epochs = 1 if smoke_test else int(train_cfg.get("epochs", 5))
    train_bs = 16 if smoke_test else int(train_cfg.get("batch_size", 32))
    eval_bs = 16 if smoke_test else int(train_cfg.get("eval_batch_size", 64))
    timed_runs = 5 if smoke_test else 30
    max_train = 64 if smoke_test else None
    max_eval = 32 if smoke_test else None
    cal_batches = 2 if smoke_test else int(train_cfg.get("sensitivity_calibration_batches", 16))
    amp_fp16 = bool(train_cfg.get("amp_fp16", True)) and device.type == "cuda"

    algos = ["xor"] if smoke_test else list(cfg["evaluation_matrix"]["masking_algos"])
    ratios = [3.0] if smoke_test else [1.0, 3.0, 5.0]
    batch_sweep = [1] if smoke_test else list(cfg["metering"]["batch_sweep"])
    rec_cfg = cfg.get("recovery_attack", {})

    for seed in run_seeds:
        for ds_name in selected_datasets:
            print(f"\n=== Dataset: {ds_name} (seed={seed}) ===")
            bundle = load_track1_dataset(
                ds_name,
                cfg,
                seed=seed,
                max_train_samples=max_train,
                max_eval_samples=max_eval,
            )
            num_workers = 0 if smoke_test else int(train_cfg.get("num_workers", 2))
            train_loader = DataLoader(
                bundle.train_dataset,
                batch_size=train_bs,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )
            eval_loader = DataLoader(
                bundle.test_dataset,
                batch_size=eval_bs,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )

            for m_spec in model_specs:
                model_name = m_spec["name"]
                timm_id = m_spec["timm_id"]
                print(f"--- Model: {model_name} ({timm_id}) ---")

                base_model, ckpt_path = train_or_load_checkpoint(
                    model_name=model_name,
                    timm_id=timm_id,
                    dataset_name=ds_name,
                    num_classes=bundle.num_classes,
                    train_loader=train_loader,
                    device=device,
                    checkpoint_dir=ckpt_root,
                    epochs=epochs,
                    learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
                    weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
                    amp_fp16=amp_fp16,
                    seed=seed,
                )

                sensitivity_scores = compute_parameter_sensitivity(
                    base_model, train_loader, device, max_batches=cal_batches
                )

                if not only_recovery:
                    # Baseline 0: Native
                    b0_rec, baseline_vram = evaluate_b0_native(
                        base_model=base_model,
                        ckpt_path=ckpt_path,
                        model_name=model_name,
                        dataset_name=ds_name,
                        num_classes=bundle.num_classes,
                        eval_loader=eval_loader,
                        device=device,
                        amp_fp16=amp_fp16,
                        timed_runs=timed_runs,
                    )
                    if not _has_key(
                        completed, model_name, ds_name, "none", "none", BaselineMode.B0_NATIVE.value, 0.0, 1, None
                    ):
                        append_benchmark_records(out_path, [b0_rec])
                    print(f"  [B0_Native] AUROC={b0_rec.utility_metric:.4f} | lat={b0_rec.latency_ms:.2f}ms")

                    # Baseline 1: Disk AES
                    if not _has_key(
                        completed,
                        model_name,
                        ds_name,
                        "none",
                        "full_model",
                        BaselineMode.B1_DISK_AES.value,
                        100.0,
                        1,
                        None,
                    ):
                        b1_rec = evaluate_b1_disk_aes(
                            base_model=base_model,
                            ckpt_path=ckpt_path,
                            model_name=model_name,
                            dataset_name=ds_name,
                            num_classes=bundle.num_classes,
                            eval_loader=eval_loader,
                            device=device,
                            baseline_vram_mb=baseline_vram,
                            amp_fp16=amp_fp16,
                            timed_runs=timed_runs,
                        )
                        append_benchmark_records(out_path, [b1_rec])
                        print(
                            f"  [B1_DiskAES] AUROC={b1_rec.utility_metric:.4f} | cold={b1_rec.cold_start_s:.3f}s"
                        )

                    # Baseline 2: Full-Model Mask (100%)
                    for algo in algos:
                        if not _has_key(
                            completed,
                            model_name,
                            ds_name,
                            algo,
                            "full_model",
                            BaselineMode.B2_FULL_MASK.value,
                            100.0,
                            1,
                            None,
                        ):
                            b2_recs = evaluate_protected_configuration(
                                base_model=base_model,
                                ckpt_path=ckpt_path,
                                model_name=model_name,
                                dataset_name=ds_name,
                                num_classes=bundle.num_classes,
                                eval_loader=eval_loader,
                                device=device,
                                config=cfg,
                                baseline_vram_mb=baseline_vram,
                                sensitivity_scores=sensitivity_scores,
                                masking_algo=algo,
                                layer_selection="sensitivity_cross_layer",
                                protect_ratio=100.0,
                                batch_size=1,
                                baseline_mode=BaselineMode.B2_FULL_MASK.value,
                                seed=seed,
                                amp_fp16=amp_fp16,
                                timed_runs=timed_runs,
                                evaluate_unauthorized=True,
                            )
                            append_benchmark_records(out_path, b2_recs)
                            print(
                                f"  [B2_FullMask:{algo}] valid={b2_recs[0].utility_metric:.4f} | "
                                f"unauth={b2_recs[1].utility_metric:.4f} | lat={b2_recs[0].latency_ms:.2f}ms"
                            )

                    # Proposed: Selective Cross-Layer 1% / 3% / 5% x algos
                    for algo in algos:
                        for ratio in ratios:
                            if not _has_key(
                                completed,
                                model_name,
                                ds_name,
                                algo,
                                "sensitivity_cross_layer",
                                BaselineMode.PROPOSED.value,
                                float(ratio),
                                1,
                                None,
                            ):
                                prop_recs = evaluate_protected_configuration(
                                    base_model=base_model,
                                    ckpt_path=ckpt_path,
                                    model_name=model_name,
                                    dataset_name=ds_name,
                                    num_classes=bundle.num_classes,
                                    eval_loader=eval_loader,
                                    device=device,
                                    config=cfg,
                                    baseline_vram_mb=baseline_vram,
                                    sensitivity_scores=sensitivity_scores,
                                    masking_algo=algo,
                                    layer_selection="sensitivity_cross_layer",
                                    protect_ratio=float(ratio),
                                    batch_size=1,
                                    baseline_mode=BaselineMode.PROPOSED.value,
                                    seed=seed,
                                    amp_fp16=amp_fp16,
                                    timed_runs=timed_runs,
                                    evaluate_unauthorized=True,
                                )
                                append_benchmark_records(out_path, prop_recs)
                                print(
                                    f"  [Proposed:{algo}@{ratio}%] valid={prop_recs[0].utility_metric:.4f} | "
                                    f"unauth={prop_recs[1].utility_metric:.4f} | lat={prop_recs[0].latency_ms:.2f}ms"
                                )

                        # Batch-size latency tradeoff sweep at 3% protection
                        for bs in batch_sweep:
                            if bs == 1:
                                continue
                            if not _has_key(
                                completed,
                                model_name,
                                ds_name,
                                algo,
                                "sensitivity_cross_layer",
                                BaselineMode.PROPOSED.value,
                                3.0,
                                bs,
                                None,
                            ):
                                bs_recs = evaluate_protected_configuration(
                                    base_model=base_model,
                                    ckpt_path=ckpt_path,
                                    model_name=model_name,
                                    dataset_name=ds_name,
                                    num_classes=bundle.num_classes,
                                    eval_loader=eval_loader,
                                    device=device,
                                    config=cfg,
                                    baseline_vram_mb=baseline_vram,
                                    sensitivity_scores=sensitivity_scores,
                                    masking_algo=algo,
                                    layer_selection="sensitivity_cross_layer",
                                    protect_ratio=3.0,
                                    batch_size=bs,
                                    baseline_mode=BaselineMode.PROPOSED.value,
                                    seed=seed,
                                    amp_fp16=amp_fp16,
                                    timed_runs=timed_runs,
                                    evaluate_unauthorized=False,
                                )
                                append_benchmark_records(out_path, bs_recs)

                # Fine-tuning Recovery Attack (Figure 5)
                if not skip_recovery and rec_cfg.get("enabled", True):
                    per_ds_budgets = rec_cfg.get("per_dataset_ft_budget_pcts", {})
                    default_budgets = list(per_ds_budgets.get(ds_name, rec_cfg.get("ft_budget_pcts", [1.0, 5.0, 10.0])))
                    rec_budgets = [5.0] if smoke_test else default_budgets
                    rec_ratios = [3.0] if smoke_test else list(rec_cfg.get("protect_ratios", [1.0, 3.0, 5.0]))
                    rec_epochs = 1 if smoke_test else int(rec_cfg.get("epochs", 10))
                    rec_recs = run_recovery_attack_matrix(
                        base_model=base_model,
                        model_name=model_name,
                        dataset_name=ds_name,
                        num_classes=bundle.num_classes,
                        train_dataset=bundle.train_dataset,
                        eval_loader=eval_loader,
                        device=device,
                        sensitivity_scores=sensitivity_scores,
                        masking_algo=str(rec_cfg.get("masking_algo", "xor")),
                        compare_selections=list(
                            rec_cfg.get("compare_selections", ["head_only", "sensitivity_cross_layer"])
                        ),
                        protect_ratios=rec_ratios,
                        ft_budget_pcts=rec_budgets,
                        epochs=rec_epochs,
                        batch_size=train_bs,
                        learning_rate=float(rec_cfg.get("learning_rate", 1e-4)),
                        amp_fp16=amp_fp16,
                        seed=seed,
                    )
                    append_benchmark_records(out_path, rec_recs)
                    print(f"  [RecoveryAttack] wrote {len(rec_recs)} rows")

    print(f"\n[Track 1] Complete. Results saved to: {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1 Medical Imaging benchmarks.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "track1_medimg.yaml",
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-recovery", action="store_true")
    parser.add_argument("--only-recovery", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    run_track1_pipeline(
        config_path=args.config,
        datasets_filter=args.datasets,
        models_filter=args.models,
        seeds=args.seeds,
        output_csv=args.output_csv,
        checkpoint_dir=args.checkpoint_dir,
        smoke_test=args.smoke_test,
        skip_recovery=args.skip_recovery,
        only_recovery=args.only_recovery,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
