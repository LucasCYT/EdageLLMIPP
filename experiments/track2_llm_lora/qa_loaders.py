"""Medical QA dataset loaders for Track 2: MedQA-USMLE (4-option) & PubMedQA (yes/no/maybe)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MedicalQAItem:
    """Normalized multiple-choice clinical QA item for deterministic log-prob evaluation."""

    item_id: str
    prompt: str
    choice_labels: tuple[str, ...]
    gold_index: int


def format_medqa_item(row: dict[str, Any], index: int) -> MedicalQAItem:
    """Format a `GBaker/MedQA-USMLE-4-options` row into a clinical multiple-choice prompt."""
    question = str(row["question"]).strip()
    options_raw = row["options"]
    choice_labels = ("A", "B", "C", "D")

    if isinstance(options_raw, dict):
        option_lines = [f"{lbl}. {options_raw[lbl]}" for lbl in choice_labels if lbl in options_raw]
    else:
        option_lines = [f"{lbl}. {txt}" for lbl, txt in zip(choice_labels, options_raw, strict=False)]

    answer_idx_raw = str(row.get("answer_idx", "A")).strip().upper()
    gold_index = choice_labels.index(answer_idx_raw) if answer_idx_raw in choice_labels else 0

    prompt = (
        "You are a clinical decision-support assistant. Select the single best option "
        "(A, B, C, or D) for the following USMLE medical question.\n\n"
        f"Question: {question}\n"
        + "\n".join(option_lines)
        + "\nAnswer:"
    )
    return MedicalQAItem(
        item_id=f"medqa_{index}",
        prompt=prompt,
        choice_labels=choice_labels,
        gold_index=gold_index,
    )


def format_pubmedqa_item(row: dict[str, Any], index: int) -> MedicalQAItem:
    """Format a `qiaojin/PubMedQA` (`pqa_labeled`) row into a 3-way (yes/no/maybe) prompt."""
    question = str(row["question"]).strip()
    ctx_obj = row.get("context", {})
    if isinstance(ctx_obj, dict) and "contexts" in ctx_obj:
        abstract = " ".join(str(c).strip() for c in ctx_obj["contexts"])
    else:
        abstract = str(ctx_obj).strip()
    # Keep context concise so 7B prefill fits comfortably in L4 24GB VRAM
    abstract = abstract[:1800]

    choice_labels = ("yes", "no", "maybe")
    decision = str(row.get("final_decision", "yes")).strip().lower()
    gold_index = choice_labels.index(decision) if decision in choice_labels else 0

    prompt = (
        "You are a biomedical literature analyst. Based on the abstract below, answer the "
        "clinical research question with exactly one word: yes, no, or maybe.\n\n"
        f"Abstract: {abstract}\n"
        f"Question: {question}\n"
        "Answer:"
    )
    return MedicalQAItem(
        item_id=f"pubmedqa_{row.get('pubid', index)}",
        prompt=prompt,
        choice_labels=choice_labels,
        gold_index=gold_index,
    )


def select_qa_formatter(dataset_name: str):
    """Select the exact QA row formatter (check `pubmedqa` before `medqa` since pubmedqa contains medqa)."""
    return format_pubmedqa_item if "pubmedqa" in dataset_name.lower() else format_medqa_item


def load_track2_qa_items(
    dataset_name: str,
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[MedicalQAItem]:
    """Load and deterministically subsample MedQA or PubMedQA items from HuggingFace."""
    from datasets import load_dataset  # type: ignore

    ds_specs = {d["name"]: d for d in config.get("datasets", [])}
    if dataset_name not in ds_specs:
        raise ValueError(f"Unknown Track 2 dataset: {dataset_name}")
    spec = ds_specs[dataset_name]

    source = spec["source"]
    subset_cfg = spec.get("subset_config")
    split = spec.get("split", "test")
    target_n = max_samples if max_samples is not None else int(spec.get("eval_samples", 200))

    raw_ds = load_dataset(source, subset_cfg, split=split) if subset_cfg else load_dataset(source, split=split)
    total = len(raw_ds)
    keep = min(target_n, total)
    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(total, size=keep, replace=False).tolist())

    formatter = select_qa_formatter(dataset_name)
    return [formatter(raw_ds[i], i) for i in indices]
