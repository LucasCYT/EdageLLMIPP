"""M5 verification tests: Track 2 config, QA formatters, logit scoring, resume keys & notebook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core_framework import (
    AuthState,
    BaselineMode,
    BenchmarkRecord,
    append_benchmark_records,
    load_experiment_config,
)
from experiments.track2_llm_lora.llm_evaluator import score_qa_logits
from experiments.track2_llm_lora.qa_loaders import (
    format_medqa_item,
    format_pubmedqa_item,
    select_qa_formatter,
)
from experiments.track2_llm_lora.run_track2 import _has_key, _load_completed_keys

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_track2_config_has_public_qwen_med_lora_and_datasets() -> None:
    cfg = load_experiment_config(REPO_ROOT / "configs" / "track2_llm_lora.yaml")
    primary = cfg["models"]["primary"]
    assert primary["base_model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert not str(primary["lora_adapter_id"]).startswith("TBD_")
    assert len(primary["lora_fallback_ids"]) >= 1
    assert cfg["metering"]["mode"] == "batch"
    ds_names = {d["name"] for d in cfg["datasets"]}
    assert ds_names == {"medqa_subset", "pubmedqa_subset"}


def test_medqa_and_pubmedqa_formatters_and_logit_scoring() -> None:
    medqa_row = {
        "question": "A 55-year-old man presents with chest pain...",
        "options": {"A": "MI", "B": "GERD", "C": "PE", "D": "Pneumonia"},
        "answer_idx": "C",
    }
    item = format_medqa_item(medqa_row, 0)
    assert item.choice_labels == ("A", "B", "C", "D")
    assert item.gold_index == 2
    assert "C. PE" in item.prompt

    pqa_row = {
        "pubid": 12345,
        "question": "Does drug X lower systolic blood pressure?",
        "context": {"contexts": ["Randomized trial showed -12 mmHg reduction."]},
        "final_decision": "yes",
    }
    pqa_item = format_pubmedqa_item(pqa_row, 1)
    assert pqa_item.choice_labels == ("yes", "no", "maybe")
    assert pqa_item.gold_index == 0
    assert "Randomized trial" in pqa_item.prompt

    logits = np.array([-1.0, 0.2, 3.5, 1.1, 0.0], dtype=np.float32)
    assert score_qa_logits(logits, [0, 1, 2, 3]) == 2
    assert select_qa_formatter("medqa_subset") is format_medqa_item
    assert select_qa_formatter("pubmedqa_subset") is format_pubmedqa_item


def test_track2_colab_notebook_structure() -> None:
    nb_path = REPO_ROOT / "experiments" / "track2_llm_lora" / "Track2_LLM_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "run_track2.py" in joined
    assert "--only-b2-fullmask" in joined
    assert "--precision 4bit" in joined


def test_track2_resume_key_deduplication(tmp_path: Path) -> None:
    csv_path = tmp_path / "track2_resume.csv"
    rec = BenchmarkRecord(
        track="track2_llm_lora",
        model="qwen2.5-7b-med-lora_fp16",
        dataset="medqa_subset",
        masking_algo="xor",
        layer_selection="sensitivity_cross_layer",
        baseline_mode=BaselineMode.PROPOSED.value,
        protect_ratio=3.0,
        batch_size=50,
        auth_state=AuthState.VALID.value,
        cold_start_s=18.4,
        latency_ms=None,
        ttft_ms=85.2,
        tpot_ms=26.4,
        throughput=37.9,
        vram_overhead_mb=210.5,
        utility_metric=0.725,
    )
    append_benchmark_records(csv_path, [rec])
    completed = _load_completed_keys(csv_path)

    assert _has_key(
        completed,
        "qwen2.5-7b-med-lora_fp16",
        "medqa_subset",
        "xor",
        "sensitivity_cross_layer",
        "Proposed",
        3.0,
        50,
    )
    assert not _has_key(
        completed,
        "qwen2.5-7b-med-lora_fp16",
        "medqa_subset",
        "xor",
        "full_model",
        "B2_FullMask",
        100.0,
        50,
    )
