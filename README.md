# EdgeLLM-IP-Protection

**A TEE-less, Crypto-Agile Framework for Clinical Edge AI Intellectual Property Protection via Low-Cost Smart Cards: Validation on Medical Imaging and Large Language Models**

Target publication venue: **IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)** (double-column, 3.5" / 7.16" figure layout).

## Confidentiality Boundary (Dual-Track Isolation)

- **Public Research Scope (Tracked in Git)**: Threat model & honest security boundary, DESFire EV3 two-layer protocol (`AuthenticateEV2First` + Key Custody + `Debit`/`CommitTransaction` with hardware `TMC/TMV`), Fail-Closed token state machine, Sensitivity-Guided 1%–5% cross-layer selection, and lossless public baseline masking (`Bitwise XOR Stream`, `Sign-Flip + Channel/Row Permutation`).
- **Proprietary Scope (Strictly Ignored)**: `private_adapters/` is permanently excluded in `.gitignore` and `pyproject.toml`. Commercial masking variants, obfuscation logic, fused kernels, and production card layouts/AIDs must never enter tracked files.

## Directory Layout

```text
configs/                 # Unified YAML experiment & GPU adaptive configs
hardware_bench/          # Clean-room Python DESFire EV3 driver, 1,000-tx bench & trace outputs
core_framework/          # Hardware-agnostic anchor, trace-driven simulator, token FSM, masking contracts
masking_baselines/       # Public lossless baselines (Bitwise XOR, Sign-Flip + Permutation)
private_adapters/        # [GITIGNORED] Proprietary commercial adapters
experiments/
  track1_medimg/         # ResNet-50 / ViT-Base on MedMNIST+ & high-res clinical dataset + recovery attack
  track2_llm_lora/       # 7B–8B clinical LoRA (L4 FP16 / A100 Baseline 2 / 4-bit control)
results/                 # Standardized benchmark CSV outputs & automated statistical plots
paper_assets/            # IEEE JBHI 300+ DPI / vector figures & LaTeX tables
tests/                   # Boundary, contract, protocol, and masking unit tests
```

## Quick Start

```bash
# 1. Local dev environment (lightweight, no GPU required)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
pytest

# 2. Local hardware bench (PC/SC + DESFire EV3)
uv pip install -e ".[hardware]"

# 3. Google Colab (L4 / A100)
pip install -e ".[ml,plotting]"
python experiments/colab_preflight.py --config configs/track2_llm_lora.yaml
```
