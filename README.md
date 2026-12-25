# EdgeLLM-IP-Protection

**A TEE-less, Crypto-Agile Framework for Clinical Edge AI Intellectual Property Protection via Low-Cost Smart Cards: Validation on Medical Imaging and Large Language Models**

Target publication venue: **IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)** (double-column, 3.5" / 7.16" figure layout).

## 30-Second Quickstart (`edgeip` CLI — No Security Expertise or Hardware Required)

Non-security researchers and biomedical engineers can test selective 1%–5% weight protection, bit-exact authorized unmasking (`L∞ = 0.0`), and Fail-Closed rollback defense in 3 commands (supports `.pt`/`.pth`, `.safetensors`, and `.npz`):

```bash
# Install lightweight core + CLI (no GPU required)
pip install -e .

# 1. Create a tiny demo clinical checkpoint (or use your own .pt / .safetensors / .npz file)
edgeip demo-model --out demo_clinic.npz

# 2. Inspect which 1%–5% cross-layer critical tensors will be protected
edgeip inspect demo_clinic.npz --ratio 3

# 3. Seal the model (use --mode sim for instant offline demo, or --mode ev3 for a physical smart card)
edgeip seal demo_clinic.npz --out ./sealed_bundle --ratio 3 --algo xor --mode sim

# 4. Verify unauthorized corruption, bit-exact authorized restore, and Fail-Closed rollback defense
edgeip verify ./sealed_bundle --mode sim --batch-size 1
```

> **Physical Hardware Mode (`--mode ev3`)**: Install PC/SC bindings (`pip install -e ".[hardware]"`), provision a blank US\$2–4 NXP MIFARE DESFire EV3 card (`python -m hardware_bench.provision_test_card`), and replace `--mode sim` with `--mode ev3`.

## Hardware-Agnostic Standard Positioning & Open-Core Boundary

- **Vendor-Neutral Hardware Root-of-Trust Contract (`HardwareAnchor`)**: The protocol requires only three ISO/IEC 7816-4 primitives—(i) authenticated key-gated secret storage, (ii) an irreversible monotonic counter / decrement-only register, and (iii) hardware-authenticated transaction receipts. **NXP MIFARE DESFire EV3** (`ISO/IEC 14443-4 / 7816-4`, `NIST AES-128`, `EAL5+`) serves as our lowest-cost (US\$2–4), zero-custom-firmware reference instantiation, while remaining drop-in extensible to multi-vendor standards such as **GlobalPlatform Java Card 3.1** (Infineon / STMicro / Thales / NXP), **ISO/IEC 11889 TPM 2.0**, and embedded SEs (**Infineon OPTIGA Trust M / NXP EdgeLock SE050**).
- **Public Research Scope (Tracked in Git)**: Threat model & honest security boundary, clean-room EV3 protocol (`AID 0xED6E01`), Fail-Closed dual-mode FSM (`Strict` & `Batch Metering`), Sensitivity Cross-Layer selection, lossless public baseline masking (`xor`, `perm_sign`), handy `edgeip` CLI, and full reproducible Track 1/2/M2 raw CSVs & IEEE JBHI figures.
- **Proprietary Scope (Strictly Ignored)**: `private_adapters/` is permanently excluded in `.gitignore` and `pyproject.toml`. Production fused CUDA/Triton kernels, vLLM/TensorRT serving plugins, native 4-bit packed-block masking, and multi-hospital PKI/HSM/RelayTopUp infrastructure are excluded from the public research artifact.

## Directory Layout

```text
configs/                 # Unified YAML experiment & GPU adaptive configs
core_framework/          # Hardware-agnostic anchor, trace simulator, dual-mode FSM, masking contracts & `edgeip` CLI
masking_baselines/       # Public bit-exact lossless baselines (`xor`, `perm_sign`)
hardware_bench/          # Clean-room Python DESFire EV3 driver, 1,000-tx bench & real traces (281.86 ± 3.12 ms)
private_adapters/        # [GITIGNORED] Proprietary commercial adapters
experiments/
  track1_medimg/         # ResNet-50 / ViT-Base × 3 medical imaging datasets + fine-tuning recovery attack
  track2_llm_lora/       # Qwen2.5-7B-Instruct + Medical LoRA × MedQA / PubMedQA (100% single-GPU L4)
  plotting/              # Automated IEEE JBHI 300-DPI / vector PDF figure & LaTeX table builders
results/                 # Raw reproducible benchmark CSVs & publication figures (Fig. 3–5)
paper_assets/            # Architecture/protocol diagrams (Fig. 1–2) & LaTeX tables (Table 1–3)
tests/                   # 40+ unit, calibration, CLI, and zero-drift reproducibility tests
```

## Full Reproduction Commands

```bash
# Run full automated test suite (boundary, M2 EV3 calibration, M3 core, M4/M5 schemas, M6 figures, CLI)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,plotting]"
pytest -v

# Regenerate all IEEE JBHI figures (PDF + 300 DPI PNG) and LaTeX tables directly from raw CSVs
python -m experiments.plotting.build_paper_assets
```
