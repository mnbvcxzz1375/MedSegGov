# MedSegGov

**Exogenous Closed-Loop Governance for 2D/3D Medical Image Segmentation**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

**MedSegGov** decouples backbone segmentation operators from an exogenous **three-timescale closed-loop governance plane** — spanning training-time optimization control, cross-run causal consolidation and zero-API policy distillation, and deployment-time test-time adaptation and anatomical postprocessing.

> **Open-Source Release Status (Batch 1 — Core Package):** The core `medseggov` facade, `medagent` governance engine, adapters, skills, synthetic quickstart, and packaging metadata are live. Unified CLI presets, sanitized benchmark configs, and CI workflows are rolling out in Batches 2–4 (see [Release Roadmap](#release-roadmap)).

---

## Key Capabilities

- **Exogenous Closed-Loop Training Governance (`StageAndBudgetController`)**
  - Monitors class-wise Dice trends, boundary FP/FN ratios, SSL teacher entropy/pass rates, and train-vs-dev overfitting gaps at bounded checkpoint intervals.
  - Enforces single-step trust regions, foreground-protected boundary emphasis, multi-organ regression protection (`protected_classes`), and exact checkpoint rollbacks (`HistoryStore`).
- **Pre-Flight Recipe Auditor (`audit_training_recipe`)**
  - Automatically catches low-label fine-tuning failure modes across CNN, ViT, Foundation/SAM2, and Mamba backbones (e.g., unfrozen foundation encoders, excessive ViT encoder LR multipliers, missing pretrained checkpoints) before wasting GPU hours.
- **Label-Free Quality Estimation (`LabelFreeQualityEstimator`, LFQE)**
  - Enables strictly zero-validation-label training governance (`dev=0`) via entropy-consistency proxies calibrated without ground-truth masks, outperforming static baselines on 3D AMOS (`0.6933` raw Dice vs `0.6876` fixed) and 2D Kvasir-SEG (`0.8443`).
- **Causal Consolidation & Abstention-Aware Zero-API Distillation (`DistilledGraphPlanner`)**
  - Consolidates intervention edges into role-slot-abstracted `CausalExperienceStore` templates (`PROVEN` / `CANDIDATE` / `BLOCKED`) for zero-token deterministic execution (`$0` API cost), while automatically abstaining back to live LLM reasoning when a backbone paradigm lacks `PROVEN` templates.
- **Shift-Gated Safe Episodic TTA (`AgentTestTimeAdapter`)**
  - Freezes convolutional/backbone weights, adapts per-case with L2 anchoring and foreground-drift guardrails (`episodic_reset=True`), and uses source-calibrated shift gates to skip >80% of in-domain frames with exact `0.00e+00` persistent drift.
- **Pillar-G v2.1 Zero-Retrain 3D Anatomical Postprocessing (`fit_3d_anatomical_postprocess_on_control_dev`)**
  - Combines source-dev anatomical priors, empty-GT false-positive guards, anchor-relative bounding-box coordinates, and FOV-shift fallback to slash empty-organ false positives by 53.9%–68.3% without target-domain tuning.
- **Backbone- & Model-Agnostic Integration (`SimpleTorchAdapter`, `MedAgentCallback`)**
  - Wraps nnU-Net v2, MONAI 3D networks, 2D SOTA backbones (SAM2-UNet, UniMatchV2-DINOv2, Polyp-PVT, VM-UNet), or any custom PyTorch training loop in minutes, compatible with multiple LLM families (DeepSeek, Qwen, GLM, or OpenAI-compatible vLLM endpoints).

---

## Installation

Install directly from source (`pip`-ready editable or standard wheel install):

```bash
git clone https://github.com/mnbvcxzz1375/MedSegGov.git
cd MedSegGov

# Core control plane + CLI (pydantic, numpy, httpx)
pip install -e .

# With PyTorch
pip install -e ".[torch]"

# 2D vision backbones (timm, Pillow, imageio, SciPy)
pip install -e ".[2d]"

# 3D MONAI backbones + NIfTI + SciPy
pip install -e ".[monai]"

# 3D nnU-Net v2 backend
pip install -e ".[nnunet]"

# Complete multi-backbone stack (2D + 3D MONAI + nnU-Net v2 + HDF5)
pip install -e ".[all]"
```

Configure LLM credentials only if using live API planning (zero-API rule, LFQE, and distilled modes require no key):

```bash
cp .env.example .env
# Edit MEDAGENT_BASE_URL, MEDAGENT_MODEL, and MEDAGENT_API_KEY as needed
```

---

## Quickstart

### 1. Environment Health Check (CLI)

```bash
medseggov doctor
# or
python -m medseggov doctor
```

### 2. Zero-Download Synthetic 3D Multi-Organ Run (~20 seconds)

```bash
python examples/quickstart_synthetic_3d.py
```

This runs an end-to-end 3D multi-organ training loop wrapped by `SimpleTorchAdapter` and `MedAgentCallback`, demonstrating organ-adjacency warnings, causal memory retrieval, trust-region clamping, and sealed evaluation without downloading any external datasets or API keys.

### 3. Five-Minute Python API Integration

```python
from medseggov import (
    CausalMemoryGraph,
    EvaluationProtocol,
    MedAgentCallback,
    RuleBasedPlanner,
    SimpleTorchAdapter,
    StageAndBudgetPolicy,
    audit_training_recipe,
    run_medagent_experiment,
)

# Check configuration hygiene before launching GPU training
audit = audit_training_recipe(
    backbone="sam2_unet",
    img_size=352,
    labeled_count=65,
    freeze_encoder=True,
    encoder_lr_mult=0.05,
    pretrained=True,
)
assert audit.passed

# Wrap any custom PyTorch model / optimizer / dataloaders via SimpleTorchAdapter
# or attach MedAgentCallback to an existing training loop.
```

---

## Verified Benchmark Highlights

All results below are paired-bootstrap verified (`n_boot = 2,000`, isotropic voxel/pixel distance grids with zero leaked test labels):

| Benchmark Track | Setting & Cohort | Baseline vs MedSegGov | Key Result |
| :--- | :--- | :--- | :--- |
| **3D Multi-Organ CT (AMOS 5% SSL)** | 4 backbones × `n = 120` sealed | Fixed AD-MT vs MedSegGov + Pillar-G | **4/4 backbones win**: nnUNet-ResEnc `0.6999 → 0.7083` (`p < 0.0005`), SegMamba `0.6261 → 0.6349` (`p = 0.001`), MedSAM2 `0.6015 → 0.6139` (`p < 0.0005`), Empty-GT FP `-53.9%` |
| **3D Postprocessing Benchmark (Pillar-G v2.1)** | 5 cohorts (`2,760` pooled evals) | `nnunet_default_lcc` vs `pillar_g v2.1` | Beats `nnunet_default_lcc` on **3/3 AMOS cohorts** (`+0.41` to `+1.28 pp`, `p < 0.0005`; `-61.1%` Empty-GT FP) and maintains parity on external `Synapse` (`Shared-12 NSD +0.25 pp, p = 0.030`) |
| **3D Zero-Retrain Cross-Center (AMOS → Synapse)** | `n = 30` unseen CT | Fixed vs MedSegGov + Pillar-G | nnUNet-ResEnc `Shared-12 +1.32 pp` (`p < 0.0005`); Esophagus `30/30` wins (`+9.07 pp`, HD95 `98.3 → 8.9 vox`) |
| **3D Equal-GPU-Hour AutoML Pareto** | `nnUNet-ResEnc 3D`, ~2.8–2.9 GPUh | PBT / Random / TPE vs MedSegGov | **`0.7083`** vs TPE `0.6811` (`-2.82 pp`), Random `0.6749` (`-3.49 pp`), PBT `0.6583` (`-5.17 pp`, all `p < 0.0005`) |
| **3D Component Ablation & Abstention** | `nnUNet-ResEnc 3D` + `SegMamba 3D` | `random_rollback` / `no_debate` / `abstain` | Beats `random_rollback` by `+4.40 pp` (`p < 0.0005`); paradigm abstention flips SegMamba distillation from `0.6153 → 0.6395` (`+2.45 pp`, `p < 0.0005`) |
| **2D Cross-Center Polyp (3 Seeds)** | `Kvasir 10% SSL → 3 unseen centers` (`n = 1,188 × 3`) | `SAM2-UNet` Fixed vs MedSegGov | **3/3 seeds win**: Unseen Dice `0.6278 → 0.6626` (`+3.48 pp`, `p < 0.0005`), `-42.4%` cross-seed SD |
| **Cross-LLM Portability (2D & 3D)** | DeepSeek, Qwen3.8-Flash, GLM-5.3 | Static baseline vs 3 LLM families | **6/6 `(LLM × Dimension)` wins** (`+2.79` to `+3.47 pp` in 2D `p < 0.0005`; `+0.47` to `+0.85 pp` in 3D `p <= 0.008`, `0.83%–3.21%` API overhead) |

---

## Repository Layout (Batch 1)

```text
MedSegGov/
├── medseggov/          # Public Python package facade & CLI (`medseggov`)
├── medagent/           # Core governance engine, causal memory, LFQE, TTA, Pillar-G & adapters
├── skills/             # Stage skills and dynamic method cards (JSON/Markdown)
├── examples/           # Zero-download synthetic 3D quickstart
├── pyproject.toml      # PEP 621 package & optional dependency extras
├── .env.example        # Template for OpenAI-compatible LLM endpoints
└── LICENSE             # Apache License 2.0
```

---

## Release Roadmap

- [x] **Batch 1**: Clean core `medseggov` & `medagent` package, skills, quickstart, `pyproject.toml`, and README
- [ ] **Batch 2**: Unified nnU-Net-style CLI (`medseggov audit / train / postproc / tta / continual`), sanitized benchmark configs, and CI unit test suite
- [ ] **Batch 3**: Curated reproduction scripts (2D PraNet & cross-center, 3D AMOS/Synapse SSL & Pillar-G) and documentation guides
- [ ] **Batch 4**: Automated wheel/sdist build, GitHub Release `v1.0.0`, and PyPI publishing workflow

---

## License

Released under the [Apache License 2.0](LICENSE).
