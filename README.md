# MedSegGov

**Exogenous Closed-Loop Governance for 2D/3D Medical Image Segmentation**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![CI](https://github.com/mnbvcxzz1375/MedSegGov/actions/workflows/ci.yml/badge.svg)](https://github.com/mnbvcxzz1375/MedSegGov/actions/workflows/ci.yml)

**MedSegGov** decouples backbone segmentation operators from an exogenous **three-timescale closed-loop governance plane** — spanning training-time optimization control, cross-run causal consolidation and abstention-aware zero-API distillation, and deployment-time shift-gated TTA and anatomical postprocessing.

Install `medseggov` once via `pip`, then import and compose any governance module (`audit_recipe`, `SimpleTorchAdapter`, `fit_pillar_g`, `SafeTTA`, `LFQEScorer`, `DistilledGraphPlanner`, `medseggov.continual`) directly in your own project — or run end-to-end workflows via the unified `medseggov` CLI.

---

## Key Capabilities

- **Composable Python Toolbox (`import medseggov as msg`)**: PEP 562 lazy loading means `import medseggov` succeeds cleanly without heavy GPU dependencies at import time and resolves bundled skills/seed memories automatically via `importlib.resources` even outside the repository tree.
- **Pre-Flight Recipe Auditor (`medseggov audit` / `audit_recipe`)**: Catches low-label fine-tuning failure modes across CNN, ViT, Foundation/SAM2, and Mamba backbones (unfrozen encoders, excessive ViT LR multipliers, low decoder LR, small input resolution) before spending GPU hours.
- **Exogenous Closed-Loop Training Governance (`StageAndBudgetController`)**: Monitors per-class Dice trends, boundary FP/FN ratios, SSL teacher entropy, and train-vs-dev gaps; enforces single-step trust regions, protected-organ constraints, and exact checkpoint rollbacks.
- **Label-Free Quality Estimation (`LabelFreeQualityEstimator` / `LFQEScorer`, `--lfqe`)**: Enables zero-validation-label training governance (`dev = 0`) using entropy-consistency proxies calibrated without ground-truth masks.
- **Causal Consolidation, SkeMex Utility Gating & Zero-API Distillation (`DistilledGraphPlanner`, `--abstain`)**: Consolidates episode trajectories into `CausalExperienceStore` templates (`PROVEN` / `CANDIDATE` / `BLOCKED`) and `CardUtilityRegistry` scores, supporting `$0` API distilled planning inside proven paradigms with automatic abstention to live LLM reasoning outside them.
- **Shift-Gated Safe Episodic TTA (`AgentTestTimeAdapter` / `SafeTTA`)**: Freezes backbone weights, adapts per-case with L2 anchoring and foreground-drift guards (`episodic_reset=True`), and skips >80% of in-domain frames with exact `0.00e+00` persistent drift.
- **Pillar-G v2.1 Zero-Retrain 3D Anatomical Postprocessing (`medseggov postproc fit/apply`, `fit_pillar_g`)**: Combines source-dev anatomical priors, empty-GT FP guards, anchor-organ protection, and FOV-shift LCC fallback to cut empty-organ CT false positives by 53.9%–68.3%.
- **Continual New-Organ Anti-Forgetting (`medseggov.continual`)**: MiB classification-head expansion, unbiased marginalized KD loss, old-organ pseudo-label completion, and bottleneck adapters to add new organs onto pretrained weights without catastrophic forgetting.

---

## Installation

Install directly from GitHub (or local source) into any Python >=3.10 environment:

```bash
# Core lightweight control plane & CLI (pydantic, numpy, httpx)
pip install "medseggov @ git+https://github.com/mnbvcxzz1375/MedSegGov.git"

# Complete 2D + 3D + MONAI + nnU-Net v2 stack
pip install "medseggov[all] @ git+https://github.com/mnbvcxzz1375/MedSegGov.git"

# Or for local editable development:
git clone https://github.com/mnbvcxzz1375/MedSegGov.git
cd MedSegGov
pip install -e ".[all]"   # or .[torch], .[2d], .[monai], .[nnunet], .[dev]
```

Configure LLM credentials only if using live API planning (`rule`, `ssl_rule`, `distilled`, `lfqe`, and `postproc` require no API key):

```bash
cp .env.example .env
# Edit MEDAGENT_BASE_URL, MEDAGENT_MODEL, and MEDAGENT_API_KEY
```

---

## Quickstart: Unified CLI (`medseggov`)

```bash
# 1. Inspect environment, CUDA, installed backbones, bundled skills & seed memory
medseggov doctor

# 2. Pre-flight audit before GPU training
medseggov audit --backbone sam2_unet --img-size 352 --labeled-count 65 \
  --freeze-encoder --encoder-lr-mult 0.05 --base-lr 0.001 --pretrained

# Or audit a full sanitized benchmark config:
medseggov audit --config configs/polyp_2d_v6_352_crosscenter.json

# 3. Run the 20-second zero-download synthetic 3D multi-organ demo
medseggov demo

# 4. Zero-retrain 3D Pillar-G v2.1 postprocessing on any directory of .nii.gz/.npz/.npy masks
medseggov postproc fit --pred-dir ./dev_preds --gt-dir ./dev_gts --output ./pillar_g.json
medseggov postproc apply --pred-dir ./test_preds --policy ./pillar_g.json --output-dir ./clean_preds

# 5. Auto-plan & governed training (with LFQE, Pillar-G, abstention, multi-core eval)
medseggov train --config configs/amos_3d_sota_2025_v5_30k.json \
  --planner distilled --lfqe --abstain --pillar-g --eval-workers 16
```

Available CLI commands: `doctor`, `audit`, `demo`, `postproc (fit|apply)`, `plan`, `run`, `train`, `eval`, `consolidate`.

---

## Composable Python API (`import medseggov as msg`)

Use individual governance tools independently in your own PyTorch codebase:

```python
import medseggov as msg

# 1) Pre-flight recipe audit
report = msg.audit_recipe(
    "sam2_unet",
    img_size=352,
    labeled_count=65,
    freeze_encoder=True,
    encoder_lr_mult=0.05,
    base_lr=0.001,
    pretrained=True,
)
assert report.passed

# 2) Zero-API distilled planner backed by bundled causal experience store
store = msg.load_builtin_experience_store()
planner = msg.DistilledGraphPlanner(store, require_proven_paradigm=True)

# 3) Zero-retrain Pillar-G v2.1 anatomical postprocessing on 3D masks
policy = msg.fit_pillar_g(dev_cases, class_ids=[1, 2, 3], class_id_to_name={1: "Spleen", 2: "Kidney", 3: "Liver"})
clean_pred = msg.apply_pillar_g(raw_pred_3d, policy)

# 4) Wrap any custom PyTorch training loop via SimpleTorchAdapter / MedAgentCallback
#    or expand an existing checkpoint to new organs via msg.continual.expand_segmentation_head_mib(...)
```

Run the synthetic 3D quickstart script directly:

```bash
python examples/quickstart_synthetic_3d.py
```

---

## Verified Benchmark Highlights

All results below are paired-bootstrap verified (`n_boot = 2,000`, isotropic voxel/pixel grids with zero sealed-test leakage):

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

## Repository Layout

```text
MedSegGov/
├── medseggov/          # Public PEP 562 lazy API facade, unified CLI, toolbox, continual & bundled assets/
├── medagent/           # Core governance engine, causal memory, LFQE, TTA, Pillar-G v2.1, CREST-v4.5 & adapters
├── configs/            # 12 sanitized, portable 2D/3D benchmark configurations & seed memory
├── skills/             # Stage skills and dynamic method cards (also bundled inside medseggov/assets/)
├── examples/           # Zero-download synthetic 3D quickstart
├── tests/              # Self-contained unit & package integration tests
├── .github/workflows/  # Multi-version CI + isolated wheel install verification
├── pyproject.toml      # PEP 621 package & optional dependency extras
└── LICENSE             # Apache License 2.0
```

---

## Release Roadmap

- [x] **Batch 1**: Clean core `medseggov` & `medagent` package, skills, quickstart, `pyproject.toml`, and README
- [x] **Batch 2**: PEP 562 lazy pip-ready API, bundled wheel assets, unified CLI (`doctor/audit/postproc/demo/train/eval/consolidate`), 12 sanitized configs, tests, and CI
- [ ] **Batch 3**: Curated reproduction scripts (2D PraNet & cross-center, 3D AMOS/Synapse SSL & Pillar-G) and documentation guides
- [ ] **Batch 4**: Automated wheel/sdist build, GitHub Release `v1.0.0`, and PyPI publishing workflow

---

## License

Released under the [Apache License 2.0](LICENSE).
