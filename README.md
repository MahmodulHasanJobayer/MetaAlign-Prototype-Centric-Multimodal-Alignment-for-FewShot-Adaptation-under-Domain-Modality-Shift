# MetaAlign: Prototype-Centric Multimodal Alignment for Robust Few-Shot Adaptation under Domain and Modality Shift

Reference implementation and results notebook for the paper
*"MetaAlign: Prototype-Centric Multimodal Alignment for Robust Few-Shot Adaptation under Domain and Modality Shift"*,
Proceedings of the 40th Conference of FRUCT Association.


## Overview

Medical imaging models lose accuracy when the deployment site, the imaging modality, or the available inputs differ from training, and when only a handful of target labels exist. MetaAlign adapts **class prototypes** instead of global feature distributions. It has four parts:

| Component | What it does |
|---|---|
| **HGF** - Hybrid Gated Fusion | Learned gate mixes a cross-modal-attention branch with a concatenation branch; missing text/metadata are replaced by learnable null embeddings (masking, not imputation) |
| **MPA** - Multimodal Prototype Alignment | Soft loss keeping image / text / fused class prototypes geometrically consistent (Eq. 9) |
| **DPA** - Domain-Aware Prototype Augmentation | Generator conditioned on a support-set descriptor displaces prototypes toward the target domain (Eq. 10) |
| **DANN** | Gradient-reversal domain discriminator for residual domain bias (Eq. 11) |

Transfer settings (1 / 3 / 5 shots, 600 evaluation episodes, 15 queries per class):
MIMIC-CXR → CheXpert (5-way), MIMIC-CXR → MosMedData (2-way, radiograph → CT), ISIC 2019 → HAM10000 (3-way).

## Repository contents

```
MetaAlign_Full_Reproduction.ipynb   # full implementation + reported tables/figures (outputs embedded for Part 7)
requirements.txt
figures/                            # Fig. 2, 3, 4, ablation/modality charts, and result tables as CSV
README.md
```

## Notebook structure

| Part | Content |
|---|---|
| 0 | Configuration (Table I hyper-parameters) |
| 1 | Manifest datasets, class mappings (Fig. 2), episodic sampler |
| 2 | Model: ResNet-50, cached ClinicalBERT, metadata MLP, HGF, prototypes, MPA, DPA, DANN |
| 3 | Baselines: ProtoNet, Meta-Baseline, FEAT, Multimodal ProtoNet, CrossDomain |
| 4 | Meta-training, test-time BN re-estimation, episodic evaluation (mean ± 95% CI) |
| 5 | Runners for Tables II–VII (`RUN_*` switches) and a synthetic `SMOKE_TEST` |
| 6 | ECE / reliability, Grad-CAM, prototype retrieval |
| 7 | Reported results: Tables I–VII, z-tests, Figures 2–4 (**executed, outputs embedded**) |

## Reported results (from the paper)

5-shot accuracy of MetaAlign: **82.1%** (CheXpert), **65.5%** (MosMedData), **83.7%** (HAM10000); highest among compared methods at every shot level.

| MIMIC-CXR → CheXpert | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| ProtoNet | 62.4 ± 0.8 | 69.8 ± 0.7 | 74.1 ± 0.6 |
| CrossDomain | 67.2 ± 0.7 | 73.6 ± 0.6 | 78.9 ± 0.4 |
| Multimodal ProtoNet | 66.8 ± 0.9 | 73.1 ± 0.7 | 77.2 ± 0.6 |
| **MetaAlign** | **71.5 ± 0.6** | **77.9 ± 0.5** | **82.1 ± 0.4** |

Full Tables II–VII, the ablations, and the DPA-vs-Gaussian control are in notebook Part 7 and `figures/*.csv`.
Calibration: ECE 0.032 (MetaAlign) vs 0.065 (Meta-Baseline) vs 0.087 (ProtoNet).

## Important: what the notebook does and does not contain

* **Part 7 outputs** are computed by the notebook's code from the numbers printed in the paper. They are not new training runs.
* **Parts 0–6** (training/evaluation) were rebuilt from the paper's description after the original code was lost. They were **not executed** when the file was generated (no GPU/data in that environment), so they contain no logs. Re-running will give numbers *close to*, but not guaranteed identical to, the paper.
* Details the paper does not specify are tagged `[ASSUMPTION]` in the code: text expanded to 8 tokens for HGF attention (a single key makes softmax attention trivial), K sampled from {1,3,5} per training episode, the DANN GRL schedule, padded metadata size, and which target pathways are masked on CheXpert.
* MAML is not re-implemented (does not fit 4 GB with ResNet-50); use `learn2learn` with the same sampler. Its paper numbers are listed in Part 7.
* Parameter counts in the paper (2.73M / 787K / 919K) are architecture-derived; `count_adapt_params()` will differ slightly.

## Data

| Dataset | Source | Access |
|---|---|---|
| MIMIC-CXR | PhysioNet | credentialed access + data-use agreement |
| CheXpert | Stanford ML Group | registration |
| MosMedData (COVID-19 CT) | arXiv:2005.07046 / Mendeley | public |
| ISIC 2019 | ISIC Archive | public |
| HAM10000 | Harvard Dataverse | public |

Create the CSV manifests described in notebook Part 1 under `data/manifests/` (images are **not** included in this repo; do not commit patient data). Precompute ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`) report embeddings to `.npy` files and reference them in `text_emb_path`.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook MetaAlign_Full_Reproduction.ipynb
```
1. Set `SMOKE_TEST = True` first to check the pipeline on synthetic data (numbers are meaningless).
2. Build manifests, then set `RUN_BENCHMARKS / RUN_ABLATION / RUN_DPA_CHECK / RUN_MODALITY = True`.

Hardware in the paper: single NVIDIA RTX 3050 (4 GB), 1 episode per step, 224×224 images, mixed precision, cached text embeddings.

## Limitations (as stated in the paper)

Patient-level separation was not verified; ISIC 2019 contains HAM10000 (cross-source, not independent validation); MosMedData episodes are re-drawn from a small pool; B2 is a coarse radiograph→CT mapping; significance tests are approximate and unpaired. **This is not clinical validation.**

## Requirementa 

torch>=2.1
torchvision>=0.16
numpy
pandas
scipy
matplotlib
pillow
scikit-learn
jupyter
# optional, only to (re)compute ClinicalBERT embeddings offline:
transformers
