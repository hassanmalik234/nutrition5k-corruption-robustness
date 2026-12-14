# Evaluating Robust Deep Neural Networks for Nutritional Estimation from Food Images Under Real-World Image Quality Variations

Official source code, metric verification suite, figure-generation pipeline, executed research notebooks, and multi-seed Colab replication scripts for **IEEE Paper ID 254**.

- **Authors:** Muhammad Hassan Malik\*, Tajamul Shahzad, and Ghulam Zain Ul Abidin Rind
- **Affiliation:** Faculty of Computing & Department of Data Science, Riphah International University, Islamabad, Pakistan
- **Repository:** https://github.com/hassanmalik234/nutrition5k-corruption-robustness

## Overview

This repository provides a reproducible evaluation of multi-output nutritional regression (mass, calories, protein, fat, and carbohydrate) using a fixed 4,378,792-parameter **EfficientNetB0 + ANN** architecture on a verified **3,490-dish** overhead-RGB subset of **Nutrition5k** (`2,443` train / `523` validation / `524` held-out test dishes, zero dish-ID overlap) across **clean images and 19 synthetic corruptions spanning 6 families** (`Gaussian Blur`, `Gaussian Noise`, `Brightness`, `Contrast`, `JPEG Compression`, and `Spatial Resolution`).

Using scale-free **Percentage MAE (PMAE)** and non-parametric tests (10,000-resample paired bootstrap, exact binomial sign test, and paired Wilcoxon signed-rank test), we compare mutually-exclusive `tf.case` corruption sampling (**Phase-3 Robust**) against unified compositional augmentation policies (**A1 Light**, **A2 Moderate**, **A3 Strong**), designating **A3 Strong** as the recommended final deployment model.

## Repository Structure

```text
nutrition5k-corruption-robustness/
├── README.md
├── .gitignore
├── Revised_IEEE_Paper.tex                            # Revised 11-page IEEE LaTeX manuscript
├── Revised_IEEE_Paper.pdf                            # Compiled revised IEEE manuscript PDF
├── Response_to_Reviewers.pdf                         # Point-by-point response to IEEE reviewers
├── nutrition_robustness_research_code.ipynb          # Clean analytical & verification notebook
├── notebooks/
│   └── nutrition_robustness_research_executed.ipynb  # Original executed Colab research notebook (98 cells)
├── figures/                                          # 300-DPI IEEE publication figures (Figs. 1–9)
└── code/
    ├── README.md
    ├── requirements.txt
    ├── verified_metrics.json                         # Machine-verified summary metrics & test results
    ├── src/
    │   ├── model.py                                  # EfficientNetB0 + ANN regression architecture (4,378,792 params)
    │   ├── augmentations.py                          # Phase-3 tf.case & Phase-4 compositional A1–A3 policies
    │   └── corruptions.py                            # 19-condition synthetic benchmark across 6 families
    └── scripts/
        ├── verify_all_metrics.py                     # Programmatically verifies PMAE, MAE, R², bootstrap, & tests
        ├── generate_figures.py                       # Regenerates 300-DPI analytical figures (Figs. 1, 4, 6, 8, 9)
        ├── run_multiseed_colab.py                    # Single- or multi-seed (--seeds 42 123 456) Colab runner
        └── run_multiseed_colab.ipynb                 # Self-contained 4-cell Google Colab T4 GPU notebook
```

### Key Project Documents & Modules

- Manuscript LaTeX source: [Revised_IEEE_Paper.tex](Revised_IEEE_Paper.tex)
- Manuscript PDF: [Revised_IEEE_Paper.pdf](Revised_IEEE_Paper.pdf)
- Reviewer Response Letter: [Response_to_Reviewers.pdf](Response_to_Reviewers.pdf)
- Model Architecture: [code/src/model.py](code/src/model.py)
- Augmentation Policies: [code/src/augmentations.py](code/src/augmentations.py)
- Corruption Benchmark: [code/src/corruptions.py](code/src/corruptions.py)
- Verification Suite: [code/scripts/verify_all_metrics.py](code/scripts/verify_all_metrics.py)
- Colab Multi-Seed Notebook: [code/scripts/run_multiseed_colab.ipynb](code/scripts/run_multiseed_colab.ipynb)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r code/requirements.txt
```

### 2. Verify All Manuscript Metrics

Recomputes and asserts all held-out test means (`n = 524`), clean & 19-corruption PMAE values, paired bootstrap CIs, exact binomial sign test (`49/95`, `p = 0.8376`), and paired Wilcoxon tests (`A3` vs. `A0` on `6/6` corruption families, `p = 0.0312`) directly against [notebooks/nutrition_robustness_research_executed.ipynb](notebooks/nutrition_robustness_research_executed.ipynb):

```bash
python code/scripts/verify_all_metrics.py
```

### 3. Regenerate Publication Figures

```bash
python code/scripts/generate_figures.py
```

### 4. Replicate Training & Multi-Seed Evaluation (Colab GPU Recommended)

Upload [code/scripts/run_multiseed_colab.ipynb](code/scripts/run_multiseed_colab.ipynb) to Google Colab with a **T4 GPU** runtime, or run the standalone script against your prepared Nutrition5k overhead-RGB cache (`train.csv`, `validation.csv`, `test.csv`, `target_normalization.csv`, and `image_cache/{train,validation,test}/*.png`):

```bash
python code/scripts/run_multiseed_colab.py \
    --data-dir /content/drive/MyDrive/Nutrition_Robustness_Research/dataset \
    --image-cache /content/drive/MyDrive/Nutrition_Robustness_Research/image_cache \
    --drive-project-dir /content/drive/MyDrive/Nutrition_Robustness_Research \
    --output-dir /content/drive/MyDrive/Nutrition_Robustness_Research/multiseed_outputs \
    --seeds 42 123 456 \
    --use-existing-seed42
```

## Verified Results Summary (Seed 42, Test $n = 524$ Dishes)

| Model Variant | Clean Mean PMAE | Clean Mean $R^2$ | 19-Corr. Mean PMAE | 19-Corr. Mean $R^2$ | Role / Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **A0 Clean Baseline** | 29.00% | 0.8057 | 51.69% (Phase 4) | 0.4022 | Unaugmented Phase-2 reference |
| **Phase-3 Robust (`tf.case`)** | 29.71% | 0.8022 | 46.13% (Phase 3)* | +0.0128 $\Delta R^2$ | Diagnostic contrast ($p = 0.8376$, $-17.10\%$ on noise) |
| **A1 Light Ablation** | 29.48% | 0.8007 | 51.40% (Phase 4) | 0.4078 | Compositional geometric + contrast |
| **A2 Moderate Ablation** | 29.11% | 0.8023 | 51.07% (Phase 4) | 0.4157 | + Always-on Gaussian noise ($\sigma = 7.65$) |
| **A3 Strong (Recommended)** | **29.09%** | **0.8043** | **49.83%** (Phase 4) | **0.4428** | **Final model (`6/6` families improved, Wilcoxon $p = 0.0312$)** |

*\*Note: Phase 3 used an in-memory NumPy/PIL evaluator (`A0` baseline `46.72%` $\to$ `46.13%`) whereas Phase 4 re-decoded PIL images across `A0`–`A3` (`51.69%` $\to$ `49.83%`); each model is compared strictly against its matched `A0` pipeline.*

## Dataset Attribution

The Nutrition5k dataset is publicly maintained by Google Research at https://github.com/google-research-datasets/Nutrition5k.

## Citation

```bibtex
@inproceedings{malik2026nutrition_robustness,
  title     = {Evaluating Robust Deep Neural Networks for Nutritional Estimation from Food Images Under Real-World Image Quality Variations},
  author    = {Malik, Muhammad Hassan and Shahzad, Tajamul and Rind, Ghulam Zain Ul Abidin},
  year      = {2026},
  note      = {IEEE Manuscript ID 254. Code: \url{https://github.com/hassanmalik234/nutrition5k-corruption-robustness}}
}
```
