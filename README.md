# Evaluating Robust Deep Neural Networks for Nutritional Estimation from Food Images Under Real-World Image Quality Variations

Official source code, metric verification suite, figure-generation pipeline, executed research notebooks, and verified 3-seed replication artifacts for **IEEE Paper ID 254**.

- **Authors:** Muhammad Hassan Malik\*, Tajamul Shahzad, and Ghulam Zain Ul Abidin Rind
- **Affiliation:** Faculty of Computing & Department of Data Science, Riphah International University, Islamabad, Pakistan
- **Repository:** https://github.com/hassanmalik234/nutrition5k-corruption-robustness

## Overview

This repository provides a reproducible evaluation of multi-output nutritional regression (mass, calories, protein, fat, and carbohydrate) using a fixed 4,378,792-parameter **EfficientNetB0 + ANN** architecture on a verified **3,490-dish** overhead-RGB subset of **Nutrition5k** (`2,443` train / `523` validation / `524` held-out test dishes, zero dish-ID overlap) across **clean images and 19 synthetic corruptions spanning 6 families** (`Gaussian Blur`, `Gaussian Noise`, `Brightness`, `Contrast`, `JPEG Compression`, and `Spatial Resolution`).

Using scale-free **Percentage MAE (PMAE)** and non-parametric tests (10,000-resample paired bootstrap, exact binomial sign test, and paired Wilcoxon signed-rank test), we evaluate both the archived single-seed diagnostic comparison and a full **three-seed replication (seeds 42, 123, and 456)** comparing mutually-exclusive `tf.case` corruption sampling (**Phase-3 Robust**) against unified compositional augmentation (**A1 Light**, **A2 Moderate**, **A3 Strong**).

## Repository Structure

```text
nutrition5k-corruption-robustness/
├── README.md
├── .gitignore
├── Revised_IEEE_Paper.tex                            # Revised IEEE LaTeX manuscript (incl. Section V-G, Table XII, Fig. 10)
├── Revised_IEEE_Paper.pdf                            # Compiled revised IEEE manuscript PDF
├── Response_to_Reviewers.pdf                         # Point-by-point response to IEEE reviewers
├── nutrition_robustness_research_code.ipynb          # Clean analytical & verification notebook
├── notebooks/
│   └── nutrition_robustness_research_executed.ipynb  # Original executed Colab research notebook (98 cells)
├── figures/                                          # 300-DPI IEEE publication figures (Figs. 1–10)
└── code/
    ├── README.md
    ├── requirements.txt
    ├── verified_metrics.json                         # Machine-verified single-seed & 3-seed summary metrics
    ├── multiseed_results/                            # Complete 3-seed (42, 123, 456) evaluation CSVs & JSON
    │   ├── all_seeds_results.csv                     # 1,500 rows (3 seeds x 5 models x 20 conditions x 5 targets)
    │   ├── multiseed_clean_summary.csv
    │   ├── multiseed_19corr_summary.csv
    │   ├── multiseed_family_r2_summary.csv
    │   └── multiseed_report.json
    ├── src/
    │   ├── model.py                                  # EfficientNetB0 + ANN regression architecture (4,378,792 params)
    │   ├── augmentations.py                          # Phase-3 tf.case & Phase-4 compositional A1–A3 policies
    │   └── corruptions.py                            # 19-condition synthetic benchmark across 6 families
    └── scripts/
        ├── verify_all_metrics.py                     # Programmatically verifies single-seed & 3-seed metrics + tests
        ├── generate_figures.py                       # Regenerates 300-DPI analytical figures (Figs. 1, 4, 6, 8, 9, 10)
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
- 3-Seed Results Report: [code/multiseed_results/multiseed_report.json](code/multiseed_results/multiseed_report.json)
- Colab Multi-Seed Notebook: [code/scripts/run_multiseed_colab.ipynb](code/scripts/run_multiseed_colab.ipynb)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r code/requirements.txt
```

### 2. Verify All Manuscript Metrics (Single-Seed & 3-Seed)

Recomputes and asserts all held-out test means (`n = 524`), clean & 19-corruption PMAE values, paired bootstrap CIs, exact binomial sign tests, paired Wilcoxon tests, and all 1,500 rows of the 3-seed replication (`seeds 42, 123, 456`):

```bash
python code/scripts/verify_all_metrics.py
```

### 3. Regenerate Publication Figures

```bash
python code/scripts/generate_figures.py
```

### 4. Replicate Training & Multi-Seed Evaluation (Colab GPU Recommended)

Upload [code/scripts/run_multiseed_colab.ipynb](code/scripts/run_multiseed_colab.ipynb) to Google Colab with a **T4 GPU** runtime, or run:

```bash
python code/scripts/run_multiseed_colab.py \
    --data-dir /content/drive/MyDrive/Nutrition_Robustness_Research/dataset \
    --image-cache /content/drive/MyDrive/Nutrition_Robustness_Research/image_cache \
    --drive-project-dir /content/drive/MyDrive/Nutrition_Robustness_Research \
    --output-dir /content/drive/MyDrive/Nutrition_Robustness_Research/multiseed_outputs \
    --seeds 42 123 456 \
    --use-existing-seed42
```

## Verified Results Summary

### Three-Seed Replication (Seeds 42, 123, 456; Unified 20-Condition Benchmark, Test $n = 524$)

| Model Variant | Clean Mean PMAE (%) | Clean Mean $R^2$ | 19-Corr. Mean PMAE (%) | 19-Corr. Mean $R^2$ | Family $R^2$ Wins vs. A0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A0 Clean Baseline** | $29.27 \pm 0.22$ | $0.7986 \pm 0.0080$ | $48.42 \pm 2.18$ | $0.4816 \pm 0.0439$ | — (Ref.) |
| **Phase-3 Robust (`tf.case`)** | **$28.99 \pm 0.19$** | **$0.8064 \pm 0.0064$** | **$44.08 \pm 1.03$** | **$0.5725 \pm 0.0203$** | **6/6 (Wilcoxon $p = 0.031$)** |
| **A1 Light Ablation** | $29.30 \pm 0.15$ | $0.8001 \pm 0.0056$ | $48.17 \pm 2.12$ | $0.4880 \pm 0.0444$ | 5/6 ($p = 0.313$) |
| **A2 Moderate Ablation** | $29.55 \pm 0.14$ | $0.7968 \pm 0.0025$ | $48.24 \pm 2.00$ | $0.4863 \pm 0.0422$ | 5/6 ($p = 0.063$) |
| **A3 Strong (Agnostic)** | $29.47 \pm 0.16$ | $0.7956 \pm 0.0065$ | $47.17 \pm 1.56$ | $0.5040 \pm 0.0317$ | 3/6 ($p = 0.563$) |

- **When degradations are anticipated & training converges fully:** Phase-3 `tf.case` wins `6/6` corruption families (`p = 0.031`) and `87–90/95` condition–target pairs per seed (`p < 10^{-11}`), cutting 19-corruption PMAE variance by more than half vs. A0 (`1.03 pp` vs. `2.18 pp`).
- **When blur/downscaling are unseen at training time:** Compositional **A3 Strong** consistently improves over A0 in all 3 seeds (`47.17 ± 1.56%` vs. `48.42 ± 2.18%` PMAE; Blur $R^2$ `0.0125 -> 0.1051`, Resolution $R^2$ `0.2189 -> 0.2764`).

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
