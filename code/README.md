# Robust Food Image Nutritional Regression (IEEE Paper ID 254)

Reproducible codebase, verification suite, figure-generation pipeline, and verified 3-seed replication artifacts for:

> **Evaluating Robust Deep Neural Networks for Nutritional Estimation from Food Images Under Real-World Image Quality Variations**  
> Muhammad Hassan Malik\*, Tajamul Shahzad, Ghulam Zain Ul Abidin Rind  
> Faculty of Computing & Department of Data Science, Riphah International University, Islamabad, Pakistan  
> **Public Repository:** https://github.com/hassanmalik234/nutrition5k-corruption-robustness

## Directory Structure

```text
code/
├── README.md
├── requirements.txt
├── verified_metrics.json
├── multiseed_results/
│   ├── all_seeds_results.csv          # 1,500 rows across seeds 42, 123, 456
│   ├── multiseed_clean_summary.csv
│   ├── multiseed_19corr_summary.csv
│   ├── multiseed_family_r2_summary.csv
│   └── multiseed_report.json
├── src/
│   ├── model.py                       # EfficientNetB0 + dense multi-output regression head (4,378,792 params)
│   ├── augmentations.py               # Phase-3 tf.case policy + Phase-4 compositional A1/A2/A3 pipelines
│   └── corruptions.py                 # 19-condition synthetic benchmark across 6 corruption families
└── scripts/
    ├── verify_all_metrics.py          # Recomputes & asserts single-seed + 3-seed PMAE, MAE, R², & tests
    ├── generate_figures.py            # Generates 300-DPI IEEE analytical figures (incl. Fig. 10)
    ├── run_multiseed_colab.py         # Ready-to-run single- or multi-seed (--seeds 42 123 456) Colab runner
    └── run_multiseed_colab.ipynb      # Self-contained 4-cell Colab T4 GPU notebook
```

## Quick Start

### 1. Verify All Paper Numbers (Single-Seed & 3-Seed)
```bash
pip install -r code/requirements.txt
python code/scripts/verify_all_metrics.py
```

This verifies the recovered test-set target means (`n = 524` dishes) from `notebooks/nutrition_robustness_research_executed.ipynb`, clean and 19-corruption Percentage MAE (`PMAE`), paired bootstrap 95% confidence intervals, exact binomial sign tests, paired Wilcoxon signed-rank tests, and all 3-seed (`42, 123, 456`) summaries in `code/multiseed_results/`, saving `code/verified_metrics.json`.

### 2. Replicate Training & Multi-Seed Evaluation (Colab GPU Recommended)
Upload `code/scripts/run_multiseed_colab.ipynb` directly to Google Colab with a **T4 GPU** runtime, or run:

```bash
python code/scripts/run_multiseed_colab.py \
    --data-dir /content/drive/MyDrive/Nutrition_Robustness_Research/dataset \
    --image-cache /content/drive/MyDrive/Nutrition_Robustness_Research/image_cache \
    --drive-project-dir /content/drive/MyDrive/Nutrition_Robustness_Research \
    --output-dir /content/drive/MyDrive/Nutrition_Robustness_Research/multiseed_outputs \
    --seeds 42 123 456 \
    --use-existing-seed42
```

## Key Findings (3-Seed Replication: Seeds 42, 123, 456)

- **Phase-3 Robust (`tf.case`, converged):** `28.99 ± 0.19%` clean PMAE, `44.08 ± 1.03%` 19-corruption PMAE (vs. A0 `48.42 ± 2.18%`), `R² = 0.5725 ± 0.0203` (vs. `0.4816 ± 0.0439`), winning `6/6` corruption families (`p = 0.0312`) and `87–90/95` pairs per seed (`p < 1e-11`).
- **A3 Strong (corruption-agnostic):** Consistently outperforms A0 across all 3 seeds (`47.17 ± 1.56%` 19-corruption PMAE; `R² = 0.5040 ± 0.0317`) without ever seeing blur, resolution downscaling, brightness, or JPEG during training.
