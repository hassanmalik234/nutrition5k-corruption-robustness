# Robust Food Image Nutritional Regression (IEEE Paper ID 254)

Reproducible codebase, verification suite, and figure-generation pipeline for:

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
├── src/
│   ├── model.py           # EfficientNetB0 + dense multi-output regression head (4,378,792 params)
│   ├── augmentations.py   # Phase-3 tf.case policy + Phase-4 compositional A1/A2/A3 pipelines
│   └── corruptions.py     # 19-condition synthetic benchmark across 6 corruption families
└── scripts/
    ├── verify_all_metrics.py   # Recomputes & asserts all PMAE, MAE, R², bootstrap, and sign/Wilcoxon tests
    ├── generate_figures.py     # Generates 300-DPI IEEE analytical figures
    ├── run_multiseed_colab.py  # Ready-to-run single- or multi-seed (--seeds 42 123 456) Colab runner
    └── run_multiseed_colab.ipynb # Self-contained 4-cell Colab T4 GPU notebook
```

## Quick Start

### 1. Verify All Paper Numbers Against Notebook Outputs
```bash
pip install -r code/requirements.txt
python code/scripts/verify_all_metrics.py
```

This verifies the recovered test-set target means (`n = 524` dishes) from `notebooks/nutrition_robustness_research_executed.ipynb`, clean and 19-corruption Percentage MAE (`PMAE`), paired bootstrap 95% confidence intervals, exact binomial sign test (`49/95`, `p = 0.8376`), and paired Wilcoxon signed-rank tests (`A3` vs `A0`: `6/6` corruption families improved in $R^2$, `p = 0.0312`), saving `code/verified_metrics.json`.

### 2. Replicate Training & Multi-Seed Evaluation (Colab GPU Recommended)
After caching the Nutrition5k overhead RGB split (`train.csv`, `validation.csv`, `test.csv`, `target_normalization.csv`, and `image_cache/{train,validation,test}/*.png`):

```bash
python code/scripts/run_multiseed_colab.py \
    --data-dir /content/drive/MyDrive/Nutrition_Robustness_Research/dataset \
    --image-cache /content/drive/MyDrive/Nutrition_Robustness_Research/image_cache \
    --drive-project-dir /content/drive/MyDrive/Nutrition_Robustness_Research \
    --output-dir /content/drive/MyDrive/Nutrition_Robustness_Research/multiseed_outputs \
    --seeds 42 123 456 \
    --use-existing-seed42
```

Or upload `code/scripts/run_multiseed_colab.ipynb` directly to Google Colab with a T4 GPU runtime.

## Final Model Selection

Among all evaluated models, **A3 Strong** (compositional horizontal flip, $\pm 10\%$ rotation, $\pm 20\%$ zoom, $0.35$ contrast, and Gaussian noise $\sigma = 17.85$ on $[0, 255]$) is designated as the recommended deployment model: it preserves clean accuracy (`29.09%` mean PMAE vs. `29.00%` for A0 Clean Baseline) while lowering 19-corruption mean PMAE from `51.69%` to `49.83%` and improving mean $R^2$ across all 6 corruption families (`0.4022` to `0.4428`, Wilcoxon `p = 0.0312`), even though blur, resolution, brightness, and JPEG corruptions were never seen during A3 training.
