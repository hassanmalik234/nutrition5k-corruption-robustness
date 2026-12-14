"""
Reproducible Training, 19-Corruption Evaluation, and Multi-Seed Replication Script
for Nutrition5k Overhead RGB Nutritional Regression Robustness.

Supports single-seed replication (seed=42) or multi-seed replication (e.g., --seeds 42 123 456)
to compute mean +/- std across random seeds as requested by IEEE Reviewers.

Usage (e.g. in Google Colab with Nutrition5k subset prepared):
    python scripts/run_multiseed_colab.py \
        --data-dir /content/drive/MyDrive/Nutrition_Robustness_Research/dataset \
        --image-cache /content/drive/MyDrive/Nutrition_Robustness_Research/image_cache \
        --drive-project-dir /content/drive/MyDrive/Nutrition_Robustness_Research \
        --output-dir /content/drive/MyDrive/Nutrition_Robustness_Research/multiseed_outputs \
        --seeds 42 123 456 \
        --use-existing-seed42
"""

import argparse
import gc
import json
import os
import pathlib
import random
import sys
import zipfile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.augmentations import make_ablation_map_fn, robustness_augmentation
from src.corruptions import CORRUPTION_BENCHMARK, apply_corruption, get_corruption_family
from src.model import TARGET_COLUMNS, build_nutrition_model, unfreeze_top_layers

MODEL_ORDER = [
    "A0 Clean Baseline",
    "Phase-3 Robust",
    "A1 Light",
    "A2 Moderate",
    "A3 Strong",
]

EXISTING_SEED42_REL_PATHS = {
    "A0 Clean Baseline": pathlib.Path("models/baseline/baseline_phase2_finetuned_best.keras"),
    "Phase-3 Robust": pathlib.Path("models/robustness_enhanced/robustness_enhanced_best.keras"),
    "A1 Light": pathlib.Path("models/ablation/A1_light_best.keras"),
    "A2 Moderate": pathlib.Path("models/ablation/A2_moderate_best.keras"),
    "A3 Strong": pathlib.Path("models/ablation/A3_strong_best.keras"),
}

CORRUPTION_FAMILIES = [
    "Gaussian Blur",
    "Gaussian Noise",
    "Brightness",
    "Contrast",
    "JPEG",
    "Resolution",
]


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def clear_tf_session() -> None:
    tf.keras.backend.clear_session()
    gc.collect()


def load_image_tf(path: tf.Tensor, label: tf.Tensor):
    raw = tf.io.read_file(path)
    img = tf.image.decode_png(raw, channels=3)
    img = tf.image.resize(img, [224, 224])
    return tf.cast(img, tf.float32), label


def build_base_ds(
    df: pd.DataFrame,
    image_dir: pathlib.Path,
    norm_stats: dict,
    cache_in_ram: bool = True,
) -> tf.data.Dataset:
    paths = [str(image_dir / f"{did}.png") for did in df["dish_id"].astype(str)]
    y = np.stack(
        [
            (df[t].to_numpy(dtype=np.float32) - norm_stats[t]["mean"]) / norm_stats[t]["std"]
            for t in TARGET_COLUMNS
        ],
        axis=1,
    )
    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    ds = ds.map(load_image_tf, num_parallel_calls=tf.data.AUTOTUNE)
    if cache_in_ram:
        ds = ds.cache()
    return ds


def preload_test_images(test_df: pd.DataFrame, test_img_dir: pathlib.Path) -> List[Image.Image]:
    """Preload and resize the 524 held-out test PIL images once into RAM."""
    images: List[Image.Image] = []
    for did in test_df["dish_id"].astype(str):
        img_path = pathlib.Path(test_img_dir) / f"{did}.png"
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        images.append(im)
    return images


def evaluate_models_unified(
    model_paths: Dict[str, pathlib.Path],
    test_df: pd.DataFrame,
    test_images: List[Image.Image],
    norm_stats: dict,
    batch_size: int = 32,
) -> pd.DataFrame:
    """
    Evaluate all 5 models for a seed across Clean + 19 corruptions.
    Generates each 524x224x224x3 float32 condition batch ONCE (with fixed test noise seed=42),
    runs predictions across all 5 models, and frees the batch immediately.
    """
    means = np.array([norm_stats[t]["mean"] for t in TARGET_COLUMNS], dtype=np.float32)
    stds = np.array([norm_stats[t]["std"] for t in TARGET_COLUMNS], dtype=np.float32)
    y_true = test_df[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    test_means = y_true.mean(axis=0)

    loaded_models: Dict[str, tf.keras.Model] = {}
    for model_name in MODEL_ORDER:
        m_path = model_paths[model_name]
        print(f"  Loading model for evaluation [{model_name}]: {m_path}")
        loaded_models[model_name] = tf.keras.models.load_model(m_path, compile=False)

    records = []
    conditions = [("Clean", "clean", 0.0)] + CORRUPTION_BENCHMARK
    for cond_idx, (cond_name, kind, val) in enumerate(conditions, 1):
        print(f"  Evaluating condition {cond_idx}/{len(conditions)}: {cond_name}")
        if kind == "clean":
            x = np.stack([np.asarray(im, dtype=np.float32) for im in test_images], axis=0)
        else:
            x = np.stack(
                [
                    np.asarray(apply_corruption(im, kind, val, seed=42), dtype=np.float32)
                    for im in test_images
                ],
                axis=0,
            )

        family = get_corruption_family(cond_name)
        for model_name in MODEL_ORDER:
            model = loaded_models[model_name]
            pred_norm = model.predict(x, batch_size=batch_size, verbose=0)
            y_pred = pred_norm * stds + means
            for i, target_name in enumerate(TARGET_COLUMNS):
                mae = float(mean_absolute_error(y_true[:, i], y_pred[:, i]))
                rmse = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
                r2 = float(r2_score(y_true[:, i], y_pred[:, i]))
                pmae = mae / float(test_means[i]) * 100.0
                records.append(
                    {
                        "Model": model_name,
                        "Condition": cond_name,
                        "Family": family,
                        "Target": target_name,
                        "MAE": mae,
                        "RMSE": rmse,
                        "R2": r2,
                        "PMAE": pmae,
                    }
                )
        del x
        gc.collect()

    loaded_models.clear()
    clear_tf_session()
    return pd.DataFrame(records)


def make_callbacks(path: pathlib.Path, lr_patience: int) -> list:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=lr_patience,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
    ]


def is_valid_seed_csv(csv_path: pathlib.Path) -> bool:
    if not csv_path.exists():
        return False
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return False
    expected_rows = len(MODEL_ORDER) * (1 + len(CORRUPTION_BENCHMARK)) * len(TARGET_COLUMNS)
    if len(df) != expected_rows:
        return False
    return (
        set(df["Model"].unique()) == set(MODEL_ORDER)
        and set(df["Target"].unique()) == set(TARGET_COLUMNS)
        and df["Condition"].nunique() == 1 + len(CORRUPTION_BENCHMARK)
    )


def resolve_existing_seed42_paths(drive_project_dir: Optional[pathlib.Path]) -> Optional[Dict[str, pathlib.Path]]:
    if drive_project_dir is None:
        return None
    resolved = {k: drive_project_dir / rel for k, rel in EXISTING_SEED42_REL_PATHS.items()}
    missing = [str(p) for p in resolved.values() if not p.exists()]
    if missing:
        print(f"Existing Seed-42 checkpoints incomplete (missing {len(missing)} files): {missing}")
        return None
    return resolved


def run_seed(
    seed: int,
    data_dir: pathlib.Path,
    image_cache: pathlib.Path,
    out_dir: pathlib.Path,
    test_df: pd.DataFrame,
    test_images: List[Image.Image],
    norm_stats: dict,
    batch_size: int = 32,
    use_existing_seed42: bool = False,
    drive_project_dir: Optional[pathlib.Path] = None,
) -> pd.DataFrame:
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    seed_csv = seed_dir / "full_results.csv"

    if is_valid_seed_csv(seed_csv):
        print(f"\n[Seed {seed}] Found complete cached results at {seed_csv}; skipping training/eval.")
        df_cached = pd.read_csv(seed_csv)
        df_cached["Seed"] = seed
        return df_cached

    if seed == 42 and use_existing_seed42:
        existing_paths = resolve_existing_seed42_paths(drive_project_dir)
        if existing_paths is not None:
            print(f"\n[Seed 42] Evaluating existing verified checkpoints from {drive_project_dir}...")
            df_42 = evaluate_models_unified(existing_paths, test_df, test_images, norm_stats, batch_size)
            df_42["Seed"] = 42
            df_42.to_csv(seed_csv, index=False)
            print(f"[Seed 42] Saved unified evaluation to {seed_csv}")
            return df_42
        print("\n[Seed 42] Existing checkpoints not found; training Seed 42 from scratch.")

    print(f"\n================ TRAINING SEED {seed} ================")
    set_global_seed(seed)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")

    train_base = build_base_ds(train_df, image_cache / "train", norm_stats, cache_in_ram=True)
    val_ds = (
        build_base_ds(val_df, image_cache / "validation", norm_stats, cache_in_ram=True)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Warm RAM caches once before training phases
    print(f"[Seed {seed}] Warming RAM cache for {len(train_df)} train and {len(val_df)} val images...")
    _ = sum(1 for _ in train_base)
    _ = sum(1 for _ in val_ds)

    model_paths: Dict[str, pathlib.Path] = {}

    # Phase 1: Frozen backbone head warmup (Table IV: Adam 1e-3, Plateau patience=3, max 30 ep)
    p1_path = seed_dir / "baseline_phase1.keras"
    if not p1_path.exists():
        print(f"[Seed {seed}] Phase 1: Head warmup...")
        clean_train_ds = (
            train_base.shuffle(len(train_df), seed=seed, reshuffle_each_iteration=True)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        p1_model = build_nutrition_model(trainable_backbone=False)
        p1_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
        p1_model.fit(
            clean_train_ds,
            validation_data=val_ds,
            epochs=30,
            callbacks=make_callbacks(p1_path, lr_patience=3),
            verbose=1,
        )
        del p1_model
        clear_tf_session()

    # Phase 2: Baseline clean fine-tuning A0 (Table IV: Adam 1e-5, Plateau patience=2, max 20 ep)
    a0_path = seed_dir / "A0_baseline.keras"
    if not a0_path.exists():
        print(f"[Seed {seed}] Phase 2: Clean fine-tuning (A0)...")
        clean_train_ds = (
            train_base.shuffle(len(train_df), seed=seed, reshuffle_each_iteration=True)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        a0_model = tf.keras.models.load_model(p1_path)
        a0_model = unfreeze_top_layers(a0_model, unfreeze_last_n=40)
        a0_model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="mse", metrics=["mae"])
        a0_model.fit(
            clean_train_ds,
            validation_data=val_ds,
            epochs=20,
            callbacks=make_callbacks(a0_path, lr_patience=2),
            verbose=1,
        )
        del a0_model
        clear_tf_session()
    model_paths["A0 Clean Baseline"] = a0_path

    # Phase 3: Mutually-exclusive tf.case robust training (Table IV: Adam 5e-6, Plateau patience=2, max 30 ep)
    rob_path = seed_dir / "Phase3_Robust.keras"
    if not rob_path.exists():
        print(f"[Seed {seed}] Phase 3: Mutually-exclusive tf.case Robust training...")
        robust_train_ds = (
            train_base.shuffle(len(train_df), seed=seed, reshuffle_each_iteration=True)
            .map(lambda img, y: (robustness_augmentation(img), y), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        rob_model = tf.keras.models.load_model(a0_path)
        rob_model.compile(optimizer=tf.keras.optimizers.Adam(5e-6), loss="mse", metrics=["mae"])
        rob_model.fit(
            robust_train_ds,
            validation_data=val_ds,
            epochs=30,
            callbacks=make_callbacks(rob_path, lr_patience=2),
            verbose=1,
        )
        del rob_model
        clear_tf_session()
    model_paths["Phase-3 Robust"] = rob_path

    # Phase 4: Compositional ablation A1 (light), A2 (moderate), A3 (strong)
    # Table IV: Adam 5e-6, Plateau patience=2, max 20 ep
    for level, label in [("light", "A1 Light"), ("moderate", "A2 Moderate"), ("strong", "A3 Strong")]:
        m_path = seed_dir / f"{label.replace(' ', '_')}.keras"
        if not m_path.exists():
            print(f"[Seed {seed}] Phase 4: Training {label}...")
            aug_train_ds = (
                train_base.shuffle(len(train_df), seed=seed, reshuffle_each_iteration=True)
                .map(make_ablation_map_fn(level), num_parallel_calls=tf.data.AUTOTUNE)
                .batch(batch_size)
                .prefetch(tf.data.AUTOTUNE)
            )
            m = tf.keras.models.load_model(a0_path)
            m.compile(optimizer=tf.keras.optimizers.Adam(5e-6), loss="mse", metrics=["mae"])
            m.fit(
                aug_train_ds,
                validation_data=val_ds,
                epochs=20,
                callbacks=make_callbacks(m_path, lr_patience=2),
                verbose=1,
            )
            del m
            clear_tf_session()
        model_paths[label] = m_path

    # Free training caches before unified evaluation
    del train_base, val_ds
    gc.collect()

    print(f"[Seed {seed}] Running unified 20-condition evaluation across all 5 models...")
    seed_results = evaluate_models_unified(model_paths, test_df, test_images, norm_stats, batch_size)
    seed_results["Seed"] = seed
    seed_results.to_csv(seed_csv, index=False)
    print(f"[Seed {seed}] Saved full results to {seed_csv}")
    return seed_results


def _agg_mean_std(series: pd.Series) -> dict:
    arr = series.to_numpy(dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std}


def summarize_and_save(combined: pd.DataFrame, out_dir: pathlib.Path, seeds: List[int]) -> dict:
    combined_path = out_dir / "all_seeds_results.csv"
    combined.to_csv(combined_path, index=False)

    def build_condition_summary(subset_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        # Per-seed, per-model, per-target averages (over conditions in subset)
        per_seed_target = (
            subset_df.groupby(["Seed", "Model", "Target"], as_index=False)
            .agg(MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), R2=("R2", "mean"), PMAE=("PMAE", "mean"))
        )
        # Per-seed, per-model overall averages across 5 targets (and all conditions in subset)
        per_seed_overall = (
            per_seed_target.groupby(["Seed", "Model"], as_index=False)
            .agg(Mean_PMAE=("PMAE", "mean"), Mean_R2=("R2", "mean"))
        )

        rows = []
        nested: Dict[str, dict] = {}
        for model_name in MODEL_ORDER:
            ov = per_seed_overall[per_seed_overall["Model"] == model_name]
            pmae_stats = _agg_mean_std(ov["Mean_PMAE"])
            r2_stats = _agg_mean_std(ov["Mean_R2"])
            row = {
                "Model": model_name,
                "Seeds": len(ov),
                "Mean_PMAE_Mean": round(pmae_stats["mean"], 4),
                "Mean_PMAE_Std": round(pmae_stats["std"], 4),
                "Mean_R2_Mean": round(r2_stats["mean"], 4),
                "Mean_R2_Std": round(r2_stats["std"], 4),
            }
            targets_dict = {}
            for t in TARGET_COLUMNS:
                sub_t = per_seed_target[(per_seed_target["Model"] == model_name) & (per_seed_target["Target"] == t)]
                t_mae = _agg_mean_std(sub_t["MAE"])
                t_pmae = _agg_mean_std(sub_t["PMAE"])
                t_r2 = _agg_mean_std(sub_t["R2"])
                row[f"{t}_MAE_Mean"] = round(t_mae["mean"], 4)
                row[f"{t}_MAE_Std"] = round(t_mae["std"], 4)
                row[f"{t}_PMAE_Mean"] = round(t_pmae["mean"], 4)
                row[f"{t}_PMAE_Std"] = round(t_pmae["std"], 4)
                targets_dict[t] = {
                    "mae_mean": round(t_mae["mean"], 4),
                    "mae_std": round(t_mae["std"], 4),
                    "pmae_mean": round(t_pmae["mean"], 4),
                    "pmae_std": round(t_pmae["std"], 4),
                    "r2_mean": round(t_r2["mean"], 4),
                    "r2_std": round(t_r2["std"], 4),
                }
            rows.append(row)
            per_seed_map = {
                int(r["Seed"]): {
                    "mean_pmae": round(float(r["Mean_PMAE"]), 4),
                    "mean_r2": round(float(r["Mean_R2"]), 4),
                }
                for _, r in ov.sort_values("Seed").iterrows()
            }
            nested[model_name] = {
                "mean_pmae_mean": round(pmae_stats["mean"], 4),
                "mean_pmae_std": round(pmae_stats["std"], 4),
                "mean_r2_mean": round(r2_stats["mean"], 4),
                "mean_r2_std": round(r2_stats["std"], 4),
                "per_seed": per_seed_map,
                "targets": targets_dict,
            }
        return pd.DataFrame(rows), nested

    clean_df = combined[combined["Condition"] == "Clean"]
    corr_df = combined[combined["Condition"] != "Clean"]

    clean_summary_df, clean_nested = build_condition_summary(clean_df)
    corr_summary_df, corr_nested = build_condition_summary(corr_df)

    clean_summary_df.to_csv(out_dir / "multiseed_clean_summary.csv", index=False)
    corr_summary_df.to_csv(out_dir / "multiseed_19corr_summary.csv", index=False)

    # Family R2 summary across seeds
    per_seed_fam = (
        corr_df.groupby(["Seed", "Model", "Family"], as_index=False)
        .agg(Mean_R2=("R2", "mean"), Mean_PMAE=("PMAE", "mean"))
    )
    fam_rows = []
    fam_nested: Dict[str, dict] = {}
    for model_name in MODEL_ORDER:
        fam_nested[model_name] = {}
        for fam in CORRUPTION_FAMILIES:
            sub = per_seed_fam[(per_seed_fam["Model"] == model_name) & (per_seed_fam["Family"] == fam)]
            r2_s = _agg_mean_std(sub["Mean_R2"])
            pmae_s = _agg_mean_std(sub["Mean_PMAE"])
            fam_rows.append(
                {
                    "Model": model_name,
                    "Family": fam,
                    "Mean_R2_Mean": round(r2_s["mean"], 4),
                    "Mean_R2_Std": round(r2_s["std"], 4),
                    "Mean_PMAE_Mean": round(pmae_s["mean"], 4),
                    "Mean_PMAE_Std": round(pmae_s["std"], 4),
                }
            )
            fam_nested[model_name][fam] = {
                "r2_mean": round(r2_s["mean"], 4),
                "r2_std": round(r2_s["std"], 4),
                "pmae_mean": round(pmae_s["mean"], 4),
                "pmae_std": round(pmae_s["std"], 4),
            }
    fam_summary_df = pd.DataFrame(fam_rows)
    fam_summary_df.to_csv(out_dir / "multiseed_family_r2_summary.csv", index=False)

    # Paired Wilcoxon & sign tests on multi-seed mean family R2 and per-seed A3 vs A0
    a0_fam_means = np.array([fam_nested["A0 Clean Baseline"][f]["r2_mean"] for f in CORRUPTION_FAMILIES])
    family_tests = {}
    for model_name in MODEL_ORDER:
        if model_name == "A0 Clean Baseline":
            continue
        m_fam_means = np.array([fam_nested[model_name][f]["r2_mean"] for f in CORRUPTION_FAMILIES])
        diff = m_fam_means - a0_fam_means
        wins = int((diff > 0).sum())
        w_res = stats.wilcoxon(diff) if np.any(diff != 0) else None
        s_res = stats.binomtest(wins, len(CORRUPTION_FAMILIES), p=0.5, alternative="two-sided")
        family_tests[model_name] = {
            "family_wins_vs_a0": wins,
            "family_total": len(CORRUPTION_FAMILIES),
            "mean_delta_r2": round(float(diff.mean()), 4),
            "wilcoxon_p": round(float(w_res.pvalue), 4) if w_res is not None else 1.0,
            "sign_p": round(float(s_res.pvalue), 4),
        }

    # Per-seed A3 vs A0 family wins and condition-target wins (95 pairs per seed)
    per_seed_comparisons = {}
    for s in sorted(seeds):
        s_corr = corr_df[corr_df["Seed"] == s]
        piv_pmae = s_corr.pivot(index=["Condition", "Target"], columns="Model", values="PMAE")
        piv_r2 = s_corr.pivot(index=["Condition", "Target"], columns="Model", values="R2")
        p3_wins = int((piv_pmae["Phase-3 Robust"] < piv_pmae["A0 Clean Baseline"]).sum())
        a3_wins = int((piv_pmae["A3 Strong"] < piv_pmae["A0 Clean Baseline"]).sum())
        p3_binom = stats.binomtest(p3_wins, len(piv_pmae), p=0.5, alternative="two-sided")
        a3_binom = stats.binomtest(a3_wins, len(piv_pmae), p=0.5, alternative="two-sided")

        s_fam = per_seed_fam[per_seed_fam["Seed"] == s].pivot(index="Family", columns="Model", values="Mean_R2")
        a3_fam_diff = (s_fam["A3 Strong"] - s_fam["A0 Clean Baseline"]).to_numpy(dtype=np.float64)
        a3_fam_wins = int((a3_fam_diff > 0).sum())
        a3_fam_w = stats.wilcoxon(a3_fam_diff) if np.any(a3_fam_diff != 0) else None
        per_seed_comparisons[int(s)] = {
            "phase3_vs_a0_pair_wins": p3_wins,
            "phase3_pair_total": int(len(piv_pmae)),
            "phase3_binomial_p": round(float(p3_binom.pvalue), 4),
            "a3_vs_a0_pair_wins": a3_wins,
            "a3_pair_total": int(len(piv_pmae)),
            "a3_binomial_p": round(float(a3_binom.pvalue), 4),
            "a3_vs_a0_family_r2_wins": a3_fam_wins,
            "a3_family_wilcoxon_p": round(float(a3_fam_w.pvalue), 4) if a3_fam_w is not None else 1.0,
            "a3_mean_delta_r2": round(float(piv_r2["A3 Strong"].mean() - piv_r2["A0 Clean Baseline"].mean()), 4),
        }

    report = {
        "seeds": [int(s) for s in seeds],
        "clean_summary": clean_nested,
        "corr19_summary": corr_nested,
        "family_r2_summary": fam_nested,
        "multiseed_family_tests_vs_a0": family_tests,
        "per_seed_comparisons": per_seed_comparisons,
    }
    report_path = out_dir / "multiseed_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    bundle_path = out_dir / "multiseed_results_bundle.zip"
    bundle_files = [
        "all_seeds_results.csv",
        "multiseed_clean_summary.csv",
        "multiseed_19corr_summary.csv",
        "multiseed_family_r2_summary.csv",
        "multiseed_report.json",
    ]
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in bundle_files:
            fpath = out_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)

    print("\n=== MULTI-SEED CLEAN SUMMARY ===")
    print(clean_summary_df[["Model", "Seeds", "Mean_PMAE_Mean", "Mean_PMAE_Std", "Mean_R2_Mean", "Mean_R2_Std"]].to_string(index=False))
    print("\n=== MULTI-SEED 19-CORRUPTION SUMMARY ===")
    print(corr_summary_df[["Model", "Seeds", "Mean_PMAE_Mean", "Mean_PMAE_Std", "Mean_R2_Mean", "Mean_R2_Std"]].to_string(index=False))
    print(f"\nSaved bundle: {bundle_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed replication for Nutrition5k corruption robustness.")
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--image-cache", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("./multiseed_outputs"))
    parser.add_argument("--drive-project-dir", type=pathlib.Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--use-existing-seed42",
        action="store_true",
        help="Evaluate existing Seed-42 Drive checkpoints on the unified benchmark instead of retraining Seed 42.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(args.data_dir / "test.csv")
    norm_df = pd.read_csv(args.data_dir / "target_normalization.csv")
    norm_stats = {r["target"]: {"mean": float(r["mean"]), "std": float(r["std"])} for _, r in norm_df.iterrows()}

    print(f"Preloading {len(test_df)} held-out test images from {args.image_cache / 'test'}...")
    test_images = preload_test_images(test_df, args.image_cache / "test")
    print(f"Loaded {len(test_images)} test images into RAM.")

    frames = []
    for seed in args.seeds:
        df_seed = run_seed(
            seed=seed,
            data_dir=args.data_dir,
            image_cache=args.image_cache,
            out_dir=args.output_dir,
            test_df=test_df,
            test_images=test_images,
            norm_stats=norm_stats,
            batch_size=args.batch_size,
            use_existing_seed42=args.use_existing_seed42,
            drive_project_dir=args.drive_project_dir,
        )
        frames.append(df_seed)

    combined = pd.concat(frames, ignore_index=True)
    summarize_and_save(combined, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
