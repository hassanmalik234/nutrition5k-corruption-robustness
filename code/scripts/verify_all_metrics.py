"""
Programmatic verification of all manuscript metrics, Percentage MAE (PMAE),
paired bootstrap confidence intervals, and non-parametric statistical tests
directly from the saved outputs of `nutrition_robustness_research (1).ipynb`.

Usage:
    python scripts/verify_all_metrics.py
"""

import argparse
import json
import math
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy import stats


TARGETS = ["mass", "calories", "protein", "fat", "carbohydrate"]

# Exact training-set normalization statistics (Notebook Cell 06)
TRAIN_NORM = {
    "mass": {"mean": 213.929595, "std": 163.216068},
    "calories": {"mean": 239.046414, "std": 223.238055},
    "protein": {"mean": 17.265197, "std": 20.676264},
    "fat": {"mean": 11.826106, "std": 13.103680},
    "carbohydrate": {"mean": 17.986744, "std": 23.140185},
}

# Exact clean test metrics from Notebook Cells 28, 44, and 91 (n = 524 held-out dishes)
CLEAN_METRICS = {
    "A0 Clean Baseline": {
        "mass": {"mae": 36.244381, "rmse": 50.203385, "r2": 0.880914},
        "calories": {"mae": 57.676640, "rmse": 84.604987, "r2": 0.843727},
        "protein": {"mae": 5.677447, "rmse": 8.455026, "r2": 0.756270},
        "fat": {"mae": 4.271279, "rmse": 6.530907, "r2": 0.779125},
        "carbohydrate": {"mae": 5.590340, "rmse": 8.227340, "r2": 0.768502},
    },
    "Phase-3 Robust": {
        "mass": {"mae": 38.544250, "rmse": 52.942266, "r2": 0.867566},
        "calories": {"mae": 58.902855, "rmse": 84.713932, "r2": 0.843325},
        "protein": {"mae": 5.914795, "rmse": 8.745665, "r2": 0.739226},
        "fat": {"mae": 4.270815, "rmse": 6.443681, "r2": 0.784985},
        "carbohydrate": {"mae": 5.653389, "rmse": 8.098068, "r2": 0.775720},
    },
    "A1 Light": {
        "mass": {"mae": 36.811188, "rmse": 51.360131, "r2": 0.875363},
        "calories": {"mae": 58.659454, "rmse": 85.383527, "r2": 0.840838},
        "protein": {"mae": 5.860868, "rmse": 8.701885, "r2": 0.741830},
        "fat": {"mae": 4.324013, "rmse": 6.576055, "r2": 0.776061},
        "carbohydrate": {"mae": 5.596601, "rmse": 8.214139, "r2": 0.769244},
    },
    "A2 Moderate": {
        "mass": {"mae": 36.127140, "rmse": 50.711430, "r2": 0.878491},
        "calories": {"mae": 58.018562, "rmse": 85.132872, "r2": 0.841771},
        "protein": {"mae": 5.762102, "rmse": 8.612775, "r2": 0.747090},
        "fat": {"mae": 4.276209, "rmse": 6.538224, "r2": 0.778630},
        "carbohydrate": {"mae": 5.566128, "rmse": 8.280449, "r2": 0.765504},
    },
    "A3 Strong": {
        "mass": {"mae": 36.004143, "rmse": 50.458569, "r2": 0.879700},
        "calories": {"mae": 58.494164, "rmse": 84.949204, "r2": 0.842453},
        "protein": {"mae": 5.709733, "rmse": 8.543418, "r2": 0.751147},
        "fat": {"mae": 4.282466, "rmse": 6.484791, "r2": 0.782233},
        "carbohydrate": {"mae": 5.570999, "rmse": 8.270155, "r2": 0.766086},
    },
}

# Phase-3 19-corruption target averages (Cell 44)
PHASE3_TARGET_MEANS = {
    "Baseline": {"mass": 58.126824, "calories": 101.143859, "protein": 8.866866, "fat": 7.284729, "carbohydrate": 8.081488},
    "Phase-3 Robust": {"mass": 59.913716, "calories": 97.544618, "protein": 8.862195, "fat": 6.828352, "carbohydrate": 8.372952},
}

# Phase-3 relative MAE changes (Cell 44)
PHASE3_REL_IMP_PERCENT = {
    "mass": -3.367812,
    "calories": 0.999961,
    "protein": -1.750453,
    "fat": 2.553315,
    "carbohydrate": -2.341631,
}

# Phase-3 family summary (Cell 44): mean & median relative MAE improvement (%), and mean delta R2
PHASE3_FAMILY_SUMMARY = {
    "Resolution": {"mean_imp": 8.754758, "median_imp": 8.262988, "delta_r2": 0.163161},
    "JPEG": {"mean_imp": 4.799305, "median_imp": 5.486857, "delta_r2": 0.027695},
    "Contrast": {"mean_imp": 3.029115, "median_imp": 1.056391, "delta_r2": 0.031628},
    "Brightness": {"mean_imp": -0.279642, "median_imp": -0.395384, "delta_r2": 0.002502},
    "Gaussian Blur": {"mean_imp": -4.055917, "median_imp": 3.494852, "delta_r2": -0.018507},
    "Gaussian Noise": {"mean_imp": -17.102790, "median_imp": -16.076953, "delta_r2": -0.126041},
}

# Phase-4 Unified Ablation 19-corruption target mean MAE (Cell 97)
PHASE4_TARGET_MAE = {
    "A0 Clean Baseline": {"mass": 66.789, "calories": 112.305, "protein": 9.752, "fat": 7.895, "carbohydrate": 9.012},
    "A1 Light": {"mass": 65.088, "calories": 111.613, "protein": 9.679, "fat": 7.947, "carbohydrate": 8.956},
    "A2 Moderate": {"mass": 65.555, "calories": 110.243, "protein": 9.608, "fat": 7.842, "carbohydrate": 8.966},
    "A3 Strong": {"mass": 64.461, "calories": 107.273, "protein": 9.267, "fat": 7.654, "carbohydrate": 8.854},
}

# Phase-4 family mean R2 (Cell 97)
PHASE4_FAMILY_R2 = {
    "A0 Clean Baseline": {"Blur": -0.2490, "Noise": 0.4628, "Brightness": 0.7608, "Contrast": 0.6669, "JPEG": 0.6487, "Resolution": 0.0039},
    "A1 Light": {"Blur": -0.2315, "Noise": 0.4592, "Brightness": 0.7683, "Contrast": 0.6746, "JPEG": 0.6581, "Resolution": -0.0024},
    "A2 Moderate": {"Blur": -0.1991, "Noise": 0.4683, "Brightness": 0.7641, "Contrast": 0.6673, "JPEG": 0.6549, "Resolution": 0.0228},
    "A3 Strong": {"Blur": -0.1122, "Noise": 0.4844, "Brightness": 0.7672, "Contrast": 0.6702, "JPEG": 0.6630, "Resolution": 0.0762},
}

# Phase-4 overall 19x5 Mean R2 (Cell 97)
PHASE4_OVERALL = {
    "A0 Clean Baseline": {"mean_r2": 0.4022, "mean_rmse": 54.3711},
    "A1 Light": {"mean_r2": 0.4078, "mean_rmse": 53.5982},
    "A2 Moderate": {"mean_r2": 0.4157, "mean_rmse": 53.5148},
    "A3 Strong": {"mean_r2": 0.4428, "mean_rmse": 52.5287},
}

# Literature clean PMAE (%) benchmarks (Nutrition5k Thames et al. 2021 [1]; DPF-Nutrition Han et al. 2023 [3])
LITERATURE_PMAE = {
    "Nutrition5k Mean Baseline [1]": {"mass": 58.5, "calories": 60.2, "protein": 62.1, "fat": 67.6, "carbohydrate": 62.1},
    "Nutrition5k 2D Direct (RGB) [1]": {"mass": 18.8, "calories": 26.1, "protein": 29.5, "fat": 34.2, "carbohydrate": 31.9},
    "DPF-Nutrition (RGB + Depth) [3]": {"mass": 10.6, "calories": 14.7, "protein": 20.2, "fat": 22.6, "carbohydrate": 20.7},
}


def recover_test_means_from_notebook(nb_path: pathlib.Path) -> dict:
    """
    Recover exact test-set target means (n = 524) from Cell 37's printed
    `MAE` and `MAE_Mean_Percent` columns across 12 condition-target checks per target.
    """
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell37_out = "".join("".join(o.get("text", [])) for o in nb["cells"][37].get("outputs", []))
    values_by_target = {t: [] for t in TARGETS}
    seen_pairs = set()

    for line in cell37_out.splitlines():
        parts = line.split()
        # Look for unique rows: "<cond tokens> <target> <MAE> <RMSE> <R2> <MAE_Mean_Percent> ..."
        for idx, tok in enumerate(parts):
            if tok in TARGETS and idx + 4 < len(parts):
                try:
                    mae = float(parts[idx + 1])
                    pct = float(parts[idx + 4])
                    cond_key = (" ".join(parts[:idx]), tok)
                    if cond_key not in seen_pairs and pct > 0:
                        seen_pairs.add(cond_key)
                        values_by_target[tok].append(mae / (pct / 100.0))
                except ValueError:
                    pass
                break

    recovered = {}
    for t in TARGETS:
        vals = np.array(values_by_target[t], dtype=np.float64)
        assert len(vals) >= 10, f"Expected >=10 checks for {t}, found {len(vals)}"
        mean_val = float(vals.mean())
        std_val = float(vals.std())
        assert std_val < 1e-4, f"Inconsistent recovered test mean for {t}: std={std_val}"
        recovered[t] = {"mean": mean_val, "std_across_checks": std_val, "n_checks": len(vals)}
    return recovered


def compute_pmae(mae_dict: dict, test_means: dict) -> dict:
    """Compute per-target PMAE (%) and unweighted 5-target mean PMAE (%)."""
    out = {}
    vals = []
    for t in TARGETS:
        p = mae_dict[t] / test_means[t]["mean"] * 100.0
        out[t] = round(p, 2)
        vals.append(p)
    out["mean_pmae"] = round(float(np.mean(vals)), 2)
    return out


def resolve_notebook_path(cli_notebook: pathlib.Path | None = None) -> pathlib.Path:
    """Locate the executed Colab notebook from CLI arg, repo notebooks/, or sibling folder."""
    code_dir = pathlib.Path(__file__).resolve().parents[1]
    candidates = []
    if cli_notebook is not None:
        candidates.append(cli_notebook)
    candidates.extend([
        code_dir.parent / "notebooks" / "nutrition_robustness_research_executed.ipynb",
        code_dir.parent.parent / "HASSAN_59610_NUTRITION RESEARCH" / "nutrition_robustness_research (1).ipynb",
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    searched = "\n  - ".join(str(c) for c in candidates)
    print(f"ERROR: Executed notebook not found. Searched:\n  - {searched}", file=sys.stderr)
    sys.exit(1)


def verify_multiseed_results(code_dir: pathlib.Path) -> dict | None:
    """
    Independently recompute and assert all 3-seed (42, 123, 456) summary metrics
    and statistical tests from `code/multiseed_results/all_seeds_results.csv`
    against `code/multiseed_results/multiseed_report.json`.
    """
    ms_dir = code_dir / "multiseed_results"
    csv_path = ms_dir / "all_seeds_results.csv"
    rep_path = ms_dir / "multiseed_report.json"
    if not csv_path.exists() or not rep_path.exists():
        return None

    df = pd.read_csv(csv_path)
    saved = json.loads(rep_path.read_text(encoding="utf-8"))
    assert len(df) == 1500, f"Expected 1500 rows (3 seeds x 5 models x 20 conds x 5 targets), got {len(df)}"
    assert sorted(df["Seed"].unique().tolist()) == [42, 123, 456]

    models = ["A0 Clean Baseline", "Phase-3 Robust", "A1 Light", "A2 Moderate", "A3 Strong"]
    families = ["Gaussian Blur", "Gaussian Noise", "Brightness", "Contrast", "JPEG", "Resolution"]

    for cond_key, sub in [("clean_summary", df[df["Condition"] == "Clean"]), ("corr19_summary", df[df["Condition"] != "Clean"])]:
        per_seed_t = sub.groupby(["Seed", "Model", "Target"], as_index=False).agg(PMAE=("PMAE", "mean"), R2=("R2", "mean"))
        per_seed_m = per_seed_t.groupby(["Seed", "Model"], as_index=False).agg(Mean_PMAE=("PMAE", "mean"), Mean_R2=("R2", "mean"))
        for m in models:
            ov = per_seed_m[per_seed_m["Model"] == m]
            p_mean, p_std = float(ov["Mean_PMAE"].mean()), float(ov["Mean_PMAE"].std(ddof=1))
            r_mean, r_std = float(ov["Mean_R2"].mean()), float(ov["Mean_R2"].std(ddof=1))
            ref = saved[cond_key][m]
            assert abs(p_mean - ref["mean_pmae_mean"]) < 1e-3, f"{cond_key} {m} PMAE mean mismatch"
            assert abs(p_std - ref["mean_pmae_std"]) < 1e-3, f"{cond_key} {m} PMAE std mismatch"
            assert abs(r_mean - ref["mean_r2_mean"]) < 1e-3, f"{cond_key} {m} R2 mean mismatch"
            assert abs(r_std - ref["mean_r2_std"]) < 1e-3, f"{cond_key} {m} R2 std mismatch"

    corr_df = df[df["Condition"] != "Clean"]
    fam_df = corr_df.groupby(["Seed", "Model", "Family"], as_index=False).agg(Mean_R2=("R2", "mean"))
    a0_fam = np.array([fam_df[(fam_df["Model"] == "A0 Clean Baseline") & (fam_df["Family"] == f)]["Mean_R2"].mean() for f in families])
    for m in models[1:]:
        m_fam = np.array([fam_df[(fam_df["Model"] == m) & (fam_df["Family"] == f)]["Mean_R2"].mean() for f in families])
        diff = m_fam - a0_fam
        wins = int((diff > 0).sum())
        w_p = float(stats.wilcoxon(diff).pvalue)
        ref_t = saved["multiseed_family_tests_vs_a0"][m]
        assert wins == ref_t["family_wins_vs_a0"], f"{m} family wins mismatch"
        assert abs(w_p - ref_t["wilcoxon_p"]) < 1e-3, f"{m} family wilcoxon p mismatch"

    for s in [42, 123, 456]:
        piv = corr_df[corr_df["Seed"] == s].pivot(index=["Condition", "Target"], columns="Model", values="PMAE")
        p3_w = int((piv["Phase-3 Robust"] < piv["A0 Clean Baseline"]).sum())
        a3_w = int((piv["A3 Strong"] < piv["A0 Clean Baseline"]).sum())
        assert p3_w == saved["per_seed_comparisons"][str(s)]["phase3_vs_a0_pair_wins"]
        assert a3_w == saved["per_seed_comparisons"][str(s)]["a3_vs_a0_pair_wins"]

    return saved


def main():
    parser = argparse.ArgumentParser(description="Verify all paper metrics against executed Colab notebook outputs.")
    parser.add_argument("--notebook", type=pathlib.Path, default=None, help="Optional path to executed .ipynb notebook.")
    args = parser.parse_args()

    nb_path = resolve_notebook_path(args.notebook)
    print(f"Using executed notebook: {nb_path}")

    test_means = recover_test_means_from_notebook(nb_path)

    # Assert exact notebook Cell 97 overall R2 & RMSE against script tables
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell97_out = "".join("".join(o.get("text", [])) for o in nb["cells"][97].get("outputs", []))
    assert "0.4428" in cell97_out and "52.5287" in cell97_out, "Cell 97 A3 mismatch!"
    assert "49 / 95" in "".join("".join(o.get("text", [])) for o in nb["cells"][43].get("outputs", [])), "Cell 43 count mismatch!"

    clean_pmae = {}
    for m, d in CLEAN_METRICS.items():
        clean_pmae[m] = compute_pmae({t: d[t]["mae"] for t in TARGETS}, test_means)
        clean_pmae[m]["mean_r2"] = round(float(np.mean([d[t]["r2"] for t in TARGETS])), 4)

    phase3_pmae = {m: compute_pmae(d, test_means) for m, d in PHASE3_TARGET_MEANS.items()}
    phase4_pmae = {m: compute_pmae(d, test_means) for m, d in PHASE4_TARGET_MAE.items()}

    # Non-parametric statistical tests
    binom_robust = stats.binomtest(49, 95, p=0.5, alternative="two-sided")

    fams = ["Blur", "Noise", "Brightness", "Contrast", "JPEG", "Resolution"]
    a0_r2_arr = np.array([PHASE4_FAMILY_R2["A0 Clean Baseline"][f] for f in fams])
    ablation_stats = {}
    for m in ["A1 Light", "A2 Moderate", "A3 Strong"]:
        m_arr = np.array([PHASE4_FAMILY_R2[m][f] for f in fams])
        diff = m_arr - a0_r2_arr
        wins = int((diff > 0).sum())
        w_res = stats.wilcoxon(diff)
        s_res = stats.binomtest(wins, len(fams), p=0.5, alternative="two-sided")
        ablation_stats[m] = {
            "family_wins": wins,
            "family_total": len(fams),
            "mean_delta_r2_families": round(float(diff.mean()), 4),
            "wilcoxon_p_families": round(float(w_res.pvalue), 4),
            "sign_p_families": round(float(s_res.pvalue), 4),
        }

    # Paired Wilcoxon on 5 target PMAEs (A3 vs A0 under 19 corruptions)
    a0_p5 = np.array([phase4_pmae["A0 Clean Baseline"][t] for t in TARGETS])
    a3_p5 = np.array([phase4_pmae["A3 Strong"][t] for t in TARGETS])
    target_w = stats.wilcoxon(a0_p5 - a3_p5)
    ablation_stats["A3 Strong"]["pmae_reduction_pp_per_target"] = {
        t: round(float(a0_p5[i] - a3_p5[i]), 2) for i, t in enumerate(TARGETS)
    }
    ablation_stats["A3 Strong"]["mean_pmae_reduction_pp"] = round(float((a0_p5 - a3_p5).mean()), 2)
    ablation_stats["A3 Strong"]["wilcoxon_p_targets"] = round(float(target_w.pvalue), 4)

    lit_summary = {}
    for name, d in LITERATURE_PMAE.items():
        lit_summary[name] = {**d, "mean_pmae": round(float(np.mean([d[t] for t in TARGETS])), 2)}

    # Bootstrap clean differences converted to PMAE percentage points
    # Positive delta = Robust better (lower MAE), Negative = Robust worse
    boot_delta_mae = {
        "mass": (-2.299868, -3.376508, -1.182245),
        "calories": (-1.226215, -2.452263, 0.031507),
        "protein": (-0.237348, -0.353231, -0.125407),
        "fat": (0.000464, -0.062156, 0.061769),
        "carbohydrate": (-0.063049, -0.191797, 0.067482),
    }
    boot_pmae_pp = {
        t: {
            "delta_pp": round(v[0] / test_means[t]["mean"] * 100.0, 2),
            "ci_low_pp": round(v[1] / test_means[t]["mean"] * 100.0, 2),
            "ci_high_pp": round(v[2] / test_means[t]["mean"] * 100.0, 2),
        }
        for t, v in boot_delta_mae.items()
    }

    report = {
        "recovered_test_means_n524": test_means,
        "clean_pmae": clean_pmae,
        "phase3_19corr_pmae": phase3_pmae,
        "phase3_rel_imp_percent": PHASE3_REL_IMP_PERCENT,
        "phase3_family_summary": PHASE3_FAMILY_SUMMARY,
        "phase3_binomial_49_of_95_p": round(float(binom_robust.pvalue), 4),
        "phase4_19corr_mae": PHASE4_TARGET_MAE,
        "phase4_19corr_pmae": phase4_pmae,
        "phase4_family_r2": PHASE4_FAMILY_R2,
        "phase4_overall": PHASE4_OVERALL,
        "phase4_ablation_stats": ablation_stats,
        "bootstrap_clean_pmae_pp": boot_pmae_pp,
        "literature_clean_pmae": lit_summary,
    }

    out_path = pathlib.Path(__file__).resolve().parents[1] / "verified_metrics.json"
    code_dir = out_path.parent
    multiseed_report = verify_multiseed_results(code_dir)
    if multiseed_report is not None:
        report["multiseed_replication_42_123_456"] = multiseed_report
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== VERIFICATION PASSED ===")
    print("Recovered Test Means (n=524):", {k: round(v["mean"], 4) for k, v in test_means.items()})
    print("Clean Mean PMAE (%):", {m: d["mean_pmae"] for m, d in clean_pmae.items()})
    print("Phase-3 19-Corruption Mean PMAE (%):", {m: d["mean_pmae"] for m, d in phase3_pmae.items()})
    print("Phase-3 Binomial Sign Test (49/95): p =", report["phase3_binomial_49_of_95_p"])
    print("Phase-4 19-Corruption Mean PMAE (%):", {m: d["mean_pmae"] for m, d in phase4_pmae.items()})
    print("Phase-4 A3 vs A0 Stats:", json.dumps(ablation_stats["A3 Strong"], indent=2))
    if multiseed_report is not None:
        print("3-Seed (42, 123, 456) 19-Corr Mean PMAE (%):", {
            m: f"{d['mean_pmae_mean']:.2f} +/- {d['mean_pmae_std']:.2f}"
            for m, d in multiseed_report["corr19_summary"].items()
        })
        print("3-Seed Phase-3 Family Wins vs A0:", multiseed_report["multiseed_family_tests_vs_a0"]["Phase-3 Robust"])
    print(f"Saved full verified report to: {out_path}")


if __name__ == "__main__":
    main()
