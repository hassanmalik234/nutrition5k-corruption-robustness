"""
Extract clean original figures from `research paper (2) (1).pdf` and generate
updated/new 300-DPI publication-grade analytical figures for the revised IEEE paper.

Usage:
    python scripts/generate_figures.py
"""

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


# Colorblind-safe Okabe-Ito / academic palette
BLUE = "#1F5A8A"
TEAL = "#1B7F79"
ORANGE = "#D55E00"
AMBER = "#CC79A7"
SLATE = "#5C6773"
GREEN = "#2E7D32"
RED = "#B22222"
BG_LIGHT = "#F8FAFC"


def set_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def generate_fig1_architecture(out_dir: pathlib.Path):
    """Crisp IEEE two-column width architecture diagram (4,378,792 total params)."""
    fig, ax = plt.subplots(figsize=(4.4, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    kw = dict(arrowstyle="-|>", lw=1.25, color="#1F2937", mutation_scale=11)
    layers = [
        (0.87, 0.10, "Input Food Image\n(Overhead RGB Dish Photograph)", "#EEF2FA", BLUE),
        (0.73, 0.10, "Preprocessing\nRGB Decode & Resize to 224 × 224 × 3 ([0, 255])", "#EEF2FA", BLUE),
        (0.58, 0.11, "EfficientNetB0 CNN Backbone (ImageNet-Pretrained)\n4,049,571 Params | Unfreeze Top 40 Layers in Phase 2–4", "#E6F0FA", BLUE),
        (0.45, 0.09, "Global Average Pooling (1,280-D Deep Feature Vector)", "#EEF2FA", BLUE),
        (0.31, 0.10, "Shared ANN Regression Head (329,221 Params)\nDense(256, ReLU) → Dropout(0.30)", "#EEF2FA", BLUE),
        (0.18, 0.09, "Linear Output Layer (5 Simultaneous Outputs)\nInverse Z-Score Transform to Physical Units", "#E8F5E9", GREEN),
    ]
    for y, h, txt, fc, ec in layers:
        draw_box(ax, 0.10, y, 0.80, h, txt, fc=fc, ec=ec, lw=1.15, fs=8.3, bold=("EfficientNetB0" in txt or "Linear Output" in txt))

    # Downward arrows between vertical layers
    for i in range(len(layers) - 1):
        y_top = layers[i][0]
        y_bot = layers[i + 1][0] + layers[i + 1][1]
        ax.annotate("", xy=(0.50, y_bot + 0.002), xytext=(0.50, y_top - 0.002), arrowprops=kw)

    # Branch to 5 outputs
    out_y, out_h, out_w = 0.02, 0.09, 0.168
    xs = [0.02 + i * 0.198 for i in range(5)]
    targets = ["Mass\n(g)", "Calories\n(kcal)", "Protein\n(g)", "Fat\n(g)", "Carbs\n(g)"]
    ax.plot([0.50, 0.50], [0.18, 0.14], color="#1F2937", lw=1.25)
    ax.plot([xs[0] + out_w / 2, xs[-1] + out_w / 2], [0.14, 0.14], color="#1F2937", lw=1.25)
    for x, lbl in zip(xs, targets):
        cx = x + out_w / 2
        ax.annotate("", xy=(cx, out_y + out_h + 0.003), xytext=(cx, 0.14), arrowprops=kw)
        draw_box(ax, x, out_y, out_w, out_h, lbl, fc="#E8F5E9", ec=GREEN, lw=1.1, fs=8.2, bold=True)

    plt.tight_layout(pad=0.15)
    plt.savefig(out_dir / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close()


def extract_originals(pdf_path: pathlib.Path, out_dir: pathlib.Path):
    import pymupdf
    doc = pymupdf.open(pdf_path)

    # Fig. 2 (p6 xref 12): Representative held-out Nutrition5k test dish
    pix2 = doc.extract_image(12)["image"]
    (out_dir / "fig2_representative_dish.png").write_bytes(pix2)

    # Fig. 3 (p8 xref 22): Representative corruptions strip
    pix3 = doc.extract_image(22)["image"]
    (out_dir / "fig3_representative_corruptions.png").write_bytes(pix3)

    # Fig. 5: Side-by-side Phase 1 loss & MAE curves (p9 xrefs 28 & 29)
    im5a_path = out_dir / "_tmp_5a.png"
    im5b_path = out_dir / "_tmp_5b.png"
    im5a_path.write_bytes(doc.extract_image(28)["image"])
    im5b_path.write_bytes(doc.extract_image(29)["image"])
    im5a = Image.open(im5a_path).convert("RGB")
    im5b = Image.open(im5b_path).convert("RGB")
    target_h = max(im5a.height, im5b.height)
    pad = 40
    canvas = Image.new("RGB", (im5a.width + im5b.width + pad, target_h + 75), "white")
    canvas.paste(im5a, (0, 0))
    canvas.paste(im5b, (im5a.width + pad, 0))
    # Draw crisp (a) and (b) labels via matplotlib
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.imshow(canvas)
    ax.axis("off")
    ax.text(0.24, 0.02, "(a)", transform=ax.transAxes, ha="center", va="bottom", fontsize=12, fontweight="bold", family="serif")
    ax.text(0.76, 0.02, "(b)", transform=ax.transAxes, ha="center", va="bottom", fontsize=12, fontweight="bold", family="serif")
    plt.tight_layout(pad=0.2)
    plt.savefig(out_dir / "fig5_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close()
    im5a_path.unlink(missing_ok=True)
    im5b_path.unlink(missing_ok=True)

    # Fig. 7 (p11 xref 38): Baseline MAE degradation heatmap under severe conditions
    (out_dir / "fig7_baseline_heatmap.png").write_bytes(doc.extract_image(38)["image"])


def draw_box(ax, x, y, w, h, text, fc="#EEF4FA", ec="#1F5A8A", lw=1.2, fs=8.3, bold=False):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal",
        color="#111827", family="serif"
    )


def generate_fig4_methodology(out_dir: pathlib.Path):
    """Updated Fig. 4 showing shared Phase-2 checkpoint -> A0, Phase-3 tf.case, and Phase-4 A1-A3."""
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top row: Dataset & Phase 1-2 common backbone
    draw_box(ax, 0.03, 0.80, 0.27, 0.15,
             "Verified Nutrition5k Subset\n3,490 Overhead RGB Dishes\n5 Targets: Mass, Cal, P, F, C",
             fc="#EDF2F7", ec=SLATE, bold=True)
    draw_box(ax, 0.365, 0.80, 0.27, 0.15,
             "Dish-Level Split (Seed 42)\nTrain: 2,443 | Val: 523 | Test: 524\nZero Dish-ID Overlap (No Leakage)",
             fc="#EDF2F7", ec=SLATE, bold=True)
    draw_box(ax, 0.70, 0.80, 0.27, 0.15,
             "Common Phase 1–2 Baseline (A0)\nEfficientNetB0 + Dense(256)-Drop(0.3)-5\nClean Training + Train-Only Z-Score",
             fc="#E6F0FA", ec=BLUE, bold=True)

    # Arrows top row
    kw = dict(arrowstyle="-|>", lw=1.3, color="#374151", mutation_scale=12)
    ax.annotate("", xy=(0.362, 0.875), xytext=(0.303, 0.875), arrowprops=kw)
    ax.annotate("", xy=(0.697, 0.875), xytext=(0.638, 0.875), arrowprops=kw)

    # Middle-top connector bar from Phase-2 Baseline down to 3 training branches
    ax.plot([0.835, 0.835], [0.797, 0.72], color="#374151", lw=1.3)
    ax.plot([0.165, 0.835], [0.72, 0.72], color="#374151", lw=1.3)
    for cx in [0.165, 0.50, 0.835]:
        ax.annotate("", xy=(cx, 0.655), xytext=(cx, 0.72), arrowprops=kw)

    # Three Experimental Branches
    draw_box(ax, 0.03, 0.44, 0.27, 0.21,
             "Branch 1: Clean Baseline (A0)\nNo further corruption tuning\nPhase-2 Best Checkpoint\n(Adam 1e-5, Clean Val)",
             fc="#F3F4F6", ec=SLATE)
    draw_box(ax, 0.365, 0.44, 0.27, 0.21,
             "Branch 2: Phase-3 Robust (tf.case)\nMutually-Exclusive Ops (Adam 5e-6):\n30% Clean | 20% Res | 20% Blur\n10% Noise | 10% Bright | 10% Contrast",
             fc="#FFF4ED", ec=ORANGE)
    draw_box(ax, 0.70, 0.44, 0.27, 0.21,
             "Branch 3: Phase-4 Ablation (A1–A3)\nCompositional Sequential (Adam 5e-6):\nFlip + Rot + Zoom + Contrast\n+ Always-On Noise (A2/A3 Strong)",
             fc="#E8F5E9", ec=GREEN, bold=True)

    # Arrows down to Common Evaluation
    for cx in [0.165, 0.50, 0.835]:
        ax.plot([cx, cx], [0.437, 0.365], color="#374151", lw=1.3)
    ax.plot([0.165, 0.835], [0.365, 0.365], color="#374151", lw=1.3)
    ax.annotate("", xy=(0.50, 0.295), xytext=(0.50, 0.365), arrowprops=kw)

    # Common Evaluation & Statistical Protocol
    draw_box(ax, 0.08, 0.05, 0.84, 0.24,
             "Controlled Held-Out Evaluation (Identical 524 Dishes, 0 Leakage, Clean Validation Reference)\n"
             "• Clean Test Set (n = 524) + 19 Synthetic Corruptions across 6 Families (Blur, Noise, Brightness, Contrast, JPEG, Resolution)\n"
             "• Scale-Free Metrics: Percentage MAE (PMAE = MAE / Test Mean × 100%), MAE, RMSE, R², Relative Error Change\n"
             "• Statistical Testing: 10,000-Resample Paired Bootstrap (95% CI), Exact Binomial Sign Test, Paired Wilcoxon Signed-Rank Test\n"
             "• Final Model Selection: A3 Strong (Clean PMAE 29.09%, 19-Corruption Mean PMAE 49.83%, Improves 6/6 Families, p = 0.031)",
             fc="#F0F7FF", ec=BLUE, fs=8.3)

    plt.tight_layout(pad=0.25)
    plt.savefig(out_dir / "fig4_methodology.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_fig6_baseline_severity(out_dir: pathlib.Path):
    """Regenerate Fig. 6 with identical verified values and clean margins (no text clipping)."""
    conditions = [
        "Brightness 0.50",
        "Brightness 1.50",
        "Contrast 0.25",
        "JPEG Q10",
        "Gaussian Noise Severe",
        "Gaussian Blur Severe",
        "Resolution 28",
    ]
    increases = [9.8, 10.2, 55.5, 67.3, 75.8, 271.9, 282.9]
    colors = [SLATE, SLATE, BLUE, BLUE, BLUE, RED, RED]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    bars = ax.barh(conditions, increases, color=colors, height=0.62, edgecolor="#1F2937", linewidth=0.5)
    for bar, val in zip(bars, increases):
        ax.text(val + 5.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                va="center", ha="left", fontsize=8.5, fontweight="bold", color="#111827")
    ax.set_xlim(0, 328)
    ax.set_xlabel("Average Relative MAE Increase Across 5 Targets (%)")
    ax.set_ylabel("Representative Severe Condition")
    ax.set_title("Baseline Degradation Under Representative Severe Image Corruptions")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "fig6_baseline_degradation.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_fig8_phase3_tradeoff(metrics: dict, out_dir: pathlib.Path):
    """Fig. 8: Phase-3 Robust (tf.case) vs Baseline family improvement & target PMAE comparison."""
    fam_order = ["Gaussian Noise", "Gaussian Blur", "Brightness", "Contrast", "JPEG", "Resolution"]
    fam_data = metrics["phase3_family_summary"]
    vals = [fam_data[f]["mean_imp"] for f in fam_order]
    dr2 = [fam_data[f]["delta_r2"] for f in fam_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): Diverging family MAE improvement (%)
    colors = [RED if v < 0 else TEAL for v in vals]
    bars = ax1.barh(fam_order, vals, color=colors, height=0.58, edgecolor="#1F2937", linewidth=0.5)
    ax1.axvline(0, color="#111827", linewidth=1.0)
    for bar, v, r in zip(bars, vals, dr2):
        if v >= 0:
            ax1.text(v + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{v:+.2f}% (ΔR²={r:+.3f})", va="center", ha="left", fontsize=7.8)
        else:
            ax1.text(v - 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{v:+.2f}% (ΔR²={r:+.3f})", va="center", ha="right", fontsize=7.8)
    ax1.set_xlim(-31.5, 22.0)
    ax1.set_xlabel("Mean Relative MAE Improvement Over Baseline (%)")
    ax1.set_title("(a) Phase-3 Robust (tf.case) Effect by Family\n(49/95 Cases Improved, Binomial p = 0.838)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel (b): Clean vs 19-Corruption PMAE (%) per target
    targets = ["mass", "calories", "protein", "fat", "carbohydrate"]
    labels = ["Mass", "Calories", "Protein", "Fat", "Carbohydrate"]
    base_clean = [metrics["clean_pmae"]["A0 Clean Baseline"][t] for t in targets]
    rob_clean = [metrics["clean_pmae"]["Phase-3 Robust"][t] for t in targets]
    base_corr = [metrics["phase3_19corr_pmae"]["Baseline"][t] for t in targets]
    rob_corr = [metrics["phase3_19corr_pmae"]["Phase-3 Robust"][t] for t in targets]

    x = np.arange(len(labels))
    w = 0.19
    ax2.bar(x - 1.5 * w, base_clean, w, label="Baseline (Clean)", color="#6B9AC4", edgecolor="#1F2937", linewidth=0.4)
    ax2.bar(x - 0.5 * w, rob_clean, w, label="Phase-3 Robust (Clean)", color="#97D8C4", edgecolor="#1F2937", linewidth=0.4)
    ax2.bar(x + 0.5 * w, base_corr, w, label="Baseline (19-Corr. Mean)", color=BLUE, edgecolor="#1F2937", linewidth=0.4)
    ax2.bar(x + 1.5 * w, rob_corr, w, label="Phase-3 Robust (19-Corr. Mean)", color=ORANGE, edgecolor="#1F2937", linewidth=0.4)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Percentage MAE — PMAE (%)")
    ax2.set_ylim(0, 72)
    ax2.set_title("(b) Scale-Free PMAE Comparison by Target\n(Overall 19-Corr. Mean PMAE: 46.72% → 46.13%)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5, ncol=1)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(out_dir / "fig8_phase3_robust_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_fig9_ablation_and_families(metrics: dict, out_dir: pathlib.Path):
    """Fig. 9: Phase-4 Clean vs 19-Corruption PMAE Pareto trade-off and 6-Family R² progression."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [0.92, 1.18]})

    # Panel (a): Clean Mean PMAE vs 19-Corruption Mean PMAE Pareto curve
    models = ["A0 Clean Baseline", "A1 Light", "A2 Moderate", "A3 Strong"]
    short = ["A0 Baseline", "A1 Light", "A2 Moderate", "A3 Strong\n(Recommended)"]
    clean_p = [metrics["clean_pmae"][m]["mean_pmae"] for m in models]
    corr_p = [metrics["phase4_19corr_pmae"][m]["mean_pmae"] for m in models]
    pts_colors = [SLATE, AMBER, BLUE, GREEN]

    ax1.plot(clean_p, corr_p, linestyle="--", color="#9CA3AF", linewidth=1.2, zorder=1)
    for cx, cy, lbl, col in zip(clean_p, corr_p, short, pts_colors):
        size = 135 if "A3" in lbl else 85
        marker = "*" if "A3" in lbl else "o"
        ax1.scatter([cx], [cy], s=size, color=col, marker=marker, edgecolor="#111827", linewidth=0.8, zorder=3)

    # Careful non-overlapping label offsets
    offsets = {
        "A0 Baseline": (0.04, 0.14),
        "A1 Light": (-0.04, 0.14),
        "A2 Moderate": (0.04, 0.14),
        "A3 Strong\n(Recommended)": (0.04, 0.12),
    }
    for cx, cy, lbl in zip(clean_p, corr_p, short):
        dx, dy = offsets[lbl]
        ax1.annotate(
            f"{lbl}\n({cx:.2f}%, {cy:.2f}%)",
            xy=(cx, cy), xytext=(cx + dx, cy + dy),
            fontsize=7.8, fontweight="bold" if "A3" in lbl else "normal",
            ha="left" if dx > 0 else "right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D1D5DB", alpha=0.9),
        )
    ax1.set_xlim(28.88, 29.66)
    ax1.set_ylim(49.50, 52.25)
    ax1.set_xlabel("Clean Test Mean PMAE (%) [Lower is Better]")
    ax1.set_ylabel("19-Corruption Mean PMAE (%) [Lower is Better]")
    ax1.set_title("(a) Clean vs. Corrupted PMAE Trade-Off\n(Bottom-Left = Pareto Optimal)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Per-family Mean R² across A0, A1, A2, A3
    fams = ["Blur", "Resolution", "Noise", "JPEG", "Contrast", "Brightness"]
    x = np.arange(len(fams))
    w = 0.19
    m_styles = [
        ("A0 Clean Baseline", "A0 Baseline", "#94A3B8"),
        ("A1 Light", "A1 Light", "#E69F00"),
        ("A2 Moderate", "A2 Moderate", "#56B4E9"),
        ("A3 Strong", "A3 Strong (Best 6/6)", GREEN),
    ]
    for idx, (mkey, mlbl, col) in enumerate(m_styles):
        vals = [metrics["phase4_family_r2"][mkey][f] for f in fams]
        ax2.bar(x + (idx - 1.5) * w, vals, w, label=mlbl, color=col, edgecolor="#1F2937", linewidth=0.4)

    ax2.axhline(0, color="#111827", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fams)
    ax2.set_ylabel("Mean R² Across Severities & Targets")
    ax2.set_ylim(-0.32, 0.88)
    ax2.set_title("(b) Phase-4 Ablation Mean R² Across All 6 Corruption Families\n(A3 Improves Over A0 in 6/6 Families, Wilcoxon p = 0.031)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(out_dir / "fig9_ablation_pareto_and_families.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_fig10_multiseed(ms_report: dict, out_dir: pathlib.Path):
    """Fig. 10: 3-seed (42, 123, 456) Clean vs 19-Corruption PMAE trade-off and 6-Family R² with +/- std."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [0.95, 1.18]})

    # Panel (a): Clean vs 19-Corruption Mean PMAE (mean +/- std across 3 seeds)
    models = ["A0 Clean Baseline", "Phase-3 Robust", "A1 Light", "A2 Moderate", "A3 Strong"]
    short = {
        "A0 Clean Baseline": "A0 Baseline",
        "Phase-3 Robust": "Phase-3 Robust (tf.case)",
        "A1 Light": "A1 Light",
        "A2 Moderate": "A2 Moderate",
        "A3 Strong": "A3 Strong",
    }
    colors = {
        "A0 Clean Baseline": SLATE,
        "Phase-3 Robust": TEAL,
        "A1 Light": "#E69F00",
        "A2 Moderate": BLUE,
        "A3 Strong": GREEN,
    }
    label_pos = {
        "A0 Clean Baseline": (28.76, 50.85, "left"),
        "A1 Light": (28.76, 46.15, "left"),
        "A2 Moderate": (29.66, 50.55, "left"),
        "A3 Strong": (29.62, 45.15, "left"),
        "Phase-3 Robust": (29.27, 43.35, "left"),
    }

    for m in models:
        cd = ms_report["clean_summary"][m]
        kd = ms_report["corr19_summary"][m]
        cx, sx = cd["mean_pmae_mean"], cd["mean_pmae_std"]
        cy, sy = kd["mean_pmae_mean"], kd["mean_pmae_std"]
        is_best = m == "Phase-3 Robust"
        ax1.errorbar(
            cx, cy, xerr=sx, yerr=sy,
            fmt="*" if is_best else "o",
            markersize=12 if is_best else 7.5,
            color=colors[m], ecolor=colors[m], elinewidth=1.1, capsize=3,
            markeredgecolor="#111827", markeredgewidth=0.7, zorder=4,
        )
        tx, ty, ha = label_pos[m]
        ax1.annotate(
            f"{short[m]}\n({cx:.2f}±{sx:.2f}%, {cy:.2f}±{sy:.2f}%)",
            xy=(cx, cy), xytext=(tx, ty),
            fontsize=7.3, fontweight="bold" if m in ("Phase-3 Robust", "A3 Strong") else "normal",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.75, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D1D5DB", alpha=0.94),
            zorder=5,
        )

    ax1.set_xlim(28.66, 30.38)
    ax1.set_ylim(42.3, 52.1)
    ax1.set_xlabel("3-Seed Clean Mean PMAE (%) [Lower is Better]")
    ax1.set_ylabel("3-Seed 19-Corruption Mean PMAE (%) [Lower is Better]")
    ax1.set_title("(a) 3-Seed Clean vs. Corrupted PMAE (Seeds 42, 123, 456)\n(Error Bars = ±1 SD Across Random Initializations)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Grouped bar chart with +/- std across 6 corruption families
    fams_api = ["Gaussian Blur", "Resolution", "Gaussian Noise", "JPEG", "Contrast", "Brightness"]
    fams_lbl = ["Blur", "Resolution", "Noise", "JPEG", "Contrast", "Brightness"]
    x = np.arange(len(fams_api))
    w = 0.25
    bar_specs = [
        ("A0 Clean Baseline", "A0 Baseline", "#94A3B8"),
        ("A3 Strong", "A3 Strong (Corruption-Agnostic)", GREEN),
        ("Phase-3 Robust", "Phase-3 Robust (6/6 Best, p = 0.031)", TEAL),
    ]
    for idx, (mkey, mlbl, col) in enumerate(bar_specs):
        means = [ms_report["family_r2_summary"][mkey][f]["r2_mean"] for f in fams_api]
        stds = [ms_report["family_r2_summary"][mkey][f]["r2_std"] for f in fams_api]
        ax2.bar(
            x + (idx - 1.0) * w, means, w, yerr=stds,
            capsize=2.5, error_kw=dict(elinewidth=0.9, ecolor="#1F2937"),
            label=mlbl, color=col, edgecolor="#1F2937", linewidth=0.45, zorder=3,
        )

    ax2.axhline(0, color="#111827", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fams_lbl)
    ax2.set_ylabel("3-Seed Mean R² Across Severities & Targets (± SD)")
    ax2.set_ylim(-0.22, 0.90)
    ax2.set_title("(b) 3-Seed Per-Family Mean R² Across 6 Corruption Families\n(Phase-3 Wins 6/6 Families, Wilcoxon p = 0.031; A3 Beats A0 on Blur/Res)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(out_dir / "fig10_multiseed_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    set_pub_style()
    code_dir = pathlib.Path(__file__).resolve().parents[1]
    rev_dir = code_dir.parent
    fig_dir = rev_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ws_root = rev_dir.parent
    pdf_path = ws_root / "HASSAN_59610_NUTRITION RESEARCH" / "research paper (2) (1).pdf"
    metrics_path = code_dir / "verified_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    if pdf_path.exists():
        try:
            extract_originals(pdf_path, fig_dir)
        except ImportError:
            print(f"Note: pymupdf not installed; keeping pre-extracted fig2/fig3/fig5/fig7 in {fig_dir}.")
    else:
        print(f"Note: Original draft PDF not present at {pdf_path}; keeping pre-extracted fig2/fig3/fig5/fig7 in {fig_dir}.")
    generate_fig1_architecture(fig_dir)
    generate_fig4_methodology(fig_dir)
    generate_fig6_baseline_severity(fig_dir)
    generate_fig8_phase3_tradeoff(metrics, fig_dir)
    generate_fig9_ablation_and_families(metrics, fig_dir)
    ms_path = code_dir / "multiseed_results" / "multiseed_report.json"
    if ms_path.exists():
        ms_report = json.loads(ms_path.read_text(encoding="utf-8"))
        generate_fig10_multiseed(ms_report, fig_dir)

    print("Generated/extracted all figures in:", fig_dir)
    for p in sorted(fig_dir.glob("*.png")):
        im = Image.open(p)
        print(f"  {p.name:38s} {im.size[0]:4d}x{im.size[1]:4d} ({p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
