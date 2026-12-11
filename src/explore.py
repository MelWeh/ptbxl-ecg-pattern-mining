"""
CS505 final project, step 2: explore the PTB-XL feature table.

Reads data/features.csv (made by build_features.py) and saves the
dataset-overview figures to figures/ and a summary table to results/:

  figures/class_counts.png         ECGs per diagnostic superclass
  figures/cooccurrence.png         how often two diagnoses appear together
  figures/demographics.png         age distribution by sex, and age by diagnosis
  figures/features_by_class.png    key signal features by diagnosis
  figures/feature_correlation.png  correlations between the signal features
  figures/example_ecgs.png         one example lead-II trace per diagnosis
                                   (needs the raw data and the wfdb package)
  results/dataset_summary.csv      numbers for the report's dataset table

Usage (run from the project root):
    python src/explore.py
    python src/explore.py --data-dir data/ptb-xl   # also draws example ECGs
"""

import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_NAMES = {
    "NORM": "Normal",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}
# One fixed, colour-blind-friendly colour per diagnosis, used in every figure.
CLASS_COLORS = {
    "NORM": "#4C78A8",
    "MI": "#E45756",
    "STTC": "#F58518",
    "CD": "#54A24B",
    "HYP": "#B279A2",
}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
RHYTHM_FEATURES = ["hr_mean", "hr_std", "sdnn_ms", "rmssd_ms", "rr_cv"]

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,           # print quality for the report
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_dir / name}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_class_counts(df: pd.DataFrame, out_dir: Path) -> None:
    counts = df[SUPERCLASSES].sum().sort_values(ascending=True)
    pct = counts / len(df) * 100

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([CLASS_NAMES[c] for c in counts.index], counts.values,
            color=[CLASS_COLORS[c] for c in counts.index])
    for i, (n, p) in enumerate(zip(counts.values, pct.values)):
        ax.text(n + len(df) * 0.005, i, f"{n:,} ({p:.0f}%)", va="center", fontsize=9)
    ax.set_xlabel("Number of ECGs (an ECG can have more than one diagnosis)")
    ax.set_title(f"ECGs per diagnostic superclass (n = {len(df):,})")
    ax.set_xlim(0, counts.max() * 1.22)
    save(fig, out_dir, "class_counts.png")


def plot_cooccurrence(df: pd.DataFrame, out_dir: Path) -> None:
    """Row = has this diagnosis; cell = % of those ECGs that also have the column's."""
    labels = df[SUPERCLASSES]
    both = labels.T @ labels                      # counts of ECGs with both
    pct = both.div(np.diag(both), axis=0) * 100   # P(column | row) in %

    # The diagonal is always 100%, so blank it and print each class's size
    # there instead; this lets the colour scale show the real overlaps.
    shown = pct.values.astype(float).copy()
    np.fill_diagonal(shown, np.nan)
    vmax = max(np.nanmax(shown), 1)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks(range(5), SUPERCLASSES)
    ax.set_yticks(range(5), SUPERCLASSES)
    for i in range(5):
        for j in range(5):
            if i == j:
                ax.text(j, i, f"n = {int(both.values[i, i]):,}", ha="center",
                        va="center", fontsize=8, color="0.4")
                continue
            v = shown[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.6 * vmax else "black")
    ax.set_xlabel("...also has this diagnosis")
    ax.set_ylabel("ECGs with this diagnosis...")
    ax.set_title("Diagnosis co-occurrence")
    fig.colorbar(im, ax=ax, shrink=0.8, label="% of row's ECGs")
    save(fig, out_dir, "cooccurrence.png")


def plot_demographics(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    # Left: age histogram by sex (PTB-XL codes sex as 0 = male, 1 = female).
    bins = np.arange(0, 95, 5)
    for code, name, color in [(0, "Male", "#4C78A8"), (1, "Female", "#E45756")]:
        ages = df.loc[df["sex"] == code, "age"].dropna()
        axes[0].hist(ages, bins=bins, histtype="step", linewidth=2, color=color,
                     label=f"{name} (n = {len(ages):,})")
    axes[0].set_xlabel("Age (years; ages over 89 shown as 90)")
    axes[0].set_ylabel("Number of ECGs")
    axes[0].set_title("Age distribution by sex")
    axes[0].legend(frameon=False)

    # Right: age by diagnosis (ECGs that carry that label).
    data = [df.loc[df[c] == 1, "age"].dropna() for c in SUPERCLASSES]
    bp = axes[1].boxplot(data, tick_labels=SUPERCLASSES, patch_artist=True,
                         showfliers=False, widths=0.6)
    for patch, c in zip(bp["boxes"], SUPERCLASSES):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.8)
    for med in bp["medians"]:
        med.set_color("black")
    axes[1].set_ylabel("Age (years)")
    axes[1].set_title("Age by diagnosis")
    save(fig, out_dir, "demographics.png")


def plot_features_by_class(df: pd.DataFrame, out_dir: Path) -> None:
    """Compare ECGs that have exactly one diagnosis, so the groups don't overlap."""
    single = df[df["n_superclasses"] == 1].copy()
    single["label"] = single[SUPERCLASSES].idxmax(axis=1)

    panels = [
        ("hr_mean", "Heart rate (bpm)"),
        ("sdnn_ms", "Heart-rate variability, SDNN (ms)"),
        ("ptp_V2", "QRS size in V2, peak-to-peak (mV)"),
        ("sokolow_lyon_mv", "Sokolow-Lyon voltage (mV)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (col, title) in zip(axes, panels):
        data = [single.loc[single["label"] == c, col].dropna() for c in SUPERCLASSES]
        bp = ax.boxplot(data, tick_labels=SUPERCLASSES, patch_artist=True,
                        showfliers=False, widths=0.6)
        for patch, c in zip(bp["boxes"], SUPERCLASSES):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.8)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_title(title)
    fig.suptitle(f"Signal features by diagnosis (single-diagnosis ECGs only, "
                 f"n = {len(single):,}; outliers hidden)", y=1.02)
    save(fig, out_dir, "features_by_class.png")


def plot_feature_correlation(df: pd.DataFrame, out_dir: Path) -> None:
    cols = (RHYTHM_FEATURES + [f"ramp_{l}" for l in LEADS]
            + [f"ptp_{l}" for l in LEADS] + ["sokolow_lyon_mv", "age"])
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr(method="spearman")  # rank-based: robust to outliers

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)), cols, fontsize=7)
    ax.set_title("Spearman correlation between signal features")
    fig.colorbar(im, ax=ax, shrink=0.7, label="Correlation")
    save(fig, out_dir, "feature_correlation.png")


def plot_example_ecgs(df: pd.DataFrame, data_dir: Path, out_dir: Path) -> None:
    """One lead-II trace per diagnosis, from good-quality single-diagnosis ECGs."""
    try:
        import wfdb
    except ImportError:
        print("  skipped example_ecgs.png (wfdb not installed)")
        return

    db = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    noise_cols = [c for c in df.columns if c.startswith("has_")]
    clean = df[(df["n_superclasses"] == 1) & (df[noise_cols].sum(axis=1) == 0)]

    fig, axes = plt.subplots(5, 1, figsize=(10, 8), sharex=True)
    for ax, c in zip(axes, SUPERCLASSES):
        candidates = clean.index[clean[c] == 1]
        if len(candidates) == 0:
            ax.set_visible(False)
            continue
        ecg_id = candidates[0]
        signal, _ = wfdb.rdsamp(str(data_dir / db.loc[ecg_id, "filename_lr"]))
        t = np.arange(signal.shape[0]) / 100
        ax.plot(t, signal[:, LEADS.index("II")], color=CLASS_COLORS[c], lw=0.9)
        ax.set_ylabel("mV")
        ax.set_title(f"{CLASS_NAMES[c]} (ecg_id {ecg_id})", loc="left", fontsize=10)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Example 10-second ECGs, lead II", y=1.0)
    save(fig, out_dir, "example_ecgs.png")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def write_summary(df: pd.DataFrame, out_dir: Path) -> None:
    rows = [
        ("ECG records", f"{len(df):,}"),
        ("Patients", f"{df['patient_id'].nunique():,}"),
        ("Age, median (IQR)",
         f"{df['age'].median():.0f} ({df['age'].quantile(.25):.0f}-"
         f"{df['age'].quantile(.75):.0f})"),
        ("Female", f"{(df['sex'] == 1).mean() * 100:.1f}%"),
        ("ECGs with more than one diagnosis",
         f"{(df['n_superclasses'] > 1).mean() * 100:.1f}%"),
        ("ECGs with no superclass label",
         f"{(df['n_superclasses'] == 0).sum():,}"),
        ("Heart rate, median (IQR), bpm",
         f"{df['hr_mean'].median():.0f} ({df['hr_mean'].quantile(.25):.0f}-"
         f"{df['hr_mean'].quantile(.75):.0f})"),
        ("Height missing", f"{df['height'].isna().mean() * 100:.0f}%"),
        ("Weight missing", f"{df['weight'].isna().mean() * 100:.0f}%"),
    ]
    rows += [(f"{CLASS_NAMES[c]} ({c})",
              f"{int(df[c].sum()):,} ({df[c].mean() * 100:.1f}%)")
             for c in SUPERCLASSES]
    table = pd.DataFrame(rows, columns=["Measure", "Value"])
    table.to_csv(out_dir / "dataset_summary.csv", index=False)
    print(f"  saved {out_dir / 'dataset_summary.csv'}\n")
    print(table.to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptb-xl"),
                        help="raw PTB-XL folder, used only for the example ECGs")
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.figures.mkdir(exist_ok=True)
    args.results.mkdir(exist_ok=True)
    df = pd.read_csv(args.features, index_col="ecg_id")
    print(f"Loaded {len(df):,} ECGs from {args.features}")

    plot_class_counts(df, args.figures)
    plot_cooccurrence(df, args.figures)
    plot_demographics(df, args.figures)
    plot_features_by_class(df, args.figures)
    plot_feature_correlation(df, args.figures)
    if (args.data_dir / "ptbxl_database.csv").exists():
        plot_example_ecgs(df, args.data_dir, args.figures)
    else:
        print(f"  skipped example_ecgs.png ({args.data_dir} not found)")
    write_summary(df, args.results)


if __name__ == "__main__":
    main()
