"""
CS505 final project, step 4: classical models and feature importance.

Trains one yes/no classifier per diagnostic superclass (NORM, MI, STTC, CD,
HYP) on the interpretable features from step 1, and compares four models:

    Logistic regression   simple, linear baseline
    Random forest         many decision trees voting
    Gradient boosting     trees built one after another to fix errors
    Small neural network  a 2-layer MLP, as a non-linear comparison

Evaluation follows the PTB-XL authors' recommended patient-wise split:
folds 1-9 for training, fold 10 for testing, so no patient appears in both.
The main score is ROC AUC per diagnosis, plus its average ("macro AUC")
with a bootstrap 95% confidence interval.

Outputs
    figures/model_comparison.png    AUC per diagnosis for every model
    figures/roc_curves.png          ROC curves, one panel per diagnosis
    figures/feature_importance.png  top features per diagnosis (best model)
    figures/confusion_matrices.png  test-set errors per diagnosis (best model)
    results/model_scores.csv        AUC, average precision, F1 per model/diagnosis
    results/model_summary.csv       macro AUC with 95% CI per model
    results/feature_importance.csv  permutation importance, every feature

Signal-only ablation (--signal-only)
    Retrains everything without age and sex, to measure how much of the
    accuracy comes from the ECG itself. Every output file gets a
    "_signal_only" suffix so the main results are not overwritten, and
    results/demographics_effect.csv compares the two runs side by side.

Usage (run from the project root):
    python src/train_models.py                  # full run (do this first)
    python src/train_models.py --signal-only    # ablation
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_COLORS = {"NORM": "#4C78A8", "MI": "#E45756", "STTC": "#F58518",
                "CD": "#54A24B", "HYP": "#B279A2"}
MODEL_COLORS = {"Logistic regression": "#9E9E9E", "Random forest": "#4C78A8",
                "Gradient boosting": "#E45756", "Neural network (MLP)": "#F58518"}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.titlesize": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


# Set in main(). For the signal-only run every output file gets a suffix,
# so it never overwrites the main results, and every title gets a note.
RUN = {"suffix": "", "note": ""}


def tagged(name: str) -> str:
    """'roc_curves.png' -> 'roc_curves_signal_only.png' in the signal-only run."""
    stem, ext = name.rsplit(".", 1)
    return f"{stem}{RUN['suffix']}.{ext}"


def save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    path = out_dir / tagged(name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def pretty(name: str) -> str:
    """Readable labels for feature names in the figures."""
    fixed = {"hr_mean": "Heart rate", "hr_std": "Heart-rate SD",
             "sdnn_ms": "HRV (SDNN)", "rmssd_ms": "HRV (RMSSD)",
             "rr_cv": "RR irregularity (CV)", "n_beats": "Beats in 10 s",
             "sokolow_lyon_mv": "Sokolow-Lyon voltage", "age": "Age",
             "sex": "Sex", "axis_left": "Left axis deviation",
             "axis_right": "Right axis deviation", "pacemaker": "Pacemaker",
             "noisy": "Noisy recording"}
    if name in fixed:
        return fixed[name]
    if name.startswith("ptp_"):
        return f"QRS size, {name[4:]}"
    if name.startswith("ramp_"):
        return f"R amplitude, {name[5:]}"
    return name


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path: Path, signal_only: bool = False):
    df = pd.read_csv(path, index_col="ecg_id")
    df = df[df["n_superclasses"] > 0]  # drop the ECGs with no superclass label

    axis = df["heart_axis"].fillna("").astype(str)
    X = pd.DataFrame(index=df.index)
    for col in ["age", "sex", "hr_mean", "hr_std", "sdnn_ms", "rmssd_ms",
                "rr_cv", "n_beats", "sokolow_lyon_mv"]:
        X[col] = df[col]
    for lead in LEADS:
        X[f"ptp_{lead}"] = df[f"ptp_{lead}"]
        X[f"ramp_{lead}"] = df[f"ramp_{lead}"]
    X["axis_left"] = axis.str.contains("LAD").astype(int)
    X["axis_right"] = axis.str.contains("RAD").astype(int)
    X["pacemaker"] = df["pacemaker"].notna().astype(int)
    X["noisy"] = (df[[c for c in df.columns if c.startswith("has_")]]
                  .sum(axis=1) > 0).astype(int)
    # Height/weight are left out (57-68% missing); infarction stage is left out
    # because it is only recorded for MI patients, so it would leak the label.
    if signal_only:  # ablation: what can the ECG alone do, without age and sex?
        X = X.drop(columns=["age", "sex"])

    Y = df[SUPERCLASSES]
    test = df["strat_fold"] == 10
    return X[~test], X[test], Y[~test], Y[test]


def make_models() -> dict:
    """Fresh, untrained models. Each handles missing values its own way."""
    impute_scale = lambda: [SimpleImputer(strategy="median"), StandardScaler()]
    return {
        "Logistic regression": make_pipeline(
            *impute_scale(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                   class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED)),
        "Gradient boosting": HistGradientBoostingClassifier(  # handles NaN itself
            max_iter=300, learning_rate=0.05, class_weight="balanced",
            early_stopping=True, random_state=SEED),
        "Neural network (MLP)": make_pipeline(
            *impute_scale(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                          early_stopping=True, max_iter=300, random_state=SEED)),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def bootstrap_macro_auc(Y_true: pd.DataFrame, P: pd.DataFrame,
                        n_boot: int = 300) -> tuple:
    """95% CI for macro AUC by resampling test ECGs with replacement."""
    rng = np.random.default_rng(SEED)
    y, p, n = Y_true.to_numpy(), P.to_numpy(), len(Y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if (y[idx].sum(axis=0) == 0).any():  # a class vanished; skip sample
            continue
        scores.append(np.mean([roc_auc_score(y[idx, j], p[idx, j])
                               for j in range(y.shape[1])]))
    return np.percentile(scores, [2.5, 97.5])


def plot_model_comparison(scores: pd.DataFrame, summary: pd.DataFrame,
                          out_dir: Path) -> None:
    models = list(summary.index)
    groups = SUPERCLASSES + ["Macro"]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, m in enumerate(models):
        vals = [scores.loc[(m, c), "auc"] for c in SUPERCLASSES]
        vals.append(summary.loc[m, "macro_auc"])
        x = np.arange(len(groups)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, vals, width, color=MODEL_COLORS[m], label=m)
    lo = summary["ci_low"].to_numpy()
    hi = summary["ci_high"].to_numpy()
    xm = len(groups) - 1 + (np.arange(len(models)) - (len(models) - 1) / 2) * width
    ax.errorbar(xm, summary["macro_auc"], yerr=[summary["macro_auc"] - lo,
                hi - summary["macro_auc"]], fmt="none", ecolor="black",
                capsize=2, lw=0.8)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("ROC AUC (test fold)")
    ax.set_title("Model comparison per diagnosis (0.5 = chance, 1.0 = perfect; "
                 f"bars on Macro = 95% CI){RUN['note']}")
    ax.legend(frameon=False, ncol=len(models), fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, out_dir, "model_comparison.png")


def plot_roc_curves(Y_test: pd.DataFrame, probs: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True)
    for ax, c in zip(axes, SUPERCLASSES):
        for m, P in probs.items():
            fpr, tpr, _ = roc_curve(Y_test[c], P[c])
            auc = roc_auc_score(Y_test[c], P[c])
            ax.plot(fpr, tpr, color=MODEL_COLORS[m], lw=1.4,
                    label=f"{m.split(' (')[0]}: {auc:.3f}")
        ax.plot([0, 1], [0, 1], color="0.7", ls=":", lw=0.8)
        ax.set_title(c, color=CLASS_COLORS[c], fontweight="bold")
        ax.set_xlabel("False positive rate")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        ax.set_aspect("equal")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle(f"ROC curves on the test fold (legend = AUC){RUN['note']}", y=1.02)
    save(fig, out_dir, "roc_curves.png")


def plot_confusion(Y_test: pd.DataFrame, P: pd.DataFrame, model: str,
                   out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
    for ax, c in zip(axes, SUPERCLASSES):
        cm = confusion_matrix(Y_test[c], P[c] >= 0.5)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["no", "yes"])
        ax.set_yticks([0, 1], ["no", "yes"])
        ax.set_xlabel("Predicted")
        ax.set_title(c, color=CLASS_COLORS[c], fontweight="bold")
    axes[0].set_ylabel("Actual")
    fig.suptitle(f"Confusion matrices, {model}, test fold (threshold 0.5)"
                 f"{RUN['note']}", y=1.04)
    save(fig, out_dir, "confusion_matrices.png")


def feature_importance(fitted: dict, X_test, Y_test, model: str,
                       out_fig: Path, out_res: Path, top: int = 10) -> None:
    """Permutation importance: how much test AUC drops when a feature is shuffled."""
    rows = []
    for c in SUPERCLASSES:
        r = permutation_importance(fitted[c], X_test, Y_test[c], scoring="roc_auc",
                                   n_repeats=5, random_state=SEED, n_jobs=-1)
        for f, mean, sd in zip(X_test.columns, r.importances_mean, r.importances_std):
            rows.append({"diagnosis": c, "feature": f, "auc_drop": mean, "sd": sd})
    imp = pd.DataFrame(rows)
    imp.to_csv(out_res / tagged("feature_importance.csv"), index=False)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    for ax, c in zip(axes, SUPERCLASSES):
        d = imp[imp["diagnosis"] == c].nlargest(top, "auc_drop").iloc[::-1]
        ax.barh([pretty(f) for f in d["feature"]], d["auc_drop"],
                xerr=d["sd"], color=CLASS_COLORS[c], ecolor="0.4", capsize=2)
        ax.set_title(c, color=CLASS_COLORS[c], fontweight="bold")
        ax.set_xlabel("Drop in AUC when shuffled")
        ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle(f"Top {top} features per diagnosis ({model}, permutation "
                 f"importance on the test fold){RUN['note']}", y=1.03)
    save(fig, out_fig, "feature_importance.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--signal-only", action="store_true",
                        help="leave out age and sex, to measure what the ECG "
                             "features achieve on their own")
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True)
    args.results.mkdir(exist_ok=True)
    if args.signal_only:
        RUN.update(suffix="_signal_only", note="\n(signal features only: no age or sex)")

    X_train, X_test, Y_train, Y_test = load_data(args.features, args.signal_only)
    mode = "SIGNAL-ONLY run (no age or sex)" if args.signal_only else "Full run"
    print(f"{mode}\nTrain: {len(X_train):,} ECGs (folds 1-9)  |  "
          f"Test: {len(X_test):,} ECGs (fold 10)  |  {X_train.shape[1]} features\n")

    probs, fitted_all, rows = {}, {}, []
    for name in make_models():
        start = time.time()
        P = pd.DataFrame(index=X_test.index, columns=SUPERCLASSES, dtype=float)
        fitted = {}
        for c in SUPERCLASSES:  # one yes/no model per diagnosis
            model = make_models()[name].fit(X_train, Y_train[c])
            P[c] = model.predict_proba(X_test)[:, 1]
            fitted[c] = model
            rows.append({"model": name, "diagnosis": c,
                         "auc": roc_auc_score(Y_test[c], P[c]),
                         "avg_precision": average_precision_score(Y_test[c], P[c]),
                         "f1": f1_score(Y_test[c], P[c] >= 0.5)})
        probs[name], fitted_all[name] = P, fitted
        print(f"  {name:<22} trained in {time.time() - start:5.1f} s")

    scores = pd.DataFrame(rows).set_index(["model", "diagnosis"])
    scores.round(4).to_csv(args.results / tagged("model_scores.csv"))

    summary = []
    for name, P in probs.items():
        lo, hi = bootstrap_macro_auc(Y_test, P)
        summary.append({"model": name,
                        "macro_auc": scores.loc[name, "auc"].mean(),
                        "ci_low": lo, "ci_high": hi,
                        "macro_f1": scores.loc[name, "f1"].mean()})
    summary = pd.DataFrame(summary).set_index("model")
    summary.round(4).to_csv(args.results / tagged("model_summary.csv"))

    best = summary["macro_auc"].idxmax()
    print("\nTest-fold results (macro AUC with 95% bootstrap CI):")
    for m, r in summary.iterrows():
        mark = "  <- best" if m == best else ""
        print(f"  {m:<22} {r.macro_auc:.3f} [{r.ci_low:.3f}-{r.ci_high:.3f}]  "
              f"macro F1 {r.macro_f1:.3f}{mark}")
    print("\nAUC per diagnosis:")
    print(scores["auc"].unstack()[SUPERCLASSES].round(3).to_string())
    print()

    plot_model_comparison(scores, summary, args.figures)
    plot_roc_curves(Y_test, probs, args.figures)
    plot_confusion(Y_test, probs[best], best, args.figures)
    print("  computing feature importance (takes a minute)...")
    feature_importance(fitted_all[best], X_test, Y_test, best,
                       args.figures, args.results)

    if args.signal_only:
        compare_with_full_run(scores, summary, args.results)


def compare_with_full_run(scores: pd.DataFrame, summary: pd.DataFrame,
                          results: Path) -> None:
    """Put the signal-only AUCs next to the full run's, if that run exists."""
    full_path = results / "model_scores.csv"
    if not full_path.exists():
        print("\n(Run without --signal-only first to get the side-by-side comparison.)")
        return
    full = pd.read_csv(full_path, index_col=["model", "diagnosis"])["auc"]
    table = pd.DataFrame({"auc_with_age_sex": full,
                          "auc_signal_only": scores["auc"]})
    table["difference"] = table["auc_with_age_sex"] - table["auc_signal_only"]
    table.round(4).to_csv(results / "demographics_effect.csv")

    macro = table.groupby(level="model")[["auc_with_age_sex", "auc_signal_only"]].mean()
    macro["difference"] = macro["auc_with_age_sex"] - macro["auc_signal_only"]
    print("\nHow much do age and sex add? (macro AUC, test fold)")
    print(macro.loc[summary.index].round(3).to_string())
    print("\nPer diagnosis, best model by full-run AUC:")
    best_full = full.groupby(level="model").mean().idxmax()
    print(table.loc[best_full].loc[SUPERCLASSES].round(3).to_string())
    print(f"\n  saved {results / 'demographics_effect.csv'}")


if __name__ == "__main__":
    main()
