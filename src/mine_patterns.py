"""
CS505 final project, step 3: data mining on the PTB-XL feature table.

Part A - Clustering (unsupervised)
    Groups ECGs by their signal features alone (heart rate, variability,
    voltages), with no diagnosis information. It then checks how age, sex
    and the 5 diagnoses spread across the groups, to see whether
    signal-defined groups line up with real cardiac conditions.

Part B - Association rules
    Turns patients and signals into yes/no "items" (e.g. "age 75+",
    "HR > 100", "Sokolow-Lyon > 3.5 mV") and searches, Apriori-style, for
    rules of the form  {items} -> diagnosis  with high lift. Also mines
    diagnosis -> diagnosis rules (which conditions occur together).

Outputs
    figures/cluster_selection.png   silhouette score for k = 2..8
    figures/cluster_pca.png         clusters in 2-D (PCA projection)
    figures/cluster_profiles.png    what makes each cluster different
    figures/cluster_diagnoses.png   diagnosis mix per cluster vs. overall
    figures/top_rules.png           strongest feature -> diagnosis rules
    results/cluster_selection.csv, cluster_profiles.csv, cluster_diagnoses.csv
    results/rules_features_to_diagnosis.csv
    results/rules_diagnosis_cooccurrence.csv
    data/clusters.csv               cluster label per ECG (for step 4)

Usage (run from the project root):
    python src/mine_patterns.py
    python src/mine_patterns.py --k 4          # force a number of clusters
"""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_COLORS = {"NORM": "#4C78A8", "MI": "#E45756", "STTC": "#F58518",
                "CD": "#54A24B", "HYP": "#B279A2"}
CLUSTER_COLORS = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A",
                  "#66A61E", "#E6AB02", "#A6761D", "#666666"]
LIMB = ["I", "II", "III", "aVR", "aVL", "aVF"]
CHEST = ["V1", "V2", "V3", "V4", "V5", "V6"]

# Signal features used for clustering, with readable names for the figures.
CLUSTER_FEATURES = {
    "hr_mean": "Heart rate (bpm)",
    "log_sdnn": "HR variability, log SDNN",
    "limb_voltage": "Limb-lead voltage (mV)",
    "chest_voltage": "Chest-lead voltage (mV)",
    "sokolow_lyon_mv": "Sokolow-Lyon (mV)",
    "ramp_V1": "R amplitude in V1 (mV)",
}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.titlesize": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_dir / name}")


# ===========================================================================
# Part A: clustering
# ===========================================================================
def add_summary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Condense the 24 per-lead amplitudes into a few interpretable summaries."""
    df = df.copy()
    df["limb_voltage"] = df[[f"ptp_{l}" for l in LIMB]].median(axis=1)
    df["chest_voltage"] = df[[f"ptp_{l}" for l in CHEST]].median(axis=1)
    df["log_sdnn"] = np.log1p(df["sdnn_ms"])  # SDNN is very right-skewed
    return df


def prepare_matrix(df: pd.DataFrame) -> np.ndarray:
    """Fill gaps, clip extreme values, and put every feature on one scale."""
    X = df[list(CLUSTER_FEATURES)].copy()
    X = X.fillna(X.median())
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    X = X.clip(lo, hi, axis=1)  # stop a few extreme ECGs dominating
    return StandardScaler().fit_transform(X)


def choose_k(X: np.ndarray, k_values, out_fig: Path, out_res: Path) -> int:
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(X), size=min(5000, len(X)), replace=False)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        sil = silhouette_score(X[sample], km.labels_[sample])
        rows.append({"k": k, "silhouette": sil, "inertia": km.inertia_})
        print(f"    k = {k}: silhouette = {sil:.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(out_res / "cluster_selection.csv", index=False)

    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(table["k"], table["silhouette"], marker="o", color="#333333")
    ax.axvline(best_k, color="#E45756", ls="--", lw=1)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score (higher = better)")
    ax.set_title(f"Choosing k (best: k = {best_k})")
    save(fig, out_fig, "cluster_selection.png")
    return best_k


def plot_pca(X: np.ndarray, labels: np.ndarray, out_fig: Path) -> None:
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    pts = pca.transform(X)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(6000, len(X)), replace=False)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    for c in np.unique(labels):
        m = labels[idx] == c
        ax.scatter(pts[idx][m, 0], pts[idx][m, 1], s=6, alpha=0.5,
                   color=CLUSTER_COLORS[c], label=f"Cluster {c + 1}")
    var = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.0f}% of variance)")
    ax.set_title("ECG clusters, projected to 2-D")
    ax.legend(frameon=False, markerscale=3, fontsize=9)
    save(fig, out_fig, "cluster_pca.png")


def profile_clusters(df: pd.DataFrame, labels: np.ndarray,
                     out_fig: Path, out_res: Path) -> None:
    d = df.assign(cluster=labels + 1)
    cols = list(CLUSTER_FEATURES) + ["age"]
    names = list(CLUSTER_FEATURES.values()) + ["Age (years)"]

    medians = d.groupby("cluster")[cols].median()
    medians["female_pct"] = d.groupby("cluster")["sex"].mean() * 100
    medians["n_ecgs"] = d.groupby("cluster").size()
    medians.to_csv(out_res / "cluster_profiles.csv")

    # Colour = how far each cluster's mean sits from the overall mean (z-score).
    z = (d.groupby("cluster")[cols].mean() - d[cols].mean()) / d[cols].std()
    z["female"] = ((d.groupby("cluster")["sex"].mean() - d["sex"].mean())
                   / d["sex"].std())
    show = medians[cols + ["female_pct"]]
    labels_x = names + ["Female (%)"]

    fig, ax = plt.subplots(figsize=(1.15 * len(labels_x) + 1.5,
                                    0.6 * len(z) + 1.6))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(labels_x)), labels_x, rotation=30, ha="right")
    ax.set_yticks(range(len(z)),
                  [f"Cluster {c} (n = {medians.loc[c, 'n_ecgs']:,})" for c in z.index])
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = show.values[i, j]
            ax.text(j, i, f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if abs(z.values[i, j]) > 1 else "black")
    fig.colorbar(im, ax=ax, shrink=0.9, label="vs. overall (z)")
    ax.set_title("Cluster profiles (text = cluster median; colour = above/below "
                 "the overall average)")
    save(fig, out_fig, "cluster_profiles.png")


def cluster_vs_diagnosis(df: pd.DataFrame, labels: np.ndarray,
                         out_fig: Path, out_res: Path) -> None:
    d = df.assign(cluster=labels + 1)
    d = d[d["n_superclasses"] > 0]  # only ECGs with a diagnosis label
    pct = d.groupby("cluster")[SUPERCLASSES].mean() * 100
    overall = d[SUPERCLASSES].mean() * 100
    lift = (pct / overall).clip(lower=0.01)  # avoid log(0) for empty cells

    table = pct.round(1).add_suffix("_pct")
    for c in SUPERCLASSES:  # is the diagnosis rate different across clusters?
        _, p, _, _ = chi2_contingency(pd.crosstab(d["cluster"], d[c]))
        table[f"{c}_chi2_p"] = p
    table.to_csv(out_res / "cluster_diagnoses.csv")

    fig, ax = plt.subplots(figsize=(6.2, 0.6 * len(pct) + 1.8))
    im = ax.imshow(np.log2(lift.values), cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                   aspect="auto")
    ax.set_xticks(range(5), [f"{c}\n(all: {overall[c]:.0f}%)" for c in SUPERCLASSES])
    ax.set_yticks(range(len(pct)), [f"Cluster {c}" for c in pct.index])
    for i in range(pct.shape[0]):
        for j in range(5):
            ax.text(j, i, f"{pct.values[i, j]:.0f}%", ha="center", va="center",
                    fontsize=9, color="white"
                    if abs(np.log2(lift.values[i, j])) > 1 else "black")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_ticks([-1, 0, 1], labels=["half as common", "same as overall",
                                     "twice as common"])
    ax.set_title("Diagnosis rate in each cluster")
    save(fig, out_fig, "cluster_diagnoses.png")


# ===========================================================================
# Part B: association rules
# ===========================================================================
def build_items(df: pd.DataFrame) -> pd.DataFrame:
    """Turn each ECG into yes/no items. Clinical cut-offs where they exist."""
    limb_ptp = df[[f"ptp_{l}" for l in LIMB]]
    sdnn_q1, sdnn_q3 = df["sdnn_ms"].quantile([0.25, 0.75])
    v2_q3 = df["ptp_V2"].quantile(0.75)
    axis = df["heart_axis"].fillna("").astype(str)

    items = pd.DataFrame(index=df.index)
    items["age < 40"] = df["age"] < 40
    items["age 40-59"] = df["age"].between(40, 59)
    items["age 60-74"] = df["age"].between(60, 74)
    items["age 75+"] = df["age"] >= 75
    items["female"] = df["sex"] == 1
    items["male"] = df["sex"] == 0
    items["HR < 60 (slow)"] = df["hr_mean"] < 60
    items["HR > 100 (fast)"] = df["hr_mean"] > 100
    items["low HRV (bottom 25%)"] = df["sdnn_ms"] <= sdnn_q1
    items["high HRV (top 25%)"] = df["sdnn_ms"] >= sdnn_q3
    items["Sokolow-Lyon > 3.5 mV"] = df["sokolow_lyon_mv"] > 3.5
    items["high V2 voltage (top 25%)"] = df["ptp_V2"] >= v2_q3
    items["low limb voltage (< 0.5 mV)"] = (limb_ptp < 0.5).all(axis=1)
    items["left axis deviation"] = axis.str.contains("LAD")
    items["right axis deviation"] = axis.str.contains("RAD")
    items["pacemaker"] = df["pacemaker"].notna()
    has_cols = [c for c in df.columns if c.startswith("has_")]
    items["noisy recording"] = df[has_cols].sum(axis=1) > 0
    for c in SUPERCLASSES:
        items[c] = df[c] == 1
    return items.fillna(False).astype(bool)


def mine_rules(items: pd.DataFrame, antecedents, consequents,
               min_support: float, max_len: int,
               min_conf: float, min_lift: float,
               min_improvement: float = 0.05) -> pd.DataFrame:
    """Apriori-style search for rules  {antecedent items} -> one consequent.

    1. Find every combination of up to `max_len` antecedent items that
       occurs in at least `min_support` of ECGs, growing one item at a time
       and only extending combinations that were already frequent (Apriori).
    2. For each combination A and each consequent C, compute
         support    = P(A and C)
         confidence = P(C | A)
         lift       = P(C | A) / P(C)     (> 1 means A makes C more likely)
    3. Keep a rule only if it beats every simpler rule it contains by at
       least `min_improvement` confidence (each added item must earn its
       place), so the list isn't padded with near-duplicates.
    """
    X = items.to_numpy()
    n = len(X)
    col = {name: i for i, name in enumerate(items.columns)}
    ante_idx = [col[a] for a in antecedents]

    level = [(i,) for i in ante_idx if X[:, i].mean() >= min_support]
    frequent = list(level)
    for _ in range(2, max_len + 1):
        prev = set(level)
        candidates = {tuple(sorted(a + (i,))) for a in level for i in ante_idx
                      if i > a[-1]}
        candidates = {c for c in candidates
                      if all(s in prev for s in combinations(c, len(c) - 1))}
        level = [c for c in candidates if X[:, c].all(axis=1).mean() >= min_support]
        frequent += level

    conf_of = {}
    rows = []
    for itemset in frequent:
        mask = X[:, itemset].all(axis=1)
        sup_a = mask.mean()
        for c_name in consequents:
            j = col[c_name]
            if j in itemset:
                continue
            both = (mask & X[:, j]).sum()
            conf = both / mask.sum()
            conf_of[(itemset, j)] = conf
            rows.append({"itemset": itemset, "j": j,
                         "antecedent": " + ".join(items.columns[i] for i in itemset),
                         "consequent": c_name, "n_ecgs": int(both),
                         "support": both / n, "antecedent_support": sup_a,
                         "confidence": conf, "lift": conf / X[:, j].mean()})
    rules = pd.DataFrame(rows)
    if rules.empty:
        return rules

    def improves_on_subsets(r) -> bool:
        for size in range(1, len(r["itemset"])):
            for sub in combinations(r["itemset"], size):
                if conf_of.get((sub, r["j"]), 0) + min_improvement > r["confidence"]:
                    return False
        return True

    keep = ((rules["support"] >= min_support) & (rules["confidence"] >= min_conf)
            & (rules["lift"] >= min_lift))
    rules = rules[keep]
    rules = rules[rules.apply(improves_on_subsets, axis=1)]
    return (rules.drop(columns=["itemset", "j"])
            .sort_values("lift", ascending=False).reset_index(drop=True))


def plot_top_rules(rules: pd.DataFrame, out_fig: Path, top: int = 15) -> None:
    if rules.empty:
        print("  skipped top_rules.png (no rules passed the thresholds)")
        return
    r = rules.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(r) + 1.2))
    ax.barh(range(len(r)), r["lift"],
            color=[CLASS_COLORS[c] for c in r["consequent"]])
    ax.set_yticks(range(len(r)),
                  [f"{a}  →  {c}" for a, c in zip(r["antecedent"], r["consequent"])],
                  fontsize=8.5)
    for i, (lift, conf, n) in enumerate(zip(r["lift"], r["confidence"], r["n_ecgs"])):
        ax.text(lift + 0.03, i, f"conf {conf:.0%}, n = {n:,}", va="center", fontsize=8)
    ax.axvline(1, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("Lift (how many times more likely than average)")
    ax.set_xlim(0, r["lift"].max() * 1.35)
    ax.set_title(f"Top {len(r)} association rules: patient & signal features → diagnosis")
    save(fig, out_fig, "top_rules.png")


# ===========================================================================
# Main
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--k", type=int, default=None,
                        help="number of clusters (default: best silhouette, 2-8)")
    parser.add_argument("--min-support", type=float, default=0.01)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--min-lift", type=float, default=1.5)
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True)
    args.results.mkdir(exist_ok=True)

    df = add_summary_features(pd.read_csv(args.features, index_col="ecg_id"))
    print(f"Loaded {len(df):,} ECGs")

    # ---- Part A ----------------------------------------------------------
    print("\nPart A: clustering on signal features")
    X = prepare_matrix(df)
    k = args.k or choose_k(X, range(2, 9), args.figures, args.results)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    labels = km.labels_
    print(f"  using k = {k}; cluster sizes: "
          + ", ".join(f"{c + 1}: {n:,}" for c, n in
                      zip(*np.unique(labels, return_counts=True))))
    pd.Series(labels + 1, index=df.index, name="cluster").to_csv(
        args.features.parent / "clusters.csv")
    plot_pca(X, labels, args.figures)
    profile_clusters(df, labels, args.figures, args.results)
    cluster_vs_diagnosis(df, labels, args.figures, args.results)

    # ---- Part B ----------------------------------------------------------
    print("\nPart B: association rules")
    labelled = df[df["n_superclasses"] > 0]
    items = build_items(labelled)
    feature_items = [c for c in items.columns if c not in SUPERCLASSES]
    print(f"  {len(labelled):,} labelled ECGs, {len(feature_items)} feature items")

    rules = mine_rules(items, feature_items, SUPERCLASSES, args.min_support,
                       max_len=3, min_conf=args.min_confidence,
                       min_lift=args.min_lift)
    rules.to_csv(args.results / "rules_features_to_diagnosis.csv", index=False)
    print(f"  {len(rules)} feature -> diagnosis rules kept")
    plot_top_rules(rules, args.figures)

    dx_rules = mine_rules(items, SUPERCLASSES, SUPERCLASSES, args.min_support,
                          max_len=2, min_conf=args.min_confidence, min_lift=1.0)
    dx_rules.to_csv(args.results / "rules_diagnosis_cooccurrence.csv", index=False)
    print(f"  {len(dx_rules)} diagnosis -> diagnosis rules kept")

    show = ["antecedent", "consequent", "n_ecgs", "confidence", "lift"]
    with pd.option_context("display.width", 140, "display.max_colwidth", 60):
        if not rules.empty:
            print("\nTop 10 feature -> diagnosis rules:")
            print(rules[show].head(10).round(2).to_string(index=False))
        if not dx_rules.empty:
            print("\nTop diagnosis co-occurrence rules:")
            print(dx_rules[show].head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
