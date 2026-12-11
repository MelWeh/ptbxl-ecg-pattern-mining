# Mining Patterns in Clinical 12-Lead ECGs (PTB-XL)

A data-mining study of **21,799 clinical 12-lead ECGs** from the public
[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset. It asks:

> What patterns link patient characteristics, measurable ECG features and
> cardiac diagnoses, and how far can simple, interpretable features go?

The project turns every ECG into 37 interpretable features (heart rate, heart-rate
variability, wave sizes per lead, the Sokolow-Lyon hypertrophy index, age, sex)
and analyses them three independent ways: **k-means clustering**,
**association rule mining** and **four supervised classifiers**.

*CS505 Data Mining final project.*

---

## Contents

1. [Key results](#key-results)
2. [Repository layout](#repository-layout)
3. [Requirements](#requirements)
4. [Step-by-step: reproduce everything](#step-by-step-reproduce-everything)
5. [What each script does](#what-each-script-does)
6. [Checking that your results match](#checking-that-your-results-match)
7. [Troubleshooting](#troubleshooting)
8. [Methods in brief](#methods-in-brief)
9. [Limitations](#limitations)
10. [Data source and citation](#data-source-and-citation)

---

## Key results

| Finding | Number |
| --- | --- |
| Association rule *Sokolow-Lyon > 3.5 mV → hypertrophy* (the textbook clinical criterion, rediscovered from data) | 74% confidence, 6.0× the base rate |
| Clusters found from signal features alone | 3: high-voltage (hypertrophy 3× overall), low-voltage regular, irregular rhythm |
| Best classifier (random forest / gradient boosting), macro ROC AUC on the held-out test fold | **0.828** [95% CI 0.816–0.839] |
| Same models **without age and sex** | 0.811, so ~95% of the skill above chance comes from the ECG itself |
| Easiest / hardest diagnosis | Hypertrophy (AUC 0.873) / ST-T change (AUC 0.761) |

---

## Repository layout

```text
cs505-ptbxl-ecg-pattern-mining/
├── README.md               this file
├── requirements.txt        Python packages
├── .gitignore              keeps data/ and .venv/ out of git
├── src/                    the four pipeline scripts, run in order
│   ├── build_features.py   step 1: raw ECGs -> feature table
│   ├── explore.py          step 2: dataset overview figures
│   ├── mine_patterns.py    step 3: clustering + association rules
│   └── train_models.py     step 4: classifiers + feature importance
├── figures/                every chart the scripts produce (PNG, 300 dpi)
├── results/                every table the scripts produce (CSV)
└── data/                   NOT in git: you download PTB-XL here (step 2 below)
    ├── ptb-xl/             the unzipped dataset
    ├── features.csv        made by step 1
    └── clusters.csv        made by step 3
```

`figures/` and `results/` are committed, so you can see every result on GitHub
without running anything. `data/` is excluded because the dataset is 1.7 GB and
freely downloadable.

---

## Requirements

| Need | Version / size |
| --- | --- |
| Python | 3.10 or newer |
| Disk space | about 4 GB free (1.7 GB zip + 2 GB unzipped, the zip can be deleted afterwards) |
| RAM | 4 GB is enough |
| Time | about 10 minutes of computing in total, plus the download |
| GPU | not needed |

Python packages (installed in step 3 below): `numpy`, `pandas`, `scipy`,
`scikit-learn`, `matplotlib`, `seaborn`, `wfdb` (reads the ECG files) and `tqdm`
(progress bars).

---

## Step-by-step: reproduce everything

Commands are shown for **Windows PowerShell** (the environment this project was
built in). macOS/Linux equivalents are given where they differ. Run every command
from the **repository root folder** (the folder that contains this README).

### Step 1. Get the code

```powershell
git clone https://github.com/MelWeh/cs505-ptbxl-ecg-pattern-mining.git
cd cs505-ptbxl-ecg-pattern-mining
```

### Step 2. Download the PTB-XL dataset (1.7 GB)

#### Option A: command line

```powershell
mkdir data
curl.exe -L --retry 5 -o data\ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
Expand-Archive data\ptb-xl.zip -DestinationPath data
```

macOS/Linux:

```bash
mkdir -p data
curl -L --retry 5 -o data/ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
unzip data/ptb-xl.zip -d data
```

#### Option B: browser

Open <https://physionet.org/content/ptb-xl/1.0.3/>,
click **"Download the ZIP file"** under *Files*, move the zip into a `data`
folder in the repository, and extract it there (on Windows: right-click →
*Extract All…*).

**Then rename** the extracted folder (its name is long, starting with
`ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3`) to
**`ptb-xl`**. Check that this file exists:

```text
data/ptb-xl/ptbxl_database.csv
```

You can now delete `data/ptb-xl.zip`.

### Step 3. Create a Python environment and install the packages

A virtual environment keeps this project's packages separate from the rest of
your computer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

When the environment is active, your terminal line starts with `(.venv)`.
**Activate it again every time you open a new terminal** (just the second line).

*Optional but recommended for exact reproducibility:* record the package versions
you used with `pip freeze > requirements-lock.txt`.

### Step 4. Run the pipeline

Run the scripts **in this order**; each one uses the output of the one before.

| # | Command | Time* | What it makes |
| --- | --- | --- | --- |
| 1 | `python src/build_features.py --data-dir data/ptb-xl` | a few minutes | `data/features.csv` (one row per ECG) |
| 2 | `python src/explore.py` | < 1 min | 6 overview figures + `results/dataset_summary.csv` |
| 3 | `python src/mine_patterns.py --k 3` | < 1 min | 5 cluster/rule figures + 5 CSV tables + `data/clusters.csv` |
| 4 | `python src/train_models.py` | 1–2 min | 4 model figures + 3 CSV tables |
| 5 | `python src/train_models.py --signal-only` | 1–2 min | same as #4 with `_signal_only` in the names + `results/demographics_effect.csv` |

\*On an ordinary laptop.

**Tip:** to test your setup quickly before the full run, process only 200 ECGs:

```powershell
python src/build_features.py --data-dir data/ptb-xl --limit 200
```

(Then run the full command; the quick run's `features.csv` is overwritten.)

Every script prints what it is doing and lists each file it saves. Every script
also accepts `--help` to list its options, for example
`python src/mine_patterns.py --help`.

---

## What each script does

### `src/build_features.py`: raw ECGs → feature table

For each of the 21,799 ECGs (100 Hz version):

1. Reads patient metadata (age, sex, heart axis, signal-quality notes).
2. Converts the cardiologists' SCP-ECG codes into the 5 **diagnostic
   superclasses** as 0/1 columns (an ECG can have several):

   | Code | Meaning |
   | --- | --- |
   | NORM | Normal ECG |
   | MI | Myocardial infarction (heart attack) |
   | STTC | ST/T change |
   | CD | Conduction disturbance (e.g. bundle branch block) |
   | HYP | Hypertrophy (enlarged heart muscle) |

3. Filters the signal (0.5–40 Hz band-pass) and finds each heartbeat (R peak)
   in lead II with a simplified Pan-Tompkins detector.
4. Computes features: heart rate, heart-rate variability (SDNN, RMSSD,
   irregularity), wave size (peak-to-peak) and R-wave amplitude in all 12
   leads, and the **Sokolow-Lyon index** (S in V1 + R in V5/V6, a classic
   hypertrophy marker).

Ages above 89, which PTB-XL stores near 300 for privacy, are set to 90.

| Option | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | `data/ptb-xl` | folder containing `ptbxl_database.csv` |
| `--out` | `data/features.csv` | where to write the table |
| `--limit N` | all | process only the first N ECGs (quick test) |

### `src/explore.py`: dataset overview

| Output | Shows |
| --- | --- |
| `figures/class_counts.png` | ECGs per diagnosis |
| `figures/cooccurrence.png` | how often two diagnoses appear together |
| `figures/demographics.png` | age by sex and by diagnosis |
| `figures/features_by_class.png` | heart rate, HRV and voltages per diagnosis |
| `figures/feature_correlation.png` | correlations between features |
| `figures/example_ecgs.png` | one real trace per diagnosis (needs `--data-dir`, default `data/ptb-xl`) |
| `results/dataset_summary.csv` | the numbers for the report's dataset table |

### `src/mine_patterns.py`: clustering and association rules

**Part A, clustering.** Groups ECGs by six signal features only (no diagnosis
information), using k-means. Without `--k` it tries k = 2…8 and picks the best
silhouette score; **this project uses `--k 3`**, the second-best score, because
it gives clinically distinct groups (k = 2 only separates hypertrophy).

**Part B, association rules.** Turns each ECG into 17 yes/no items (e.g.
"age 75+", "HR > 100", "Sokolow-Lyon > 3.5 mV") and searches for rules
*items → diagnosis* with an Apriori-style algorithm. A rule is kept if it covers
≥ 1% of ECGs, has ≥ 25% confidence and ≥ 1.5 lift, and beats every simpler rule
it contains by ≥ 5 confidence points.

| Output | Shows |
| --- | --- |
| `figures/cluster_selection.png` | silhouette score for k = 2…8 |
| `figures/cluster_pca.png` | the clusters in 2-D |
| `figures/cluster_profiles.png` | what defines each cluster |
| `figures/cluster_diagnoses.png` | diagnosis rate per cluster |
| `figures/top_rules.png` | strongest feature → diagnosis rules |
| `results/cluster_*.csv` | the numbers behind the cluster figures, with chi-square p-values |
| `results/rules_features_to_diagnosis.csv` | every kept rule |
| `results/rules_diagnosis_cooccurrence.csv` | which diagnoses occur together |
| `data/clusters.csv` | cluster number for every ECG |

| Option | Default | Meaning |
| --- | --- | --- |
| `--k` | best silhouette | number of clusters (**use 3** to match this project) |
| `--min-support` | 0.01 | minimum share of ECGs a rule must cover |
| `--min-confidence` | 0.25 | minimum confidence |
| `--min-lift` | 1.5 | minimum lift |

### `src/train_models.py`: classifiers and feature importance

Trains one yes/no classifier per diagnosis with four models (logistic
regression, random forest, gradient boosting, a small neural network). It uses
PTB-XL's recommended **patient-wise split**: folds 1–9 for training
(19,230 ECGs), fold 10 for testing (2,158 ECGs), so no patient is in both.
Scores are ROC AUC per diagnosis and their average (macro AUC) with a 95%
bootstrap confidence interval. For the best model it measures **permutation
importance** (how much test AUC drops when a feature is shuffled).

`--signal-only` retrains everything **without age and sex** to show how much of
the accuracy comes from the ECG itself. Its outputs get a `_signal_only` suffix
so they never overwrite the main results. **Run the normal version first**; the
signal-only run then prints a side-by-side comparison.

| Output | Shows |
| --- | --- |
| `figures/model_comparison.png` | AUC per diagnosis for every model |
| `figures/roc_curves.png` | ROC curves per diagnosis |
| `figures/feature_importance.png` | top 10 features per diagnosis |
| `figures/confusion_matrices.png` | test-set errors per diagnosis |
| `results/model_scores.csv` | AUC, average precision and F1 per model and diagnosis |
| `results/model_summary.csv` | macro AUC with 95% CI per model |
| `results/feature_importance.csv` | importance of every feature |
| `results/demographics_effect.csv` | with vs. without age and sex (signal-only run) |

---

## Checking that your results match

All randomness is fixed (`random_state = 42`), so a re-run on the same package
versions gives the same numbers. Newer package versions may shift the last
decimal place. Compare what the scripts print with these reference values:

**Step 1** (`build_features.py`):

```text
Wrote 21,799 rows x 53 columns to data\features.csv
Records skipped: 0
NORM    9514
MI      5469
STTC    5235
CD      4898
HYP     2649
Median heart rate: 71.0 bpm
```

**Step 2** (`explore.py`): 18,869 patients; median age 62; 47.9% female;
23.6% of ECGs have more than one diagnosis; 411 have no superclass label.

**Step 3** (`mine_patterns.py --k 3`):

```text
k = 2: silhouette = 0.280
k = 3: silhouette = 0.223
cluster sizes: 1: 5,036, 2: 12,365, 3: 4,398
21,388 labelled ECGs, 17 feature items
53 feature -> diagnosis rules kept
10 diagnosis -> diagnosis rules kept
```

and the rule `Sokolow-Lyon > 3.5 mV -> HYP` with 912 ECGs, confidence 0.74,
lift 6.01. (With `--k 3` the silhouette scores are not printed, because k is
fixed; run once without `--k` to see them.)

**Step 4** (`train_models.py`):

```text
Train: 19,230 ECGs (folds 1-9)  |  Test: 2,158 ECGs (fold 10)  |  37 features
Logistic regression    0.805 [0.792-0.815]
Random forest          0.828 [0.816-0.838]
Gradient boosting      0.828 [0.817-0.839]
Neural network (MLP)   0.825 [0.814-0.835]
```

**Step 5** (`train_models.py --signal-only`): macro AUC 0.778 / 0.811 / 0.810 /
0.808 for the same four models.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'pandas'` (or any package) | The virtual environment is not active. Run `.venv\Scripts\Activate.ps1` (macOS/Linux: `source .venv/bin/activate`) so `(.venv)` shows, then `pip install -r requirements.txt`. If it still fails, call the environment's Python directly: `.venv\Scripts\python.exe src/build_features.py ...` |
| PowerShell: *"running scripts is disabled on this system"* when activating | Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| `Expand-Archive`: *"End of Central Directory record could not be found"* | The download is incomplete. Check its size with `(Get-Item data\ptb-xl.zip).Length / 1GB` (should be about 1.7). Re-download with `curl.exe -L -C - --retry 5 ...` (resumes) or use the browser (Option B). |
| `FileNotFoundError: ... ptbxl_database.csv` | The dataset folder is not at `data/ptb-xl`. Rename the extracted folder, or pass its real location with `--data-dir`. |
| `data/features.csv` not found (steps 2–4) | Run step 1 first. |
| `ConvergenceWarning` during step 4 | Harmless; results are unaffected. |
| VS Code runs the wrong Python | `Ctrl+Shift+P` → *Python: Select Interpreter* → pick the one inside `.venv`. |
| Results differ slightly from the reference values | Different package versions. Compare with `pip freeze`; differences in the third decimal are expected. |

---

## Methods in brief

- **Data:** PTB-XL v1.0.3, 100 Hz records; 411 ECGs without a superclass label
  are excluded from every diagnosis-based analysis.
- **Features (37):** age, sex, heart rate and its SD, SDNN, RMSSD, RR
  coefficient of variation, beat count, Sokolow-Lyon index, QRS peak-to-peak
  and R amplitude in each of the 12 leads, left/right axis deviation,
  pacemaker and noisy-recording flags. Height and weight are excluded
  (57–68% missing); infarction stage is excluded because it would leak the
  MI label.
- **Clustering:** 6 condensed signal features, clipped to the 1st–99th
  percentile and standardized; k-means (10 initializations); silhouette on a
  5,000-ECG sample; chi-square test per diagnosis.
- **Association rules:** clinical cut-offs where they exist (HR < 60 / > 100,
  Sokolow-Lyon > 3.5 mV, low limb voltage < 0.5 mV), quartiles otherwise;
  rules of up to 3 items, ranked by lift.
- **Classification:** one binary model per diagnosis; logistic regression,
  random forest (300 trees), histogram gradient boosting, MLP (64-32);
  ROC AUC with 300-sample bootstrap CI; permutation importance (5 repeats);
  signal-only ablation.

---

## Limitations

- Heart-rate variability from a 10-second, 100 Hz recording is rough and
  includes some beat-detection errors (clinical standards use ≥ 5 minutes).
- No ST-segment or T-wave features are extracted, which is why ST-T change
  (STTC) is the hardest class.
- Permutation importance undervalues correlated features (the 24 lead
  amplitudes), so the signal-only ablation is the better measure of their
  joint value.
- Association rules show co-occurrence, not cause.
- PTB-XL was recorded 1989–1996 with devices from one manufacturer; results
  should be validated on independent data.

---

## Data source and citation

PTB-XL is hosted on PhysioNet; see its page for the data license and terms of
use. If you use this code or dataset, cite:

> Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I.,
> Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available
> electrocardiography dataset. *Scientific Data*, 7, 154.
>
> Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet:
> Components of a new research resource for complex physiologic signals.
> *Circulation*, 101(23), e215–e220.
