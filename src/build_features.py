"""
CS505 final project, step 1: build the feature table from PTB-XL.

For every ECG in PTB-XL this script:
  1. reads the patient metadata (age, sex, height, weight, heart axis, ...),
  2. turns the SCP-ECG statements into the 5 diagnostic superclasses
     (NORM, MI, STTC, CD, HYP) as 0/1 columns (an ECG can have several),
  3. loads the 10-second, 12-lead waveform at 100 Hz and extracts
     interpretable features: heart rate, heart-rate variability,
     per-lead R-wave and peak-to-peak amplitudes, and the Sokolow-Lyon
     voltage index (a classic hypertrophy marker),
and writes everything to one CSV, one row per ECG.

Usage (run from the project root):
    python src/build_features.py --data-dir data/ptb-xl
    python src/build_features.py --data-dir data/ptb-xl --limit 200   # quick test
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

FS = 100  # sampling rate of the "lr" (low-resolution) records, in Hz
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Signal-quality columns: free text in the CSV, empty when there was no problem.
QUALITY_COLS = ["baseline_drift", "static_noise", "burst_noise",
                "electrodes_problems", "extra_beats"]


# ---------------------------------------------------------------------------
# Metadata and labels
# ---------------------------------------------------------------------------
def load_metadata(data_dir: Path) -> pd.DataFrame:
    """Load ptbxl_database.csv and add the 5 superclass label columns."""
    db = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)

    # scp_statements.csv maps each SCP code to its diagnostic superclass.
    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diagnostic = scp[scp["diagnostic"] == 1]

    def to_superclasses(codes: dict) -> set:
        return {diagnostic.loc[c, "diagnostic_class"]
                for c in codes if c in diagnostic.index}

    labels = db["scp_codes"].apply(to_superclasses)
    for sc in SUPERCLASSES:
        db[sc] = labels.apply(lambda s, sc=sc: int(sc in s))
    db["n_superclasses"] = db[SUPERCLASSES].sum(axis=1)

    # PTB-XL stores ages above 89 in the ~300 range (HIPAA). Cap them at 90.
    db.loc[db["age"] >= 300, "age"] = 90

    # Turn the free-text quality notes into simple yes/no flags.
    for col in QUALITY_COLS:
        db[f"has_{col}"] = db[col].notna().astype(int)

    keep = (["patient_id", "age", "sex", "height", "weight", "site", "device",
             "heart_axis", "infarction_stadium1", "pacemaker", "strat_fold",
             "filename_lr"]
            + [f"has_{c}" for c in QUALITY_COLS]
            + SUPERCLASSES + ["n_superclasses"])
    return db[keep]


# ---------------------------------------------------------------------------
# Signal features
# ---------------------------------------------------------------------------
def bandpass(x: np.ndarray, lo: float = 0.5, hi: float = 40.0,
             fs: int = FS, order: int = 3) -> np.ndarray:
    """Remove baseline wander (<0.5 Hz) and high-frequency noise (>40 Hz)."""
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=0)


def detect_r_peaks(lead: np.ndarray, fs: int = FS) -> np.ndarray:
    """Find R-peak indices in one filtered lead (simplified Pan-Tompkins).

    The squared derivative highlights the steep QRS complex; a moving
    average smooths it into one bump per beat. Peaks of that envelope
    are then snapped to the largest absolute deflection nearby.
    """
    energy = np.diff(lead, prepend=lead[0]) ** 2
    win = max(1, int(0.1 * fs))
    envelope = np.convolve(energy, np.ones(win) / win, mode="same")
    threshold = 0.3 * np.percentile(envelope, 99)
    peaks, _ = find_peaks(envelope, height=threshold, distance=int(0.3 * fs))

    half = int(0.05 * fs)
    refined = []
    for p in peaks:
        lo, hi = max(0, p - half), min(len(lead), p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(lead[lo:hi]))))
    return np.unique(np.array(refined, dtype=int))


def extract_features(signal: np.ndarray, fs: int = FS) -> dict:
    """Compute interpretable features from one (samples x 12) ECG in mV."""
    x = bandpass(signal, fs=fs)
    feats = {}

    # --- Rhythm features from lead II (index 1) -------------------------
    peaks = detect_r_peaks(x[:, 1], fs)
    feats["n_beats"] = len(peaks)
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs                      # seconds between beats
        feats["hr_mean"] = 60.0 / rr.mean()           # beats per minute
        feats["hr_std"] = (60.0 / rr).std()
        feats["sdnn_ms"] = rr.std() * 1000            # overall variability
        feats["rmssd_ms"] = np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000
        feats["rr_cv"] = rr.std() / rr.mean()         # irregularity
    else:
        for k in ["hr_mean", "hr_std", "sdnn_ms", "rmssd_ms", "rr_cv"]:
            feats[k] = np.nan

    # --- Amplitude features for every lead ------------------------------
    for i, name in enumerate(LEADS):
        feats[f"ptp_{name}"] = float(x[:, i].max() - x[:, i].min())
        feats[f"ramp_{name}"] = (float(np.median(x[peaks, i]))
                                 if len(peaks) else np.nan)

    # --- Sokolow-Lyon index: deepest S in V1 + tallest R in V5/V6 --------
    if len(peaks):
        half = int(0.06 * fs)
        s_v1, r_v56 = [], []
        for p in peaks:
            lo, hi = max(0, p - half), min(len(x), p + half + 1)
            s_v1.append(-x[lo:hi, LEADS.index("V1")].min())
            r_v56.append(max(x[lo:hi, LEADS.index("V5")].max(),
                             x[lo:hi, LEADS.index("V6")].max()))
        feats["sokolow_lyon_mv"] = float(np.median(s_v1) + np.median(r_v56))
    else:
        feats["sokolow_lyon_mv"] = np.nan

    return feats


def read_signal(path: Path) -> np.ndarray:
    """Read one WFDB record; returns an array of shape (samples, 12) in mV."""
    import wfdb  # imported here so the rest of the file works without it
    signal, _ = wfdb.rdsamp(str(path))
    return signal


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptb-xl"),
                        help="folder that contains ptbxl_database.csv")
    parser.add_argument("--out", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N ECGs (for a quick test)")
    args = parser.parse_args()

    meta = load_metadata(args.data_dir)
    if args.limit:
        meta = meta.head(args.limit)

    try:
        from tqdm import tqdm
        rows = tqdm(meta.iterrows(), total=len(meta), desc="ECGs")
    except ImportError:
        rows = meta.iterrows()

    records, failures = [], 0
    for ecg_id, row in rows:
        try:
            feats = extract_features(read_signal(args.data_dir / row["filename_lr"]))
        except Exception as err:  # keep going if one file is bad
            failures += 1
            print(f"  skipped ecg_id {ecg_id}: {err}")
            feats = {}
        feats["ecg_id"] = ecg_id
        records.append(feats)

    features = pd.DataFrame(records).set_index("ecg_id")
    table = meta.drop(columns="filename_lr").join(features)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out)

    print(f"\nWrote {len(table):,} rows x {table.shape[1]} columns to {args.out}")
    print(f"Records skipped: {failures}")
    print("ECGs per superclass (an ECG can have more than one):")
    print(table[SUPERCLASSES].sum().to_string())
    print(f"Median heart rate: {table['hr_mean'].median():.1f} bpm")


if __name__ == "__main__":
    main()
