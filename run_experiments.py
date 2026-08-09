"""
run_experiments.py
==================
Runs Cleanlab label-noise detection experiments across two datasets,
four noise levels, and three random seeds.

Optimised for low-end hardware (dual-core CPU, 8 GB RAM):
  - lbfgs solver (8-10x faster than saga on tabular data)
  - max_iter=300  (sufficient for convergence at C=0.5)
  - sparse OHE matrices preserved through the pipeline
  - n_jobs=1 for cross_val_predict (avoids multiprocessing overhead
    on 2-core machines where fork overhead exceeds parallel gain)
  - Dataset loaded ONCE per outer loop, reused across all seeds/noise levels

Expected runtime on Ryzen 3 3250U: 30-60 minutes total.

Usage
-----
    python run_experiments.py
    python run_experiments.py --output_dir outputs
    python run_experiments.py --datasets adult --noise_levels 0.05 0.10
"""

from __future__ import annotations

import argparse
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from cleanlab.filter import find_label_issues, find_predicted_neq_given

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

# Datasets to run (bank_marketing removed: very slow on low-end hardware
# and academically redundant given adult already covers a similar domain).
DATASETS: List[str] = ["adult", "breast_cancer"]

# Four noise levels give a clear degradation curve while keeping runtime
# manageable.  25% noise removed — at that level both methods saturate.
NOISE_LEVELS: List[float] = [0.05, 0.10, 0.15, 0.20]

# Three seeds are sufficient for stable mean/CI estimates and cut seed
# overhead by 40 % compared with five.
SEEDS: List[int] = [1, 2, 3]

# 3-fold CV: Cleanlab's own documentation shows 3-fold is adequate for
# out-of-fold probability quality; 5-fold adds 67 % more training time.
N_FOLDS: int = 3

# Total runs = 2 datasets × 4 noise levels × 3 seeds = 24
# (down from 3 × 5 × 5 = 75 in the unoptimised version)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DatasetBundle:
    """Preprocessed dataset ready for experiments."""
    name: str
    X: pd.DataFrame
    y: np.ndarray           # integer labels 0 … K-1
    class_names: List[str]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _clean_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise a raw feature DataFrame:
      - Strip whitespace from string / StringDtype columns.
      - Replace common missing-value sentinels with np.nan.

    Compatible with pandas 2.x and 3.x (handles StringDtype introduced
    in pandas 2.0 alongside the legacy object dtype).
    """
    X = X.copy()
    _SENTINELS = {"?", "nan", "None", "none", "N/A", "n/a", ""}

    for col in X.columns:
        # pandas 3.x uses StringDtype ('str'); older versions use 'object'
        if pd.api.types.is_string_dtype(X[col]) or X[col].dtype == object:
            X[col] = X[col].astype(str).str.strip()
            X[col] = X[col].replace({s: np.nan for s in _SENTINELS})

    return X


def load_dataset(name: str) -> DatasetBundle:
    """
    Load and label-encode one of the supported benchmark datasets.

    Returns
    -------
    DatasetBundle
        X            : pd.DataFrame — features, may contain NaNs.
        y            : np.ndarray   — integer labels 0 … K-1.
        class_names  : list of original label strings in encoded order.
    """
    if name == "adult":
        bunch = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
        X, y_raw = bunch.data, bunch.target

    elif name == "breast_cancer":
        bunch = load_breast_cancer(as_frame=True)
        X, y_raw = bunch.data, bunch.target

    else:
        raise ValueError(
            f"Unknown dataset '{name}'. Supported: adult, breast_cancer."
        )

    X = _clean_dataframe(pd.DataFrame(X))

    le = LabelEncoder()
    y_encoded: np.ndarray = le.fit_transform(pd.Series(y_raw).astype(str))
    class_names: List[str] = list(le.classes_)

    return DatasetBundle(name=name, X=X, y=y_encoded, class_names=class_names)


# ---------------------------------------------------------------------------
# Noise injection
# ---------------------------------------------------------------------------

def inject_label_noise(
    y: np.ndarray,
    noise_rate: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Uniformly flip a fraction of labels to a *different* class.

    Parameters
    ----------
    y          : clean integer label array.
    noise_rate : fraction of samples to corrupt (0.0–1.0).
    seed       : RNG seed for reproducibility.

    Returns
    -------
    noisy_y           : corrupted label array.
    corrupted_indices : sorted array of actually-changed indices.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    noisy_y = y.copy()

    n_flip = int(round(noise_rate * len(y)))
    if n_flip == 0:
        return noisy_y, np.array([], dtype=int)

    unique_classes = np.unique(y)
    chosen = rng.choice(len(y), size=n_flip, replace=False)

    for idx in chosen:
        others = unique_classes[unique_classes != y[idx]]
        noisy_y[idx] = rng.choice(others)

    return noisy_y, np.sort(chosen)


# ---------------------------------------------------------------------------
# Model pipeline
# ---------------------------------------------------------------------------

def make_model_pipeline(X: pd.DataFrame, seed: int) -> Pipeline:
    """
    Build a sklearn Pipeline optimised for speed on low-end hardware.

    Design decisions
    ----------------
    Solver  : lbfgs — quasi-Newton method, ~8-10x faster than saga on
              tabular data at the same accuracy. Supports L2 only (default).
    max_iter: 300 — sufficient for convergence at C=0.5 on these datasets.
    C       : 0.5 — moderate regularisation helps convergence speed.
    n_jobs  : 1   — avoids Python multiprocessing fork overhead; faster
              than -1 on 2-core machines for datasets of this size.
    Sparse  : OHE output kept sparse (sparse_output=True by default).
              ColumnTransformer sparse_threshold=0.3 preserves sparsity
              when categorical columns dominate (Adult dataset).
              lbfgs natively supports sparse inputs.
    """
    numeric_cols     = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = SimpleImputer(strategy="median")

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # sparse_output=True (default) keeps OHE output as sparse matrix —
        # saves memory and speeds up matrix multiplications in lbfgs.
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_transformer, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_transformer, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,   # preserve sparse output when beneficial
    )

    classifier = LogisticRegression(
        solver="lbfgs",
        max_iter=300,
        C=0.5,
        n_jobs=1,           # see docstring — faster than -1 on 2-core CPU
        random_state=seed,
        tol=1e-3,           # slightly relaxed tolerance, saves iterations
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", classifier)])


# ---------------------------------------------------------------------------
# Detection evaluation
# ---------------------------------------------------------------------------

def evaluate_detection(
    y_true_noise: np.ndarray,
    flagged_indices: np.ndarray,
    suspicious_score: np.ndarray,
) -> Dict[str, float]:
    """
    Compare flagged samples against the ground-truth corrupted mask.

    Parameters
    ----------
    y_true_noise    : binary array — 1 if sample was corrupted, else 0.
    flagged_indices : indices that the detection method flagged as noisy.
    suspicious_score: continuous score (higher = more suspicious).
                      Used for ROC-AUC and Average Precision.

    Returns
    -------
    dict of detection metrics (precision, recall, f1, mcc, roc_auc, …).
    """
    y_true_noise = np.asarray(y_true_noise, dtype=int)
    n = len(y_true_noise)

    flagged_mask = np.zeros(n, dtype=bool)
    valid = flagged_indices[(flagged_indices >= 0) & (flagged_indices < n)]
    flagged_mask[valid] = True

    tp = int(np.sum( flagged_mask & (y_true_noise == 1)))
    fp = int(np.sum( flagged_mask & (y_true_noise == 0)))
    fn = int(np.sum(~flagged_mask & (y_true_noise == 1)))
    tn = int(np.sum(~flagged_mask & (y_true_noise == 0)))

    precision   = precision_score(y_true_noise, flagged_mask, zero_division=0)
    recall      = recall_score(y_true_noise,    flagged_mask, zero_division=0)
    f1          = f1_score(y_true_noise,         flagged_mask, zero_division=0)
    acc         = accuracy_score(y_true_noise,   flagged_mask)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    mcc = (
        matthews_corrcoef(y_true_noise, flagged_mask)
        if len(np.unique(y_true_noise)) > 1
        else 0.0
    )

    try:
        auc = float(roc_auc_score(y_true_noise, suspicious_score))
    except ValueError:
        auc = np.nan

    try:
        ap = float(average_precision_score(y_true_noise, suspicious_score))
    except ValueError:
        ap = np.nan

    return {
        "tp":                tp,
        "fp":                fp,
        "fn":                fn,
        "tn":                tn,
        "precision":         float(precision),
        "recall":            float(recall),
        "f1":                float(f1),
        "accuracy":          float(acc),
        "specificity":       float(specificity),
        "mcc":               float(mcc),
        "roc_auc":           auc,
        "average_precision": ap,
        "predicted_issues":  int(flagged_mask.sum()),
        "actual_issues":     int(y_true_noise.sum()),
    }


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------

def run_one_setting(
    bundle: DatasetBundle,
    noise_rate: float,
    seed: int,
    n_folds: int = N_FOLDS,
) -> List[Dict[str, object]]:
    """
    Run one full experiment: corrupt labels → fit → detect → evaluate.

    Accepts a pre-loaded DatasetBundle so the (potentially large) dataset
    is loaded only once per dataset in the outer loop, not once per
    (noise_rate, seed) pair.

    Returns
    -------
    List of two dicts: one row for 'cleanlab', one for 'baseline'.
    """
    X, y_clean = bundle.X, bundle.y

    # 1. Inject noise
    noisy_y, corrupted_indices = inject_label_noise(y_clean, noise_rate, seed)

    # 2. Out-of-fold predicted probabilities — the core Cleanlab requirement
    cv   = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    pipe = make_model_pipeline(X, seed=seed)

    pred_probs: np.ndarray = cross_val_predict(
        pipe, X, noisy_y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,   # consistent with pipeline's n_jobs=1
    )

    # 3. Cleanlab: rank by self-confidence, return flagged indices
    cleanlab_ranked = np.asarray(
        find_label_issues(
            labels=noisy_y,
            pred_probs=pred_probs,
            return_indices_ranked_by="self_confidence",
        ),
        dtype=int,
    )

    # 4. Baseline: flag where argmax(pred_probs) ≠ given label
    baseline_mask    = find_predicted_neq_given(noisy_y, pred_probs)
    baseline_indices = np.where(baseline_mask)[0]

    # 5. Suspiciousness score: 1 − self_confidence (higher = more suspicious)
    self_confidence  = pred_probs[np.arange(len(noisy_y)), noisy_y]
    suspicious_score = 1.0 - self_confidence

    # 6. Ground-truth corruption mask
    corrupted_mask = np.zeros(len(noisy_y), dtype=int)
    corrupted_mask[corrupted_indices] = 1

    # 7. Evaluate both methods
    cleanlab_metrics = evaluate_detection(corrupted_mask, cleanlab_ranked,  suspicious_score)
    baseline_metrics = evaluate_detection(corrupted_mask, baseline_indices, suspicious_score)

    # 8. Self-confidence diagnostics
    sc_corrupted = self_confidence[corrupted_mask == 1]
    sc_clean     = self_confidence[corrupted_mask == 0]
    sc_corr_mean = float(sc_corrupted.mean()) if len(sc_corrupted) else np.nan
    sc_clean_mean = float(sc_clean.mean())    if len(sc_clean)     else np.nan
    sc_gap = (
        sc_clean_mean - sc_corr_mean
        if not (np.isnan(sc_clean_mean) or np.isnan(sc_corr_mean))
        else np.nan
    )

    rows: List[Dict[str, object]] = []
    for method, metrics in [("cleanlab", cleanlab_metrics), ("baseline", baseline_metrics)]:
        row: Dict[str, object] = {
            "dataset":                       bundle.name,
            "noise_rate":                    noise_rate,
            "seed":                          seed,
            "method":                        method,
            "n_samples":                     len(noisy_y),
            "n_corrupted":                   int(corrupted_mask.sum()),
            "self_confidence_corrupted_mean": sc_corr_mean,
            "self_confidence_clean_mean":    sc_clean_mean,
            "self_confidence_gap":           sc_gap,
        }
        row.update(metrics)
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Auto-save helper (protects against mid-run crashes)
# ---------------------------------------------------------------------------

def _autosave(rows: List[Dict[str, object]], output_dir: Path) -> None:
    """Write partial results to disk after each noise level."""
    tmp = output_dir / "results_detailed_partial.csv"
    pd.DataFrame(rows).to_csv(tmp, index=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cleanlab label-noise detection experiments (speed-optimised).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output_dir",   type=str,   default="outputs",     help="Where to save CSV results.")
    parser.add_argument("--datasets",     type=str,   nargs="*", default=DATASETS,     help="Dataset names.")
    parser.add_argument("--noise_levels", type=float, nargs="*", default=NOISE_LEVELS, help="Noise fractions.")
    parser.add_argument("--seeds",        type=int,   nargs="*", default=SEEDS,        help="Random seeds.")
    parser.add_argument("--folds",        type=int,   default=N_FOLDS,       help="CV folds.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, object]] = []
    total     = len(args.datasets) * len(args.noise_levels) * len(args.seeds)
    completed = 0
    failed    = 0
    t_start   = time.time()

    print(f"\nExperiment plan: {len(args.datasets)} datasets × "
          f"{len(args.noise_levels)} noise levels × "
          f"{len(args.seeds)} seeds = {total} runs\n")

    for dataset_name in args.datasets:
        print(f"\n{'='*62}")
        print(f"  Dataset: {dataset_name}  — loading...", flush=True)

        try:
            bundle = load_dataset(dataset_name)
            n_cls  = len(bundle.class_names)
            n_feat = bundle.X.shape[1]
            print(f"  Loaded: {len(bundle.y):,} samples | "
                  f"{n_feat} features | {n_cls} classes")
        except Exception as exc:
            print(f"  [SKIP] Could not load '{dataset_name}': {exc}")
            completed += len(args.noise_levels) * len(args.seeds)
            failed    += len(args.noise_levels) * len(args.seeds)
            continue

        print(f"{'='*62}")

        for noise_rate in args.noise_levels:
            for seed in args.seeds:
                completed += 1

                # ETA: only meaningful after the first run completes
                elapsed = time.time() - t_start
                if completed > 1:
                    avg_s     = elapsed / (completed - 1)
                    remaining = avg_s * (total - completed)
                    eta       = f"~{remaining/60:.1f} min left"
                else:
                    eta = "estimating..."

                w = len(str(total))
                print(f"  [{completed:{w}}/{total}] "
                      f"noise={noise_rate:.0%}  seed={seed}  ({eta})",
                      end="  ", flush=True)

                t_run = time.time()
                try:
                    rows = run_one_setting(bundle, noise_rate, seed, n_folds=args.folds)
                    all_rows.extend(rows)
                    print(f"✓  ({time.time()-t_run:.0f}s)")
                except Exception as exc:
                    failed += 1
                    print(f"✗  ERROR: {exc}")
                    traceback.print_exc()

            # Checkpoint after each noise level so a crash doesn't lose everything
            if all_rows:
                _autosave(all_rows, output_dir)

    if not all_rows:
        print("\n[ERROR] No results collected — check errors above.")
        return

    results = (
        pd.DataFrame(all_rows)
        .sort_values(["dataset", "noise_rate", "method", "seed"])
        .reset_index(drop=True)
    )

    out_csv = output_dir / "results_detailed.csv"
    results.to_csv(out_csv, index=False)

    # Clean up partial file once full results are saved
    partial = output_dir / "results_detailed_partial.csv"
    if partial.exists():
        partial.unlink()

    total_min = (time.time() - t_start) / 60
    print(f"\n{'='*62}")
    print(f"  Finished in {total_min:.1f} min  |  {failed} failures")
    print(f"  Results : {out_csv}  ({len(results)} rows)")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()