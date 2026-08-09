# Cleanlab Label-Noise Research Project

This project runs a reproducible experiment on how label noise affects Cleanlab's ability to detect mislabeled samples.

## What it does

- Loads 3 tabular classification datasets:
  - Adult Income
  - Bank Marketing
  - Breast Cancer Wisconsin
- Injects synthetic label noise at multiple levels
- Runs a classifier to get out-of-sample predicted probabilities
- Uses Cleanlab to detect likely mislabeled rows
- Compares detected rows against the true corrupted rows
- Saves CSV result files and graphs

## Files

- `run_experiments.py`  
  Runs all experiments and saves detailed results.

- `analyze_results.py`  
  Builds summary tables, extra statistics, and graphs.

## Install

```bash
pip install -r requirements.txt
```

## Run experiments

```bash
python run_experiments.py --output_dir outputs
```

## Create summaries and graphs

```bash
python analyze_results.py --input_csv outputs/results_detailed.csv --output_dir outputs
```

## Notes

- Adult and Bank Marketing are downloaded via `fetch_openml`.
- Breast Cancer is loaded from scikit-learn.
- The project uses cross-validated predicted probabilities, which is the recommended Cleanlab workflow.
- Results are averaged over multiple random seeds.

## Outputs

After running, you should get:

- `results_detailed.csv`
- `summary_metrics.csv`
- `trend_summary.csv`
- `cleanlab_precision.png`
- `cleanlab_recall.png`
- `cleanlab_f1.png`
- `cleanlab_auc.png`
- `cleanlab_ap.png`
- `self_confidence_gap.png`

## Why this version is stronger

Compared with a basic one-metric project, this version also records:

- ROC-AUC for suspicious-label scores
- Average Precision
- self-confidence gap between corrupted and clean samples
- performance trend slopes across noise levels
- 95% confidence intervals over repeated seeds

That gives you more material for the analysis section of the paper.
