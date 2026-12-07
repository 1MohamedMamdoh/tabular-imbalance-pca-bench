# tabular-imbalance-pca-bench (`imb_pca_bench`)

A modular, leak-free Python benchmarking suite for high-dimensional, imbalanced tabular classification. Originally refactored from a UCI Arrhythmia classification pipeline (452 records, 279 features, 16 imbalanced classes), `imb_pca_bench` lets researchers and ML engineers run reproducible preprocessing, variance-threshold PCA, multi-model benchmarking, and overfitting diagnostics on any CSV dataset via Python or CLI.

## Key Features

- **Zero-Leakage Preprocessing (`preprocessing.py`)**: Splits data into train/test *before* computing missing-value drop masks, fitting imputers (median, mean, most frequent, constant, or custom), or fitting `StandardScaler`.
- **Variance-Threshold PCA (`dimensionality.py`)**: Automatically selects the minimum number of principal components needed to retain a target cumulative explained variance (e.g., 95%), fit strictly on training data, with explained-variance curve plotting.
- **Imbalanced Benchmarking Suite (`models.py`)**: Evaluates 6 classifiers out of the box—KNN, Logistic Regression, Decision Tree, Linear SVM, RBF SVM, and Random Forest—with optional `class_weight="balanced"` and training-only SMOTE oversampling.
- **Overfitting & Metric Diagnostics (`evaluation.py`)**: Tracks train vs. test accuracy, flags overfitting gaps (`train_accuracy - test_accuracy`), computes weighted and macro precision/recall/F1, and generates confusion matrices and before/after PCA comparison plots.
- **CLI & Python API (`cli.py`)**: Installable via `pip install -e .` with an `imb-pca-bench` command-line entry point.

## Installation

```bash
git clone https://github.com/your-org/tabular-imbalance-pca-bench.git
cd tabular-imbalance-pca-bench

# Standard install
pip install -e .

# With optional SMOTE (imbalanced-learn), dev tools (pytest), and Jupyter support
pip install -e ".[all]"
```

## Quickstart: CLI

Run the full Raw vs. PCA benchmark on any CSV dataset:

```bash
imb-pca-bench \
  --data data/arrhythmia.csv \
  --target class \
  --missing-threshold 0.5 \
  --impute median \
  --pca-variance 0.95 \
  --class-weight balanced \
  --output-dir outputs/
```

Enable SMOTE on the training split (requires `imbalanced-learn`):

```bash
imb-pca-bench --data data/arrhythmia.csv --target class --smote --output-dir outputs_smote/
```

Generated outputs in `--output-dir`:
- `benchmark_results.csv` — Full metrics table for Raw and PCA runs (including `overfitting_gap` and `overfit_flag`)
- `pca_variance_curve.png` — Cumulative explained variance plot with threshold cutoff
- `pca_comparison.png` — Grouped bar chart comparing Before PCA vs. After PCA
- `best_model_confusion_matrix.png` — Confusion matrix for the top-performing model

## Quickstart: Python API

```python
import pandas as pd
from imb_pca_bench import (
    PreprocessingConfig,
    prepare_tabular_data,
    PCASelector,
    run_benchmark,
    compare_before_after_pca,
)

df = pd.read_csv("data/arrhythmia.csv")

# 1. Leak-free split, missing-column drop, imputation, and scaling
config = PreprocessingConfig(missing_threshold=0.5, imputation_strategy="median", test_size=0.2)
data = prepare_tabular_data(df, target_col="class", config=config)

# 2. Variance-threshold PCA (fit on train only)
pca = PCASelector(variance_threshold=0.95)
X_train_pca = pca.fit_transform(data.X_train)
X_test_pca = pca.transform(data.X_test)

# 3. Benchmark models on Raw vs. PCA features
_, raw_metrics = run_benchmark(data.X_train, data.y_train, data.X_test, data.y_test, class_weight="balanced")
_, pca_metrics = run_benchmark(X_train_pca, data.y_train, X_test_pca, data.y_test, class_weight="balanced")

# 4. Compare before/after PCA and inspect overfitting gaps
comparison = compare_before_after_pca(raw_metrics, pca_metrics)
print(comparison)
```

## Repository Structure

```text
tabular-imbalance-pca-bench/
├── src/
│   └── imb_pca_bench/
│       ├── __init__.py
│       ├── preprocessing.py   # Missing-value threshold dropping, imputation, leak-free split & StandardScaler
│       ├── dimensionality.py  # Variance-threshold PCA selector & variance curve plotting
│       ├── models.py          # 6-model benchmarking suite + class-weight / SMOTE handling
│       ├── evaluation.py      # Overfitting gap detector, weighted/macro metrics, plots
│       └── cli.py             # argparse CLI entry point
├── tests/
│   ├── test_preprocessing.py  # Zero data leakage & missing-column dropping tests
│   └── test_pipeline.py       # End-to-end smoke test on synthetic imbalanced data
├── notebooks/
│   └── arrhythmia_case_study.ipynb
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Running Tests

```bash
pytest
```

## License

MIT License — see [LICENSE](LICENSE) for details.
