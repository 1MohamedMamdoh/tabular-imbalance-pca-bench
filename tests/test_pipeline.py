"""End-to-end smoke test on synthetic imbalanced high-dimensional tabular data."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from imb_pca_bench.cli import main as cli_main
from imb_pca_bench.dimensionality import PCASelector, plot_explained_variance
from imb_pca_bench.evaluation import (
    compare_before_after_pca,
    plot_confusion_matrix,
    plot_pca_comparison,
)
from imb_pca_bench.models import run_benchmark
from imb_pca_bench.preprocessing import PreprocessingConfig, prepare_tabular_data


def _make_synthetic_imbalanced_df(seed: int = 42) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=200,
        n_features=40,
        n_informative=12,
        n_redundant=10,
        n_classes=4,
        weights=[0.55, 0.25, 0.12, 0.08],
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
    # Inject a high-missing column (>50%) and sparse missing values
    df["feat_0"] = np.nan
    df.loc[df.index[:10], "feat_1"] = np.nan
    df["target"] = y
    return df


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    df = _make_synthetic_imbalanced_df()

    config = PreprocessingConfig(missing_threshold=0.5, test_size=0.2, random_state=42)
    data = prepare_tabular_data(df, target_col="target", config=config)
    assert "feat_0" in data.dropped_columns
    assert data.X_train.shape[1] == 39

    pca = PCASelector(variance_threshold=0.95, random_state=42)
    X_train_pca = pca.fit_transform(data.X_train)
    X_test_pca = pca.transform(data.X_test)
    assert X_train_pca.shape[1] <= 39

    raw_models, raw_results = run_benchmark(
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
        feature_set="raw",
        class_weight="balanced",
        random_state=42,
    )
    pca_models, pca_results = run_benchmark(
        X_train_pca,
        data.y_train,
        X_test_pca,
        data.y_test,
        feature_set="pca",
        class_weight="balanced",
        random_state=42,
    )

    assert len(raw_results) == 6
    assert len(pca_results) == 6
    assert "overfitting_gap" in raw_results.columns
    assert "overfit_flag" in raw_results.columns

    comparison = compare_before_after_pca(raw_results, pca_results)
    assert len(comparison) == 6
    assert "delta_macro_f1" in comparison.columns

    var_path = tmp_path / "variance.png"
    cmp_path = tmp_path / "comparison.png"
    cm_path = tmp_path / "cm.png"

    fig1 = plot_explained_variance(pca, save_path=var_path)
    fig2 = plot_pca_comparison(raw_results, pca_results, save_path=cmp_path)
    best_name = str(pca_results.iloc[0]["model"])
    fig3 = plot_confusion_matrix(
        data.y_test,
        pca_models[best_name].predict(X_test_pca),
        save_path=cm_path,
    )
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)

    assert var_path.exists()
    assert cmp_path.exists()
    assert cm_path.exists()


def test_cli_end_to_end(tmp_path: Path) -> None:
    df = _make_synthetic_imbalanced_df(seed=99)
    csv_path = tmp_path / "synthetic.csv"
    out_dir = tmp_path / "cli_out"
    df.to_csv(csv_path, index=False)

    exit_code = cli_main(
        [
            "--data",
            str(csv_path),
            "--target",
            "target",
            "--pca-variance",
            "0.90",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    assert (out_dir / "benchmark_results.csv").exists()
    assert (out_dir / "pca_variance_curve.png").exists()
    assert (out_dir / "pca_comparison.png").exists()
    assert (out_dir / "best_model_confusion_matrix.png").exists()
