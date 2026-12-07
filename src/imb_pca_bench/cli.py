"""Command-line interface for imb-pca-bench."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from imb_pca_bench.dimensionality import PCASelector, plot_explained_variance
from imb_pca_bench.evaluation import (
    compare_before_after_pca,
    plot_confusion_matrix,
    plot_pca_comparison,
)
from imb_pca_bench.models import run_benchmark
from imb_pca_bench.preprocessing import PreprocessingConfig, prepare_tabular_data


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="imb-pca-bench",
        description=(
            "Leak-free preprocessing, variance-threshold PCA, and multi-model "
            "benchmarking for high-dimensional, imbalanced tabular datasets."
        ),
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to input CSV dataset.",
    )
    parser.add_argument(
        "--target",
        default="target",
        help="Name of the target column in the CSV (default: 'target').",
    )
    parser.add_argument(
        "--missing-threshold",
        type=float,
        default=0.5,
        help="Drop columns with missing fraction strictly above this threshold (default: 0.5).",
    )
    parser.add_argument(
        "--impute",
        choices=["median", "mean", "most_frequent"],
        default="median",
        help="Imputation strategy fit strictly on training data (default: median).",
    )
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=0.95,
        help="Cumulative explained variance threshold for PCA (default: 0.95).",
    )
    parser.add_argument(
        "--no-pca",
        action="store_true",
        help="Skip PCA transformation and run models on raw scaled features only.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split fraction (default: 0.2).",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced",
        help="Class weighting strategy for supported classifiers (default: balanced).",
    )
    parser.add_argument(
        "--smote",
        action="store_true",
        help="Apply SMOTE oversampling to training data (requires imbalanced-learn).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write benchmark CSV and diagnostic PNG plots (default: outputs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Treat the input CSV as having no header row (uses integer column indices).",
    ) 
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, header=None if args.no_header else "infer")

    # Allow negative or integer indices (like "-1" or "279") when --no-header is used
    target_col = args.target
    if args.no_header:
        try:
            idx = int(target_col)
            target_col = df.columns[idx]
        except ValueError:
            pass
        config = PreprocessingConfig(
            missing_threshold=args.missing_threshold,
            imputation_strategy=args.impute,
            test_size=args.test_size,
            random_state=args.seed,
        )
        
    data = prepare_tabular_data(df, target_col=target_col, config=config)

    print(
        f"Prepared dataset: train={data.X_train.shape}, test={data.X_test.shape}, "
        f"dropped_columns={len(data.dropped_columns)}"
    )

    cw = None if args.class_weight == "none" else args.class_weight
    raw_models, raw_results = run_benchmark(
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
        feature_set="raw",
        use_smote=args.smote,
        class_weight=cw,
        random_state=args.seed,
    )

    all_results = [raw_results]
    best_model_name = str(raw_results.iloc[0]["model"])
    best_model = raw_models[best_model_name]
    best_X_test = data.X_test
    best_tag = "raw"

    if not args.no_pca:
        pca_selector = PCASelector(
            variance_threshold=args.pca_variance,
            random_state=args.seed,
        )
        X_train_pca = pca_selector.fit_transform(data.X_train)
        X_test_pca = pca_selector.transform(data.X_test)
        pca_summary = pca_selector.summary()
        print(
            f"PCA selected {pca_summary['n_components']}/{pca_summary['n_features_in']} "
            f"components (retained variance={pca_summary['retained_variance']:.4f})"
        )

        fig_var = plot_explained_variance(
            pca_selector,
            save_path=out_dir / "pca_variance_curve.png",
        )
        plt.close(fig_var)

        pca_models, pca_results = run_benchmark(
            X_train_pca,
            data.y_train,
            X_test_pca,
            data.y_test,
            feature_set="pca",
            use_smote=args.smote,
            class_weight=cw,
            random_state=args.seed,
        )
        all_results.append(pca_results)

        comparison = compare_before_after_pca(raw_results, pca_results)
        print("\n=== Before vs. After PCA Summary ===")
        print(comparison.to_string(index=False))

        fig_cmp = plot_pca_comparison(
            raw_results,
            pca_results,
            metric="macro_f1",
            save_path=out_dir / "pca_comparison.png",
        )
        plt.close(fig_cmp)

        if float(pca_results.iloc[0]["macro_f1"]) >= float(raw_results.iloc[0]["macro_f1"]):
            best_model_name = str(pca_results.iloc[0]["model"])
            best_model = pca_models[best_model_name]
            best_X_test = X_test_pca
            best_tag = "pca"

    combined = pd.concat(all_results, ignore_index=True)
    results_csv = out_dir / "benchmark_results.csv"
    combined.to_csv(results_csv, index=False)

    print("\n=== Full Benchmark Results ===")
    print(combined.to_string(index=False))

    y_pred_best = best_model.predict(best_X_test)
    fig_cm = plot_confusion_matrix(
        data.y_test,
        y_pred_best,
        title=f"Confusion Matrix — {best_model_name} ({best_tag})",
        save_path=out_dir / "best_model_confusion_matrix.png",
    )
    plt.close(fig_cm)
    print(f"\nSaved results and plots to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
