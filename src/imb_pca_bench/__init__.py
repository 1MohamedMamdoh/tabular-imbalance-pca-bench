"""Modular benchmarking suite for high-dimensional, imbalanced tabular classification."""

from imb_pca_bench.dimensionality import PCASelector, plot_explained_variance
from imb_pca_bench.evaluation import (
    compare_before_after_pca,
    compute_classification_metrics,
    evaluate_models,
    plot_confusion_matrix,
    plot_pca_comparison,
)
from imb_pca_bench.models import apply_smote, get_default_models, run_benchmark
from imb_pca_bench.preprocessing import (
    PreparedData,
    PreprocessingConfig,
    drop_high_missing_columns,
    prepare_tabular_data,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PreprocessingConfig",
    "PreparedData",
    "drop_high_missing_columns",
    "prepare_tabular_data",
    "PCASelector",
    "plot_explained_variance",
    "get_default_models",
    "apply_smote",
    "run_benchmark",
    "compute_classification_metrics",
    "evaluate_models",
    "compare_before_after_pca",
    "plot_confusion_matrix",
    "plot_pca_comparison",
]
