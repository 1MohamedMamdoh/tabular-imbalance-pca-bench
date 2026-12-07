"""Model benchmarking suite with optional class-weight balancing and SMOTE."""

from __future__ import annotations

import time
from typing import Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from imb_pca_bench.evaluation import evaluate_models


def get_default_models(
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Return the default 6-model classification benchmarking suite.

    Models included:
        - KNN (``KNeighborsClassifier``)
        - Logistic Regression (``LogisticRegression``)
        - Decision Tree (``DecisionTreeClassifier``)
        - Linear SVM (``SVC(kernel="linear")``)
        - RBF SVM (``SVC(kernel="rbf")``)
        - Random Forest (``RandomForestClassifier``)

    Args:
        class_weight: Passed to models supporting ``class_weight`` (e.g.,
            ``"balanced"`` or ``None``).
        random_state: Random seed for deterministic estimators.

    Returns:
        Dictionary mapping model display names to unfitted scikit-learn estimators.
    """
    cw = None if (class_weight is None or str(class_weight).lower() == "none") else class_weight
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight=cw,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight=cw,
            random_state=random_state,
        ),
        "Linear SVM": SVC(
            kernel="linear",
            class_weight=cw,
            probability=True,
            random_state=random_state,
        ),
        "RBF SVM": SVC(
            kernel="rbf",
            class_weight=cw,
            probability=True,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight=cw,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    k_neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE oversampling strictly to training data.

    Automatically clamps ``k_neighbors`` when the smallest minority class has
    fewer than ``k_neighbors + 1`` samples. Requires ``imbalanced-learn``.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:
        raise ImportError(
            "SMOTE requires 'imbalanced-learn'. Install it with: "
            "pip install imb-pca-bench[smote]"
        ) from exc

    _, counts = np.unique(y_train, return_counts=True)
    min_count = int(np.min(counts))
    if min_count < 2:
        warnings.warn(
            "Smallest class in training set has < 2 samples; skipping SMOTE.",
            UserWarning,
            stacklevel=2,
        )
        return X_train, y_train

    effective_k = min(k_neighbors, min_count - 1)
    smote = SMOTE(k_neighbors=effective_k, random_state=random_state)
    return smote.fit_resample(X_train, y_train)


def run_benchmark(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models: Optional[dict[str, BaseEstimator]] = None,
    feature_set: str = "raw",
    use_smote: bool = False,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
) -> tuple[dict[str, BaseEstimator], pd.DataFrame]:
    """Fit and evaluate a suite of classifiers on a train/test split.

    Args:
        X_train: Training feature matrix.
        y_train: Training target labels.
        X_test: Test feature matrix.
        y_test: Test target labels.
        models: Optional custom dictionary of ``{name: estimator}``. Uses
            ``get_default_models`` when ``None``.
        feature_set: Label for the feature representation (e.g., ``"raw"`` or ``"pca"``).
        use_smote: Whether to apply SMOTE oversampling to ``X_train, y_train`` only.
        class_weight: Class weighting strategy for ``get_default_models``.
        random_state: Random seed.

    Returns:
        Tuple of ``(fitted_models_dict, evaluation_dataframe)``.
    """
    suite = models if models is not None else get_default_models(
        class_weight=class_weight,
        random_state=random_state,
    )

    X_tr, y_tr = np.asarray(X_train), np.asarray(y_train)
    if use_smote:
        X_tr, y_tr = apply_smote(X_tr, y_tr, random_state=random_state)

    fitted_models: dict[str, BaseEstimator] = {}
    fit_times: dict[str, float] = {}

    for name, estimator in suite.items():
        model = clone(estimator)
        start = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_times[name] = time.perf_counter() - start
        fitted_models[name] = model

    metrics_df = evaluate_models(
        fitted_models=fitted_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_set=feature_set,
        fit_times=fit_times,
    )
    return fitted_models, metrics_df
