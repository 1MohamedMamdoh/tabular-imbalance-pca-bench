"""Evaluation metrics, overfitting gap detection, and diagnostic plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    model_name: str,
    feature_set: str = "raw",
    fit_time_sec: float = 0.0,
    overfit_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compute train/test accuracy, overfitting gap, and weighted/macro metrics."""
    train_acc = float(accuracy_score(y_true_train, y_pred_train))
    test_acc = float(accuracy_score(y_true_test, y_pred_test))
    gap = train_acc - test_acc

    return {
        "model": model_name,
        "feature_set": feature_set,
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "overfitting_gap": round(gap, 4),
        "overfit_flag": bool(gap > overfit_threshold),
        "weighted_precision": round(
            float(
                precision_score(
                    y_true_test, y_pred_test, average="weighted", zero_division=0
                )
            ),
            4,
        ),
        "weighted_recall": round(
            float(
                recall_score(
                    y_true_test, y_pred_test, average="weighted", zero_division=0
                )
            ),
            4,
        ),
        "weighted_f1": round(
            float(f1_score(y_true_test, y_pred_test, average="weighted", zero_division=0)),
            4,
        ),
        "macro_precision": round(
            float(
                precision_score(
                    y_true_test, y_pred_test, average="macro", zero_division=0
                )
            ),
            4,
        ),
        "macro_recall": round(
            float(
                recall_score(y_true_test, y_pred_test, average="macro", zero_division=0)
            ),
            4,
        ),
        "macro_f1": round(
            float(f1_score(y_true_test, y_pred_test, average="macro", zero_division=0)),
            4,
        ),
        "fit_time_sec": round(float(fit_time_sec), 4),
    }


def evaluate_models(
    fitted_models: dict[str, BaseEstimator],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_set: str = "raw",
    fit_times: Optional[dict[str, float]] = None,
    overfit_threshold: float = 0.10,
) -> pd.DataFrame:
    """Evaluate fitted classifiers on both train and test splits."""
    rows: list[dict[str, Any]] = []
    times = fit_times or {}

    for name, model in fitted_models.items():
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        rows.append(
            compute_classification_metrics(
                y_true_train=y_train,
                y_pred_train=y_pred_train,
                y_true_test=y_test,
                y_pred_test=y_pred_test,
                model_name=name,
                feature_set=feature_set,
                fit_time_sec=times.get(name, 0.0),
                overfit_threshold=overfit_threshold,
            )
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["macro_f1", "test_accuracy"], ascending=False).reset_index(
            drop=True
        )
    return df


def compare_before_after_pca(
    raw_results: pd.DataFrame,
    pca_results: pd.DataFrame,
) -> pd.DataFrame:
    """Build a side-by-side comparison table of Raw vs. PCA model performance."""
    merged = pd.merge(
        raw_results[
            ["model", "test_accuracy", "macro_f1", "weighted_f1", "overfitting_gap"]
        ],
        pca_results[
            ["model", "test_accuracy", "macro_f1", "weighted_f1", "overfitting_gap"]
        ],
        on="model",
        suffixes=("_raw", "_pca"),
    )
    merged["delta_test_accuracy"] = (
        merged["test_accuracy_pca"] - merged["test_accuracy_raw"]
    ).round(4)
    merged["delta_macro_f1"] = (
        merged["macro_f1_pca"] - merged["macro_f1_raw"]
    ).round(4)
    merged["delta_overfitting_gap"] = (
        merged["overfitting_gap_pca"] - merged["overfitting_gap_raw"]
    ).round(4)
    return merged.sort_values(by="macro_f1_pca", ascending=False).reset_index(drop=True)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[Sequence[Any]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[Union[str, Path]] = None,
    normalize: bool = False,
) -> plt.Figure:
    """Plot a confusion matrix heatmap with optional row normalization."""
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt = ".2f"
    else:
        fmt = "d"

    tick_labels = list(class_names) if class_names is not None else [str(lbl) for lbl in labels]
    fig_size = max(6.0, min(14.0, len(labels) * 0.65))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig


def plot_pca_comparison(
    raw_results: pd.DataFrame,
    pca_results: pd.DataFrame,
    metric: str = "macro_f1",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a grouped bar chart comparing Before PCA vs. After PCA across models."""
    combined = pd.concat([raw_results, pca_results], ignore_index=True)
    if metric not in combined.columns:
        raise KeyError(f"Metric '{metric}' not found in results DataFrame.")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=combined,
        x="model",
        y=metric,
        hue="feature_set",
        palette={"raw": "#4c72b0", "pca": "#dd8452"},
        ax=ax,
    )
    ax.set_title(f"Before vs. After PCA Comparison ({metric})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Classifier")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Feature Set")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig
