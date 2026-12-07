"""Leak-free preprocessing utilities for high-dimensional, imbalanced tabular data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class PreprocessingConfig:
    """Configuration for leak-free tabular preprocessing.

    Attributes:
        missing_threshold: Drop feature columns whose missing-value fraction in the
            training split strictly exceeds this value (must be in [0.0, 1.0]).
        imputation_strategy: Strategy passed to ``SimpleImputer`` (``"median"``,
            ``"mean"``, ``"most_frequent"``, ``"constant"``) or ``"custom"`` when
            providing a ``custom_imputer`` to ``prepare_tabular_data``.
        fill_value: Constant fill value when ``imputation_strategy="constant"``.
        test_size: Fraction of samples reserved for the test split.
        random_state: Random seed for reproducible splitting.
        stratify: Whether to stratify the train/test split by target class.
        scale: Whether to apply ``StandardScaler`` (fit strictly on training data).
        na_values: String tokens treated as missing values (e.g., ``"?"`` in UCI datasets).
    """

    missing_threshold: float = 0.5
    imputation_strategy: str = "median"
    fill_value: Optional[Any] = None
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True
    scale: bool = True
    na_values: tuple[str, ...] = ("?", "NA", "N/A", "nan", "NaN", "")


@dataclass
class PreparedData:
    """Container for preprocessed train/test arrays and fitted transformers."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    imputer: Optional[Any] = None
    scaler: Optional[StandardScaler] = None
    label_encoder: Optional[LabelEncoder] = None


def drop_high_missing_columns(
    df: pd.DataFrame,
    threshold: float = 0.5,
    protected_columns: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns whose missing-value fraction strictly exceeds ``threshold``.

    Args:
        df: Input feature DataFrame.
        threshold: Maximum allowed missing fraction in [0.0, 1.0].
        protected_columns: Columns that must never be dropped.

    Returns:
        Tuple of ``(filtered_dataframe, dropped_column_names)``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")

    protected = set(protected_columns or ())
    missing_ratios = df.isna().mean()
    to_drop = [
        col
        for col, ratio in missing_ratios.items()
        if col not in protected and float(ratio) > threshold
    ]
    return df.drop(columns=to_drop), to_drop


def _coerce_numeric_features(
    df: pd.DataFrame,
    na_values: Sequence[str],
) -> pd.DataFrame:
    """Replace sentinel missing tokens and coerce feature columns to numeric."""
    cleaned = df.replace(list(na_values), np.nan)
    for col in cleaned.columns:
        if not pd.api.types.is_numeric_dtype(cleaned[col]):
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    return cleaned


def prepare_tabular_data(
    df: pd.DataFrame,
    target_col: str,
    config: Optional[PreprocessingConfig] = None,
    custom_imputer: Optional[Any] = None,
) -> PreparedData:
    """Run a strictly leak-free preprocessing pipeline on a tabular DataFrame.

    The train/test split is performed *before* computing missing-value column drops,
    fitting the imputer, or fitting ``StandardScaler``. This guarantees zero
    statistical leakage from the test set into training transformations.

    Args:
        df: Full input DataFrame containing features and ``target_col``.
        target_col: Name of the target label column.
        config: Optional ``PreprocessingConfig``. Defaults to standard settings.
        custom_imputer: Optional scikit-learn-compatible imputer implementing
            ``fit_transform`` and ``transform``. Used when provided or when
            ``config.imputation_strategy == "custom"``.

    Returns:
        ``PreparedData`` containing transformed arrays, kept feature names,
        dropped columns, and fitted transformers.
    """
    cfg = config or PreprocessingConfig()
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    if not 0.0 < cfg.test_size < 1.0:
        raise ValueError(f"test_size must be in (0.0, 1.0), got {cfg.test_size}")

    working_df = df.dropna(subset=[target_col]).copy()
    y_raw = working_df[target_col]
    X_raw = _coerce_numeric_features(
        working_df.drop(columns=[target_col]),
        na_values=cfg.na_values,
    )

    label_encoder: Optional[LabelEncoder] = None
    if not pd.api.types.is_numeric_dtype(y_raw):
        label_encoder = LabelEncoder()
        y_values = label_encoder.fit_transform(y_raw.astype(str))
    else:
        y_values = y_raw.to_numpy()

    stratify_target: Optional[np.ndarray] = None
    if cfg.stratify:
        _, counts = np.unique(y_values, return_counts=True)
        if np.any(counts < 2):
            warnings.warn(
                "At least one class has fewer than 2 samples; falling back to "
                "non-stratified train_test_split.",
                UserWarning,
                stacklevel=2,
            )
        else:
            stratify_target = y_values

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_raw,
        y_values,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=stratify_target,
    )

    # Compute missing-value column drops strictly from X_train_df
    X_train_df, dropped_cols = drop_high_missing_columns(
        X_train_df,
        threshold=cfg.missing_threshold,
    )
    X_test_df = X_test_df.drop(columns=dropped_cols)

    # Also drop columns that are 100% NaN in training even if threshold == 1.0
    all_nan_train = [col for col in X_train_df.columns if X_train_df[col].isna().all()]
    if all_nan_train:
        X_train_df = X_train_df.drop(columns=all_nan_train)
        X_test_df = X_test_df.drop(columns=all_nan_train)
        dropped_cols.extend(all_nan_train)

    if X_train_df.shape[1] == 0:
        raise ValueError("All feature columns were dropped due to missing values.")

    feature_names = list(X_train_df.columns)

    # Fit imputer strictly on X_train_df
    if custom_imputer is not None:
        imputer = custom_imputer
    elif cfg.imputation_strategy == "custom":
        raise ValueError(
            "imputation_strategy='custom' requires passing custom_imputer."
        )
    else:
        imputer = SimpleImputer(
            strategy=cfg.imputation_strategy,
            fill_value=cfg.fill_value,
        )

    X_train_arr = imputer.fit_transform(X_train_df.to_numpy(dtype=float))
    X_test_arr = imputer.transform(X_test_df.to_numpy(dtype=float))

    # Fit StandardScaler strictly on X_train_arr
    scaler: Optional[StandardScaler] = None
    if cfg.scale:
        scaler = StandardScaler()
        X_train_arr = scaler.fit_transform(X_train_arr)
        X_test_arr = scaler.transform(X_test_arr)

    return PreparedData(
        X_train=X_train_arr,
        X_test=X_test_arr,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        feature_names=feature_names,
        dropped_columns=dropped_cols,
        imputer=imputer,
        scaler=scaler,
        label_encoder=label_encoder,
    )
