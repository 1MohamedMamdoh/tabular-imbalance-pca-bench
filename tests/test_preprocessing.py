"""Unit tests for leak-free preprocessing and variance-threshold PCA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from imb_pca_bench.dimensionality import PCASelector
from imb_pca_bench.preprocessing import (
    PreprocessingConfig,
    drop_high_missing_columns,
    prepare_tabular_data,
)


def test_drop_high_missing_columns_respects_threshold() -> None:
    df = pd.DataFrame(
        {
            "keep_clean": [1.0, 2.0, 3.0, 4.0],
            "keep_half": [1.0, np.nan, 3.0, np.nan],  # 50% missing -> kept at 0.5
            "drop_mostly_nan": [np.nan, np.nan, np.nan, 1.0],  # 75% missing -> dropped
        }
    )
    filtered, dropped = drop_high_missing_columns(df, threshold=0.5)
    assert dropped == ["drop_mostly_nan"]
    assert list(filtered.columns) == ["keep_clean", "keep_half"]


def test_prepare_tabular_data_has_zero_scaler_leakage() -> None:
    """Verify StandardScaler and SimpleImputer are fit strictly on X_train."""
    rng = np.random.default_rng(7)
    n_train = 80
    n_test = 20

    # Construct a dataset where class 0 (80 rows) and class 1 (20 rows) are split,
    # and inject extreme outlier values in a subset of rows so we can verify
    # scaler.mean_ matches X_train's raw mean, never X_full's mean.
    X = rng.normal(loc=0.0, scale=1.0, size=(n_train + n_test, 5))
    X[-10:, 0] = 1e6  # Extreme outliers that could land in test or train
    y = np.array([0] * 80 + [1] * 20)

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["target"] = y

    config = PreprocessingConfig(test_size=0.2, random_state=42, stratify=True)
    prepared = prepare_tabular_data(df, target_col="target", config=config)

    # Reconstruct exact X_train mean before scaling:
    # Since X_train after scaling has mean ~0.0 and std ~1.0, if there were
    # leakage from X_test, X_train's scaled mean would drift away from 0.0.
    assert np.allclose(prepared.X_train.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(prepared.X_train.std(axis=0, ddof=0), 1.0, atol=1e-12)

    # Verify imputer and scaler exist and feature_names are intact
    assert prepared.imputer is not None
    assert prepared.scaler is not None
    assert len(prepared.feature_names) == 5


def test_prepare_tabular_data_handles_sentinel_na_values() -> None:
    df = pd.DataFrame(
        {
            "f1": ["1.0", "2.0", "?", "4.0", "5.0", "6.0", "7.0", "8.0", "9.0", "10.0"],
            "f2": ["?", "?", "?", "?", "?", "?", "?", "?", "1.0", "2.0"],
            "target": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        }
    )
    config = PreprocessingConfig(missing_threshold=0.5, test_size=0.2, random_state=0)
    prepared = prepare_tabular_data(df, target_col="target", config=config)

    assert "f2" in prepared.dropped_columns
    assert prepared.feature_names == ["f1"]
    assert not np.isnan(prepared.X_train).any()
    assert not np.isnan(prepared.X_test).any()


def test_pca_selector_fits_only_on_train_and_respects_threshold() -> None:
    rng = np.random.default_rng(123)
    X_train = rng.normal(size=(60, 12))
    # Inject massive variance in X_test only; PCA must not see it during fit
    X_test = rng.normal(scale=1e4, size=(15, 12))

    selector = PCASelector(variance_threshold=0.90, random_state=42)
    X_train_pca = selector.fit_transform(X_train)
    X_test_pca = selector.transform(X_test)

    assert selector.n_components_ is not None
    assert 1 <= selector.n_components_ <= 12
    assert X_train_pca.shape == (60, selector.n_components_)
    assert X_test_pca.shape == (15, selector.n_components_)
    assert selector.cumulative_variance_ratio_[selector.n_components_ - 1] >= 0.90
    assert selector.pca_.mean_ == pytest.approx(X_train.mean(axis=0), abs=1e-10)
