"""Variance-threshold PCA dimensionality reduction and explained-variance visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


class PCASelector:
    """Leak-free PCA selector that chooses components by cumulative explained variance.

    Fits full PCA strictly on training data, determines the minimum number of
    principal components needed to reach ``variance_threshold``, and projects
    train/test feature matrices onto those components.

    Args:
        variance_threshold: Cumulative explained variance ratio to retain in (0.0, 1.0].
        random_state: Random seed passed to ``sklearn.decomposition.PCA``.
    """

    def __init__(
        self,
        variance_threshold: float = 0.95,
        random_state: int = 42,
    ) -> None:
        if not 0.0 < variance_threshold <= 1.0:
            raise ValueError(
                f"variance_threshold must be in (0.0, 1.0], got {variance_threshold}"
            )
        self.variance_threshold = variance_threshold
        self.random_state = random_state

        self._full_pca: Optional[PCA] = None
        self.pca_: Optional[PCA] = None
        self.n_features_in_: Optional[int] = None
        self.n_components_: Optional[int] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.cumulative_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y: Optional[np.ndarray] = None) -> "PCASelector":
        """Fit PCA on training features only and select ``n_components_``."""
        X_arr = np.asarray(X_train, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X_arr.shape}")

        self.n_features_in_ = X_arr.shape[1]
        self._full_pca = PCA(random_state=self.random_state)
        self._full_pca.fit(X_arr)

        self.explained_variance_ratio_ = self._full_pca.explained_variance_ratio_
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)

        if self.variance_threshold >= 1.0:
            n_comp = len(self.cumulative_variance_ratio_)
        else:
            n_comp = int(
                np.searchsorted(
                    self.cumulative_variance_ratio_,
                    self.variance_threshold,
                    side="left",
                )
                + 1
            )
            n_comp = min(n_comp, len(self.cumulative_variance_ratio_))

        self.n_components_ = n_comp
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        self.pca_.fit(X_arr)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project features onto the selected principal components."""
        if self.pca_ is None:
            raise RuntimeError("PCASelector must be fitted before calling transform().")
        return self.pca_.transform(np.asarray(X, dtype=float))

    def fit_transform(
        self,
        X_train: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit on training data and return the reduced training projection."""
        return self.fit(X_train, y=y).transform(X_train)

    def summary(self) -> dict[str, Any]:
        """Return a summary dictionary of dimensionality reduction statistics."""
        if self.n_components_ is None or self.cumulative_variance_ratio_ is None:
            raise RuntimeError("PCASelector must be fitted before calling summary().")
        retained = float(self.cumulative_variance_ratio_[self.n_components_ - 1])
        return {
            "n_features_in": self.n_features_in_,
            "n_components": self.n_components_,
            "variance_threshold": self.variance_threshold,
            "retained_variance": retained,
            "compression_ratio": round(
                1.0 - (self.n_components_ / max(1, self.n_features_in_ or 1)), 4
            ),
        }


def plot_explained_variance(
    selector: PCASelector,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "PCA Cumulative Explained Variance",
) -> plt.Figure:
    """Plot cumulative and per-component explained variance with threshold cutoff.

    Args:
        selector: Fitted ``PCASelector`` instance.
        save_path: Optional output image path (e.g., ``pca_variance_curve.png``).
        title: Plot title.

    Returns:
        Matplotlib ``Figure`` object.
    """
    if selector.cumulative_variance_ratio_ is None or selector.n_components_ is None:
        raise RuntimeError("PCASelector must be fitted before plotting.")

    cum_var = selector.cumulative_variance_ratio_
    ind_var = selector.explained_variance_ratio_
    components = np.arange(1, len(cum_var) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        components,
        cum_var,
        color="#1f77b4",
        linewidth=2.2,
        label="Cumulative Explained Variance",
    )
    ax.bar(
        components,
        ind_var,
        color="#aec7e8",
        alpha=0.65,
        label="Individual Component Variance",
    )
    ax.axhline(
        selector.variance_threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({selector.variance_threshold:.0%})",
    )
    ax.axvline(
        selector.n_components_,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.8,
        label=f"Selected Components (n={selector.n_components_})",
    )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig
