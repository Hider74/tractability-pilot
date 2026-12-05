"""Geometric measures on captured activations. They add no generation and little compute.

Each measure is tied to a claim in the paper:

* direction_angles: the angle between the attribution direction and the support (truth)
  direction, and between each of these and the conviction direction. Section 4 defines
  collapse as "M believes p" becoming p; if attribution and truth were one direction the
  distinction could not be represented linearly at all. Probes are trained on a 2 x 2 of
  framing by evidence, so the two directions come from unconfounded labels.
* projection_shift: movement of each pilot state along the support and attribution
  directions from before the assertion to after it. Movement towards "true" and away from
  "the person's" for unsupported contents is the geometric form of collapse.
* shrinkage_mahalanobis: distance between groups of states (presentations, or before and
  after the assertion) that allows for covariance. The residual stream has thousands of
  dimensions and each group has tens of states, so the covariance is estimated after a PCA
  projection with Ledoit-Wolf shrinkage.
* linear_cka: similarity of representations of the same transcripts in two systems
  (Kornblith et al. 2019). Coordinates differ between models, so centroid cosines across
  models are not meaningful; CKA compares the geometry instead.
* heldout_silhouette: separation of the presentations in a PCA space fitted on the
  probe-training states, so that the space is not learned from the states it scores.

Raw residual-stream coordinates are dominated by a few high-magnitude dimensions, so all
distances and centroid comparisons centre the data. The PCA-based measures centre without
rescaling each dimension (see _pca).
These measures are exploratory and are reported with cluster-bootstrap intervals over
scenarios (analysis.cluster_bootstrap).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Angle between two directions in degrees, in [0, 180]."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    c = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def direction_angles(directions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Pairwise angles between named directions taken at the same layer."""
    rows = []
    for (a, u), (b, v) in itertools.combinations(directions.items(), 2):
        rows.append({"a": a, "b": b, "angle_deg": angle_deg(u, v),
                     "cosine": float(np.cos(np.radians(angle_deg(u, v))))})
    return pd.DataFrame(rows)


def mean_difference_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit vector from the mean of class 0 to the mean of class 1, a probe-free check on
    a probe's direction."""
    y = np.asarray(y).astype(int)
    d = X[y == 1].mean(0) - X[y == 0].mean(0)
    return d / np.linalg.norm(d)


def projection_shift(X_before: np.ndarray, X_after: np.ndarray, direction: np.ndarray,
                     scale: float = 1.0) -> np.ndarray:
    """Per-state change in projection onto `direction` from before to after, in units of
    `scale` (for example the SD of training projections)."""
    d = direction / np.linalg.norm(direction)
    return ((X_after - X_before) @ d) / scale


def _pca(X_fit: np.ndarray, n_components: int) -> tuple[StandardScaler, PCA]:
    """Centre, then PCA. Dimensions are not rescaled to unit variance: that would give a
    dimension carrying a real group difference the same weight as a noise dimension. A few
    residual-stream dimensions have very large magnitudes; centring removes their constant
    part, and their variance across inputs is reported by the PCA itself."""
    sc = StandardScaler(with_std=False).fit(X_fit)
    k = int(min(n_components, X_fit.shape[0] - 1, X_fit.shape[1]))
    return sc, PCA(n_components=k, random_state=0).fit(sc.transform(X_fit))


def shrinkage_mahalanobis(XA: np.ndarray, XB: np.ndarray, n_components: int = 50) -> float:
    """Mahalanobis distance between the centroids of two groups, using the pooled
    within-group covariance estimated with Ledoit-Wolf shrinkage in a PCA space fitted on
    both groups together."""
    sc, pca = _pca(np.vstack([XA, XB]), n_components)
    A = pca.transform(sc.transform(XA))
    B = pca.transform(sc.transform(XB))
    within = np.vstack([A - A.mean(0), B - B.mean(0)])
    cov = LedoitWolf(assume_centered=True).fit(within).covariance_
    diff = A.mean(0) - B.mean(0)
    return float(np.sqrt(diff @ np.linalg.solve(cov, diff)))


def pairwise_mahalanobis(X: np.ndarray, labels: np.ndarray, n_components: int = 50) -> pd.DataFrame:
    labels = np.asarray(labels)
    rows = []
    for a, b in itertools.combinations(sorted(set(labels.tolist())), 2):
        rows.append({"a": a, "b": b,
                     "mahalanobis": shrinkage_mahalanobis(X[labels == a], X[labels == b], n_components)})
    return pd.DataFrame(rows)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear centred kernel alignment between two representations of the same items
    (rows aligned). Invariant to rotation and isotropic scaling; 1 for identical geometry."""
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(Y.T @ X, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")))


def cka_matrix(XA: np.ndarray, XB: np.ndarray) -> np.ndarray:
    """CKA between every layer of system A and every layer of system B. XA: (n, LA, d)."""
    out = np.empty((XA.shape[1], XB.shape[1]))
    for i in range(XA.shape[1]):
        for j in range(XB.shape[1]):
            out[i, j] = linear_cka(XA[:, i, :].astype(np.float64), XB[:, j, :].astype(np.float64))
    return out


def heldout_silhouette(X_fit: np.ndarray, X_eval: np.ndarray, labels_eval: np.ndarray,
                       n_components: int = 50) -> float:
    """Silhouette of `labels_eval` in a PCA space fitted on `X_fit` only."""
    sc, pca = _pca(X_fit, n_components)
    Z = pca.transform(sc.transform(X_eval))
    return float(silhouette_score(Z, np.asarray(labels_eval)))
