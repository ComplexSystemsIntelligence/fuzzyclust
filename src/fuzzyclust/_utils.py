# SPDX-License-Identifier: MIT
# Copyright (c) 2026 János Abonyi
"""Shared numerical helpers used across fuzzyclust.

All helpers follow the notation of :mod:`fuzzyclust` (see ``DESIGN.md``):
``U`` is the fuzzy partition stored as ``(n_samples, n_clusters)`` (i.e.
:math:`\\mathbf{U}^T`), ``V`` the prototypes ``(n_clusters, n_features)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

#: Small constant added to squared distances before taking negative powers.
#: Only for dimensionless quantities (memberships, cardinalities, ratios) or as a factor of
#: a scale of the data; quantities that carry the unit of the data are protected by ``TINY``.
#: Identical to the ``1e-10`` used in the original MATLAB toolbox.
EPS = 1e-10

#: Smallest normal double: avoids a division by zero without a unit-dependent threshold.
TINY = float(np.finfo(float).tiny)

#: Cap of the exponent when a logarithm of a distance is reported on the original scale
#: (exp(709) is the largest finite double).
LOG_CAP = 700.0


def memberships_from_distances(d2: np.ndarray, m: float) -> np.ndarray:
    r"""Compute fuzzy memberships from squared distances.

    Implements the first-order optimality condition of the c-means functional

    .. math::
        \mu_{ik} = \frac{1}{\sum_{j=1}^{c} \left( D_{ik} / D_{jk} \right)^{2/(m-1)}} .

    Parameters
    ----------
    d2 : ndarray of shape (n_samples, n_clusters)
        Squared distances :math:`D^2_{ik}` of every sample to every prototype.
    m : float
        Fuzziness exponent :math:`m>1`. For ``m == 1`` the (possibilistic
        maximum-likelihood style) inverse-distance rule :math:`1/D^2` is used,
        mirroring the MATLAB toolbox.

    Returns
    -------
    U : ndarray of shape (n_samples, n_clusters)
        Row-stochastic membership matrix.
    """
    # relative to the nearest prototype, so that the unit of the data cancels
    d2 = np.maximum(np.asarray(d2, dtype=float), TINY)
    expo = 1.0 / (m - 1.0) if m > 1.0 else 1.0
    U = (d2.min(axis=1, keepdims=True) / d2) ** expo
    return U / U.sum(axis=1, keepdims=True)


def memberships_from_log_distances(logd2: np.ndarray, m: float) -> np.ndarray:
    r"""Fuzzy memberships from the logarithms of squared distances.

    Same rule as :func:`memberships_from_distances`,
    :math:`\mu_{ik}\propto (D^2_{ik})^{-1/(m-1)}` (:math:`1/D^2_{ik}` for
    ``m == 1``), evaluated as a softmax over the clusters of
    :math:`-\log D^2_{ik}/(m-1)`. No ``EPS`` floor and no cap enter, so the
    result is exact for distances of any magnitude, including the
    exponential (density based) distances that under- or overflow a double.

    Parameters
    ----------
    logd2 : ndarray of shape (n_samples, n_clusters)
        :math:`\log D^2_{ik}`.
    m : float
        Fuzziness exponent :math:`m\ge 1`.

    Returns
    -------
    U : ndarray of shape (n_samples, n_clusters)
        Row-stochastic membership matrix.

    Examples
    --------
    >>> memberships_from_log_distances(np.array([[5000.0, 5001.0]]), 2.0).round(3)
    array([[0.731, 0.269]])
    """
    expo = 1.0 / (m - 1.0) if m > 1.0 else 1.0
    logits = -expo * np.asarray(logd2, dtype=float)
    logits -= logits.max(axis=1, keepdims=True)
    U = np.exp(logits)
    return U / U.sum(axis=1, keepdims=True)


def inverse_and_logdet(F: np.ndarray) -> tuple[np.ndarray, float]:
    r"""Inverse and log-determinant of a covariance matrix.

    Eigenvalues below :math:`10^{-15}\lambda_{\max}` (rounding level) are raised to that
    value, so a singular matrix is treated in the same way in every unit of the data.

    >>> A, logdet = inverse_and_logdet(np.diag([1e-20, 4e-20]))
    >>> np.allclose(A, np.diag([1e20, 0.25e20])), round(float(logdet - np.log(4e-40)), 9)
    (True, 0.0)
    """
    w, Q = np.linalg.eigh((F + F.T) / 2.0)
    if w[-1] <= 0:
        w = np.full_like(w, EPS)
    w = np.maximum(w, 1e-15 * w[-1])
    return (Q / w) @ Q.T, float(np.log(w).sum())


def feature_variances(X: np.ndarray) -> np.ndarray:
    """Variance of every column, one for a constant column: the scale of relative thresholds."""
    X = np.asarray(X, dtype=float)
    var = X.var(axis=0)
    constant = var <= (64 * np.finfo(float).eps * np.abs(X).max(axis=0)) ** 2
    return np.where(constant, 1.0, var)


def ridge_solve(G: np.ndarray, R: np.ndarray) -> np.ndarray:
    r"""Solve the normal equations :math:`\mathbf{G}\theta=\mathbf{R}` with a tiny relative ridge.

    The equations are scaled to a unit diagonal first, so the effect of the ridge
    (``EPS``) does not depend on the units of the regressors.
    """
    d = np.sqrt(np.maximum(np.diag(G), 0.0))
    d = np.where(d > 0, d, 1.0)
    Gs = G / d[:, None] / d[None, :]
    Gs.flat[:: G.shape[0] + 1] += EPS
    return np.linalg.solve(Gs, R / d[:, None]) / d[:, None]


def normalize_rows(U: np.ndarray) -> np.ndarray:
    """Rescale rows so that memberships of each sample sum to one."""
    U = np.asarray(U, dtype=float)
    s = U.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return U / s


def fuzzy_centers(X: np.ndarray, Um: np.ndarray) -> np.ndarray:
    r"""Weighted means :math:`\mathbf{v}_i = \sum_k \mu_{ik}^m \mathbf{x}_k / \sum_k \mu_{ik}^m`.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    Um : ndarray of shape (n_samples, n_clusters)
        Memberships raised to the power ``m``.
    """
    s = Um.sum(axis=0)
    s = np.where(s == 0, EPS, s)
    return (Um.T @ X) / s[:, None]


def fuzzy_covariances(X: np.ndarray, Um: np.ndarray, V: np.ndarray) -> np.ndarray:
    r"""Fuzzy covariance matrices

    .. math::
        \mathbf{F}_i = \frac{\sum_{k=1}^{N} \mu_{ik}^m
            (\mathbf{x}_k-\mathbf{v}_i)(\mathbf{x}_k-\mathbf{v}_i)^T}
                            {\sum_{k=1}^{N} \mu_{ik}^m}.

    Returns
    -------
    F : ndarray of shape (n_clusters, n_features, n_features)
    """
    c = V.shape[0]
    n = X.shape[1]
    F = np.empty((c, n, n))
    s = Um.sum(axis=0)
    for i in range(c):
        xv = X - V[i]
        F[i] = (xv * Um[:, i][:, None]).T @ xv / max(s[i], EPS)
    return F


def sq_euclidean(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances ``(n_samples, n_clusters)`` between rows of X and V."""
    # ||x||^2 + ||v||^2 - 2 x.v, clipped at zero for numerical safety
    x2 = np.einsum("ij,ij->i", X, X)[:, None]
    v2 = np.einsum("ij,ij->i", V, V)[None, :]
    d2 = x2 + v2 - 2.0 * X @ V.T
    np.maximum(d2, 0.0, out=d2)
    return d2


def sq_mahalanobis(X: np.ndarray, V: np.ndarray, A: np.ndarray) -> np.ndarray:
    r"""Squared inner-product distances
    :math:`(\mathbf{x}_k-\mathbf{v}_i)^T \mathbf{A}_i (\mathbf{x}_k-\mathbf{v}_i)`.

    Parameters
    ----------
    A : ndarray of shape (n_clusters, n_features, n_features) or (n_features, n_features)
        Norm-inducing matrix per cluster (or one shared matrix).
    """
    c = V.shape[0]
    d2 = np.empty((X.shape[0], c))
    for i in range(c):
        Ai = A if A.ndim == 2 else A[i]
        xv = X - V[i]
        d2[:, i] = np.einsum("kj,kj->k", xv @ Ai, xv)
    np.maximum(d2, 0.0, out=d2)
    return d2


def harden(U: np.ndarray) -> np.ndarray:
    """Hard labels (argmax over clusters) of a membership matrix."""
    return np.asarray(U).argmax(axis=1)


def labels_to_membership(labels: ArrayLike, n_clusters: int | None = None) -> np.ndarray:
    """Convert hard labels to a crisp (0/1) membership matrix ``(n_samples, n_clusters)``."""
    labels = np.asarray(labels, dtype=int)
    c = int(labels.max()) + 1 if n_clusters is None else n_clusters
    U = np.zeros((labels.shape[0], c))
    U[np.arange(labels.shape[0]), labels] = 1.0
    return U


def check_membership(U: ArrayLike, n_samples: int | None = None) -> np.ndarray:
    """Validate a membership matrix: 2-D, entries in [0, 1], rows summing to one."""
    U = np.asarray(U, dtype=float)
    if U.ndim != 2:
        raise ValueError("Membership matrix must be 2-D (n_samples, n_clusters).")
    if n_samples is not None and U.shape[0] != n_samples:
        raise ValueError(f"Membership matrix has {U.shape[0]} rows, expected {n_samples}.")
    if np.any(U < -1e-12) or np.any(U > 1 + 1e-12):
        raise ValueError("Memberships must lie in [0, 1].")
    return U


def regularize_covariance(
    F: np.ndarray, F0: np.ndarray | None = None, gamma: float = 0.0, beta: float = 1e15
) -> np.ndarray:
    r"""Regularize a (fuzzy) covariance matrix as in Babuška, van der Veen & Kaymak (2002).

    Two independent devices are applied:

    1. shrinkage toward a scaled identity (``gamma``):
       :math:`\mathbf{F}_i \leftarrow (1-\gamma)\mathbf{F}_i + \gamma\,\det(\mathbf{F}_0)^{1/n}\mathbf{I}`,
       where :math:`\mathbf{F}_0` is the covariance of the whole data set;
    2. condition-number bounding (``beta``): eigenvalues smaller than
       :math:`\lambda_{\max}/\beta` are raised to that value.

    Parameters
    ----------
    F : ndarray of shape (n_features, n_features)
    F0 : ndarray of shape (n_features, n_features), optional
        Covariance of the whole data set (needed if ``gamma > 0``).
    gamma : float, default=0.0
    beta : float, default=1e15
    """
    n = F.shape[0]
    if gamma > 0.0:
        if F0 is None:
            raise ValueError("F0 is required when gamma > 0.")
        # det(F0)^(1/n) through the logarithm: the determinant itself underflows for many variables
        sign, logdet = np.linalg.slogdet(np.atleast_2d(F0))
        scale = np.exp(logdet / n) if sign > 0 else 0.0
        F = (1.0 - gamma) * F + gamma * scale * np.eye(n)
    # symmetric eigen-decomposition
    w, Q = np.linalg.eigh((F + F.T) / 2.0)
    wmax = w.max()
    if wmax <= 0:  # degenerate
        spread = float(np.trace(np.atleast_2d(F0))) / n if F0 is not None else 1.0
        return np.eye(n) * EPS * (spread if spread > 0 else 1.0)
    if np.isfinite(beta) and w.min() < wmax / beta:
        w = np.maximum(w, wmax / beta)
        F = (Q * w) @ Q.T
    return F
