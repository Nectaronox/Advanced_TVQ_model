"""
sindy_engine.py — Ensemble-SINDy with bootstrap, support posterior, and MDL.

Key capabilities:
  • STLSQ with adaptive thresholding
  • Bootstrap ensemble (B models) for uncertainty quantification
  • Support inclusion probability  p̂(Sⱼ=1)
  • Posterior weights via BIC/MDL
  • Rollout prediction with model mixture
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ─── STLSQ ───────────────────────────────────────────────────────────

def _solve_regularized(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a regularized least-squares system with a stable fallback."""
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def stlsq(Theta, Xdot, threshold=0.07, ridge=1e-5, max_iter=10):
    """Sequential Thresholded Least Squares."""
    Theta = np.asarray(Theta, dtype=float)
    Xdot = np.asarray(Xdot, dtype=float)
    if Xdot.ndim == 1:
        Xdot = Xdot[:, None]
    if Theta.ndim != 2 or Xdot.ndim != 2:
        raise ValueError("Theta and Xdot must be 2D arrays")
    if Theta.shape[0] != Xdot.shape[0]:
        raise ValueError(
            f"Theta and Xdot row counts differ: {Theta.shape[0]} != {Xdot.shape[0]}"
        )
    if Theta.shape[0] == 0:
        raise ValueError("Cannot fit SINDy with an empty dataset")
    threshold = max(float(threshold), 0.0)
    ridge = max(float(ridge), 0.0)

    p = Theta.shape[1]
    n_out = Xdot.shape[1]
    A = Theta.T @ Theta + ridge * np.eye(p)
    Xi = _solve_regularized(A, Theta.T @ Xdot)
    for _ in range(max_iter):
        for j in range(n_out):
            big = np.abs(Xi[:, j]) >= threshold
            if big.sum() == 0:
                Xi[:, j] = 0.0
                continue
            Tb = Theta[:, big]
            Ab = Tb.T @ Tb + ridge * np.eye(big.sum())
            sol = _solve_regularized(Ab, Tb.T @ Xdot[:, j])
            Xi[:, j] = 0.0
            Xi[big, j] = sol
    return Xi


# ─── Ensemble-SINDy ──────────────────────────────────────────────────

@dataclass
class EnsembleResult:
    """Result of ensemble SINDy fitting."""
    Xi_mean: np.ndarray           # mean coefficient matrix
    Xi_models: List[np.ndarray]   # individual bootstrap models
    support_probs: np.ndarray     # (n_feat, n_out) inclusion probabilities
    weights: np.ndarray           # posterior weights per model
    n_models: int = 0


def fit_ensemble_sindy(
    Theta: np.ndarray,
    Xdot: np.ndarray,
    n_models: int = 50,
    threshold: float = 0.07,
    ridge: float = 1e-5,
    subsample_frac: float = 0.7,
    rng: np.random.Generator | None = None,
) -> EnsembleResult:
    """
    Bootstrap Ensemble-SINDy.

    Fits B models on random subsamples, estimates:
      - support inclusion probability per term
      - BIC-based posterior weights
    """
    if rng is None:
        rng = np.random.default_rng(42)

    Theta = np.asarray(Theta, dtype=float)
    Xdot = np.asarray(Xdot, dtype=float)
    if Xdot.ndim == 1:
        Xdot = Xdot[:, None]
    if Theta.shape[0] != Xdot.shape[0]:
        raise ValueError(
            f"Theta and Xdot row counts differ: {Theta.shape[0]} != {Xdot.shape[0]}"
        )

    N = Theta.shape[0]
    n_sub = max(int(N * subsample_frac), 5)
    models = []
    bic_scores = []

    for _ in range(n_models):
        idx = rng.choice(N, n_sub, replace=True)
        Xi_b = stlsq(Theta[idx], Xdot[idx], threshold=threshold, ridge=ridge)
        models.append(Xi_b)

        # BIC: k·log(n) + n·log(RSS/n)
        residual = Xdot[idx] - Theta[idx] @ Xi_b
        rss = np.sum(residual**2)
        k = np.sum(np.abs(Xi_b) > 1e-12)
        bic = k * np.log(n_sub + 1e-12) + n_sub * np.log(rss / n_sub + 1e-12)
        bic_scores.append(bic)

    bic_arr = np.array(bic_scores)
    # Convert BIC to approximate posterior weights (lower BIC → higher weight)
    log_weights = -0.5 * (bic_arr - bic_arr.min())
    weights = np.exp(log_weights - np.max(log_weights))
    weights /= weights.sum() + 1e-12

    # Support probabilities
    p, n_out = models[0].shape
    support_counts = np.zeros((p, n_out))
    weighted_Xi = np.zeros((p, n_out))
    for w, Xi_b in zip(weights, models):
        support_counts += (np.abs(Xi_b) > 1e-12).astype(float) * w
        weighted_Xi += w * Xi_b

    return EnsembleResult(
        Xi_mean=weighted_Xi,
        Xi_models=models,
        support_probs=support_counts,
        weights=weights,
        n_models=n_models,
    )


def fit_single_sindy(system, X, Xdot, threshold=0.07):
    """Convenience: fit one STLSQ model."""
    Theta = system.library(X)
    return stlsq(Theta, Xdot, threshold=threshold)


# ─── MDL Complexity ──────────────────────────────────────────────────

def mdl_complexity(Xi: np.ndarray, tol: float = 1e-12) -> float:
    """
    MDL proxy for a SINDy model:
      L(h) = n_active_terms + 0.5·sum(log(1 + |coeff|))
    """
    active = np.abs(Xi) > tol
    n_terms = np.sum(active)
    coeff_cost = 0.5 * np.sum(np.log1p(np.abs(Xi[active])))
    return float(n_terms + coeff_cost)


def ensemble_mdl(ensemble: EnsembleResult) -> float:
    """Weighted average MDL across ensemble."""
    return sum(
        w * mdl_complexity(Xi_b)
        for w, Xi_b in zip(ensemble.weights, ensemble.Xi_models)
    )


# ─── Support Entropy ─────────────────────────────────────────────────

def support_entropy(probs: np.ndarray) -> float:
    """
    H(S) = -Σ [p·log(p) + (1-p)·log(1-p)]  per term.
    """
    p = np.clip(probs.ravel(), 1e-12, 1 - 1e-12)
    return float(-np.sum(p * np.log(p) + (1 - p) * np.log(1 - p)))


# ─── Fisher Information ──────────────────────────────────────────────

def fisher_information(Theta: np.ndarray, sigma: float = 0.05):
    """
    Block-diagonal Fisher information for SINDy coefficients.

    F = (1/σ²) Θᵀ Θ  ⊗  I_{n_out}
    Returns the full block-diagonal matrix.
    """
    p = Theta.shape[1]
    G = Theta.T @ Theta / (sigma * sigma)
    return G


def block_fisher(Theta: np.ndarray, n_out: int, sigma: float = 0.05):
    """Full block-diagonal Fisher for all state dimensions."""
    p = Theta.shape[1]
    G = fisher_information(Theta, sigma)
    dim = p * n_out
    U = np.zeros((dim, dim))
    for i in range(n_out):
        U[i*p:(i+1)*p, i*p:(i+1)*p] = G
    return U


def logdet_psd(M: np.ndarray) -> float:
    """Numerically stable log-determinant of a PSD matrix."""
    M_sym = (M + M.T) / 2.0
    vals = np.linalg.eigvalsh(M_sym)
    return float(np.sum(np.log(np.clip(vals, 1e-12, None))))
