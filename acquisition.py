"""
acquisition.py — TVQ+ acquisition functions and baseline query strategies.

Implements the full TVQ+ objective from the paper:
  TVQ+(q) = λ_T·EPIG_F(q;T) + λ_F·Δ_F(q) + λ_S·SIG(q)
           + λ_M·ΔMDL(q) - λ_C·C(q) - λ_U·U_V(q)
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, replace
from typing import List, Tuple, Optional

from sindy_engine import (
    fit_ensemble_sindy, stlsq, block_fisher, logdet_psd,
    support_entropy, mdl_complexity, ensemble_mdl,
)
from integrator import integrate, integrate_model


# ─── Normalization helper ─────────────────────────────────────────────

def robust_norm(x: np.ndarray) -> np.ndarray:
    """Robust 0-1 normalization using 5th/95th percentiles."""
    x = np.array(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    x[~finite] = np.min(x[finite])
    lo, hi = np.percentile(x[finite], [5, 95])
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


# ─── Score dataclass ──────────────────────────────────────────────────

@dataclass
class CandidateScores:
    """Scores for all candidate queries."""
    epig: np.ndarray
    fisher_gain: np.ndarray
    sig: np.ndarray           # support information gain
    mdl_gain: np.ndarray
    cost: np.ndarray
    verifier_risk: np.ndarray
    tvq_plus: np.ndarray      # final combined score
    # Components for ablation
    raw_epig: np.ndarray = None
    raw_fisher: np.ndarray = None


# ─── Core acquisition computations ───────────────────────────────────

def compute_fisher_epig(
    F_t: np.ndarray,
    U_q: np.ndarray,
    U_T: np.ndarray,
) -> float:
    """
    Fisher-form EPIG (Eq. from paper_improvement_patch §2.3):

    EPIG_F(q;T) = 0.5·[log|F+U_T| + log|F+U_q| - log|F| - log|F+U_q+U_T|]
    """
    ld_F = logdet_psd(F_t)
    ld_FT = logdet_psd(F_t + U_T)
    ld_Fq = logdet_psd(F_t + U_q)
    ld_FqT = logdet_psd(F_t + U_q + U_T)
    return max(0.0, 0.5 * (ld_FT + ld_Fq - ld_F - ld_FqT))


def compute_fisher_d_optimal(F_t: np.ndarray, U_q: np.ndarray) -> float:
    """
    Fisher D-optimal gain (Eq. §2.4):
    Δ_F(q) = 0.5·[log|F+U_q| - log|F|]
    """
    return max(0.0, 0.5 * (logdet_psd(F_t + U_q) - logdet_psd(F_t)))


def compute_support_info_gain(
    system,
    current_data: Tuple[np.ndarray, np.ndarray],
    candidate_X: np.ndarray,
    candidate_Xdot: np.ndarray,
    ensemble_rng: np.random.Generator,
    n_models: int = 30,
    threshold: float = 0.07,
) -> float:
    """
    Support Information Gain (SIG):
    SIG(q) = H(S|D_t) - E[H(S|D_t ∪ {(q,Y_q)})]

    Estimated via bootstrap re-fitting.
    """
    X_cur, Xdot_cur = current_data
    Theta_cur = system.library(X_cur)

    # Current support entropy
    ens_cur = fit_ensemble_sindy(
        Theta_cur, Xdot_cur, n_models=n_models,
        threshold=threshold, rng=ensemble_rng,
    )
    H_before = support_entropy(ens_cur.support_probs)

    # After adding candidate data
    X_aug = np.vstack([X_cur, candidate_X])
    Xdot_aug = np.vstack([Xdot_cur, candidate_Xdot])
    Theta_aug = system.library(X_aug)
    ens_aug = fit_ensemble_sindy(
        Theta_aug, Xdot_aug, n_models=n_models,
        threshold=threshold, rng=ensemble_rng,
    )
    H_after = support_entropy(ens_aug.support_probs)

    return max(0.0, H_before - H_after)


def compute_mdl_gain(
    system,
    current_data: Tuple[np.ndarray, np.ndarray],
    candidate_X: np.ndarray,
    candidate_Xdot: np.ndarray,
    threshold: float = 0.07,
) -> float:
    """
    MDL compression gain: Δ_MDL(q) = L̄_t - E[L̄_{t+1}]
    """
    X_cur, Xdot_cur = current_data
    Xi_before = stlsq(system.library(X_cur), Xdot_cur, threshold=threshold)
    mdl_before = mdl_complexity(Xi_before)

    X_aug = np.vstack([X_cur, candidate_X])
    Xdot_aug = np.vstack([Xdot_cur, candidate_Xdot])
    Xi_after = stlsq(system.library(X_aug), Xdot_aug, threshold=threshold)
    mdl_after = mdl_complexity(Xi_after)

    return mdl_before - mdl_after  # can be negative (that's ok)


def compute_query_cost(q: tuple) -> float:
    """Cost proportional to amplitude squared."""
    return float(sum(x**2 for x in q))


def compute_verifier_risk(
    Xi_pred: np.ndarray,
    system,
    q: tuple,
    T: float = 1.5,
    dt: float = 0.05,
) -> float:
    """
    Verifier risk: probability that the model diverges at query q.
    Returns 0-1 risk score.
    """
    X_pred = integrate_model(Xi_pred, system.phi_one, q, T=T, dt=dt, max_abs=100.0)
    if X_pred is None:
        return 1.0
    max_val = np.max(np.abs(X_pred))
    # Sigmoid risk: high amplitude → high risk
    risk = 1.0 / (1.0 + np.exp(-0.5 * (max_val - 50.0)))
    return float(risk)


def candidate_probe_trajectory(
    system,
    Xi_hat: np.ndarray,
    q: tuple,
    T: float,
    dt: float,
    max_abs: float = 100.0,
) -> np.ndarray | None:
    """
    Predict the states a candidate query will probe.

    Learned models can be unstable early in an active-learning run. Instead of
    discarding high-amplitude questions when the current model diverges, fall
    back to a local probe around the initial condition. This keeps the Fisher
    score tied to the library features excited by q without asking the verifier
    before q is selected.
    """
    X_q = integrate_model(Xi_hat, system.phi_one, q, T=T, dt=dt, max_abs=max_abs)
    if X_q is not None:
        return X_q

    q_arr = np.asarray(q, dtype=float)
    if q_arr.shape != (system.state_dim,) or not np.all(np.isfinite(q_arr)):
        return None

    n_probe = max(6, min(24, int(round(T / dt)) + 1))
    offsets = np.linspace(-0.03, 0.03, n_probe)[:, None]
    directions = np.ones((1, system.state_dim))
    return q_arr[None, :] + offsets * directions


def predicted_derivatives(system, Xi_hat: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Derivative observations predicted by the current SINDy model."""
    return system.library(states) @ Xi_hat


# ─── Full TVQ+ scorer ────────────────────────────────────────────────

@dataclass
class TVQConfig:
    """Hyperparameters for TVQ+ acquisition."""
    lambda_T: float = 0.35     # EPIG weight
    lambda_F: float = 0.25     # Fisher D-optimal weight
    lambda_S: float = 0.15     # Support info gain weight
    lambda_M: float = 0.10     # MDL compression gain weight
    lambda_C: float = 0.08     # Cost penalty
    lambda_U: float = 0.07     # Verifier risk penalty
    n_ensemble: int = 30       # Bootstrap models for SIG
    threshold: float = 0.07    # STLSQ threshold
    sigma: float = 0.05        # Noise std for Fisher
    use_sig: bool = True       # Whether to compute SIG (expensive)


def score_candidates_tvq_plus(
    system,
    current_data: Tuple[np.ndarray, np.ndarray],
    candidates: List[tuple],
    config: TVQConfig = None,
    rng: np.random.Generator = None,
) -> CandidateScores:
    """
    Score all candidate queries using TVQ+.
    """
    if config is None:
        config = TVQConfig()
    if rng is None:
        rng = np.random.default_rng(0)

    X_cur, Xdot_cur = current_data
    Theta_cur = system.library(X_cur)
    Xi_hat = stlsq(Theta_cur, Xdot_cur, threshold=config.threshold)

    # Current Fisher information
    n_out = system.state_dim
    dim = system.n_features * n_out
    F_t = block_fisher(Theta_cur, n_out, sigma=config.sigma)
    F_t += 1e-2 * np.eye(dim)

    # Target trajectory Fisher
    target_ic = system.default_target()
    params = system.default_integration_params()
    X_target = integrate_model(
        Xi_hat, system.phi_one, target_ic,
        T=params["T"]*2, dt=params["dt"], max_abs=100.0,
    )
    if X_target is None:
        X_target = integrate(system.rhs, target_ic, T=params["T"]*2, dt=params["dt"])
    if X_target is None:
        X_target = np.zeros((10, system.state_dim))
    U_T = block_fisher(system.library(X_target), n_out, sigma=config.sigma)

    # Score each candidate
    raw_epig = []
    raw_fisher = []
    raw_sig = []
    raw_mdl = []
    raw_cost = []
    raw_risk = []

    for q in candidates:
        # Simulate candidate trajectory under the current model, with a local
        # library probe fallback when that immature model diverges.
        X_q = candidate_probe_trajectory(
            system, Xi_hat, q, T=params["T"], dt=params["dt"], max_abs=100.0,
        )
        if X_q is None:
            raw_epig.append(-1e9)
            raw_fisher.append(-1e9)
            raw_sig.append(0.0)
            raw_mdl.append(0.0)
            raw_cost.append(compute_query_cost(q))
            raw_risk.append(1.0)
            continue

        U_q = block_fisher(system.library(X_q), n_out, sigma=config.sigma)

        # EPIG
        epig_val = compute_fisher_epig(F_t, U_q, U_T)
        raw_epig.append(epig_val)

        # Fisher D-optimal
        fisher_val = compute_fisher_d_optimal(F_t, U_q)
        raw_fisher.append(fisher_val)

        # SIG (expensive, optional)
        if config.use_sig:
            try:
                Xdot_q_pred = predicted_derivatives(system, Xi_hat, X_q)
                sig_val = compute_support_info_gain(
                    system, current_data, X_q, Xdot_q_pred,
                    ensemble_rng=np.random.default_rng(rng.integers(1 << 30)),
                    n_models=config.n_ensemble,
                    threshold=config.threshold,
                )
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                sig_val = 0.0
        else:
            sig_val = 0.0
        raw_sig.append(sig_val)

        # MDL gain
        try:
            Xdot_q_pred = predicted_derivatives(system, Xi_hat, X_q)
            mdl_val = compute_mdl_gain(
                system, current_data, X_q, Xdot_q_pred,
                threshold=config.threshold,
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            mdl_val = 0.0
        raw_mdl.append(mdl_val)

        # Cost and risk
        raw_cost.append(compute_query_cost(q))
        raw_risk.append(compute_verifier_risk(Xi_hat, system, q))

    # Normalize all scores
    epig_n = robust_norm(np.array(raw_epig))
    fisher_n = robust_norm(np.array(raw_fisher))
    sig_n = robust_norm(np.array(raw_sig))
    mdl_n = robust_norm(np.array(raw_mdl))
    cost_n = robust_norm(np.array(raw_cost))
    risk_n = robust_norm(np.array(raw_risk))

    # TVQ+ combined score
    tvq = (
        config.lambda_T * epig_n
        + config.lambda_F * fisher_n
        + config.lambda_S * sig_n
        + config.lambda_M * mdl_n
        - config.lambda_C * cost_n
        - config.lambda_U * risk_n
    )

    return CandidateScores(
        epig=epig_n,
        fisher_gain=fisher_n,
        sig=sig_n,
        mdl_gain=mdl_n,
        cost=cost_n,
        verifier_risk=risk_n,
        tvq_plus=tvq,
        raw_epig=np.array(raw_epig),
        raw_fisher=np.array(raw_fisher),
    )


# ─── Baseline strategies ─────────────────────────────────────────────

def select_random(candidates, rng):
    """Random baseline."""
    return int(rng.integers(0, len(candidates)))


def select_max_variance(system, data, candidates, config=None):
    """Max prediction variance baseline."""
    if config is None:
        config = TVQConfig()
    X_cur, Xdot_cur = data
    Theta = system.library(X_cur)
    Xi_hat = stlsq(Theta, Xdot_cur, threshold=config.threshold)
    params = system.default_integration_params()

    variances = []
    for q in candidates:
        X_q = integrate_model(
            Xi_hat, system.phi_one, q,
            T=params["T"], dt=params["dt"], max_abs=100.0,
        )
        if X_q is None:
            variances.append(-1e9)
        else:
            variances.append(float(np.var(X_q)))
    return int(np.argmax(variances))


def select_max_disagreement(system, data, candidates, rng, config=None):
    """Max ensemble disagreement baseline."""
    if config is None:
        config = TVQConfig()
    X_cur, Xdot_cur = data
    Theta = system.library(X_cur)
    ensemble = fit_ensemble_sindy(
        Theta, Xdot_cur, n_models=config.n_ensemble,
        threshold=config.threshold, rng=rng,
    )
    params = system.default_integration_params()

    disagreements = []
    for q in candidates:
        preds = []
        for Xi_b in ensemble.Xi_models:
            X_pred = integrate_model(
                Xi_b, system.phi_one, q,
                T=params["T"], dt=params["dt"], max_abs=100.0,
            )
            if X_pred is not None:
                preds.append(X_pred[-1])
        if len(preds) < 2:
            disagreements.append(-1e9)
        else:
            preds_arr = np.array(preds)
            disagreements.append(float(np.mean(np.var(preds_arr, axis=0))))
    return int(np.argmax(disagreements))


def select_support_entropy(system, data, candidates, rng, config=None):
    """Max support entropy reduction baseline."""
    if config is None:
        config = TVQConfig()
    X_cur, Xdot_cur = data
    Xi_hat = stlsq(system.library(X_cur), Xdot_cur, threshold=config.threshold)
    params = system.default_integration_params()
    gains = []
    for q in candidates:
        try:
            X_q = candidate_probe_trajectory(
                system, Xi_hat, q, T=params["T"], dt=params["dt"], max_abs=100.0,
            )
            if X_q is None:
                gains.append(-1e9)
                continue
            Xdot_q = predicted_derivatives(system, Xi_hat, X_q)
            sig = compute_support_info_gain(
                system, data, X_q, Xdot_q,
                ensemble_rng=np.random.default_rng(rng.integers(1 << 30)),
                n_models=config.n_ensemble,
                threshold=config.threshold,
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            sig = -1e9
        gains.append(sig)
    return int(np.argmax(gains))


def select_fisher_only(system, data, candidates, config=None):
    """Pure Fisher D-optimal baseline."""
    if config is None:
        config = TVQConfig()
    X_cur, Xdot_cur = data
    Theta = system.library(X_cur)
    Xi_hat = stlsq(Theta, Xdot_cur, threshold=config.threshold)
    n_out = system.state_dim
    dim = system.n_features * n_out
    F_t = block_fisher(Theta, n_out, sigma=config.sigma) + 1e-2*np.eye(dim)
    params = system.default_integration_params()

    gains = []
    for q in candidates:
        X_q = candidate_probe_trajectory(
            system, Xi_hat, q, T=params["T"], dt=params["dt"], max_abs=100.0,
        )
        if X_q is None:
            gains.append(-1e9)
        else:
            U_q = block_fisher(system.library(X_q), n_out, sigma=config.sigma)
            gains.append(compute_fisher_d_optimal(F_t, U_q))
    return int(np.argmax(gains))


# ─── Unified policy dispatcher ───────────────────────────────────────

POLICIES = [
    "random", "fisher", "max_variance", "max_disagreement",
    "support_entropy", "tvq_plus", "tvq_tuned",
]


def select_query(
    policy: str,
    system,
    data: Tuple[np.ndarray, np.ndarray],
    candidates: List[tuple],
    rng: np.random.Generator,
    config: TVQConfig = None,
) -> Tuple[int, Optional[CandidateScores]]:
    """
    Select a query according to the named policy.
    Returns (index, scores_or_None).
    """
    if config is None:
        config = TVQConfig()

    if policy == "random":
        return select_random(candidates, rng), None

    elif policy == "fisher":
        return select_fisher_only(system, data, candidates, config), None

    elif policy == "max_variance":
        return select_max_variance(system, data, candidates, config), None

    elif policy == "max_disagreement":
        return select_max_disagreement(system, data, candidates, rng, config), None

    elif policy == "support_entropy":
        return select_support_entropy(system, data, candidates, rng, config), None

    elif policy == "tvq_plus":
        scores = score_candidates_tvq_plus(
            system, data, candidates, config=config, rng=rng,
        )
        return int(np.argmax(scores.tvq_plus)), scores

    elif policy == "tvq_tuned":
        tuned = replace(
            config,
            lambda_T=0.38,
            lambda_F=0.36,
            lambda_S=0.20,
            lambda_M=0.03,
            lambda_C=0.02,
            lambda_U=0.01,
            use_sig=True,
        )
        scores = score_candidates_tvq_plus(
            system, data, candidates, config=tuned, rng=rng,
        )
        return int(np.argmax(scores.tvq_plus)), scores

    else:
        raise ValueError(f"Unknown policy '{policy}'. Available: {POLICIES}")
