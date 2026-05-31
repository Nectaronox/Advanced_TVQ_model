"""
metrics.py — Evaluation metrics for Active-SINDy-TVQ experiments.
"""
from __future__ import annotations
import numpy as np
from integrator import integrate_model


def exact_support_recovery(Xi_pred, Xi_true, tol=0.10):
    """True iff predicted support matches ground-truth support exactly."""
    pred = np.abs(Xi_pred) > tol
    true = np.abs(Xi_true) > 1e-12
    return bool(np.array_equal(pred, true))


def support_f1(Xi_pred, Xi_true, tol=0.10):
    """F1 score of term inclusion (support)."""
    pred = (np.abs(Xi_pred) > tol).ravel()
    true = (np.abs(Xi_true) > 1e-12).ravel()
    tp = np.sum(pred & true)
    fp = np.sum(pred & ~true)
    fn = np.sum(~pred & true)
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    return float(2 * prec * rec / (prec + rec + 1e-12))


def support_precision_recall(Xi_pred, Xi_true, tol=0.10):
    pred = (np.abs(Xi_pred) > tol).ravel()
    true = (np.abs(Xi_true) > 1e-12).ravel()
    tp = np.sum(pred & true)
    fp = np.sum(pred & ~true)
    fn = np.sum(~pred & true)
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    return float(prec), float(rec)


def relative_coefficient_error(Xi_pred, Xi_true):
    """Relative Frobenius error: ‖Ξ̂ − Ξ*‖_F / ‖Ξ*‖_F."""
    return float(
        np.linalg.norm(Xi_pred - Xi_true) / (np.linalg.norm(Xi_true) + 1e-12)
    )


def rollout_nrmse(Xi_pred, system, target_ic=None, T_pred=3.5, dt=0.05):
    """
    Normalized root-mean-square error on target trajectory prediction.
    """
    if target_ic is None:
        target_ic = system.default_target()

    X_true = integrate_model(
        system.true_Xi, system.phi_one, target_ic, T=T_pred, dt=dt, max_abs=1e6
    )
    X_pred = integrate_model(
        Xi_pred, system.phi_one, target_ic, T=T_pred, dt=dt, max_abs=100.0
    )

    if X_true is None:
        # Use direct integration for ground truth
        from integrator import integrate
        X_true = integrate(system.rhs, target_ic, T=T_pred, dt=dt)
    if X_pred is None or X_true is None:
        return 100.0

    n = min(len(X_true), len(X_pred))
    err = np.sqrt(np.mean((X_pred[:n] - X_true[:n]) ** 2))
    scale = np.std(X_true[:n]) + 1e-8
    return float(err / scale)


def active_terms_count(Xi, tol=0.10):
    """Number of active (nonzero) terms."""
    return int(np.sum(np.abs(Xi) > tol))


def query_to_recovery(support_history: list[bool]) -> int:
    """First query step where exact support was recovered. -1 if never."""
    for i, s in enumerate(support_history):
        if s:
            return i
    return -1


def compute_all_metrics(Xi_pred, system, target_ic=None, T_pred=3.5, dt=0.05):
    """Compute all metrics as a dictionary."""
    Xi_true = system.true_Xi
    if target_ic is None:
        target_ic = system.default_target()

    prec, rec = support_precision_recall(Xi_pred, Xi_true)

    return {
        "support_exact": exact_support_recovery(Xi_pred, Xi_true),
        "support_f1": support_f1(Xi_pred, Xi_true),
        "support_precision": prec,
        "support_recall": rec,
        "coeff_error": relative_coefficient_error(Xi_pred, Xi_true),
        "rollout_nrmse": rollout_nrmse(Xi_pred, system, target_ic, T_pred, dt),
        "n_active_terms": active_terms_count(Xi_pred),
        "n_true_terms": active_terms_count(Xi_true, tol=1e-12),
    }
