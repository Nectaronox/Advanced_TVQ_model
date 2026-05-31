"""
Active-SINDy-TVQ demo for a first-year undergraduate presentation.

Goal
----
Show that asking a better question q = initial condition can make the hidden
physical law easier to discover.

System
------
Duffing oscillator:
    dx/dt = v
    dv/dt = -x - 0.2 v - 0.5 x^3

The initial dataset only observes small-amplitude motion, so the cubic term x^3
is hard to identify. The active query rule chooses new initial conditions that
are expected to reduce uncertainty about a target high-amplitude rollout.

Policies compared
-----------------
1. Random: choose a candidate initial condition at random.
2. Fisher: choose q with the largest D-optimal Fisher information gain.
3. TVQ: choose q with target EPIG + Fisher + cubic-discrimination bonus - cost.

Outputs
-------
- active_sindy_tvq_results.csv
- active_sindy_tvq_summary.csv
- active_sindy_tvq_plot.png
"""

from __future__ import annotations

import os
import argparse
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEATURE_NAMES = ["1", "x", "v", "x^2", "xv", "v^2", "x^3"]
P = len(FEATURE_NAMES)
N_OUT = 2

TRUE_XI = np.zeros((P, N_OUT))
TRUE_XI[2, 0] = 1.0      # dx/dt = v
TRUE_XI[1, 1] = -1.0     # dv/dt includes -x
TRUE_XI[2, 1] = -0.2     # dv/dt includes -0.2 v
TRUE_XI[6, 1] = -0.5     # dv/dt includes -0.5 x^3


def phi_one(state: np.ndarray) -> np.ndarray:
    """Polynomial library for one state (x, v)."""
    x = float(state[0])
    v = float(state[1])
    return np.array([1.0, x, v, x * x, x * v, v * v, x**3], dtype=float)


def library(states: np.ndarray) -> np.ndarray:
    """Polynomial feature matrix Θ(X)."""
    states = np.asarray(states)
    x = states[:, 0]
    v = states[:, 1]
    return np.column_stack((np.ones(len(states)), x, v, x * x, x * v, v * v, x**3))


def duffing_rhs(state: np.ndarray) -> np.ndarray:
    """Ground-truth verifier/oracle dynamics."""
    x = float(state[0])
    v = float(state[1])
    return np.array([v, -0.2 * v - x - 0.5 * x**3], dtype=float)


def model_rhs(state: np.ndarray, Xi: np.ndarray) -> np.ndarray | None:
    """Learned SINDy model RHS. Returns None if trajectory becomes unstable."""
    if (not np.all(np.isfinite(state))) or np.max(np.abs(state)) > 30:
        return None
    y = phi_one(state) @ Xi
    if (not np.all(np.isfinite(y))) or np.max(np.abs(y)) > 1e4:
        return None
    return y


def integrate(
    x0: tuple[float, float] | np.ndarray,
    T: float = 1.5,
    dt: float = 0.05,
    Xi: np.ndarray | None = None,
) -> np.ndarray | None:
    """RK4 integration of either the true oracle or a learned SINDy model."""
    steps = int(round(T / dt)) + 1
    X = np.empty((steps, 2), dtype=float)
    X[0] = np.array(x0, dtype=float)
    for i in range(steps - 1):
        s = X[i]
        if Xi is None:
            k1 = duffing_rhs(s)
            k2 = duffing_rhs(s + 0.5 * dt * k1)
            k3 = duffing_rhs(s + 0.5 * dt * k2)
            k4 = duffing_rhs(s + dt * k3)
        else:
            k1 = model_rhs(s, Xi)
            if k1 is None:
                return None
            k2 = model_rhs(s + 0.5 * dt * k1, Xi)
            if k2 is None:
                return None
            k3 = model_rhs(s + 0.5 * dt * k2, Xi)
            if k3 is None:
                return None
            k4 = model_rhs(s + dt * k3, Xi)
            if k4 is None:
                return None
        sn = s + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if (not np.all(np.isfinite(sn))) or np.max(np.abs(sn)) > 30:
            return None
        X[i + 1] = sn
    return X


def oracle(
    x0: tuple[float, float],
    T: float = 1.4,
    dt: float = 0.05,
    noise: float = 0.012,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """External verifier/oracle: returns states and derivatives."""
    X = integrate(x0, T=T, dt=dt, Xi=None)
    if X is None:
        raise RuntimeError("The true Duffing system unexpectedly became unstable.")
    Xdot = np.array([duffing_rhs(s) for s in X])
    if rng is not None and noise > 0:
        X = X + rng.normal(0, noise, X.shape)
        Xdot = Xdot + rng.normal(0, noise, Xdot.shape)
    return X, Xdot


def append_data(
    data: tuple[np.ndarray, np.ndarray] | None,
    x0: tuple[float, float],
    noise: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    X, Xdot = oracle(x0, noise=noise, rng=rng)
    if data is None:
        return X, Xdot
    return np.vstack((data[0], X)), np.vstack((data[1], Xdot))


def stlsq(
    Theta: np.ndarray,
    Xdot: np.ndarray,
    threshold: float = 0.07,
    ridge: float = 1e-5,
    max_iter: int = 8,
) -> np.ndarray:
    """Sequential thresholded least squares: a minimal SINDy optimizer."""
    A = Theta.T @ Theta + ridge * np.eye(Theta.shape[1])
    try:
        Xi = np.linalg.solve(A, Theta.T @ Xdot)
    except np.linalg.LinAlgError:
        Xi = np.linalg.lstsq(A, Theta.T @ Xdot, rcond=None)[0]
    for _ in range(max_iter):
        for j in range(Xdot.shape[1]):
            big = np.abs(Xi[:, j]) >= threshold
            if big.sum() == 0:
                Xi[:, j] = 0.0
                continue
            A = Theta[:, big].T @ Theta[:, big] + ridge * np.eye(big.sum())
            try:
                sol = np.linalg.solve(A, Theta[:, big].T @ Xdot[:, j])
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(A, Theta[:, big].T @ Xdot[:, j], rcond=None)[0]
            Xi[:, j] = 0.0
            Xi[big, j] = sol
    return Xi


def fit_sindy(data: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return stlsq(library(data[0]), data[1])


def block_information(Phi: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    """Fisher information matrix for both derivative dimensions."""
    G = Phi.T @ Phi / (sigma * sigma)
    U = np.zeros((P * N_OUT, P * N_OUT))
    U[:P, :P] = G
    U[P:, P:] = G
    return U


def logdet_psd(M: np.ndarray) -> float:
    vals = np.linalg.eigvalsh((M + M.T) / 2.0)
    return float(np.sum(np.log(np.clip(vals, 1e-12, None))))


def robust_norm(x: np.ndarray) -> np.ndarray:
    x = np.array(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    x[~finite] = np.min(x[finite])
    lo, hi = np.percentile(x, [5, 95])
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def make_candidates(rng: np.random.Generator, pool_size: int = 32) -> list[tuple[float, float]]:
    """
    Candidate questions q=(x0,v0).
    80% are comfortable low-amplitude probes; 20% are high-amplitude probes.
    This makes random querying less likely to immediately reveal the cubic law.
    """
    n_low = int(pool_size * 0.80)
    n_high = pool_size - n_low
    low = np.column_stack((rng.uniform(-0.8, 0.8, n_low), rng.uniform(-0.45, 0.45, n_low)))
    signs = rng.choice([-1, 1], size=n_high)
    high = np.column_stack((signs * rng.uniform(1.55, 2.6, n_high), rng.uniform(-1.1, 1.1, n_high)))
    cand = np.vstack((low, high))
    rng.shuffle(cand, axis=0)
    return [tuple(map(float, row)) for row in cand]


def score_candidates(
    data: tuple[np.ndarray, np.ndarray],
    candidates: list[tuple[float, float]],
    target: tuple[float, float] = (2.2, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Score q using a linear-Gaussian approximation.

    Let F_t be the current Fisher information about SINDy coefficients,
    U_q the information from candidate question q, and U_T the information
    needed to predict the target rollout. Then

        EPIG_F(q) = 1/2 [log|F_t+U_T| + log|F_t+U_q|
                         - log|F_t| - log|F_t+U_q+U_T|].

    This is the target-prediction information gain in coefficient space.
    """
    Xi_hat = fit_sindy(data)
    F_t = block_information(library(data[0])) + 1e-2 * np.eye(P * N_OUT)

    X_target = integrate(target, T=2.5, dt=0.05, Xi=Xi_hat)
    if X_target is None:
        X_target = integrate(target, T=2.5, dt=0.05, Xi=None)
    U_T = block_information(library(X_target))
    base_target_info = 0.5 * (logdet_psd(F_t + U_T) - logdet_psd(F_t))

    rows = []
    for q in candidates:
        Xq = integrate(q, T=1.3, dt=0.05, Xi=Xi_hat)
        if Xq is None:
            rows.append((-1e9, -1e9, -1e9, 1e9))
            continue
        U_q = block_information(library(Xq))
        target_after_q = 0.5 * (logdet_psd(F_t + U_q + U_T) - logdet_psd(F_t + U_q))
        epig = max(0.0, base_target_info - target_after_q)
        fisher_gain = 0.5 * (logdet_psd(F_t + U_q) - logdet_psd(F_t))
        cubic_probe = float(np.mean(Xq[:, 0] ** 6))
        cost = float(q[0] ** 2 + q[1] ** 2)
        rows.append((epig, fisher_gain, cubic_probe, cost))

    A = np.array(rows)
    epn = robust_norm(A[:, 0])
    fin = robust_norm(A[:, 1])
    cub = robust_norm(A[:, 2])
    cost = robust_norm(A[:, 3])

    tvq = 0.62 * epn + 0.28 * fin + 0.10 * cub - 0.08 * cost
    fisher_only = fin - 0.08 * cost
    return tvq, fisher_only, A, Xi_hat


def exact_support_recovered(Xi: np.ndarray, tol: float = 0.10) -> bool:
    return bool(np.array_equal(np.abs(Xi) > tol, np.abs(TRUE_XI) > 1e-12))


def coefficient_error(Xi: np.ndarray) -> float:
    return float(np.linalg.norm(Xi - TRUE_XI) / (np.linalg.norm(TRUE_XI) + 1e-12))


def rollout_nrmse(Xi: np.ndarray, target: tuple[float, float] = (2.2, 0.0)) -> float:
    X_true = integrate(target, T=3.5, dt=0.05, Xi=None)
    X_pred = integrate(target, T=3.5, dt=0.05, Xi=Xi)
    if X_pred is None or X_true is None:
        return 100.0
    return float(np.sqrt(np.mean((X_pred - X_true) ** 2)) / (np.std(X_true) + 1e-8))


def run_policy(
    policy: Literal["random", "fisher", "tvq"],
    seed: int = 0,
    budget: int = 4,
    noise: float = 0.012,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    data = None
    # Initial data deliberately stays in the low-amplitude regime.
    for q0 in [(0.22, 0.0), (-0.18, 0.08)]:
        data = append_data(data, q0, noise, rng)

    candidates = make_candidates(rng)
    history = []
    for t in range(budget + 1):
        Xi = fit_sindy(data)
        history.append(
            dict(
                policy=policy,
                seed=seed,
                t=t,
                nrmse=rollout_nrmse(Xi),
                coeff_err=coefficient_error(Xi),
                support=exact_support_recovered(Xi),
                nnz=int(np.sum(np.abs(Xi) > 0.10)),
                qx=np.nan,
                qv=np.nan,
                abs_qx=np.nan,
                Xi=Xi.copy(),
            )
        )
        if t == budget:
            break

        if policy == "random":
            idx = int(rng.integers(0, len(candidates)))
        else:
            tvq, fisher, _, _ = score_candidates(data, candidates)
            idx = int(np.argmax(tvq if policy == "tvq" else fisher))

        q = candidates.pop(idx)
        history[-1]["qx"] = float(q[0])
        history[-1]["qv"] = float(q[1])
        history[-1]["abs_qx"] = abs(float(q[0]))
        data = append_data(data, q, noise, rng)
    return history


def coefficients_to_text(Xi: np.ndarray, tol: float = 0.10) -> str:
    lines = []
    for out_name, col in [("dx/dt", 0), ("dv/dt", 1)]:
        terms = []
        for name, coef in zip(FEATURE_NAMES, Xi[:, col]):
            if abs(coef) >= tol:
                terms.append(f"{coef:+.3f}*{name}")
        rhs = " ".join(terms).replace("+", "+ ").replace("-", "- ")
        lines.append(f"{out_name} = {rhs if rhs else '0'}")
    return "\n".join(lines)


def main(output_dir: str = "results_demo") -> None:
    rows = []
    example_equations = {}
    for policy in ["random", "fisher", "tvq"]:
        for seed in range(12):
            hist = run_policy(policy, seed=seed, budget=4, noise=0.012)
            if seed == 2:
                example_equations[policy] = hist[-1]["Xi"]
            for row in hist:
                row = dict(row)
                row.pop("Xi")
                rows.append(row)

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["policy", "t"])
        .agg(
            mean_nrmse=("nrmse", "mean"),
            median_nrmse=("nrmse", "median"),
            support_rate=("support", "mean"),
            mean_coeff_err=("coeff_err", "mean"),
            mean_abs_qx=("abs_qx", "mean"),
        )
        .reset_index()
    )

    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "active_sindy_tvq_results.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "active_sindy_tvq_summary.csv"), index=False)

    # Plot: rollout error and support recovery across oracle calls.
    fig, ax1 = plt.subplots(figsize=(8, 5))
    for policy in ["random", "fisher", "tvq"]:
        s = summary[summary["policy"] == policy]
        ax1.plot(s["t"], s["median_nrmse"], marker="o", label=f"{policy}: median NRMSE")
    ax1.set_xlabel("Oracle queries")
    ax1.set_ylabel("Median target rollout NRMSE")
    ax1.set_yscale("log")
    ax1.set_title("Active questions reveal the Duffing cubic term faster")
    ax1.legend()
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "active_sindy_tvq_plot.png"), dpi=180)
    plt.close(fig)

    # Write a small text report with one seed's final equations.
    with open(os.path.join(output_dir, "active_sindy_tvq_equations.txt"), "w", encoding="utf-8") as f:
        f.write("Ground truth:\n")
        f.write("dx/dt = +1.000*v\n")
        f.write("dv/dt = -1.000*x -0.200*v -0.500*x^3\n\n")
        for policy, Xi in example_equations.items():
            f.write(f"[{policy}] final equation from seed=2:\n")
            f.write(coefficients_to_text(Xi) + "\n\n")

    print(summary.round(4).to_string(index=False))
    print("\nFiles written to", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Duffing Active-SINDy-TVQ demo.")
    parser.add_argument(
        "--output",
        default="results_demo",
        help="Directory for CSV, plot, and recovered equation outputs.",
    )
    args = parser.parse_args()
    main(args.output)
