"""
integrator.py — Numerical integration utilities for Active-SINDy-TVQ.
"""
from __future__ import annotations
from typing import Callable, Tuple, Optional
import numpy as np


def rk4_step(f, state, t, dt):
    k1 = f(state, t)
    k2 = f(state + 0.5*dt*k1, t + 0.5*dt)
    k3 = f(state + 0.5*dt*k2, t + 0.5*dt)
    k4 = f(state + dt*k3, t + dt)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def integrate(f, x0, T=1.5, dt=0.05, max_abs=1e6):
    x0 = np.asarray(x0, dtype=float)
    if x0.ndim != 1:
        raise ValueError("x0 must be a one-dimensional state vector")
    if T <= 0 or dt <= 0:
        raise ValueError("T and dt must be positive")
    steps = int(round(T/dt)) + 1
    X = np.empty((steps, len(x0)), dtype=float)
    X[0] = x0
    for i in range(steps - 1):
        X[i+1] = rk4_step(f, X[i], i*dt, dt)
        if not np.all(np.isfinite(X[i+1])) or np.max(np.abs(X[i+1])) > max_abs:
            return None
    return X


def integrate_with_derivatives(f, x0, T=1.5, dt=0.05, max_abs=1e6):
    X = integrate(f, x0, T=T, dt=dt, max_abs=max_abs)
    if X is None:
        return None
    steps = X.shape[0]
    t_arr = np.arange(steps) * dt
    Xdot = np.array([f(X[i], t_arr[i]) for i in range(steps)])
    return X, Xdot, t_arr


def integrate_model(Xi, phi_one, x0, T=1.5, dt=0.05, max_abs=100.0):
    def model_f(state, t):
        return phi_one(state) @ Xi
    return integrate(model_f, x0, T=T, dt=dt, max_abs=max_abs)


def oracle_query(system, x0, T=None, dt=None, noise_std=0.01, rng=None):
    params = system.default_integration_params()
    if T is not None:
        params["T"] = T
    if dt is not None:
        params["dt"] = dt
    result = integrate_with_derivatives(system.rhs, x0, T=params["T"], dt=params["dt"])
    if result is None:
        raise RuntimeError(f"Oracle diverged: system={system.name}, x0={x0}")
    X, Xdot, _ = result
    if rng is not None and noise_std > 0:
        X = X + rng.normal(0, noise_std, X.shape)
        Xdot = Xdot + rng.normal(0, noise_std, Xdot.shape)
    return X, Xdot


def numerical_derivative(X, dt, method="central"):
    N, d = X.shape
    Xdot = np.zeros_like(X)
    if method == "forward":
        Xdot[:-1] = np.diff(X, axis=0) / dt
        Xdot[-1] = Xdot[-2]
    elif method == "central":
        Xdot[1:-1] = (X[2:] - X[:-2]) / (2*dt)
        Xdot[0] = (-3*X[0] + 4*X[1] - X[2]) / (2*dt)
        Xdot[-1] = (3*X[-1] - 4*X[-2] + X[-3]) / (2*dt)
    else:
        raise ValueError(f"Unknown method '{method}'")
    return Xdot
