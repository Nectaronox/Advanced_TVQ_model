"""
systems.py — Dynamical system benchmarks for Active-SINDy-TVQ.

Each system provides:
  • ground-truth RHS
  • polynomial / mixed library
  • true sparse coefficient matrix Ξ*
  • default target initial condition (high-amplitude or critical regime)
  • candidate query pool generator
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────────────

@dataclass
class DynamicalSystem(ABC):
    """Interface every benchmark system must satisfy."""

    name: str = ""
    state_dim: int = 0
    feature_names: List[str] = field(default_factory=list)
    true_Xi: np.ndarray = field(default_factory=lambda: np.empty(0))

    # ── dynamics ──────────────────────────────────────────────────
    @abstractmethod
    def rhs(self, state: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Ground-truth right-hand side  ẋ = f(x)."""
        ...

    # ── library ───────────────────────────────────────────────────
    @abstractmethod
    def phi_one(self, state: np.ndarray) -> np.ndarray:
        """Library row for a single state vector."""
        ...

    def library(self, states: np.ndarray) -> np.ndarray:
        """Library matrix Θ(X) for an (N, d) state array."""
        return np.array([self.phi_one(s) for s in np.atleast_2d(states)])

    # ── experiment design ─────────────────────────────────────────
    @abstractmethod
    def default_target(self) -> Tuple[float, ...]:
        """A high-amplitude / critical-regime target IC for EPIG."""
        ...

    @abstractmethod
    def initial_queries(self) -> List[Tuple[float, ...]]:
        """Low-amplitude seed ICs that make the full law hard to see."""
        ...

    @abstractmethod
    def candidate_pool(
        self, rng: np.random.Generator, n: int = 64
    ) -> List[Tuple[float, ...]]:
        """Random candidate questions q = IC."""
        ...

    # ── convenience ───────────────────────────────────────────────
    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def true_support(self) -> np.ndarray:
        """Boolean mask of ground-truth active terms."""
        return np.abs(self.true_Xi) > 1e-12

    def default_integration_params(self) -> dict:
        """Default T, dt for this system."""
        return {"T": 1.5, "dt": 0.05}


# ─────────────────────────────────────────────────────────────────────
# 1. Duffing Oscillator
#    ẋ = v,   v̇ = −x − 0.2v − 0.5x³
# ─────────────────────────────────────────────────────────────────────

class DuffingOscillator(DynamicalSystem):
    def __init__(self):
        names = ["1", "x", "v", "x²", "xv", "v²", "x³"]
        Xi = np.zeros((7, 2))
        Xi[2, 0] = 1.0       # ẋ = v
        Xi[1, 1] = -1.0      # v̇ = −x
        Xi[2, 1] = -0.2      # v̇ += −0.2v
        Xi[6, 1] = -0.5      # v̇ += −0.5x³
        super().__init__(
            name="Duffing",
            state_dim=2,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x, v = float(state[0]), float(state[1])
        return np.array([v, -x - 0.2 * v - 0.5 * x**3])

    def phi_one(self, state):
        x, v = float(state[0]), float(state[1])
        return np.array([1.0, x, v, x * x, x * v, v * v, x**3])

    def default_target(self):
        return (2.2, 0.0)

    def initial_queries(self):
        return [(0.15, 0.0), (-0.12, 0.05)]

    def candidate_pool(self, rng, n=64):
        n_lo = int(n * 0.85)
        n_hi = n - n_lo
        lo = np.column_stack([
            rng.uniform(-0.8, 0.8, n_lo),
            rng.uniform(-0.45, 0.45, n_lo),
        ])
        signs = rng.choice([-1, 1], size=n_hi)
        hi = np.column_stack([
            signs * rng.uniform(1.55, 2.8, n_hi),
            rng.uniform(-1.2, 1.2, n_hi),
        ])
        pool = np.vstack([lo, hi])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]


# ─────────────────────────────────────────────────────────────────────
# 2. Lotka–Volterra (Predator-Prey)
#    ẋ = αx − βxy,   ẏ = δxy − γy
#    α=1.0, β=0.5, δ=0.5, γ=2.0
# ─────────────────────────────────────────────────────────────────────

class LotkaVolterra(DynamicalSystem):
    def __init__(self, alpha=1.0, beta=0.5, delta=0.5, gamma=2.0):
        self.alpha, self.beta, self.delta, self.gamma = alpha, beta, delta, gamma
        names = ["1", "x", "y", "x²", "xy", "y²", "x³", "x²y", "xy²", "y³"]
        Xi = np.zeros((10, 2))
        Xi[1, 0] = alpha    # ẋ = αx
        Xi[4, 0] = -beta    # ẋ += −βxy
        Xi[4, 1] = delta     # ẏ = δxy
        Xi[2, 1] = -gamma   # ẏ += −γy
        super().__init__(
            name="Lotka-Volterra",
            state_dim=2,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x, y = float(state[0]), float(state[1])
        return np.array([
            self.alpha * x - self.beta * x * y,
            self.delta * x * y - self.gamma * y,
        ])

    def phi_one(self, state):
        x, y = float(state[0]), float(state[1])
        return np.array([
            1.0, x, y, x * x, x * y, y * y,
            x**3, x * x * y, x * y * y, y**3,
        ])

    def default_target(self):
        return (5.0, 3.0)

    def initial_queries(self):
        return [(1.5, 1.0), (2.0, 1.5)]

    def candidate_pool(self, rng, n=64):
        n_lo = int(n * 0.70)
        n_hi = n - n_lo
        lo = np.column_stack([
            rng.uniform(0.5, 3.0, n_lo),
            rng.uniform(0.3, 2.0, n_lo),
        ])
        hi = np.column_stack([
            rng.uniform(3.5, 8.0, n_hi),
            rng.uniform(2.5, 6.0, n_hi),
        ])
        pool = np.vstack([lo, hi])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]

    def default_integration_params(self):
        return {"T": 4.0, "dt": 0.02}


# ─────────────────────────────────────────────────────────────────────
# 3. Lorenz System (chaotic attractor)
#    ẋ = σ(y−x),   ẏ = x(ρ−z)−y,   ż = xy − βz
#    σ=10, ρ=28, β=8/3
# ─────────────────────────────────────────────────────────────────────

class LorenzSystem(DynamicalSystem):
    def __init__(self, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        self.sigma, self.rho, self.beta_ = sigma, rho, beta
        # Library: 1, x, y, z, x², xy, xz, y², yz, z²
        names = ["1", "x", "y", "z", "x²", "xy", "xz", "y²", "yz", "z²"]
        Xi = np.zeros((10, 3))
        # ẋ = σ(y − x) = −σx + σy
        Xi[1, 0] = -sigma
        Xi[2, 0] = sigma
        # ẏ = ρx − y − xz
        Xi[1, 1] = rho
        Xi[2, 1] = -1.0
        Xi[6, 1] = -1.0
        # ż = xy − βz
        Xi[5, 2] = 1.0
        Xi[3, 2] = -beta
        super().__init__(
            name="Lorenz",
            state_dim=3,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x, y, z = float(state[0]), float(state[1]), float(state[2])
        return np.array([
            self.sigma * (y - x),
            x * (self.rho - z) - y,
            x * y - self.beta_ * z,
        ])

    def phi_one(self, state):
        x, y, z = float(state[0]), float(state[1]), float(state[2])
        return np.array([
            1.0, x, y, z,
            x * x, x * y, x * z,
            y * y, y * z, z * z,
        ])

    def default_target(self):
        return (-8.0, 7.0, 27.0)

    def initial_queries(self):
        return [(-2.0, 1.0, 20.0), (1.0, -1.0, 25.0)]

    def candidate_pool(self, rng, n=64):
        n_lo = int(n * 0.65)
        n_hi = n - n_lo
        lo = np.column_stack([
            rng.uniform(-5, 5, n_lo),
            rng.uniform(-5, 5, n_lo),
            rng.uniform(15, 30, n_lo),
        ])
        hi = np.column_stack([
            rng.uniform(-18, 18, n_hi),
            rng.uniform(-20, 20, n_hi),
            rng.uniform(5, 45, n_hi),
        ])
        pool = np.vstack([lo, hi])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]

    def default_integration_params(self):
        return {"T": 1.0, "dt": 0.005}


# ─────────────────────────────────────────────────────────────────────
# 4. Linear Oscillator  (sanity check)
#    ẋ = v,   v̇ = −x
# ─────────────────────────────────────────────────────────────────────

class LinearOscillator(DynamicalSystem):
    def __init__(self):
        names = ["1", "x", "v", "x²", "xv", "v²"]
        Xi = np.zeros((6, 2))
        Xi[2, 0] = 1.0
        Xi[1, 1] = -1.0
        super().__init__(
            name="Linear",
            state_dim=2,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x, v = float(state[0]), float(state[1])
        return np.array([v, -x])

    def phi_one(self, state):
        x, v = float(state[0]), float(state[1])
        return np.array([1.0, x, v, x * x, x * v, v * v])

    def default_target(self):
        return (2.0, 0.0)

    def initial_queries(self):
        return [(0.3, 0.0), (0.0, 0.3)]

    def candidate_pool(self, rng, n=64):
        amp = rng.uniform(0.1, 3.0, n)
        angle = rng.uniform(0, 2 * np.pi, n)
        pool = np.column_stack([amp * np.cos(angle), amp * np.sin(angle)])
        return [tuple(map(float, r)) for r in pool]


# ─────────────────────────────────────────────────────────────────────
# 5. Van der Pol Oscillator
#    ẋ = v,   v̇ = μ(1−x²)v − x       (μ = 1.5)
# ─────────────────────────────────────────────────────────────────────

class VanDerPol(DynamicalSystem):
    def __init__(self, mu=1.5):
        self.mu = mu
        # Library: 1, x, v, x², xv, v², x³, x²v, xv², v³
        names = ["1", "x", "v", "x²", "xv", "v²", "x³", "x²v", "xv²", "v³"]
        Xi = np.zeros((10, 2))
        Xi[2, 0] = 1.0        # ẋ = v
        Xi[1, 1] = -1.0       # v̇ = −x
        Xi[2, 1] = mu         # v̇ += μv
        Xi[7, 1] = -mu        # v̇ += −μx²v
        super().__init__(
            name="Van der Pol",
            state_dim=2,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x, v = float(state[0]), float(state[1])
        return np.array([v, self.mu * (1 - x * x) * v - x])

    def phi_one(self, state):
        x, v = float(state[0]), float(state[1])
        return np.array([
            1.0, x, v, x * x, x * v, v * v,
            x**3, x * x * v, x * v * v, v**3,
        ])

    def default_target(self):
        return (2.5, 0.0)

    def initial_queries(self):
        return [(0.2, 0.0), (-0.15, 0.1)]

    def candidate_pool(self, rng, n=64):
        n_lo = int(n * 0.70)
        n_hi = n - n_lo
        lo = np.column_stack([
            rng.uniform(-0.5, 0.5, n_lo),
            rng.uniform(-0.3, 0.3, n_lo),
        ])
        hi = np.column_stack([
            rng.choice([-1, 1], n_hi) * rng.uniform(1.5, 3.5, n_hi),
            rng.uniform(-2.0, 2.0, n_hi),
        ])
        pool = np.vstack([lo, hi])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]

    def default_integration_params(self):
        return {"T": 6.0, "dt": 0.02}


# ─────────────────────────────────────────────────────────────────────
# 6. Forced Duffing Oscillator as an autonomous system
#    ẋ = v
#    v̇ = −x − δv − βx³ + γc
#    ċ = −ωs,   ṡ = ωc
#
# The state is (x, v, c, s), where c=cos(ωt+φ), s=sin(ωt+φ).
# This is harder than the plain Duffing pilot because SINDy must recover
# both the cubic restoring force and the forcing phase dynamics.
# ─────────────────────────────────────────────────────────────────────

class ForcedDuffingOscillator(DynamicalSystem):
    def __init__(self, delta=0.2, beta=0.5, gamma=0.25, omega=1.2):
        self.delta = delta
        self.beta = beta
        self.gamma = gamma
        self.omega = omega
        names = [
            "1", "x", "v", "c", "s",
            "x²", "xv", "v²", "x³",
            "xc", "xs", "vc", "vs", "c²", "cs", "s²",
        ]
        Xi = np.zeros((16, 4))
        Xi[2, 0] = 1.0          # ẋ = v
        Xi[1, 1] = -1.0         # v̇ += −x
        Xi[2, 1] = -delta       # v̇ += −δv
        Xi[8, 1] = -beta        # v̇ += −βx³
        Xi[3, 1] = gamma        # v̇ += γcos(phase)
        Xi[4, 2] = -omega       # ċ = −ωs
        Xi[3, 3] = omega        # ṡ = ωc
        super().__init__(
            name="Forced Duffing",
            state_dim=4,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x, v, c, s = map(float, state[:4])
        return np.array([
            v,
            -x - self.delta * v - self.beta * x**3 + self.gamma * c,
            -self.omega * s,
            self.omega * c,
        ])

    def phi_one(self, state):
        x, v, c, s = map(float, state[:4])
        return np.array([
            1.0, x, v, c, s,
            x * x, x * v, v * v, x**3,
            x * c, x * s, v * c, v * s, c * c, c * s, s * s,
        ])

    def default_target(self):
        return (2.0, 0.0, 1.0, 0.0)

    def initial_queries(self):
        return [
            (0.12, 0.0, 1.0, 0.0),
            (-0.10, 0.05, 0.0, 1.0),
        ]

    def candidate_pool(self, rng, n=64):
        n_lo = int(n * 0.75)
        n_hi = n - n_lo
        phase_lo = rng.uniform(0, 2 * np.pi, n_lo)
        lo = np.column_stack([
            rng.uniform(-0.55, 0.55, n_lo),
            rng.uniform(-0.35, 0.35, n_lo),
            np.cos(phase_lo),
            np.sin(phase_lo),
        ])
        phase_hi = rng.uniform(0, 2 * np.pi, n_hi)
        hi = np.column_stack([
            rng.choice([-1, 1], n_hi) * rng.uniform(1.6, 2.7, n_hi),
            rng.uniform(-1.1, 1.1, n_hi),
            np.cos(phase_hi),
            np.sin(phase_hi),
        ])
        pool = np.vstack([lo, hi])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]

    def default_integration_params(self):
        return {"T": 2.5, "dt": 0.02}


# ─────────────────────────────────────────────────────────────────────
# 7. Coupled Forced Duffing Oscillators
#    ẋ₁ = v₁
#    v̇₁ = −x₁ − δ₁v₁ − β₁x₁³ + κ(x₂−x₁) + γ₁c
#    ẋ₂ = v₂
#    v̇₂ = −α₂x₂ − δ₂v₂ − β₂x₂³ + κ(x₁−x₂) + γ₂s
#    ċ = −ωs,   ṡ = ωc
#
# This is a substantially harder physical benchmark: two nonlinear
# oscillators are coupled, each has its own cubic restoring force, and the
# forcing phase must also be recovered as part of the autonomous state.
# ─────────────────────────────────────────────────────────────────────

class CoupledForcedDuffing(DynamicalSystem):
    def __init__(
        self,
        delta1=0.15,
        delta2=0.18,
        beta1=0.45,
        beta2=0.35,
        alpha2=1.25,
        kappa=0.22,
        gamma1=0.18,
        gamma2=0.14,
        omega=1.1,
    ):
        self.delta1 = delta1
        self.delta2 = delta2
        self.beta1 = beta1
        self.beta2 = beta2
        self.alpha2 = alpha2
        self.kappa = kappa
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.omega = omega
        names = [
            "1", "x1", "v1", "x2", "v2", "c", "s",
            "x1²", "x1v1", "v1²", "x2²", "x2v2", "v2²",
            "x1x2", "x1v2", "x2v1", "x1³", "x2³",
            "x1²x2", "x1x2²",
        ]
        Xi = np.zeros((20, 6))
        Xi[2, 0] = 1.0                       # ẋ1 = v1
        Xi[1, 1] = -1.0 - kappa              # v̇1 += −x1 − κx1
        Xi[2, 1] = -delta1                   # v̇1 += −δ1v1
        Xi[3, 1] = kappa                     # v̇1 += κx2
        Xi[16, 1] = -beta1                   # v̇1 += −β1x1³
        Xi[5, 1] = gamma1                    # v̇1 += γ1c
        Xi[4, 2] = 1.0                       # ẋ2 = v2
        Xi[1, 3] = kappa                     # v̇2 += κx1
        Xi[3, 3] = -alpha2 - kappa           # v̇2 += −α2x2 − κx2
        Xi[4, 3] = -delta2                   # v̇2 += −δ2v2
        Xi[17, 3] = -beta2                   # v̇2 += −β2x2³
        Xi[6, 3] = gamma2                    # v̇2 += γ2s
        Xi[6, 4] = -omega                    # ċ = −ωs
        Xi[5, 5] = omega                     # ṡ = ωc
        super().__init__(
            name="Coupled Forced Duffing",
            state_dim=6,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        x1, v1, x2, v2, c, s = map(float, state[:6])
        return np.array([
            v1,
            -x1 - self.delta1 * v1 - self.beta1 * x1**3
            + self.kappa * (x2 - x1) + self.gamma1 * c,
            v2,
            -self.alpha2 * x2 - self.delta2 * v2 - self.beta2 * x2**3
            + self.kappa * (x1 - x2) + self.gamma2 * s,
            -self.omega * s,
            self.omega * c,
        ])

    def phi_one(self, state):
        x1, v1, x2, v2, c, s = map(float, state[:6])
        return np.array([
            1.0, x1, v1, x2, v2, c, s,
            x1 * x1, x1 * v1, v1 * v1, x2 * x2, x2 * v2, v2 * v2,
            x1 * x2, x1 * v2, x2 * v1, x1**3, x2**3,
            x1 * x1 * x2, x1 * x2 * x2,
        ])

    def default_target(self):
        return (1.9, 0.0, -1.7, 0.2, 1.0, 0.0)

    def initial_queries(self):
        return [
            (0.10, 0.0, -0.08, 0.04, 1.0, 0.0),
            (-0.12, 0.03, 0.10, -0.02, 0.0, 1.0),
        ]

    def candidate_pool(self, rng, n=64):
        n_lo = int(n * 0.78)
        n_hi = n - n_lo
        phase_lo = rng.uniform(0, 2 * np.pi, n_lo)
        lo = np.column_stack([
            rng.uniform(-0.45, 0.45, n_lo),
            rng.uniform(-0.30, 0.30, n_lo),
            rng.uniform(-0.45, 0.45, n_lo),
            rng.uniform(-0.30, 0.30, n_lo),
            np.cos(phase_lo),
            np.sin(phase_lo),
        ])
        phase_hi = rng.uniform(0, 2 * np.pi, n_hi)
        hi = np.column_stack([
            rng.choice([-1, 1], n_hi) * rng.uniform(1.4, 2.4, n_hi),
            rng.uniform(-1.0, 1.0, n_hi),
            rng.choice([-1, 1], n_hi) * rng.uniform(1.2, 2.2, n_hi),
            rng.uniform(-1.0, 1.0, n_hi),
            np.cos(phase_hi),
            np.sin(phase_hi),
        ])
        pool = np.vstack([lo, hi])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]

    def default_integration_params(self):
        return {"T": 2.4, "dt": 0.02}


# ─────────────────────────────────────────────────────────────────────
# 8. Projectile Motion with Quadratic Drag
#    ṗx = vx
#    ṗy = vy
#    v̇x = −k ||v|| vx
#    v̇y = −g − k ||v|| vy
#
# This benchmark is designed to separate question-selection strategies.
# Low-speed launches look nearly ballistic, so random low-energy queries
# struggle to identify drag. High-speed launches expose quadratic drag.
# TVQ+ is target-oriented: the default target is a fast long-range shot.
# ─────────────────────────────────────────────────────────────────────

class QuadraticDragProjectile(DynamicalSystem):
    def __init__(self, gravity=9.81, drag=0.12):
        self.gravity = gravity
        self.drag = drag
        names = [
            "1", "px", "py", "vx", "vy", "|v|",
            "|v|vx", "|v|vy", "vx²", "vxvy", "vy²",
            "pxvx", "pyvy",
        ]
        Xi = np.zeros((13, 4))
        Xi[3, 0] = 1.0          # ṗx = vx
        Xi[4, 1] = 1.0          # ṗy = vy
        Xi[6, 2] = -drag        # v̇x = −k|v|vx
        Xi[0, 3] = -gravity     # v̇y = −g
        Xi[7, 3] = -drag        # v̇y += −k|v|vy
        super().__init__(
            name="Quadratic Drag Projectile",
            state_dim=4,
            feature_names=names,
            true_Xi=Xi,
        )

    def rhs(self, state, t=0.0):
        _px, _py, vx, vy = map(float, state[:4])
        speed = float(np.hypot(vx, vy))
        return np.array([
            vx,
            vy,
            -self.drag * speed * vx,
            -self.gravity - self.drag * speed * vy,
        ])

    def phi_one(self, state):
        px, py, vx, vy = map(float, state[:4])
        speed = float(np.hypot(vx, vy))
        return np.array([
            1.0, px, py, vx, vy, speed,
            speed * vx, speed * vy,
            vx * vx, vx * vy, vy * vy,
            px * vx, py * vy,
        ])

    def default_target(self):
        return (0.0, 0.0, 32.0, 22.0)

    def initial_queries(self):
        return [
            (0.0, 0.0, 1.5, 1.0),
            (0.0, 0.0, 2.0, 0.8),
        ]

    def candidate_pool(self, rng, n=64):
        n_low = int(n * 0.80)
        n_mid = int(n * 0.10)
        n_high = int(n * 0.07)
        n_extreme = n - n_low - n_mid - n_high

        low_speed = rng.uniform(1.0, 4.0, n_low)
        low_angle = rng.uniform(np.deg2rad(15), np.deg2rad(70), n_low)
        low = np.column_stack([
            np.zeros(n_low),
            np.zeros(n_low),
            low_speed * np.cos(low_angle),
            low_speed * np.sin(low_angle),
        ])

        mid_speed = rng.uniform(6.0, 14.0, n_mid)
        mid_angle = rng.uniform(np.deg2rad(20), np.deg2rad(65), n_mid)
        mid = np.column_stack([
            np.zeros(n_mid),
            np.zeros(n_mid),
            mid_speed * np.cos(mid_angle),
            mid_speed * np.sin(mid_angle),
        ])

        high_speed = rng.uniform(24.0, 42.0, n_high)
        high_angle = rng.uniform(np.deg2rad(25), np.deg2rad(55), n_high)
        high = np.column_stack([
            np.zeros(n_high),
            np.zeros(n_high),
            high_speed * np.cos(high_angle),
            high_speed * np.sin(high_angle),
        ])

        extreme_speed = rng.uniform(55.0, 85.0, n_extreme)
        extreme_angle = rng.uniform(np.deg2rad(8), np.deg2rad(78), n_extreme)
        extreme = np.column_stack([
            np.zeros(n_extreme),
            np.zeros(n_extreme),
            extreme_speed * np.cos(extreme_angle),
            extreme_speed * np.sin(extreme_angle),
        ])

        pool = np.vstack([low, mid, high, extreme])
        rng.shuffle(pool, axis=0)
        return [tuple(map(float, r)) for r in pool]

    def default_integration_params(self):
        return {"T": 1.6, "dt": 0.02}


# ─────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────

SYSTEMS = {
    "duffing": DuffingOscillator,
    "lotka": LotkaVolterra,
    "lorenz": LorenzSystem,
    "linear": LinearOscillator,
    "vanderpol": VanDerPol,
    "forcedduffing": ForcedDuffingOscillator,
    "coupledduffing": CoupledForcedDuffing,
    "dragprojectile": QuadraticDragProjectile,
    "quadraticdrag": QuadraticDragProjectile,
}


def get_system(name: str) -> DynamicalSystem:
    """Factory: return an instantiated system by short name."""
    key = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    for k, cls in SYSTEMS.items():
        if key.startswith(k[:4]):
            return cls()
    raise ValueError(f"Unknown system '{name}'. Available: {list(SYSTEMS)}")
