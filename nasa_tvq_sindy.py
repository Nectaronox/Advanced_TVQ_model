"""
NASA C-MAPSS TVQ + SINDy experiment.

This is the physics-facing counterpart to the MNIST active-learning toy.

Question q:
    A candidate engine/cycle window from C-MAPSS.

Verifier V(q):
    An offline oracle that reveals the verified sensor trajectory, numerical
    derivative, and RUL target for that specific window. The learner cannot add
    a window to the training set without calling this verifier.

Model:
    1. Normalize sensors and project them to a low-dimensional health state z.
    2. Fit sparse SINDy dynamics dz/dt = Theta(z) Xi on verified windows.
    3. Fit a small ridge RUL head on verified window summaries plus SINDy
       dynamics/residual features.
    4. Use TVQ-SINDy to choose which unverified window to ask for next.
"""
from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from sindy_engine import block_fisher, fit_ensemble_sindy, logdet_psd, mdl_complexity, stlsq


SETTING_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
CMAPSS_COLS = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]


@dataclass
class CMapssPreprocessor:
    sensor_cols: list[str]
    sensor_mean: list[float]
    sensor_std: list[float]
    pca_mean: list[float]
    components: list[list[float]]
    latent_dim: int

    def transform_values(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=float)
        mean = np.asarray(self.sensor_mean, dtype=float)
        std = np.asarray(self.sensor_std, dtype=float)
        pca_mean = np.asarray(self.pca_mean, dtype=float)
        components = np.asarray(self.components, dtype=float)
        x_norm = (x - mean) / std
        return (x_norm - pca_mean) @ components.T

    def transform_df(self, df: pd.DataFrame) -> np.ndarray:
        return self.transform_values(df[self.sensor_cols].to_numpy(dtype=float))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CMapssPreprocessor":
        return cls(
            sensor_cols=list(data["sensor_cols"]),
            sensor_mean=list(data["sensor_mean"]),
            sensor_std=list(data["sensor_std"]),
            pca_mean=list(data["pca_mean"]),
            components=[list(row) for row in data["components"]],
            latent_dim=int(data["latent_dim"]),
        )


@dataclass
class WindowRecord:
    qid: str
    split: str
    unit: int
    start_cycle: int
    end_cycle: int
    z: np.ndarray
    zdot: np.ndarray
    rul: float
    raw_rul: float


@dataclass
class VerifiedWindow:
    qid: str
    accepted: bool
    reason: str
    record: WindowRecord | None


@dataclass
class RULRegressor:
    weights: list[float]
    feature_mean: list[float]
    feature_std: list[float]
    ridge: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        mean = np.asarray(self.feature_mean, dtype=float)
        std = np.asarray(self.feature_std, dtype=float)
        w = np.asarray(self.weights, dtype=float)
        x_norm = (x - mean) / std
        x_aug = np.column_stack([x_norm, np.ones(x_norm.shape[0])])
        return x_aug @ w

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RULRegressor":
        return cls(
            weights=list(data["weights"]),
            feature_mean=list(data["feature_mean"]),
            feature_std=list(data["feature_std"]),
            ridge=float(data["ridge"]),
        )


class CMAPSSVerifier:
    """Offline verifier/oracle for C-MAPSS windows."""

    def __init__(self, records: Sequence[WindowRecord]):
        self._records = {record.qid: record for record in records}
        self.queried: set[str] = set()
        self.log: list[dict[str, Any]] = []

    def preview(self, qid: str) -> WindowRecord:
        """Unlabeled pool preview: sensor-derived z is visible, RUL is not used."""
        return self._records[qid]

    def query(self, qid: str) -> VerifiedWindow:
        if qid in self.queried:
            result = VerifiedWindow(qid=qid, accepted=False, reason="duplicate query", record=None)
        elif qid not in self._records:
            result = VerifiedWindow(qid=qid, accepted=False, reason="unknown query id", record=None)
        else:
            record = self._records[qid]
            finite = np.all(np.isfinite(record.z)) and np.all(np.isfinite(record.zdot))
            if not finite or len(record.z) < 3:
                result = VerifiedWindow(qid=qid, accepted=False, reason="invalid window", record=None)
            else:
                self.queried.add(qid)
                result = VerifiedWindow(qid=qid, accepted=True, reason="accepted", record=record)
        self.log.append(
            {
                "qid": qid,
                "accepted": result.accepted,
                "reason": result.reason,
                "unit": result.record.unit if result.record else np.nan,
                "end_cycle": result.record.end_cycle if result.record else np.nan,
                "rul": result.record.rul if result.record else np.nan,
            }
        )
        return result


def find_cmapss_zip(data_root: str | Path) -> Path:
    root = Path(data_root)
    if root.is_file() and root.suffix.lower() == ".zip":
        return root
    matches = list(root.rglob("CMAPSSData.zip"))
    if not matches:
        raise FileNotFoundError(f"Could not find CMAPSSData.zip under {root}")
    return matches[0]


def read_cmapss(zip_path: str | Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    subset = subset.upper()
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(f"train_{subset}.txt") as f:
            train = pd.read_csv(f, sep=r"\s+", header=None, names=CMAPSS_COLS)
        with zf.open(f"test_{subset}.txt") as f:
            test = pd.read_csv(f, sep=r"\s+", header=None, names=CMAPSS_COLS)
        with zf.open(f"RUL_{subset}.txt") as f:
            rul = pd.read_csv(f, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=float)
    return train, test, rul


def add_rul_columns(
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_final_rul: np.ndarray,
    max_rul: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()
    train_max = train.groupby("unit")["cycle"].transform("max")
    train["raw_rul"] = train_max - train["cycle"]
    train["rul"] = np.minimum(train["raw_rul"], max_rul)

    test_max_by_unit = test.groupby("unit")["cycle"].max().to_dict()
    final_by_unit = {
        int(unit): float(test_final_rul[int(unit) - 1])
        for unit in sorted(test["unit"].unique())
    }
    raw_rul = []
    for unit, cycle in zip(test["unit"], test["cycle"]):
        raw_rul.append(final_by_unit[int(unit)] + (test_max_by_unit[int(unit)] - int(cycle)))
    test["raw_rul"] = raw_rul
    test["rul"] = np.minimum(test["raw_rul"], max_rul)
    return train, test


def fit_preprocessor(
    train: pd.DataFrame,
    latent_dim: int,
    min_sensor_std: float = 1e-8,
) -> CMapssPreprocessor:
    sensor_std_raw = train[SENSOR_COLS].std(axis=0).to_numpy(dtype=float)
    sensor_cols = [col for col, std in zip(SENSOR_COLS, sensor_std_raw) if std > min_sensor_std]
    if len(sensor_cols) < latent_dim:
        sensor_cols = list(SENSOR_COLS)
    values = train[sensor_cols].to_numpy(dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    norm = (values - mean) / std
    pca_mean = norm.mean(axis=0)
    centered = norm - pca_mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    d = min(int(latent_dim), vt.shape[0])
    components = vt[:d]
    return CMapssPreprocessor(
        sensor_cols=sensor_cols,
        sensor_mean=mean.tolist(),
        sensor_std=std.tolist(),
        pca_mean=pca_mean.tolist(),
        components=components.tolist(),
        latent_dim=d,
    )


def numerical_derivative_window(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if len(z) < 2:
        return np.zeros_like(z)
    if len(z) == 2:
        dz = np.vstack([z[1] - z[0], z[1] - z[0]])
        return dz
    dz = np.zeros_like(z)
    dz[1:-1] = (z[2:] - z[:-2]) / 2.0
    dz[0] = -1.5 * z[0] + 2.0 * z[1] - 0.5 * z[2]
    dz[-1] = 1.5 * z[-1] - 2.0 * z[-2] + 0.5 * z[-3]
    return dz


def build_windows(
    df: pd.DataFrame,
    preprocessor: CMapssPreprocessor,
    split: str,
    window_size: int,
    stride: int,
    last_only: bool = False,
    max_windows: int = 0,
    seed: int = 0,
) -> list[WindowRecord]:
    records: list[WindowRecord] = []
    for unit, group in df.groupby("unit"):
        group = group.sort_values("cycle").reset_index(drop=True)
        z_all = preprocessor.transform_df(group)
        n = len(group)
        if n < 3:
            continue
        if last_only:
            ends = [n - 1]
        else:
            start_end = min(max(window_size - 1, 2), n - 1)
            ends = list(range(start_end, n, max(stride, 1)))
            if ends and ends[-1] != n - 1:
                ends.append(n - 1)
        for end_idx in ends:
            start_idx = max(0, end_idx - window_size + 1)
            window_group = group.iloc[start_idx : end_idx + 1]
            z = z_all[start_idx : end_idx + 1]
            zdot = numerical_derivative_window(z)
            end_cycle = int(window_group["cycle"].iloc[-1])
            start_cycle = int(window_group["cycle"].iloc[0])
            qid = f"{split}_u{int(unit):04d}_c{end_cycle:04d}"
            records.append(
                WindowRecord(
                    qid=qid,
                    split=split,
                    unit=int(unit),
                    start_cycle=start_cycle,
                    end_cycle=end_cycle,
                    z=z,
                    zdot=zdot,
                    rul=float(window_group["rul"].iloc[-1]),
                    raw_rul=float(window_group["raw_rul"].iloc[-1]),
                )
            )
    if max_windows and max_windows > 0 and len(records) > max_windows:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(records), size=max_windows, replace=False)
        records = [records[int(i)] for i in keep]
    return records


def poly_library(z: np.ndarray, degree: int = 2) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    cols = [np.ones(len(z))]
    cols.extend([z[:, i] for i in range(z.shape[1])])
    if degree >= 2:
        for i in range(z.shape[1]):
            cols.append(z[:, i] ** 2)
        for i in range(z.shape[1]):
            for j in range(i + 1, z.shape[1]):
                cols.append(z[:, i] * z[:, j])
    return np.column_stack(cols)


def poly_feature_names(latent_dim: int, degree: int = 2) -> list[str]:
    names = ["1"]
    names.extend([f"z{i + 1}" for i in range(latent_dim)])
    if degree >= 2:
        names.extend([f"z{i + 1}^2" for i in range(latent_dim)])
        for i in range(latent_dim):
            for j in range(i + 1, latent_dim):
                names.append(f"z{i + 1}*z{j + 1}")
    return names


def stack_verified(records: Sequence[WindowRecord]) -> tuple[np.ndarray, np.ndarray]:
    if not records:
        raise ValueError("No verified records available")
    return np.vstack([r.z for r in records]), np.vstack([r.zdot for r in records])


def fit_sindy_from_records(
    records: Sequence[WindowRecord],
    threshold: float,
    ridge: float,
    degree: int,
) -> np.ndarray:
    z, zdot = stack_verified(records)
    theta = poly_library(z, degree=degree)
    return stlsq(theta, zdot, threshold=threshold, ridge=ridge)


def fit_sindy_or_zero(
    records: Sequence[WindowRecord],
    latent_dim: int,
    threshold: float,
    ridge: float,
    degree: int,
) -> np.ndarray:
    n_features = len(poly_feature_names(latent_dim, degree=degree))
    if len(records) < 2:
        return np.zeros((n_features, latent_dim), dtype=float)
    try:
        return fit_sindy_from_records(records, threshold=threshold, ridge=ridge, degree=degree)
    except (ValueError, np.linalg.LinAlgError):
        return np.zeros((n_features, latent_dim), dtype=float)


def window_features(record: WindowRecord, xi: np.ndarray, degree: int) -> np.ndarray:
    z = record.z
    theta = poly_library(z, degree=degree)
    pred = theta @ xi
    residual = record.zdot - pred
    slope = (z[-1] - z[0]) / max(len(z) - 1, 1)
    return np.concatenate(
        [
            z[-1],
            z.mean(axis=0),
            z.std(axis=0),
            slope,
            pred[-1],
            np.sqrt(np.mean(residual**2, axis=0)),
            np.array([float(mdl_complexity(xi))]),
        ]
    )


def fit_rul_regressor(
    records: Sequence[WindowRecord],
    xi: np.ndarray,
    degree: int,
    ridge: float,
) -> RULRegressor:
    x = np.vstack([window_features(record, xi, degree=degree) for record in records])
    y = np.asarray([record.rul for record in records], dtype=float)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    x_norm = (x - mean) / std
    x_aug = np.column_stack([x_norm, np.ones(x_norm.shape[0])])
    reg = float(ridge) * np.eye(x_aug.shape[1])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    return RULRegressor(
        weights=weights.tolist(),
        feature_mean=mean.tolist(),
        feature_std=std.tolist(),
        ridge=float(ridge),
    )


def predict_rul(records: Sequence[WindowRecord], xi: np.ndarray, regressor: RULRegressor, degree: int) -> np.ndarray:
    x = np.vstack([window_features(record, xi, degree=degree) for record in records])
    return regressor.predict(x)


def feature_matrix(records: Sequence[WindowRecord], xi: np.ndarray, degree: int) -> np.ndarray:
    return np.vstack([window_features(record, xi, degree=degree) for record in records])


def fit_rul_weights_from_matrix(x: np.ndarray, y: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    x_norm = (x - mean) / std
    x_aug = np.column_stack([x_norm, np.ones(x_norm.shape[0])])
    reg = float(ridge) * np.eye(x_aug.shape[1])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    return weights, mean, std


def rul_bootstrap_uncertainty(
    verified: Sequence[WindowRecord],
    candidate_features: np.ndarray,
    xi: np.ndarray,
    degree: int,
    ridge: float,
    rng: np.random.Generator,
    n_boot: int = 24,
) -> np.ndarray:
    if len(verified) < 8:
        return np.zeros(candidate_features.shape[0], dtype=float)
    x_verified = feature_matrix(verified, xi, degree=degree)
    y_verified = np.asarray([record.rul for record in verified], dtype=float)
    preds = []
    n = len(verified)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        try:
            weights, mean, std = fit_rul_weights_from_matrix(
                x_verified[idx],
                y_verified[idx],
                ridge=ridge,
            )
        except np.linalg.LinAlgError:
            continue
        x_norm = (candidate_features - mean) / std
        x_aug = np.column_stack([x_norm, np.ones(x_norm.shape[0])])
        preds.append(x_aug @ weights)
    if len(preds) < 2:
        return np.zeros(candidate_features.shape[0], dtype=float)
    return np.std(np.vstack(preds), axis=0)


def nasa_score(pred: np.ndarray, true: np.ndarray) -> float:
    errors = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    terms = np.where(errors < 0, np.exp(-errors / 13.0) - 1.0, np.exp(errors / 10.0) - 1.0)
    return float(np.sum(terms))


def evaluate_model(
    records: Sequence[WindowRecord],
    xi: np.ndarray,
    regressor: RULRegressor,
    degree: int,
    max_rul: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    true = np.asarray([record.rul for record in records], dtype=float)
    pred = np.clip(predict_rul(records, xi, regressor, degree=degree), 0.0, max_rul)
    err = pred - true
    metrics = {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "nasa_score": nasa_score(pred, true),
        "mean_pred": float(np.mean(pred)),
        "mean_true": float(np.mean(true)),
    }
    rows = [
        {
            "qid": record.qid,
            "unit": record.unit,
            "end_cycle": record.end_cycle,
            "true_rul": float(t),
            "pred_rul": float(p),
            "error": float(e),
        }
        for record, t, p, e in zip(records, true, pred, err)
    ]
    return metrics, pd.DataFrame(rows)


def robust_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    filled = x.copy()
    filled[~finite] = np.min(filled[finite])
    lo, hi = np.percentile(filled[finite], [5, 95])
    if hi - lo < 1e-12:
        return np.zeros_like(filled)
    return np.clip((filled - lo) / (hi - lo), 0.0, 1.0)


def fisher_epig(f_current: np.ndarray, u_query: np.ndarray, u_target: np.ndarray) -> float:
    return max(
        0.0,
        0.5
        * (
            logdet_psd(f_current + u_target)
            + logdet_psd(f_current + u_query)
            - logdet_psd(f_current)
            - logdet_psd(f_current + u_query + u_target)
        ),
    )


def score_candidates_tvq_sindy(
    verified: Sequence[WindowRecord],
    candidates: Sequence[WindowRecord],
    target_records: Sequence[WindowRecord],
    xi: np.ndarray,
    regressor: RULRegressor | None,
    threshold: float,
    ridge: float,
    rul_ridge: float,
    degree: int,
    sigma: float,
    rng: np.random.Generator,
    n_ensemble: int = 12,
) -> pd.DataFrame:
    latent_dim = candidates[0].z.shape[1]
    n_features = len(poly_feature_names(latent_dim, degree=degree))
    z_verified, zdot_verified = stack_verified(verified)
    theta_verified = poly_library(z_verified, degree=degree)
    f_current = block_fisher(theta_verified, latent_dim, sigma=sigma)
    f_current += 1e-2 * np.eye(n_features * latent_dim)

    target_z = np.vstack([record.z for record in target_records])
    if len(target_z) > 5000:
        idx = rng.choice(len(target_z), size=5000, replace=False)
        target_z = target_z[idx]
    u_target = block_fisher(poly_library(target_z, degree=degree), latent_dim, sigma=sigma)

    ensemble = None
    if len(verified) >= 5:
        try:
            ensemble = fit_ensemble_sindy(
                theta_verified,
                zdot_verified,
                n_models=n_ensemble,
                threshold=threshold,
                ridge=ridge,
                rng=rng,
            )
        except (ValueError, np.linalg.LinAlgError):
            ensemble = None

    verified_end = np.vstack([record.z[-1] for record in verified])
    verified_mean = verified_end.mean(axis=0)
    verified_std = verified_end.std(axis=0) + 1e-6
    verified_features = feature_matrix(verified, xi, degree=degree)
    candidate_features = feature_matrix(candidates, xi, degree=degree)
    target_features = feature_matrix(target_records, xi, degree=degree)
    feature_mean = verified_features.mean(axis=0)
    feature_std = verified_features.std(axis=0)
    feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)
    verified_features_n = (verified_features - feature_mean) / feature_std
    candidate_features_n = (candidate_features - feature_mean) / feature_std
    target_features_n = (target_features - feature_mean) / feature_std
    verified_unit_counts: dict[int, int] = {}
    for record in verified:
        verified_unit_counts[record.unit] = verified_unit_counts.get(record.unit, 0) + 1
    rul_uncertainty = rul_bootstrap_uncertainty(
        verified=verified,
        candidate_features=candidate_features,
        xi=xi,
        degree=degree,
        ridge=rul_ridge,
        rng=rng,
    )
    if regressor is not None:
        rul_pred = regressor.predict(candidate_features)
    else:
        rul_pred = np.zeros(len(candidates), dtype=float)

    rows: list[dict[str, Any]] = []
    for k, record in enumerate(candidates):
        theta_q = poly_library(record.z, degree=degree)
        u_query = block_fisher(theta_q, latent_dim, sigma=sigma)
        epig = fisher_epig(f_current, u_query, u_target)
        fisher_gain = max(0.0, 0.5 * (logdet_psd(f_current + u_query) - logdet_psd(f_current)))
        if ensemble is not None:
            preds = np.stack([theta_q @ model for model in ensemble.Xi_models], axis=0)
            disagreement = float(np.mean(np.var(preds, axis=0)))
        else:
            # Before enough verified windows exist for an ensemble, use the
            # current model's predicted dynamics magnitude as an uncertainty
            # proxy. Do not use candidate zdot here; zdot is verifier-returned
            # information and should not drive pre-query selection.
            pred = theta_q @ xi
            disagreement = float(np.mean(np.var(pred, axis=0)))
        distances = np.linalg.norm(verified_end - record.z[-1], axis=1)
        diversity = float(np.min(distances))
        feature_diversity = float(np.min(np.linalg.norm(verified_features_n - candidate_features_n[k], axis=1)))
        target_distance = float(np.min(np.linalg.norm(target_features_n - candidate_features_n[k], axis=1)))
        ood = float(np.mean(np.abs((record.z[-1] - verified_mean) / verified_std)))
        cost = float(len(record.z))
        rows.append(
            {
                "qid": record.qid,
                "unit": record.unit,
                "end_cycle": record.end_cycle,
                "epig": epig,
                "fisher": fisher_gain,
                "disagreement": disagreement,
                "diversity": diversity,
                "feature_diversity": feature_diversity,
                "target_distance": target_distance,
                "rul_uncertainty": float(rul_uncertainty[k]),
                "rul_pred": float(rul_pred[k]),
                "unit_novelty": float(1.0 / math.sqrt(verified_unit_counts.get(record.unit, 0) + 1.0)),
                "risk": ood,
                "cost": cost,
            }
        )

    df = pd.DataFrame(rows)
    epig_n = robust_norm(df["epig"].to_numpy())
    fisher_n = robust_norm(df["fisher"].to_numpy())
    disagreement_n = robust_norm(df["disagreement"].to_numpy())
    diversity_n = robust_norm(df["diversity"].to_numpy())
    feature_diversity_n = robust_norm(df["feature_diversity"].to_numpy())
    target_coverage_n = 1.0 - robust_norm(df["target_distance"].to_numpy())
    rul_uncertainty_n = robust_norm(df["rul_uncertainty"].to_numpy())
    unit_novelty_n = robust_norm(df["unit_novelty"].to_numpy())
    risk_n = robust_norm(df["risk"].to_numpy())
    cost_n = robust_norm(df["cost"].to_numpy())
    df["tvq_sindy"] = (
        0.34 * epig_n
        + 0.24 * fisher_n
        + 0.22 * disagreement_n
        + 0.14 * diversity_n
        - 0.04 * risk_n
        - 0.02 * cost_n
    )
    df["tvq_sindy_rul"] = (
        0.26 * rul_uncertainty_n
        + 0.24 * target_coverage_n
        + 0.16 * feature_diversity_n
        + 0.14 * epig_n
        + 0.10 * fisher_n
        + 0.06 * disagreement_n
        - 0.18 * risk_n
        - 0.02 * cost_n
    )
    df["target_coverage"] = target_coverage_n
    df["rul_uncertainty_n"] = rul_uncertainty_n
    df["feature_diversity_n"] = feature_diversity_n
    df["unit_novelty_n"] = unit_novelty_n
    return df


def select_query_batch(
    policy: str,
    verified: Sequence[WindowRecord],
    candidates: Sequence[WindowRecord],
    target_records: Sequence[WindowRecord],
    xi: np.ndarray,
    regressor: RULRegressor | None,
    query_size: int,
    threshold: float,
    ridge: float,
    rul_ridge: float,
    degree: int,
    sigma: float,
    rng: np.random.Generator,
    score_pool_size: int,
) -> tuple[list[str], pd.DataFrame]:
    if not candidates:
        return [], pd.DataFrame()
    pool = list(candidates)
    if score_pool_size > 0 and len(pool) > score_pool_size:
        idx = rng.choice(len(pool), size=score_pool_size, replace=False)
        pool = [pool[int(i)] for i in idx]
    query_size = min(query_size, len(pool))
    if policy == "random":
        idx = rng.choice(len(pool), size=query_size, replace=False)
        rows = [
            {
                "qid": pool[int(i)].qid,
                "unit": pool[int(i)].unit,
                "end_cycle": pool[int(i)].end_cycle,
                "selected_rank": rank + 1,
                "policy": policy,
            }
            for rank, i in enumerate(idx)
        ]
        return [row["qid"] for row in rows], pd.DataFrame(rows)

    scores = score_candidates_tvq_sindy(
        verified=verified,
        candidates=pool,
        target_records=target_records,
        xi=xi,
        regressor=regressor,
        threshold=threshold,
        ridge=ridge,
        rul_ridge=rul_ridge,
        degree=degree,
        sigma=sigma,
        rng=rng,
    )
    if policy == "fisher":
        key = "fisher"
    elif policy == "disagreement":
        key = "disagreement"
    elif policy == "tvq_sindy":
        key = "tvq_sindy"
    elif policy == "tvq_sindy_rul":
        key = "tvq_sindy_rul"
    else:
        raise ValueError("policy must be random, fisher, disagreement, tvq_sindy, or tvq_sindy_rul")
    ranked = scores.sort_values(key, ascending=False)
    selected = ranked.head(query_size).copy()
    selected["selected_rank"] = np.arange(1, len(selected) + 1)
    selected["policy"] = policy
    return selected["qid"].astype(str).tolist(), selected


def write_sindy_equations(path: str | Path, xi: np.ndarray, latent_dim: int, degree: int, tol: float) -> None:
    names = poly_feature_names(latent_dim, degree=degree)
    lines = []
    for out in range(xi.shape[1]):
        terms = []
        for name, coef in zip(names, xi[:, out]):
            if abs(coef) >= tol:
                terms.append(f"{coef:+.5f}*{name}")
        rhs = " ".join(terms).replace("+", "+ ").replace("-", "- ")
        lines.append(f"dz{out + 1}/dt = {rhs if rhs else '0'}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_checkpoint(
    path: str | Path,
    preprocessor: CMapssPreprocessor,
    xi: np.ndarray,
    regressor: RULRegressor,
    config: dict[str, Any],
) -> None:
    payload = {
        "preprocessor": preprocessor.to_dict(),
        "xi": xi.tolist(),
        "regressor": regressor.to_dict(),
        "config": config,
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path) -> tuple[CMapssPreprocessor, np.ndarray, RULRegressor, dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    preprocessor = CMapssPreprocessor.from_dict(payload["preprocessor"])
    xi = np.asarray(payload["xi"], dtype=float)
    regressor = RULRegressor.from_dict(payload["regressor"])
    return preprocessor, xi, regressor, dict(payload["config"])
