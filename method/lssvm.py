from __future__ import annotations

import warnings

import numpy as np

from .scaling import StandardScaler


class LSSVMRegressor:
    """RBF least-squares support vector machine for regression.

    This implementation uses the standard equality-constrained formulation:

        [0   1^T] [b]   [0]
        [1 K+1/g] [a] = [y]

    Feature and target scalers are fitted only on the data passed to ``fit``.
    Callers are responsible for fitting those scalers on a training partition
    before passing validation or test data.
    """

    def __init__(
        self,
        gamma: float = 10.0,
        sigma: float = 5.0,
        *,
        feature_scaler: StandardScaler | None = None,
        target_scaler: StandardScaler | None = None,
        jitter: float = 1e-8,
    ) -> None:
        if gamma <= 0 or sigma <= 0:
            raise ValueError("gamma and sigma must be positive")
        self.gamma = float(gamma)
        self.sigma = float(sigma)
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.jitter = float(jitter)
        self.x_train_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.b_: float | None = None
        self.fit_condition_number_: float | None = None

    def _prepare_features(self, x: np.ndarray, *, fit: bool) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("X must be a 2-D array")
        if self.feature_scaler is not None:
            if fit:
                if self.feature_scaler.mean_ is None:
                    self.feature_scaler.fit(x)
                return self.feature_scaler.transform(x)
            return self.feature_scaler.transform(x)
        return x

    def _prepare_target(self, y: np.ndarray, *, fit: bool) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if self.target_scaler is not None:
            if fit:
                if self.target_scaler.mean_ is None:
                    self.target_scaler.fit(y)
                return self.target_scaler.transform(y).reshape(-1)
            return self.target_scaler.transform(y).reshape(-1)
        return y.reshape(-1)

    @staticmethod
    def _rbf(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
        a_sq = np.sum(a * a, axis=1, keepdims=True)
        b_sq = np.sum(b * b, axis=1, keepdims=True).T
        dist_sq = a_sq + b_sq - 2.0 * a @ b.T
        dist_sq = np.maximum(dist_sq, 0.0)
        return np.exp(-dist_sq / (2.0 * sigma * sigma))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LSSVMRegressor":
        x_prepared = self._prepare_features(x, fit=True)
        y_prepared = self._prepare_target(y, fit=True)
        n = x_prepared.shape[0]
        if n != y_prepared.size:
            raise ValueError("X and y have different numbers of rows")
        if n < 2:
            raise ValueError("At least two training samples are required")

        kernel = self._rbf(x_prepared, x_prepared, self.sigma)
        system = np.empty((n + 1, n + 1), dtype=float)
        system[0, 0] = 0.0
        system[0, 1:] = 1.0
        system[1:, 0] = 1.0
        system[1:, 1:] = kernel + np.eye(n) * (1.0 / self.gamma + self.jitter)
        rhs = np.concatenate(([0.0], y_prepared))

        try:
            solution = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError as exc:
            warnings.warn(
                f"LSSVM linear solve failed ({exc}); using a least-squares fallback.",
                RuntimeWarning,
            )
            solution = np.linalg.lstsq(system, rhs, rcond=None)[0]

        self.b_ = float(solution[0])
        self.alpha_ = solution[1:]
        self.x_train_ = x_prepared
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.x_train_ is None or self.alpha_ is None or self.b_ is None:
            raise RuntimeError("Model is not fitted")
        x_prepared = self._prepare_features(x, fit=False)
        kernel = self._rbf(x_prepared, self.x_train_, self.sigma)
        prediction = kernel @ self.alpha_ + self.b_
        if self.target_scaler is not None:
            return self.target_scaler.inverse_transform(
                prediction.reshape(-1, 1)
            ).reshape(-1)
        return prediction
