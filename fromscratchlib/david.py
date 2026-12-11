import numpy as np

from . import base as _base
from . import mihnea as _mihnea


class Ridge(_mihnea.LinearRegression):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha < 0:
            raise ValueError("alpha cannot be negative")
        if self.alpha == 0:
            return super().fit(X, y)
        Xc, yc, X_mean, y_mean = _mihnea._center_regression(X, y)
        penalty = self.alpha * np.eye(Xc.shape[1])
        self.coef_ = _base.solve(Xc.T @ Xc + penalty, Xc.T @ yc)
        self.intercept_ = y_mean - X_mean @ self.coef_
        return self


class Lasso(_mihnea.LinearRegression):
    def __init__(self, alpha=1.0, max_iter=1000):
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        if self.alpha < 0:
            raise ValueError("alpha cannot be negative")
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if self.alpha == 0:
            return super().fit(X, y)

        Xc, yc, X_mean, y_mean = _mihnea._center_regression(X, y)
        self.coef_ = np.zeros(Xc.shape[1])
        norms_sq = np.sum(Xc ** 2, axis=0)
        threshold = len(Xc) * self.alpha
        # The residual tracks yc - Xc @ coef_ after each coordinate update.
        residual = yc
        for _ in range(self.max_iter):
            max_change = 0.0
            for index, x in enumerate(Xc.T):
                norm_sq = norms_sq[index]
                if norm_sq == 0:
                    continue
                old = self.coef_[index]
                rho = x @ residual + norm_sq * old
                new = np.sign(rho) * max(0.0, abs(rho) - threshold) / norm_sq
                change = new - old
                if change != 0:
                    self.coef_[index] = new
                    residual -= x * change
                    max_change = max(max_change, abs(change))
            if max_change < 1e-6:
                break
        self.intercept_ = y_mean - X_mean @ self.coef_
        return self


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    def __init__(self, max_iter=1000):
        self.max_iter = max_iter

    def fit(self, X, y):
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        X = np.asarray(X, dtype=float)
        self.classes_, encoded = _mihnea._binary_targets(y)
        self.coef_ = np.zeros(X.shape[1])
        self.intercept_ = 0.0
        step = 4 / (1 + np.sum(X ** 2) / len(X))
        for _ in range(self.max_iter):
            error = _sigmoid(X @ self.coef_ + self.intercept_) - encoded
            self.coef_ -= step * (X.T @ error) / len(X)
            self.intercept_ -= step * error.mean()
        return self

    def predict(self, X):
        scores = np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
        return self.classes_[(scores > 0).astype(int)]

    def predict_proba(self, X):
        p = _sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)
        return np.column_stack((1 - p, p))
