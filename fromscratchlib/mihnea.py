from collections import Counter

import numpy as np

from . import base as _base


# Estimators


class KMeans:
    def __init__(self, n_clusters=2, max_iter=100):
        self.n_clusters = n_clusters
        self.max_iter = max_iter

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.n_clusters <= len(X):
            raise ValueError("n_clusters must be between 1 and the number of samples")
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")

        indices = np.random.default_rng(0).choice(len(X), self.n_clusters, replace=False)
        self.cluster_centers_ = X[indices]
        previous = None
        for _ in range(self.max_iter):
            labels = self.predict(X)
            if np.array_equal(labels, previous):
                break
            for index in range(self.n_clusters):
                members = X[labels == index]
                if len(members):
                    self.cluster_centers_[index] = members.mean(axis=0)
            previous = labels
        else:
            labels = self.predict(X)
        self.labels_ = labels
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = np.empty((len(X), self.n_clusters))
        for index, center in enumerate(self.cluster_centers_):
            distances[:, index] = np.sum((X - center) ** 2, axis=1)
        return distances.argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_


class KNeighborsClassifier:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.n_neighbors <= len(X):
            raise ValueError("n_neighbors must be between 1 and the number of samples")
        self._X = X
        self.classes_, self._labels = np.unique(y, return_inverse=True)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        labels = np.empty(len(X), dtype=int)
        for index, row in enumerate(X):
            distances = np.sum((self._X - row) ** 2, axis=1)
            neighbors = np.argsort(distances, kind="stable")[:self.n_neighbors]
            labels[index] = np.bincount(self._labels[neighbors]).argmax()
        return self.classes_[labels]


def _center_regression(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    X_mean, y_mean = X.mean(axis=0), y.mean()
    # Centering keeps the intercept out of the penalty.
    return X - X_mean, y - y_mean, X_mean, y_mean


class LinearRegression:
    def fit(self, X, y):
        Xc, yc, X_mean, y_mean = _center_regression(X, y)
        self.coef_ = _base.least_squares(Xc, yc)
        self.intercept_ = y_mean - X_mean @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class Ridge(LinearRegression):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha < 0:
            raise ValueError("alpha cannot be negative")
        if self.alpha == 0:
            return super().fit(X, y)
        Xc, yc, X_mean, y_mean = _center_regression(X, y)
        penalty = self.alpha * np.eye(Xc.shape[1])
        self.coef_ = _base.solve(Xc.T @ Xc + penalty, Xc.T @ yc)
        self.intercept_ = y_mean - X_mean @ self.coef_
        return self


class Lasso(LinearRegression):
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

        Xc, yc, X_mean, y_mean = _center_regression(X, y)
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


def _binary_targets(y):
    classes, encoded = np.unique(y, return_inverse=True)
    if len(classes) != 2:
        raise ValueError("Exactly two classes are required")
    return classes, encoded


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    def __init__(self, max_iter=1000):
        self.max_iter = max_iter

    def fit(self, X, y):
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        X = np.asarray(X, dtype=float)
        self.classes_, encoded = _binary_targets(y)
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


class Perceptron:
    def __init__(self, max_iter=100):
        self.max_iter = max_iter

    def fit(self, X, y):
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        X = np.asarray(X, dtype=float)
        self.classes_, encoded = _binary_targets(y)
        labels = 2 * encoded - 1
        self.coef_ = np.zeros(X.shape[1])
        self.intercept_ = 0.0
        for _ in range(self.max_iter):
            updated = False
            for row, label in zip(X, labels):
                score = row @ self.coef_ + self.intercept_
                if label * score <= 0:
                    self.coef_ += label * row
                    self.intercept_ += label
                    updated = True
            if not updated:
                break
        return self

    def predict(self, X):
        scores = np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
        return self.classes_[(scores > 0).astype(int)]


# Transformers


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.n_components <= min(X.shape):
            raise ValueError("n_components must be between 1 and min(X.shape)")
        self.mean_ = X.mean(axis=0)
        values, vectors = np.linalg.eigh(_base._sample_covariance(X - self.mean_))
        order = np.argsort(values)[::-1][:self.n_components]
        self.components_ = vectors[:, order].T
        self.explained_variance_ = values[order]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def _tokens(document):
    return document.lower().split()


def _vocabulary(words):
    return {word: index for index, word in enumerate(sorted(set(words)))}


class CountVectorizer:
    def fit(self, X):
        self.vocabulary_ = _vocabulary(word for document in X for word in _tokens(document))
        return self

    def transform(self, X):
        counts = np.zeros((len(X), len(self.vocabulary_)), dtype=int)
        for row, document in enumerate(X):
            for word in _tokens(document):
                column = self.vocabulary_.get(word)
                if column is not None:
                    counts[row, column] += 1
        return counts

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class TfidfVectorizer(CountVectorizer):
    def fit(self, X):
        frequency = Counter()
        for document in X:
            frequency.update(set(_tokens(document)))
        self.vocabulary_ = _vocabulary(frequency)
        document_counts = np.array([frequency[word] for word in self.vocabulary_])
        self.idf_ = np.log((1 + len(X)) / (1 + document_counts)) + 1
        return self

    def transform(self, X):
        weighted = super().transform(X) * self.idf_
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        # A divisor of 1 keeps empty rows zero.
        norms[norms == 0] = 1
        weighted /= norms
        return weighted
