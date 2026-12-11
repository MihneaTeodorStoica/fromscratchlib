import heapq
from collections import Counter, deque
from itertools import count

import numpy as np


# Linear algebra and scores


def solve(A, b):
    return np.linalg.solve(A, b)


def least_squares(A, b):
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _sample_covariance(centered):
    if len(centered) < 2:
        raise ValueError("Covariance requires at least two observations")
    return centered.T @ centered / (len(centered) - 1)


def covariance(X):
    """Return sample covariance with observations in rows."""
    X = np.asarray(X, dtype=float)
    return _sample_covariance(X - X.mean(axis=0))


def eigenvalues(A):
    return np.linalg.eigvals(A)


def accuracy_score(y_true, y_pred):
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))


def mean_squared_error(y_true, y_pred):
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return np.mean(error ** 2)


def _positive_counts(y_true, y_pred, pos_label):
    actual = np.asarray(y_true) == pos_label
    predicted = np.asarray(y_pred) == pos_label
    return np.count_nonzero(actual & predicted), np.count_nonzero(actual), np.count_nonzero(predicted)


def precision_score(y_true, y_pred, pos_label=1):
    tp, _, predicted = _positive_counts(y_true, y_pred, pos_label)
    return tp / predicted if predicted else 0.0


def recall_score(y_true, y_pred, pos_label=1):
    tp, actual, _ = _positive_counts(y_true, y_pred, pos_label)
    return tp / actual if actual else 0.0


def f1_score(y_true, y_pred, pos_label=1):
    tp, actual, predicted = _positive_counts(y_true, y_pred, pos_label)
    return 2 * tp / (actual + predicted) if actual + predicted else 0.0


def euclidean_distance(a, b):
    return np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))


def manhattan_distance(a, b):
    return np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).sum()


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return (a @ b) / scale if scale else 0.0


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


def _gini(labels):
    fractions = np.bincount(labels) / len(labels)
    return 1 - fractions @ fractions


class DecisionTreeClassifier:
    def __init__(self, max_depth=5):
        self.max_depth = max_depth

    def fit(self, X, y):
        if self.max_depth < 0:
            raise ValueError("max_depth cannot be negative")
        X = np.asarray(X, dtype=float)
        self.classes_, labels = np.unique(y, return_inverse=True)
        self.tree_ = self._grow(X, labels, self.max_depth)
        return self

    def _grow(self, X, labels, depth):
        counts = np.bincount(labels)
        majority = int(counts.argmax())
        if depth == 0 or counts[majority] == len(labels):
            return majority

        best_score = np.inf
        split = None
        for feature, column in enumerate(X.T):
            for threshold in np.unique(column)[1:]:
                left = column < threshold
                left_labels, right_labels = labels[left], labels[~left]
                score = len(left_labels) * _gini(left_labels) + len(right_labels) * _gini(right_labels)
                if score < best_score:
                    best_score = score
                    split = feature, threshold, left
        if split is None:
            return majority

        feature, threshold, left = split
        right = ~left
        return (
            feature,
            threshold,
            self._grow(X[left], labels[left], depth - 1),
            self._grow(X[right], labels[right], depth - 1),
        )

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        labels = np.empty(len(X), dtype=int)
        for index, row in enumerate(X):
            node = self.tree_
            while not isinstance(node, int):
                feature, threshold, left, right = node
                node = left if row[feature] < threshold else right
            labels[index] = node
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
        self.coef_ = least_squares(Xc, yc)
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
        self.coef_ = solve(Xc.T @ Xc + penalty, Xc.T @ yc)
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


class GaussianNB:
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, labels = np.unique(y, return_inverse=True)
        self.class_prior_ = np.bincount(labels) / len(X)
        self.theta_ = np.empty((len(self.classes_), X.shape[1]))
        self.var_ = np.empty_like(self.theta_)
        # A variance floor keeps scores finite for constant features.
        floor = 1e-9 * max(1.0, X.var(axis=0).max())
        for index in range(len(self.classes_)):
            members = X[labels == index]
            self.theta_[index] = members.mean(axis=0)
            self.var_[index] = members.var(axis=0) + floor
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.empty((len(X), len(self.classes_)))
        for index, (mean, var, prior) in enumerate(zip(self.theta_, self.var_, self.class_prior_)):
            scores[:, index] = np.log(prior) - 0.5 * np.sum(np.log(var) + (X - mean) ** 2 / var, axis=1)
        return self.classes_[scores.argmax(axis=1)]


# Transformers


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if not 1 <= self.n_components <= min(X.shape):
            raise ValueError("n_components must be between 1 and min(X.shape)")
        self.mean_ = X.mean(axis=0)
        values, vectors = np.linalg.eigh(_sample_covariance(X - self.mean_))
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


# Graph search


def _path(parent, start, goal):
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def bfs(graph, start, goal):
    """Return a shortest path by edge count, or None."""
    parent = {start: start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return _path(parent, start, goal)
        for neighbor in graph.get(node, ()):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    return None


def dfs(graph, start, goal):
    """Return the first depth-first path, or None."""
    parent = {}
    stack = [(start, start)]
    while stack:
        node, predecessor = stack.pop()
        if node in parent:
            continue
        parent[node] = predecessor
        if node == goal:
            return _path(parent, start, goal)
        for neighbor in reversed(graph.get(node, ())):
            if neighbor not in parent:
                stack.append((neighbor, node))
    return None


def astar(graph, start, goal, heuristic):
    """Return a minimum-cost path using heuristic(node, goal), or None."""
    if start == goal:
        return [start]

    parent = {start: start}
    best_cost = {start: 0}
    order = count()
    heap = [(heuristic(start, goal), next(order), 0, start)]
    while heap:
        _, _, cost, node = heapq.heappop(heap)
        # A cheaper route can leave an older entry in the heap.
        if cost != best_cost[node]:
            continue
        if node == goal:
            return _path(parent, start, goal)
        for neighbor, edge_cost in graph.get(node, ()):
            if edge_cost < 0:
                raise ValueError("A* requires nonnegative edge costs")
            new_cost = cost + edge_cost
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                parent[neighbor] = node
                priority = new_cost + heuristic(neighbor, goal)
                heapq.heappush(heap, (priority, next(order), new_cost, neighbor))
    return None
