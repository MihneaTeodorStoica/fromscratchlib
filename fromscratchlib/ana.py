import heapq
from collections import deque
from itertools import count

import numpy as np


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
