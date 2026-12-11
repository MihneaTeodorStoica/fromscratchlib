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
