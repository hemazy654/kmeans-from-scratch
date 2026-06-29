"""K-Means clustering implemented from scratch with NumPy.

Includes k-means++ seeding (far better than random init) and inertia tracking
so the elbow method can pick a sensible number of clusters.
"""
from __future__ import annotations

import numpy as np


class KMeans:
    def __init__(self, k=3, max_iter=300, tol=1e-4, seed=0):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def _init_plus_plus(self, X, rng):
        """k-means++ : spread initial centroids out by distance-weighted sampling."""
        n = X.shape[0]
        centroids = [X[rng.integers(n)]]
        for _ in range(1, self.k):
            d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0)
            probs = d2 / d2.sum()
            centroids.append(X[rng.choice(n, p=probs)])
        return np.array(centroids)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.centroids = self._init_plus_plus(X, rng)

        for it in range(1, self.max_iter + 1):
            labels = self._assign(X)
            new = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j) else self.centroids[j]
                for j in range(self.k)
            ])
            shift = np.linalg.norm(new - self.centroids)
            self.centroids = new
            self.n_iter_ = it
            if shift < self.tol:
                break

        self.labels_ = self._assign(X)
        self.inertia_ = self._inertia(X, self.labels_)
        return self

    def predict(self, X):
        return self._assign(np.asarray(X, dtype=float))

    def _assign(self, X):
        dists = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
        return dists.argmin(axis=1)

    def _inertia(self, X, labels):
        return float(sum(np.sum((X[labels == j] - self.centroids[j]) ** 2)
                         for j in range(self.k)))


def elbow(X, k_range=range(1, 9), seed=0):
    """Return inertia for each k so you can spot the 'elbow'."""
    return {k: KMeans(k=k, seed=seed).fit(X).inertia_ for k in k_range}


def silhouette(X, labels):
    """Mean silhouette score in [-1, 1] — a label-free clustering quality metric."""
    X = np.asarray(X, dtype=float)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    scores = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        a = np.linalg.norm(X[same] - X[i], axis=1).mean() if same.any() else 0.0
        b = min(
            np.linalg.norm(X[labels == c] - X[i], axis=1).mean()
            for c in uniq if c != labels[i]
        )
        scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(scores.mean())
