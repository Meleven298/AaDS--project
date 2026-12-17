import math

import numpy as np

EULER = 0.5772156649


def c_factor(n):
    """Средняя длина пути неуспешного поиска в бинарном дереве поиска из n элементов."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + EULER) - 2.0 * (n - 1) / n


class _Tree:
    def __init__(self, X, height_limit, rng):
        self.feature, self.thr, self.left, self.right, self.size = [], [], [], [], []
        self._build(X, 0, height_limit, rng)
        self.feature = np.array(self.feature)
        self.thr = np.array(self.thr)
        self.left = np.array(self.left)
        self.right = np.array(self.right)
        self.size = np.array(self.size)

    def _new(self, size):
        self.feature.append(-1)
        self.thr.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.size.append(size)

        return len(self.feature) - 1

    def _build(self, X, depth, height_limit, rng):
        node = self._new(len(X))
        if depth >= height_limit or len(X) <= 1:
            return node
        spread = np.where(X.max(axis=0) > X.min(axis=0))[0]
        if len(spread) == 0:
            return node
        f = int(rng.choice(spread))
        lo, hi = X[:, f].min(), X[:, f].max()
        t = rng.uniform(lo, hi)
        mask = X[:, f] < t
        self.feature[node], self.thr[node] = f, t
        self.left[node] = self._build(X[mask], depth + 1, height_limit, rng)
        self.right[node] = self._build(X[~mask], depth + 1, height_limit, rng)
        return node

    def path_length(self, X):
        node = np.zeros(len(X), dtype=int)
        depth = np.zeros(len(X))
        active = self.feature[node] >= 0
        while active.any():
            idx = np.where(active)[0]
            f = self.feature[node[idx]]
            go_left = X[idx, f] < self.thr[node[idx]]
            node[idx] = np.where(go_left, self.left[node[idx]], self.right[node[idx]])
            depth[idx] += 1
            active = self.feature[node] >= 0
        return depth + np.array([c_factor(s) for s in self.size[node]])


class IsolationForest:
    def __init__(self, n_trees=100, sample_size=256, seed=42):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.seed = seed
        self.trees = []
        self.psi = 0

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.psi = min(self.sample_size, len(X))
        height_limit = math.ceil(math.log2(max(self.psi, 2)))
        self.trees = []
        for _ in range(self.n_trees):
            sample = X[rng.choice(len(X), size=self.psi, replace=False)]
            self.trees.append(_Tree(sample, height_limit, rng))
        return self

    def score(self, X):
        X = np.asarray(X, dtype=float)
        mean_h = np.mean([t.path_length(X) for t in self.trees], axis=0)
        return 2.0 ** (-mean_h / c_factor(self.psi))
