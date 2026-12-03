import numpy as np

class Node:
    def __init__(self, value):
        self.value = float(value)
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

class DecisionTreeRegressor:
    def __init__(self, max_depth=7, min_samples_split=30, min_samples_leaf=12, max_features=None, max_thresholds=12, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_thresholds = max_thresholds
        self.random_state = random_state
        self.root = None
        self.rng = np.random.default_rng(random_state)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        node = Node(np.mean(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.var(y) < 1e-10:
            return node
        n_features = X.shape[1]
        count = n_features if self.max_features is None else min(n_features, self.max_features)
        features = self.rng.choice(n_features, count, replace=False)
        parent_error = np.sum((y - np.mean(y)) ** 2)
        best_gain, best = 0.0, None
        for feature in features:
            values = X[:, feature]
            unique = np.unique(values)
            if len(unique) < 2:
                continue
            if len(unique) > self.max_thresholds + 1:
                thresholds = np.unique(np.quantile(values, np.linspace(0.1, 0.9, self.max_thresholds)))
            else:
                thresholds = (unique[:-1] + unique[1:]) / 2
            for threshold in thresholds:
                mask = values <= threshold
                left_n = int(mask.sum())
                right_n = len(y) - left_n
                if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                    continue
                yl, yr = y[mask], y[~mask]
                error = np.sum((yl - yl.mean()) ** 2) + np.sum((yr - yr.mean()) ** 2)
                gain = parent_error - error
                if gain > best_gain:
                    best_gain, best = gain, (feature, float(threshold), mask)
        if best is None:
            return node
        feature, threshold, mask = best
        node.feature, node.threshold = int(feature), threshold
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_one(self, row, node):
        while node.feature is not None:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row, self.root) for row in X])
