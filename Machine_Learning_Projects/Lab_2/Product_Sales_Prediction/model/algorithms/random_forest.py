import numpy as np
from .decision_tree import DecisionTreeRegressor

class RandomForestRegressor:
    def __init__(self, n_estimators=12, max_depth=8, min_samples_split=35, min_samples_leaf=14, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        for i in range(self.n_estimators):
            idx = rng.integers(0, len(X), len(X))
            tree = DecisionTreeRegressor(self.max_depth, self.min_samples_split, self.min_samples_leaf, max_features=max(1, int(np.sqrt(X.shape[1]))), random_state=self.random_state + i)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        return np.mean([tree.predict(X) for tree in self.trees], axis=0)
