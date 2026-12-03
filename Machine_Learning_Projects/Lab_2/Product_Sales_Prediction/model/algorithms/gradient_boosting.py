import numpy as np
from .decision_tree import DecisionTreeRegressor

class GradientBoostingRegressor:
    def __init__(self, n_estimators=18, learning_rate=0.08, max_depth=2, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.initial = 0.0
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.initial = float(np.mean(y))
        residual = y - self.initial
        self.trees = []
        for i in range(self.n_estimators):
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=30, min_samples_leaf=12, random_state=self.random_state + i)
            tree.fit(X, residual)
            update = tree.predict(X)
            residual -= self.learning_rate * update
            self.trees.append(tree)
        return self

    def predict(self, X):
        pred = np.full(len(X), self.initial, dtype=float)
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(X)
        return pred
