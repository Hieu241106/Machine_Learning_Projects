import numpy as np

from model.algorithms.trees import BoostTree

PARAM_GRID = {"n_estimators": [150], "learning_rate": [0.1, 0.2]}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class GradientBoosting:
    """Gradient boosting for binary classification (log-loss). Each round fits a depth-3 regression tree to the
    residuals y - p and adds it, scaled by the learning rate, to the log-odds F(x)."""
    representation = "binary"

    def __init__(self, n_estimators=150, learning_rate=0.1, max_depth=3, random_state=42):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth

    def fit(self, B, y):
        BT = np.ascontiguousarray(np.asarray(B, dtype=np.float32).T)
        y = np.asarray(y, dtype=np.float64)
        p0 = y.mean()
        self.f0_ = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.f0_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            g, h = y - p, p * (1 - p)
            tree = BoostTree(self.max_depth)
            node_of = tree.fit(BT, g, h)
            F += self.learning_rate * tree.value[node_of]
            self.trees_.append(tree)
        return self

    def decision_function(self, B):
        B = np.asarray(B, dtype=np.float32)
        F = np.full(len(B), self.f0_)
        for t in self.trees_:
            F += self.learning_rate * t.predict(B)
        return F

    def spam_score(self, B):
        return _sigmoid(self.decision_function(B))

    def predict(self, B):
        return (self.decision_function(B) > 0).astype(int)


def build_model(random_state=42, **params):
    return GradientBoosting(random_state=random_state, **params)
