import numpy as np

from model.algorithms.trees import GiniTree

PARAM_GRID = {"n_estimators": [100], "max_depth": [None, 40]}


class RandomForest:
    """Bagging of decision trees: each tree sees a bootstrap sample and, at every node, a random subset of
    sqrt(n_features) candidate splits. Prediction = average of the leaf spam-probabilities."""
    representation = "binary"

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1, random_state=42):
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_leaf, self.random_state = min_samples_leaf, random_state

    def fit(self, B, y):
        rng = np.random.default_rng(self.random_state)
        BT = np.ascontiguousarray(np.asarray(B, dtype=np.float32).T)
        y = np.asarray(y); n, D = len(y), BT.shape[0]
        self.trees_ = []
        for _ in range(self.n_estimators):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)     # bootstrap weights
            tree = GiniTree(self.max_depth, self.min_samples_leaf, max(1, int(np.sqrt(D))), rng)
            self.trees_.append(tree.fit(BT, y, w))
        return self

    def spam_score(self, B):
        B = np.asarray(B, dtype=np.float32)
        return np.mean([t.predict_proba(B) for t in self.trees_], axis=0)

    def predict(self, B):
        return (self.spam_score(B) >= 0.5).astype(int)


def build_model(random_state=42, **params):
    return RandomForest(random_state=random_state, **params)
