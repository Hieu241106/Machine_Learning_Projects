import numpy as np

PARAM_GRID = {"alpha": [0.01, 0.05, 0.1, 0.5, 1.0]}


class MultinomialNB:
    """Multinomial Naive Bayes on non-negative features (TF-IDF weights + min-max scaled numerics).
    log P(c|x) ~ log P(c) + sum_j x_j * log theta_cj with Laplace/Lidstone smoothing `alpha`."""
    representation = "dense"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64); y = np.asarray(y)
        counts = np.vstack([X[y == c].sum(axis=0) for c in (0, 1)]) + self.alpha
        self.feature_log_prob_ = np.log(counts) - np.log(counts.sum(axis=1, keepdims=True))
        self.class_log_prior_ = np.log(np.array([(y == 0).mean(), (y == 1).mean()]))
        return self

    def _joint(self, X):
        return np.asarray(X, dtype=np.float64) @ self.feature_log_prob_.T + self.class_log_prior_

    def spam_score(self, X):
        jll = self._joint(X)
        return 1.0 / (1.0 + np.exp(np.clip(jll[:, 0] - jll[:, 1], -500, 500)))     # softmax of 2 classes

    def predict(self, X):
        return self._joint(X).argmax(axis=1)


def build_model(random_state=42, **params):
    return MultinomialNB(**params)
