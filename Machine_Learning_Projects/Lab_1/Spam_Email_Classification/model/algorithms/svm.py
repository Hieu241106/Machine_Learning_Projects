import numpy as np

from model.optim import lbfgs

PARAM_GRID = {"C": [0.05, 0.1, 0.5, 1, 5]}


class LinearSVM:
    """Linear support vector machine: hyperplane w.x + b separating spam from not spam.
    Loss: mean squared hinge max(0, 1 - y*f(x))^2 + ||w||^2 / (2*C*n), minimised with L-BFGS.
    (Linear kernel is the standard choice for high-dimensional sparse TF-IDF features.)"""
    representation = "dense"

    def __init__(self, C=1.0, max_iter=300):
        self.C, self.max_iter = C, max_iter

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64); ys = 2.0 * np.asarray(y, dtype=np.float64) - 1.0     # labels in {-1, +1}
        n, d = X.shape
        lam = 1.0 / (self.C * n)

        def fun(theta):
            w, b = theta[:d], theta[d]
            margin = np.maximum(0.0, 1.0 - ys * (X @ w + b))
            loss = np.mean(margin ** 2) + 0.5 * lam * (w @ w)
            r = -2.0 * ys * margin / n
            return loss, np.r_[X.T @ r + lam * w, r.sum()]

        theta = lbfgs(fun, np.zeros(d + 1), max_iter=self.max_iter)
        self.coef_, self.intercept_ = theta[:d], theta[d]
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_

    def spam_score(self, X):
        """Sigmoid of the signed distance to the hyperplane (a monotone score, not a calibrated probability)."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -500, 500)))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def build_model(random_state=42, **params):
    return LinearSVM(**params)
