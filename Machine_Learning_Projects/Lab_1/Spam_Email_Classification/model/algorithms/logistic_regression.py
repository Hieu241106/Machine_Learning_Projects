import numpy as np

from model.optim import lbfgs

PARAM_GRID = {"C": [0.1, 1, 10, 100]}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    """L2-regularised logistic regression trained with L-BFGS.
    Loss: mean log-loss + ||w||^2 / (2*C*n)  (C = inverse regularisation strength, intercept not penalised)."""
    representation = "dense"

    def __init__(self, C=1.0, max_iter=300):
        self.C, self.max_iter = C, max_iter

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        lam = 1.0 / (self.C * n)

        def fun(theta):
            w, b = theta[:d], theta[d]
            z = X @ w + b
            loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (w @ w)
            r = (_sigmoid(z) - y) / n
            return loss, np.r_[X.T @ r + lam * w, r.sum()]

        theta = lbfgs(fun, np.zeros(d + 1), max_iter=self.max_iter)
        self.coef_, self.intercept_ = theta[:d], theta[d]
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_

    def spam_score(self, X):
        return _sigmoid(self.decision_function(X))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def build_model(random_state=42, **params):
    return LogisticRegression(**params)
