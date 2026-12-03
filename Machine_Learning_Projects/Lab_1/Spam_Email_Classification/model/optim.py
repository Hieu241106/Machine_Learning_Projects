"""L-BFGS optimiser (two-loop recursion + backtracking Armijo line search) in NumPy."""
import numpy as np


def lbfgs(fun, x0, max_iter=300, m=10, gtol=1e-6):
    """Minimise a smooth convex function. `fun(x)` must return (value, gradient)."""
    x = x0.astype(np.float64).copy()
    f, g = fun(x)
    S, Y = [], []
    for _ in range(max_iter):
        if np.max(np.abs(g)) < gtol:
            break
        q = g.copy()
        hist = []
        for s, y in zip(reversed(S), reversed(Y)):
            rho = 1.0 / np.dot(y, s)
            a = rho * np.dot(s, q)
            q -= a * y
            hist.append((a, rho, s, y))
        if S:
            q *= np.dot(S[-1], Y[-1]) / np.dot(Y[-1], Y[-1])
        for a, rho, s, y in reversed(hist):
            q += s * (a - rho * np.dot(y, q))
        d = -q
        gd = np.dot(g, d)
        if gd >= 0:                                   # not a descent direction -> restart with steepest descent
            d, gd = -g, -np.dot(g, g)
            S.clear(); Y.clear()
        t = 1.0 if S else min(1.0, 1.0 / max(np.linalg.norm(g), 1e-12))
        for _ in range(40):                           # backtracking line search
            xn = x + t * d
            fn, gn = fun(xn)
            if fn <= f + 1e-4 * t * gd:
                break
            t *= 0.5
        else:
            break
        s, y = xn - x, gn - g
        if np.dot(s, y) > 1e-10:
            S.append(s); Y.append(y)
            if len(S) > m:
                S.pop(0); Y.pop(0)
        converged = abs(f - fn) < 1e-12 * max(1.0, abs(f))
        x, f, g = xn, fn, gn
        if converged:
            break
    return x
