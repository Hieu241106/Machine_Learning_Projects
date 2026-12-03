"""Decision-tree building blocks shared by Random Forest and Gradient Boosting (NumPy only).

Trees split on BINARY features ("term present", "numeric feature > threshold"). For a binary feature the
statistics of both children of a split follow from one matrix product, so all candidate splits of a node are
evaluated at once with BLAS. Convention: child `left` = feature is 0, child `right` = feature is 1.
"""
import numpy as np


def traverse(feature, left, right, value, B):
    """Leaf value of every row of the binary matrix B. feature[k] == -1 marks a leaf."""
    n = len(B)
    rows = np.arange(n)
    node = np.zeros(n, dtype=np.int64)
    while True:
        f = feature[node]
        active = f >= 0
        if not active.any():
            break
        go_right = np.zeros(n, dtype=bool)
        go_right[active] = B[rows[active], f[active]] > 0
        node = np.where(active, np.where(go_right, right[node], left[node]), node)
    return value[node]


class GiniTree:
    """Classification tree (Gini impurity) used inside the Random Forest.
    Sample weights `w` implement the bootstrap (a row drawn k times has weight k)."""

    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, rng=None):
        self.max_depth, self.min_leaf = max_depth, min_samples_leaf
        self.max_features, self.rng = max_features, rng or np.random.default_rng(0)

    def fit(self, BT, y, w):
        """BT: binary matrix transposed, shape (n_features, n_samples), float32; y in {0,1}; w: weights."""
        D = BT.shape[0]
        yf = y.astype(np.float64)
        feature, left, right, value = [-1], [-1], [-1], [0.0]
        stack = [(0, np.flatnonzero(w > 0), 0)]
        while stack:
            nid, ids, depth = stack.pop()
            wn = w[ids]; pos = wn * yf[ids]
            n, p = wn.sum(), pos.sum()
            value[nid] = p / n
            if p == 0 or p == n or n < 2 * self.min_leaf or (self.max_depth is not None and depth >= self.max_depth):
                continue
            j = self._best_split(BT, D, ids, wn.astype(np.float32), pos.astype(np.float32), n, p)
            if j is None:
                continue
            right_mask = BT[j, ids] > 0
            lids, rids = ids[~right_mask], ids[right_mask]
            if len(lids) == 0 or len(rids) == 0:
                continue
            feature[nid] = j
            for ch, side in ((lids, left), (rids, right)):
                feature.append(-1); left.append(-1); right.append(-1); value.append(0.0)
                side[nid] = len(feature) - 1
                stack.append((len(feature) - 1, ch, depth + 1))
        self.feature, self.left = np.array(feature), np.array(left)
        self.right, self.value = np.array(right), np.array(value)
        return self

    def _best_split(self, BT, D, ids, wn, pos, n, p):
        parent_cost = 2.0 * p * (n - p) / n
        k = min(self.max_features or D, D)
        feats = self.rng.choice(D, size=k, replace=False) if k < D else np.arange(D)
        while True:
            sub = BT[np.ix_(feats, ids)]
            c1 = (sub @ wn).astype(np.float64); p1 = (sub @ pos).astype(np.float64)
            c0, p0 = n - c1, p - p1
            ok = (c1 >= self.min_leaf - 1e-9) & (c0 >= self.min_leaf - 1e-9)
            if ok.any():
                with np.errstate(divide="ignore", invalid="ignore"):
                    cost = 2.0 * (p1 * (c1 - p1) / c1 + p0 * (c0 - p0) / c0)
                cost = np.where(ok, cost, np.inf)
                a = int(np.argmin(cost))
                if cost[a] < parent_cost - 1e-12:
                    return int(feats[a])
            if len(feats) == D:                      # every feature was examined
                return None
            feats = np.arange(D)                     # no useful split among the sampled features: look at all

    def predict_proba(self, B):
        return traverse(self.feature, self.left, self.right, self.value, B)


class BoostTree:
    """Depth-limited regression tree for gradient boosting. Splits maximise the reduction in squared error of the
    gradient; leaf values are Newton steps sum(g) / sum(h)."""

    def __init__(self, max_depth=3, min_samples_leaf=1):
        self.max_depth, self.min_leaf = max_depth, min_samples_leaf

    def fit(self, BT, g, h):
        """Returns the leaf index of every training sample (to update the ensemble without re-traversal)."""
        N = BT.shape[1]
        node_of = np.zeros(N, dtype=np.int64)
        feature, left, right, value = [-1], [-1], [-1], [0.0]
        frontier = [0]
        g32 = g.astype(np.float32)
        for _ in range(self.max_depth):
            if not frontier:
                break
            masks = [node_of == nid for nid in frontier]
            M = np.zeros((N, 2 * len(frontier)), dtype=np.float32)
            for a, m in enumerate(masks):
                M[:, 2 * a] = np.where(m, g32, 0.0)
                M[:, 2 * a + 1] = m
            S = BT @ M                                   # (D, 2K): per-feature sums of g and counts where feature = 1
            nxt = []
            for a, (nid, m) in enumerate(zip(frontier, masks)):
                G1, N1 = S[:, 2 * a].astype(np.float64), S[:, 2 * a + 1].astype(np.float64)
                Gt, Nt = float(g[m].sum()), float(m.sum())
                G0, N0 = Gt - G1, Nt - N1
                ok = (N1 >= self.min_leaf) & (N0 >= self.min_leaf)
                if not ok.any():
                    continue
                gain = np.where(ok, G1 ** 2 / np.maximum(N1, 1) + G0 ** 2 / np.maximum(N0, 1), -np.inf) - Gt ** 2 / Nt
                j = int(np.argmax(gain))
                if gain[j] <= 1e-12:
                    continue
                feature[nid] = j
                go_right = m & (BT[j] > 0)
                for side, sel in ((left, m & ~go_right), (right, go_right)):
                    feature.append(-1); left.append(-1); right.append(-1); value.append(0.0)
                    side[nid] = len(feature) - 1
                    node_of[sel] = len(feature) - 1
                    nxt.append(len(feature) - 1)
            frontier = nxt
        for nid in range(len(feature)):                  # Newton leaf values
            if feature[nid] == -1:
                m = node_of == nid
                if m.any():
                    value[nid] = float(g[m].sum() / (h[m].sum() + 1e-9))
        self.feature, self.left = np.array(feature), np.array(left)
        self.right, self.value = np.array(right), np.array(value)
        return node_of

    def predict(self, B):
        return traverse(self.feature, self.left, self.right, self.value, B)
