"""NumPy re-implementations of the preprocessing blocks the project needs."""
import re
from collections import Counter

import numpy as np


class TfidfVectorizer:
    """TF-IDF with the usual conventions: smooth idf = ln((1+n)/(1+df)) + 1, optional sublinear tf
    (1 + ln tf) and L2 row normalisation. Returns dense float32 matrices."""

    def __init__(self, ngram_range=(1, 1), min_df=1, max_features=None, sublinear_tf=False,
                 token_pattern=r"(?u)\b\w\w+\b"):
        self.ngram_range, self.min_df, self.max_features = ngram_range, min_df, max_features
        self.sublinear_tf, self.token_pattern = sublinear_tf, re.compile(token_pattern)

    def _terms(self, doc):
        tokens = self.token_pattern.findall(doc.lower())
        lo, hi = self.ngram_range
        out = []
        for n in range(lo, hi + 1):
            out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
        return out

    def fit(self, docs):
        df, tf = Counter(), Counter()
        for d in docs:
            terms = self._terms(d)
            tf.update(terms)
            df.update(set(terms))
        vocab = [t for t, c in df.items() if c >= self.min_df]
        if self.max_features is not None and len(vocab) > self.max_features:      # keep the most frequent terms
            vocab = sorted(vocab, key=lambda t: (-tf[t], t))[: self.max_features]
        self.feature_names_ = sorted(vocab)
        self.vocabulary_ = {t: i for i, t in enumerate(self.feature_names_)}
        n = len(docs)
        dfv = np.array([df[t] for t in self.feature_names_], dtype=np.float64)
        self.idf_ = (np.log((1 + n) / (1 + dfv)) + 1.0).astype(np.float32)
        return self

    def transform(self, docs):
        X = np.zeros((len(docs), len(self.feature_names_)), dtype=np.float32)
        for i, d in enumerate(docs):
            for term, c in Counter(self._terms(d)).items():
                j = self.vocabulary_.get(term)
                if j is not None:
                    X[i, j] = 1.0 + np.log(c) if self.sublinear_tf else c
        X *= self.idf_
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(norm, 1e-12)

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)


class MinMaxScaler:
    """Scale each column to [0, 1] using the minimum and maximum seen in fit (clipped at transform time)."""

    def fit(self, X):
        self.min_, self.max_ = X.min(axis=0), X.max(axis=0)
        return self

    def transform(self, X):
        span = np.where(self.max_ > self.min_, self.max_ - self.min_, 1.0)
        return np.clip((X - self.min_) / span, 0.0, 1.0).astype(np.float32)
