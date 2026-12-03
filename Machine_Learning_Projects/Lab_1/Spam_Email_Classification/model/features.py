"""Feature builder: TF-IDF on subject+body, TF-IDF on the subject, TF-IDF on the sender domain and
log-scaled character/structure features (!, $, UPPERCASE, URLs, HTML).

Two views of the same information are produced:
  * dense matrix X   - used by Logistic Regression, SVM and Naive Bayes;
  * binary matrix B  - used by the tree ensembles: "term is present" and "numeric feature > threshold".
All statistics (vocabularies, idf, min/max, thresholds) are learned from the data passed to fit() only,
so fitting on the training split never leaks test information.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.scripts.data_preparation import NUMERIC_FEATURES
from model.preprocessing import TfidfVectorizer, MinMaxScaler

__all__ = ["FeatureBuilder", "NUMERIC_FEATURES"]


class FeatureBuilder:
    def __init__(self, text_features=3000, subject_features=500):
        self.text_features, self.subject_features = text_features, subject_features

    def fit(self, data):
        self.text_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=self.text_features, sublinear_tf=True).fit(data["text_clean"])
        self.subject_vec = TfidfVectorizer(min_df=2, max_features=self.subject_features, sublinear_tf=True).fit(data["subject_clean"])
        self.sender_vec = TfidfVectorizer(token_pattern=r"\S+").fit(data["sender_domain"])
        self.scaler = MinMaxScaler().fit(np.log1p(data["numeric"]))
        # thresholds for the binary (tree) view: deciles of every numeric feature
        self.thresholds_ = [np.unique(np.percentile(data["numeric"][:, j], np.arange(10, 100, 10)))
                            for j in range(len(NUMERIC_FEATURES))]
        self._n_sparse = (len(self.text_vec.feature_names_) + len(self.subject_vec.feature_names_)
                          + len(self.sender_vec.feature_names_))
        self.feature_names_ = (["text:" + t for t in self.text_vec.feature_names_]
                               + ["subject:" + t for t in self.subject_vec.feature_names_]
                               + ["sender:" + t for t in self.sender_vec.feature_names_] + list(NUMERIC_FEATURES))
        self.binary_feature_names_ = (self.feature_names_[: self._n_sparse]
                                      + [f"{n} > {t:g}" for n, ts in zip(NUMERIC_FEATURES, self.thresholds_) for t in ts])
        return self

    def transform_both(self, data):
        """Return (X, B): dense TF-IDF + scaled numeric matrix, and its binary view for tree models."""
        sparse_part = np.hstack([self.text_vec.transform(data["text_clean"]),
                                 self.subject_vec.transform(data["subject_clean"]),
                                 self.sender_vec.transform(data["sender_domain"])])
        X = np.hstack([sparse_part, self.scaler.transform(np.log1p(data["numeric"]))]).astype(np.float32)
        num = data["numeric"]
        cuts = [(num[:, j] > t)[:, None] for j, ts in enumerate(self.thresholds_) for t in ts]
        B = np.hstack([sparse_part > 0] + cuts).astype(np.float32)
        return X, B

    def transform(self, data):
        return self.transform_both(data)[0]
