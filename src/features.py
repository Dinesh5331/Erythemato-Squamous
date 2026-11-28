"""Preprocessing steps that are fitted on training data only."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop features whose absolute correlation with an earlier one exceeds the threshold."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = np.abs(np.corrcoef(np.asarray(X, dtype=float), rowvar=False))
        upper = np.triu(np.nan_to_num(corr), k=1)
        self.keep_ = np.flatnonzero(~(upper > self.threshold).any(axis=0))
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]
