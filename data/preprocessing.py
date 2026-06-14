import numpy as np


class OnlineNormalizer:
    """Fit only on a chronological calibration prefix; then frozen for the stream."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None
        self.fitted = False

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        self.scale_ = std
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted yet.")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
