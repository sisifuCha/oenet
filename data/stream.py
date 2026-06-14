import numpy as np
from typing import Iterator, Tuple


class OnlineStream:
    """
    Wraps a chronological dataset into a prequential test-then-train stream.

    Each call to __iter__ yields (X_stat, X_temp, X_meta, y, labeled_mask)
    for one mini-batch.  labeled_mask is True for the sparse labeled subset.
    """

    def __init__(
        self,
        X_stat: np.ndarray,
        X_temp: np.ndarray,
        X_meta: np.ndarray,
        y: np.ndarray,
        batch_size: int = 256,
        label_ratio: float = 0.05,
        calib_size: int = 5000,
        seed: int = 42,
    ):
        self.X_stat = X_stat
        self.X_temp = X_temp
        self.X_meta = X_meta
        self.y = y
        self.batch_size = batch_size
        self.label_ratio = label_ratio
        self.calib_size = calib_size
        self.rng = np.random.default_rng(seed)

        # Build a fixed labeled index set using time-stratified sampling
        n = len(y) - calib_size
        self._labeled_idx = self._stratified_label_idx(calib_size, n)

    def _stratified_label_idx(self, offset: int, n: int) -> np.ndarray:
        n_labeled = int(n * self.label_ratio)
        idx = np.arange(offset, offset + n)
        # Time-stratified: divide into windows, sample uniformly within each
        n_windows = 20
        windows = np.array_split(idx, n_windows)
        chosen = []
        per_window = max(1, n_labeled // n_windows)
        for w in windows:
            chosen.append(self.rng.choice(w, size=min(per_window, len(w)), replace=False))
        labeled = np.concatenate(chosen)
        labeled_set = set(labeled.tolist())
        return labeled_set

    def calibration_split(self):
        return (
            self.X_stat[: self.calib_size],
            self.X_temp[: self.calib_size],
            self.X_meta[: self.calib_size],
            self.y[: self.calib_size],
        )

    def __iter__(self) -> Iterator[Tuple]:
        offset = self.calib_size
        n = len(self.y) - offset
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            global_idx = np.arange(offset + start, offset + end)
            labeled_mask = np.array([i in self._labeled_idx for i in global_idx])
            yield (
                self.X_stat[global_idx],
                self.X_temp[global_idx],
                self.X_meta[global_idx],
                self.y[global_idx],
                labeled_mask,
            )

    def __len__(self):
        return (len(self.y) - self.calib_size + self.batch_size - 1) // self.batch_size
