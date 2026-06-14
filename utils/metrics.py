import numpy as np
from collections import defaultdict
from typing import Dict, List


class MetricsTracker:
    """
    Tracks Average Accuracy (AA), Forgetting Measure (FM), and Minority Recall (MR)
    over the online prequential evaluation stream.
    """

    def __init__(self, minority_threshold_quantile: float = 0.5):
        self.minority_threshold_quantile = minority_threshold_quantile

        self.checkpoint_accs: List[float] = []
        self.class_best_recall: Dict[int, float] = defaultdict(float)
        self.class_final_recall: Dict[int, float] = {}
        self.class_appeared: Dict[int, int] = {}   # class -> first checkpoint index
        self.class_freq_labeled: Dict[int, int] = defaultdict(int)

        self._checkpoint_idx = 0

    def update_labeled_freq(self, y_labeled: np.ndarray):
        for lbl in y_labeled:
            self.class_freq_labeled[int(lbl)] += 1

    def record_checkpoint(self, y_true: np.ndarray, y_pred: np.ndarray):
        appeared = np.unique(y_true)
        for c in appeared:
            if c not in self.class_appeared:
                self.class_appeared[int(c)] = self._checkpoint_idx

        acc = float((y_true == y_pred).mean())
        self.checkpoint_accs.append(acc)

        for c in appeared:
            mask = y_true == c
            if mask.sum() == 0:
                continue
            recall = float((y_pred[mask] == c).mean())
            c = int(c)
            self.class_best_recall[c] = max(self.class_best_recall[c], recall)
            self.class_final_recall[c] = recall

        self._checkpoint_idx += 1

    def average_accuracy(self) -> float:
        if not self.checkpoint_accs:
            return 0.0
        return float(np.mean(self.checkpoint_accs))

    def forgetting_measure(self) -> float:
        observed = list(self.class_final_recall.keys())
        if not observed:
            return 0.0
        drops = []
        for c in observed:
            drop = self.class_best_recall[c] - self.class_final_recall[c]
            drops.append(max(0.0, drop))
        return float(np.mean(drops))

    def minority_recall(self) -> float:
        if not self.class_freq_labeled:
            return 0.0
        attack_classes = [c for c in self.class_final_recall if c != 0]
        if not attack_classes:
            return 0.0
        freqs = np.array([self.class_freq_labeled.get(c, 0) for c in attack_classes])
        threshold = np.quantile(freqs, self.minority_threshold_quantile)
        minority = [c for c, f in zip(attack_classes, freqs) if f <= threshold]
        if not minority:
            return 0.0
        recalls = [self.class_final_recall[c] for c in minority if c in self.class_final_recall]
        return float(np.mean(recalls)) if recalls else 0.0

    def summary(self) -> Dict[str, float]:
        return {
            "AA": self.average_accuracy(),
            "FM": self.forgetting_measure(),
            "MR": self.minority_recall(),
        }
