import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class MicroCluster:
    cf1: np.ndarray          # first-order sum of embeddings
    cf2: np.ndarray          # second-order sum
    weight: float            # decayed effective weight
    label: int
    last_update: int
    decay_step: int
    is_core: bool = False

    @property
    def centroid(self) -> np.ndarray:
        if self.weight < 1e-9:
            return self.cf1 * 0
        return self.cf1 / self.weight

    def decay(self, t: int, decay_rate: float):
        dt = t - self.decay_step
        factor = 2.0 ** (-decay_rate * dt)
        self.cf1 = self.cf1 * factor
        self.cf2 = self.cf2 * factor
        self.weight = self.weight * factor
        self.decay_step = t


class MicroClusterMemory:
    """
    Density-guided prototype memory with PMC/CMC distinction and EMA-anchored updates.

    PMC: newly emerging or unstable clusters.
    CMC: stable high-density clusters used as replay prototypes.
    """

    def __init__(
        self,
        latent_dim: int,
        max_clusters: int = 500,
        radius: float = 0.5,
        promote_threshold: float = 10.0,
        decay_rate: float = 0.001,
        replay_size: int = 50,
    ):
        self.latent_dim = latent_dim
        self.max_clusters = max_clusters
        self.radius = radius
        self.promote_threshold = promote_threshold
        self.decay_rate = decay_rate
        self.replay_size = replay_size

        self.clusters: List[MicroCluster] = []
        self.t = 0

    def update(self, embeddings: np.ndarray, labels: np.ndarray):
        self.t += 1
        for emb, lbl in zip(embeddings, labels):
            self._assign_or_create(emb, int(lbl))
        self._promote()
        self._prune()

    def _assign_or_create(self, emb: np.ndarray, label: int):
        same_label = [c for c in self.clusters if c.label == label]
        if same_label:
            dists = [np.linalg.norm(emb - c.centroid) for c in same_label]
            nearest_idx = int(np.argmin(dists))
            if dists[nearest_idx] < self.radius:
                c = same_label[nearest_idx]
                c.decay(self.t, self.decay_rate)
                c.cf1 = c.cf1 + emb
                c.cf2 = c.cf2 + emb ** 2
                c.weight += 1.0
                c.last_update = self.t
                return
        if len(self.clusters) < self.max_clusters:
            self.clusters.append(MicroCluster(
                cf1=emb.copy(),
                cf2=emb ** 2,
                weight=1.0,
                label=label,
                last_update=self.t,
                decay_step=self.t,
                is_core=False,
            ))

    def _promote(self):
        for c in self.clusters:
            if not c.is_core and c.weight >= self.promote_threshold:
                c.is_core = True

    def _prune(self):
        min_weight = 0.5
        self.clusters = [c for c in self.clusters if c.weight >= min_weight]

    def sample_replay(self, rng: np.random.Generator):
        cores = [c for c in self.clusters if c.is_core]
        if not cores:
            return None, None
        weights = np.array([c.weight for c in cores])
        weights = weights / weights.sum()
        n = min(self.replay_size, len(cores))
        idx = rng.choice(len(cores), size=n, replace=False, p=weights if n < len(cores) else None)
        centroids = np.stack([cores[i].centroid for i in idx])
        labels = np.array([cores[i].label for i in idx])
        return centroids, labels

    def core_count(self) -> int:
        return sum(1 for c in self.clusters if c.is_core)
