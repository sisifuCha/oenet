import numpy as np
import torch
import torch.nn.functional as F
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.buf_x: deque = deque(maxlen=capacity)
        self.buf_y: deque = deque(maxlen=capacity)

    def add(self, x: np.ndarray, y: np.ndarray):
        for xi, yi in zip(x, y):
            self.buf_x.append(xi)
            self.buf_y.append(yi)

    def sample(self, n: int):
        idx = self.rng.integers(0, len(self.buf_x), size=min(n, len(self.buf_x)))
        x = np.stack([self.buf_x[i] for i in idx])
        y = np.array([self.buf_y[i] for i in idx])
        return x, y

    def __len__(self):
        return len(self.buf_x)


class ERTrainer:
    """Experience Replay baseline (reservoir buffer, labeled samples only)."""

    def __init__(self, model, cfg: dict, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.rng = np.random.default_rng(cfg.get("seed", 42))
        buf_size = cfg.get("buf_size", 2000)
        self.buffer = ReplayBuffer(buf_size, self.rng)
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["optimizer"]["lr"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        )

    def update(self, x_stat, x_temp, x_meta, y, labeled_mask):
        device = self.device
        if labeled_mask.any():
            self.buffer.add(x_stat[labeled_mask], y[labeled_mask])

        x_t = torch.tensor(x_stat, dtype=torch.float32, device=device)
        y_t = torch.tensor(y, dtype=torch.long, device=device)

        self.model.train()
        logits = self.model(x_t)
        L = torch.tensor(0.0, device=device)
        if labeled_mask.any():
            L = F.cross_entropy(logits[labeled_mask], y_t[labeled_mask])

        if len(self.buffer) > 0:
            rx, ry = self.buffer.sample(64)
            rx_t = torch.tensor(rx, dtype=torch.float32, device=device)
            ry_t = torch.tensor(ry, dtype=torch.long, device=device)
            rl = F.cross_entropy(self.model(rx_t), ry_t)
            L = L + rl

        self.optimizer.zero_grad()
        L.backward()
        self.optimizer.step()
        return {"loss": L.item()}

    @torch.no_grad()
    def predict(self, x_stat, x_temp, x_meta):
        self.model.eval()
        x_t = torch.tensor(x_stat, dtype=torch.float32, device=self.device)
        return self.model(x_t).argmax(dim=-1).cpu().numpy()
