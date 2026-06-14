import numpy as np
import torch
import torch.nn.functional as F
from .er import ReplayBuffer
from utils.augmentation import weak_augment, strong_augment


class SSILTrainer:
    """
    SSIL: hybrid semi-supervised class-incremental learning baseline.
    Combines ER replay with FixMatch-style pseudo-labeling, no elastic control.
    """

    def __init__(self, model, cfg: dict, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.rng = np.random.default_rng(cfg.get("seed", 42))
        self.buffer = ReplayBuffer(cfg.get("buf_size", 2000), self.rng)
        self.conf_threshold = cfg.get("fixmatch_threshold", 0.95)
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

        # Pseudo-labeling on unlabeled
        unlabeled_mask = ~labeled_mask
        if unlabeled_mask.any():
            x_u = x_t[unlabeled_mask]
            with torch.no_grad():
                probs_weak = F.softmax(self.model(weak_augment(x_u)), dim=-1)
                conf, pseudo_y = probs_weak.max(dim=-1)
            accept = conf >= self.conf_threshold
            if accept.any():
                logits_strong = self.model(strong_augment(x_u[accept]))
                L = L + 0.5 * F.cross_entropy(logits_strong, pseudo_y[accept])

        # Replay
        if len(self.buffer) > 0:
            rx, ry = self.buffer.sample(64)
            rx_t = torch.tensor(rx, dtype=torch.float32, device=device)
            ry_t = torch.tensor(ry, dtype=torch.long, device=device)
            L = L + F.cross_entropy(self.model(rx_t), ry_t)

        self.optimizer.zero_grad()
        L.backward()
        self.optimizer.step()
        return {"loss": L.item()}

    @torch.no_grad()
    def predict(self, x_stat, x_temp, x_meta):
        self.model.eval()
        x_t = torch.tensor(x_stat, dtype=torch.float32, device=self.device)
        return self.model(x_t).argmax(dim=-1).cpu().numpy()
