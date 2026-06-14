import numpy as np
import torch
import torch.nn.functional as F
from utils.augmentation import weak_augment, strong_augment


class FixMatchTrainer:
    """
    FixMatch adapted to single-pass streaming.
    Pseudo-label threshold: conf_threshold = 0.95.
    No replay, no EMA anchoring.
    """

    def __init__(self, model, cfg: dict, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.conf_threshold = cfg.get("fixmatch_threshold", 0.95)
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["optimizer"]["lr"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        )

    def update(self, x_stat, x_temp, x_meta, y, labeled_mask):
        device = self.device
        x_t = torch.tensor(x_stat, dtype=torch.float32, device=device)
        y_t = torch.tensor(y, dtype=torch.long, device=device)

        self.model.train()
        logits = self.model(x_t)
        L = torch.tensor(0.0, device=device)
        if labeled_mask.any():
            L = F.cross_entropy(logits[labeled_mask], y_t[labeled_mask])

        unlabeled_mask = ~labeled_mask
        if unlabeled_mask.any():
            x_u = x_t[unlabeled_mask]
            with torch.no_grad():
                probs_weak = F.softmax(self.model(weak_augment(x_u)), dim=-1)
                conf, pseudo_y = probs_weak.max(dim=-1)
            accept = conf >= self.conf_threshold
            if accept.any():
                x_strong = strong_augment(x_u[accept])
                logits_strong = self.model(x_strong)
                L = L + F.cross_entropy(logits_strong, pseudo_y[accept])

        self.optimizer.zero_grad()
        L.backward()
        self.optimizer.step()
        return {"loss": L.item()}

    @torch.no_grad()
    def predict(self, x_stat, x_temp, x_meta):
        self.model.eval()
        x_t = torch.tensor(x_stat, dtype=torch.float32, device=self.device)
        return self.model(x_t).argmax(dim=-1).cpu().numpy()
