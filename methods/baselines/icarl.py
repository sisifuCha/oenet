import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict


class iCaRLTrainer:
    """iCaRL baseline adapted to the streaming setting (exemplar set per class)."""

    def __init__(self, model, cfg: dict, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.rng = np.random.default_rng(cfg.get("seed", 42))
        self.buf_size = cfg.get("buf_size", 2000)
        self.exemplars: dict = defaultdict(list)
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["optimizer"]["lr"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        )

    def _per_class_budget(self):
        n_classes = max(1, len(self.exemplars))
        return max(1, self.buf_size // n_classes)

    def update(self, x_stat, x_temp, x_meta, y, labeled_mask):
        device = self.device
        if labeled_mask.any():
            for xi, yi in zip(x_stat[labeled_mask], y[labeled_mask]):
                c = int(yi)
                self.exemplars[c].append(xi)
            budget = self._per_class_budget()
            for c in self.exemplars:
                if len(self.exemplars[c]) > budget:
                    # Keep the budget most recent
                    self.exemplars[c] = self.exemplars[c][-budget:]

        self.model.train()
        x_t = torch.tensor(x_stat, dtype=torch.float32, device=device)
        y_t = torch.tensor(y, dtype=torch.long, device=device)
        logits = self.model(x_t)
        L = torch.tensor(0.0, device=device)
        if labeled_mask.any():
            L = F.cross_entropy(logits[labeled_mask], y_t[labeled_mask])

        # Distillation on exemplars
        if self.exemplars:
            ex_x, ex_y = [], []
            for c, xs in self.exemplars.items():
                for xi in xs[-16:]:
                    ex_x.append(xi)
                    ex_y.append(c)
            if ex_x:
                ex_t = torch.tensor(np.stack(ex_x), dtype=torch.float32, device=device)
                ey_t = torch.tensor(ex_y, dtype=torch.long, device=device)
                L = L + F.cross_entropy(self.model(ex_t), ey_t)

        self.optimizer.zero_grad()
        L.backward()
        self.optimizer.step()
        return {"loss": L.item()}

    @torch.no_grad()
    def predict(self, x_stat, x_temp, x_meta):
        self.model.eval()
        x_t = torch.tensor(x_stat, dtype=torch.float32, device=self.device)
        return self.model(x_t).argmax(dim=-1).cpu().numpy()
