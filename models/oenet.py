import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import SpatioTemporalEncoder


class OENet(nn.Module):
    """
    OE-Net: student model + EMA anchor encoder + classifier.

    The student encoder is updated via gradient descent.
    The EMA anchor encoder is updated with exponential moving average
    to provide a stable reference for memory updates and MMD estimation.
    """

    def __init__(self, num_classes: int, ema_momentum: float = 0.999, dropout: float = 0.3,
                 **encoder_kwargs):
        super().__init__()
        self.student = SpatioTemporalEncoder(**encoder_kwargs)
        self.anchor = copy.deepcopy(self.student)
        for p in self.anchor.parameters():
            p.requires_grad_(False)

        self.classifier = nn.Sequential(
            nn.Linear(self.student.out_dim, self.student.out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.student.out_dim, num_classes),
        )
        self.num_classes = num_classes
        self.ema_momentum = ema_momentum

    @torch.no_grad()
    def update_ema(self):
        m = self.ema_momentum
        for sp, ap in zip(self.student.parameters(), self.anchor.parameters()):
            ap.data.mul_(m).add_(sp.data * (1 - m))

    def encode_student(self, x_stat, x_temp, h_graph) -> torch.Tensor:
        return self.student(x_stat, x_temp, h_graph)

    @torch.no_grad()
    def encode_anchor(self, x_stat, x_temp, h_graph) -> torch.Tensor:
        return self.anchor(x_stat, x_temp, h_graph)

    def classify(self, emb: torch.Tensor) -> torch.Tensor:
        return self.classifier(emb)

    def forward(self, x_stat, x_temp, h_graph):
        emb = self.encode_student(x_stat, x_temp, h_graph)
        return self.classify(emb), emb

    def mc_dropout_passes(self, x_stat, x_temp, h_graph, n_passes: int) -> torch.Tensor:
        """Run n stochastic forward passes with dropout active; returns (n_passes, B, C) logits."""
        self.train()
        passes = []
        with torch.no_grad():
            for _ in range(n_passes):
                emb = self.encode_student(x_stat, x_temp, h_graph)
                passes.append(self.classify(emb))
        return torch.stack(passes, dim=0)
