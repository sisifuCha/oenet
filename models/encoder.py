import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GraphEncoder(nn.Module):
    """Encodes batch-wise transient interaction graph (src/dst IP endpoints)."""

    def __init__(self, node_dim: int, out_dim: int):
        super().__init__()
        self.conv = GATConv(node_dim, out_dim, heads=2, concat=False)
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x, edge_index):
        h = F.elu(self.conv(x, edge_index))
        return self.proj(h)


class TemporalEncoder(nn.Module):
    """GRU over ordered temporal descriptor sequences."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, d_temp)
        _, h = self.gru(x_seq)
        return self.proj(h[-1])


class StatEncoder(nn.Module):
    """MLP over flow-level statistical features."""

    def __init__(self, input_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatingFusion(nn.Module):
    """Sample-dependent gating to fuse graph, temporal, and statistical representations."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(dim * 3, 3)

    def forward(self, h_graph, h_temp, h_stat):
        concat = torch.cat([h_graph, h_temp, h_stat], dim=-1)
        weights = torch.softmax(self.gate(concat), dim=-1)
        w1, w2, w3 = weights.unbind(dim=-1)
        return w1.unsqueeze(-1) * h_graph + w2.unsqueeze(-1) * h_temp + w3.unsqueeze(-1) * h_stat


class SpatioTemporalEncoder(nn.Module):
    """
    Fused spatio-temporal encoder: graph + GRU + MLP with gating.

    Accepts per-sample inputs; the batch-wise interaction graph is constructed
    externally and passed as (x_node, edge_index).
    """

    def __init__(self, stat_dim: int, temporal_dim: int, hidden_dim: int, latent_dim: int,
                 gru_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.graph_enc = GraphEncoder(node_dim=latent_dim, out_dim=latent_dim)
        self.temp_enc = TemporalEncoder(input_dim=temporal_dim, hidden_dim=latent_dim,
                                        num_layers=gru_layers)
        self.stat_enc = StatEncoder(input_dim=stat_dim, hidden_dim=hidden_dim, out_dim=latent_dim)
        self.gating = GatingFusion(dim=latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = latent_dim

    def forward(self, x_stat, x_temp, h_graph):
        """
        Parameters
        ----------
        x_stat   : (B, stat_dim)
        x_temp   : (B, T, temporal_dim)
        h_graph  : (B, latent_dim)  pre-computed node embeddings from GraphEncoder
        """
        h_s = self.stat_enc(x_stat)
        h_t = self.temp_enc(x_temp)
        h = self.gating(h_graph, h_t, h_s)
        return self.dropout(h)
