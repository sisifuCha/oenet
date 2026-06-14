import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from models.oenet import OENet
from memory.prototype import MicroClusterMemory
from utils.mmd import compute_mmd


def _build_graph(x_meta: np.ndarray, latent_dim: int, device: torch.device):
    """Construct a transient batch-wise directed interaction graph from metadata."""
    # x_meta columns: [src_ip_hash, dst_ip_hash, src_port, dst_port, ...]
    src_ids = x_meta[:, 0].astype(int)
    dst_ids = x_meta[:, 1].astype(int)
    all_ids = np.unique(np.concatenate([src_ids, dst_ids]))
    id_map = {v: i for i, v in enumerate(all_ids)}
    n_nodes = len(all_ids)

    edge_src = np.array([id_map[s] for s in src_ids])
    edge_dst = np.array([id_map[d] for d in dst_ids])
    edge_index = torch.tensor(np.stack([edge_src, edge_dst]), dtype=torch.long, device=device)

    # Trivial node features: one-hot degree placeholder
    x_node = torch.zeros(n_nodes, latent_dim, device=device)

    # Map each flow back to its source node embedding (used as per-sample graph rep)
    flow_node_idx = torch.tensor([id_map[s] for s in src_ids], dtype=torch.long, device=device)

    return x_node, edge_index, flow_node_idx, n_nodes


class OENetTrainer:
    def __init__(self, model: OENet, memory: MicroClusterMemory, cfg: dict, device: torch.device):
        self.model = model.to(device)
        self.memory = memory
        self.cfg = cfg
        self.device = device
        self.rng = np.random.default_rng(cfg.get("seed", 42))

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["optimizer"]["lr"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        )

        ec = cfg["elastic"]
        self.lam0_pseudo = ec["lambda0_pseudo"]
        self.lam0_replay = ec["lambda0_replay"]
        self.alpha_pseudo = ec["alpha_pseudo"]
        self.alpha_replay = ec["alpha_replay"]
        self.lam_min = ec["lambda_min"]
        self.lam_max = ec["lambda_max"]

        pl = cfg["pseudo_label"]
        self.conf_thr = pl["confidence_threshold"]
        self.ent_thr = pl["entropy_threshold"]
        self.max_cand = pl["max_candidates"]
        self.mc_passes = pl["mc_passes"]

        # Snapshot of classifier for replay distillation
        import copy
        self._snapshot = copy.deepcopy(model).to(device)
        for p in self._snapshot.parameters():
            p.requires_grad_(False)

    def _to_tensor(self, arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=self.device)

    def _entropy(self, probs: torch.Tensor) -> torch.Tensor:
        return -(probs * (probs + 1e-9).log()).sum(dim=-1)

    def update(
        self,
        x_stat: np.ndarray,
        x_temp: np.ndarray,
        x_meta: np.ndarray,
        y: np.ndarray,
        labeled_mask: np.ndarray,
    ) -> dict:
        model = self.model
        device = self.device

        x_stat_t = self._to_tensor(x_stat)
        x_temp_t = self._to_tensor(x_temp).unsqueeze(1) if x_temp.ndim == 2 else self._to_tensor(x_temp)

        x_node, edge_index, flow_node_idx, _ = _build_graph(
            x_meta, model.student.out_dim, device
        )

        # Graph embeddings from GraphEncoder
        with torch.no_grad():
            h_graph_nodes = model.student.graph_enc(x_node, edge_index)
        h_graph = h_graph_nodes[flow_node_idx]

        # Anchor embeddings for memory and MMD
        with torch.no_grad():
            h_anchor = model.encode_anchor(x_stat_t, x_temp_t, h_graph)

        # Update prototype memory with labeled embeddings
        if labeled_mask.any():
            model.update_ema()
            self.memory.update(
                h_anchor[labeled_mask].cpu().numpy(),
                y[labeled_mask],
            )

        # Student embeddings
        model.train()
        emb_student = model.encode_student(x_stat_t, x_temp_t, h_graph)

        # --- Supervised loss ---
        L_sup = torch.tensor(0.0, device=device)
        if labeled_mask.any():
            logits_lab = model.classify(emb_student[labeled_mask])
            y_lab = self._to_tensor(y[labeled_mask], dtype=torch.long)
            L_sup = F.cross_entropy(logits_lab, y_lab)

        # --- Pseudo-label selection ---
        L_pseudo = torch.tensor(0.0, device=device)
        unlabeled_mask = ~labeled_mask
        lam_pseudo = self.lam0_pseudo

        if unlabeled_mask.any():
            with torch.no_grad():
                logits_u = model.classify(emb_student[unlabeled_mask].detach())
                probs_u = F.softmax(logits_u, dim=-1)
                conf_u, pred_u = probs_u.max(dim=-1)

            # Pre-filter candidates by confidence
            cand_idx = (conf_u >= self.conf_thr).nonzero(as_tuple=True)[0]
            if len(cand_idx) > self.max_cand:
                cand_idx = cand_idx[:self.max_cand]

            if len(cand_idx) > 0:
                cand_stat = x_stat_t[unlabeled_mask][cand_idx]
                cand_temp = x_temp_t[unlabeled_mask][cand_idx]
                cand_graph = h_graph[unlabeled_mask][cand_idx]

                mc_logits = model.mc_dropout_passes(cand_stat, cand_temp, cand_graph, self.mc_passes)
                mc_probs = F.softmax(mc_logits, dim=-1).mean(dim=0)
                mc_ent = self._entropy(mc_probs)
                mc_conf, mc_pred = mc_probs.max(dim=-1)

                accept = (mc_conf >= self.conf_thr) & (mc_ent < self.ent_thr)
                if accept.any():
                    model.train()
                    acc_stat = cand_stat[accept]
                    acc_temp = cand_temp[accept]
                    acc_graph = cand_graph[accept]
                    pseudo_labels = mc_pred[accept]
                    emb_pseudo = model.encode_student(acc_stat, acc_temp, acc_graph)
                    logits_pseudo = model.classify(emb_pseudo)
                    L_pseudo = F.cross_entropy(logits_pseudo, pseudo_labels)

            # Uncertainty score for elastic weight
            uncertainty = float(self._entropy(F.softmax(logits_u, dim=-1)).mean().item())
            lam_pseudo = float(np.clip(
                self.lam0_pseudo + self.alpha_pseudo * (1.0 - uncertainty),
                self.lam_min, self.lam_max
            ))

        # --- Replay distillation ---
        L_replay = torch.tensor(0.0, device=device)
        lam_replay = self.lam0_replay
        replay_centroids, replay_labels = self.memory.sample_replay(self.rng)

        if replay_centroids is not None:
            proto_t = self._to_tensor(replay_centroids)
            with torch.no_grad():
                snap_logits = self._snapshot.classifier(proto_t)
                snap_probs = F.softmax(snap_logits, dim=-1)

            cur_logits = model.classifier(proto_t)
            cur_log_probs = F.log_softmax(cur_logits, dim=-1)
            L_replay = F.kl_div(cur_log_probs, snap_probs, reduction="batchmean")

            # MMD-based elastic weight
            mmd_val = compute_mmd(h_anchor, proto_t).item()
            lam_replay = float(np.clip(
                self.lam0_replay + self.alpha_replay * mmd_val,
                self.lam_min, self.lam_max
            ))

        loss = L_sup + lam_pseudo * L_pseudo + lam_replay * L_replay

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        model.update_ema()

        return {
            "loss": loss.item(),
            "L_sup": L_sup.item(),
            "L_pseudo": L_pseudo.item(),
            "L_replay": L_replay.item(),
            "lam_pseudo": lam_pseudo,
            "lam_replay": lam_replay,
        }

    @torch.no_grad()
    def predict(self, x_stat, x_temp, x_meta) -> np.ndarray:
        self.model.eval()
        x_stat_t = self._to_tensor(x_stat)
        x_temp_t = self._to_tensor(x_temp).unsqueeze(1) if x_temp.ndim == 2 else self._to_tensor(x_temp)
        x_node, edge_index, flow_node_idx, _ = _build_graph(
            x_meta, self.model.student.out_dim, self.device
        )
        h_graph_nodes = self.model.student.graph_enc(x_node, edge_index)
        h_graph = h_graph_nodes[flow_node_idx]
        logits, _ = self.model(x_stat_t, x_temp_t, h_graph)
        return logits.argmax(dim=-1).cpu().numpy()

    def snapshot_update(self):
        import copy
        self._snapshot = copy.deepcopy(self.model)
        for p in self._snapshot.parameters():
            p.requires_grad_(False)
