"""
Ablation study: evaluate contributions of each OE-Net component on CIC-IDS2018.

Variants
--------
full             : OE-Net (all components)
no_elastic       : fixed λ_pseudo = λ_replay = 0.5 (no MMD/uncertainty modulation)
no_clustering    : disable prototype memory → no replay, no CMC/PMC
no_pseudo        : supervised loss only (no pseudo-labeling at all)
no_multimodal    : stat-only encoder (no graph branch, no GRU branch)
"""
import argparse
import copy
import json
import os
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import load_dataset, OnlineStream
from data.preprocessing import OnlineNormalizer
from models import OENet
from memory import MicroClusterMemory
from methods import OENetTrainer
from utils import MetricsTracker


# ---------------------------------------------------------------------------
# Variant: no elastic controller
# ---------------------------------------------------------------------------

class OENetNoElasticTrainer(OENetTrainer):
    """Fix λ_pseudo and λ_replay to their base values; ignore uncertainty and MMD."""

    def update(self, x_stat, x_temp, x_meta, y, labeled_mask):
        info = super().update(x_stat, x_temp, x_meta, y, labeled_mask)
        # The elastic update already happened inside super(); here we re-run with
        # a patched config that keeps lambdas fixed. Easier: patch cfg at init time.
        return info


def _cfg_no_elastic(cfg):
    c = copy.deepcopy(cfg)
    # Set alpha to 0 so elastic term contributes nothing → λ stays at base
    c["elastic"]["alpha_pseudo"] = 0.0
    c["elastic"]["alpha_replay"] = 0.0
    return c


# ---------------------------------------------------------------------------
# Variant: no stream clustering (no prototype memory → no replay)
# ---------------------------------------------------------------------------

class OENetNoClustering(OENetTrainer):
    def update(self, x_stat, x_temp, x_meta, y, labeled_mask):
        # Temporarily disable memory and replay by providing an empty sample
        orig_sample = self.memory.sample_replay

        def _null_sample(rng):
            return None, None

        self.memory.sample_replay = _null_sample
        info = super().update(x_stat, x_temp, x_meta, y, labeled_mask)
        self.memory.sample_replay = orig_sample
        return info


# ---------------------------------------------------------------------------
# Variant: no pseudo-labeling
# ---------------------------------------------------------------------------

class OENetNoPseudo(OENetTrainer):
    def update(self, x_stat, x_temp, x_meta, y, labeled_mask):
        # Force all unlabeled samples to be discarded by setting conf_thr = 2.0
        orig = self.conf_thr
        self.conf_thr = 2.0
        info = super().update(x_stat, x_temp, x_meta, y, labeled_mask)
        self.conf_thr = orig
        return info


# ---------------------------------------------------------------------------
# Variant: stat-only encoder (no graph, no GRU)
# ---------------------------------------------------------------------------

class StatOnlyEncoder(nn.Module):
    """MLP over stat features only; drops graph and temporal branches."""

    def __init__(self, stat_dim: int, hidden_dim: int, latent_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(stat_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.out_dim = latent_dim
        # Stub attributes referenced by OENetTrainer
        self.graph_enc = None

    def forward(self, x_stat, x_temp, h_graph):
        return self.net(x_stat)


class OENetStatOnly(OENet):
    def __init__(self, num_classes, ema_momentum, stat_dim, latent_dim, hidden_dim, dropout, **kw):
        nn.Module.__init__(self)
        self.student = StatOnlyEncoder(stat_dim, hidden_dim, latent_dim, dropout)
        import copy as _copy
        self.anchor = _copy.deepcopy(self.student)
        for p in self.anchor.parameters():
            p.requires_grad_(False)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(latent_dim, num_classes),
        )
        self.num_classes = num_classes
        self.ema_momentum = ema_momentum

    def encode_student(self, x_stat, x_temp, h_graph):
        return self.student(x_stat, x_temp, h_graph)

    @torch.no_grad()
    def encode_anchor(self, x_stat, x_temp, h_graph):
        return self.anchor(x_stat, x_temp, h_graph)

    def forward(self, x_stat, x_temp, h_graph):
        emb = self.encode_student(x_stat, x_temp, h_graph)
        return self.classify(emb), emb

    def update_ema(self):
        m = self.ema_momentum
        for sp, ap in zip(self.student.parameters(), self.anchor.parameters()):
            ap.data.mul_(m).add_(sp.data * (1 - m))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _make_variant(name: str, cfg: dict, num_classes: int, device: torch.device):
    enc = cfg["encoder"]
    base_model = OENet(
        num_classes=num_classes,
        ema_momentum=cfg["optimizer"]["ema_momentum"],
        stat_dim=enc["stat_dim"],
        temporal_dim=enc["temporal_dim"],
        hidden_dim=enc["hidden_dim"],
        latent_dim=enc["latent_dim"],
        gru_layers=enc["gru_layers"],
        dropout=enc["dropout"],
    )
    memory = MicroClusterMemory(
        latent_dim=enc["latent_dim"],
        max_clusters=cfg["memory"]["max_clusters"],
        radius=cfg["memory"]["radius"],
        promote_threshold=cfg["memory"]["promote_threshold"],
        decay_rate=cfg["memory"]["decay_rate"],
        replay_size=cfg["memory"]["replay_size"],
    )

    if name == "full":
        return OENetTrainer(base_model, memory, cfg, device)
    elif name == "no_elastic":
        return OENetTrainer(base_model, memory, _cfg_no_elastic(cfg), device)
    elif name == "no_clustering":
        return OENetNoClustering(base_model, memory, cfg, device)
    elif name == "no_pseudo":
        return OENetNoPseudo(base_model, memory, cfg, device)
    elif name == "no_multimodal":
        stat_model = OENetStatOnly(
            num_classes=num_classes,
            ema_momentum=cfg["optimizer"]["ema_momentum"],
            stat_dim=enc["stat_dim"],
            latent_dim=enc["latent_dim"],
            hidden_dim=enc["hidden_dim"],
            dropout=enc["dropout"],
        )
        return OENetTrainer(stat_model, memory, cfg, device)
    else:
        raise ValueError(f"Unknown variant: {name}")


VARIANTS = ["full", "no_elastic", "no_clustering", "no_pseudo", "no_multimodal"]

VARIANT_LABELS = {
    "full":           "OE-Net (Full)",
    "no_elastic":     "w/o Elastic Controller",
    "no_clustering":  "w/o Stream Clustering",
    "no_pseudo":      "w/o Uncertainty Pseudo-Labeling",
    "no_multimodal":  "w/o Multi-Modal Encoding",
}


# ---------------------------------------------------------------------------
# Single seed × variant run
# ---------------------------------------------------------------------------

def run_variant_seed(
    variant: str,
    cfg: dict,
    seed: int,
    X_stat: np.ndarray,
    X_temp: np.ndarray,
    X_meta: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    verbose: bool = True,
) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    calib_size = 5000
    num_classes = int(y.max()) + 1

    # Auto-fix encoder dims
    actual_stat = X_stat.shape[1]
    actual_temp = X_temp.shape[1]
    cfg["encoder"]["stat_dim"] = actual_stat
    cfg["encoder"]["temporal_dim"] = actual_temp

    stream = OnlineStream(
        X_stat, X_temp, X_meta, y,
        batch_size=cfg["stream"]["batch_size"],
        label_ratio=cfg["stream"]["label_ratio"],
        calib_size=calib_size,
        seed=seed,
    )

    trainer = _make_variant(variant, cfg, num_classes, device)
    tracker = MetricsTracker()

    eval_interval = cfg["stream"]["eval_interval"]
    batch_size = cfg["stream"]["batch_size"]
    samples_seen = 0
    all_preds, all_labels = [], []

    bar = tqdm(stream, desc=f"{variant} s={seed}", dynamic_ncols=True, disable=not verbose)
    for batch in bar:
        x_stat, x_temp, x_meta, y_batch, labeled_mask = batch

        preds = trainer.predict(x_stat, x_temp, x_meta)
        all_preds.append(preds)
        all_labels.append(y_batch)
        tracker.update_labeled_freq(y_batch[labeled_mask])

        samples_seen += len(y_batch)
        if samples_seen % eval_interval < batch_size:
            tracker.record_checkpoint(np.concatenate(all_labels), np.concatenate(all_preds))
            all_preds, all_labels = [], []

        trainer.update(x_stat, x_temp, x_meta, y_batch, labeled_mask)

    if all_labels:
        tracker.record_checkpoint(np.concatenate(all_labels), np.concatenate(all_preds))

    return tracker.summary()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="OE-Net ablation study.")
    parser.add_argument("--config", default="configs/cicids2018.yaml")
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Seeds per variant (default 3 for faster ablation).")
    parser.add_argument("--out", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)

    print(f"Ablation on {cfg['dataset']}  |  variants={args.variants}  seeds={args.seeds}")
    print("-" * 70)

    dataset = load_dataset(cfg["dataset"], cfg["data_root"])
    X_stat, X_temp, X_meta, y, _ = dataset.load()

    calib_size = 5000
    norm = OnlineNormalizer()
    X_stat[:calib_size] = norm.fit_transform(X_stat[:calib_size])
    X_stat[calib_size:] = norm.transform(X_stat[calib_size:])

    all_variant_results = {}

    for variant in args.variants:
        print(f"\n[Variant] {VARIANT_LABELS.get(variant, variant)}")
        seed_results = []
        for seed in range(args.seeds):
            r = run_variant_seed(
                variant, cfg, seed, X_stat, X_temp, X_meta, y, device,
                verbose=not args.quiet,
            )
            seed_results.append(r)

        aa = np.array([r["AA"] for r in seed_results]) * 100
        fm = np.array([r["FM"] for r in seed_results]) * 100
        mr = np.array([r["MR"] for r in seed_results]) * 100
        all_variant_results[variant] = {
            "label": VARIANT_LABELS.get(variant, variant),
            "AA_mean": round(float(aa.mean()), 2),
            "FM_mean": round(float(fm.mean()), 2),
            "MR_mean": round(float(mr.mean()), 2),
        }
        print(f"  -> AA={aa.mean():.1f}  FM={fm.mean():.1f}  MR={mr.mean():.1f}")

    # ---- Ablation table (matches Table 3 in paper) --------------------------
    print(f"\n{'='*70}")
    print(f"{'Model Variant':<38} {'AA (%)':>8} {'FM (%)':>8} {'MR (%)':>8}")
    print(f"{'-'*70}")
    for variant in args.variants:
        res = all_variant_results[variant]
        print(f"{res['label']:<38} {res['AA_mean']:>8.1f} {res['FM_mean']:>8.1f} {res['MR_mean']:>8.1f}")
    print(f"{'='*70}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(all_variant_results, f, indent=2)
        print(f"\nAblation results saved → {args.out}")


if __name__ == "__main__":
    main()
