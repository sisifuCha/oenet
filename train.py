import argparse
import copy
import json
import os
import time
import yaml
import numpy as np
import torch
from tqdm import tqdm

from data import load_dataset, OnlineStream
from data.preprocessing import OnlineNormalizer
from models import OENet
from memory import MicroClusterMemory
from methods import OENetTrainer
from utils import MetricsTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_dim(cfg: dict, X_stat: np.ndarray, X_temp: np.ndarray, key: str) -> dict:
    """Override encoder dims with actual data dims to avoid config mismatch."""
    cfg = copy.deepcopy(cfg)
    actual_stat = X_stat.shape[1]
    actual_temp = X_temp.shape[1]
    if actual_stat != cfg["encoder"]["stat_dim"]:
        print(f"  [dim] stat_dim {cfg['encoder']['stat_dim']} → {actual_stat} (from data)")
        cfg["encoder"]["stat_dim"] = actual_stat
    if actual_temp != cfg["encoder"]["temporal_dim"]:
        print(f"  [dim] temporal_dim {cfg['encoder']['temporal_dim']} → {actual_temp} (from data)")
        cfg["encoder"]["temporal_dim"] = actual_temp
    return cfg


def _make_model(cfg: dict, num_classes: int) -> OENet:
    enc = cfg["encoder"]
    return OENet(
        num_classes=num_classes,
        ema_momentum=cfg["optimizer"]["ema_momentum"],
        stat_dim=enc["stat_dim"],
        temporal_dim=enc["temporal_dim"],
        hidden_dim=enc["hidden_dim"],
        latent_dim=enc["latent_dim"],
        gru_layers=enc["gru_layers"],
        dropout=enc["dropout"],
    )


def _make_memory(cfg: dict) -> MicroClusterMemory:
    mc = cfg["memory"]
    return MicroClusterMemory(
        latent_dim=cfg["encoder"]["latent_dim"],
        max_clusters=mc["max_clusters"],
        radius=mc["radius"],
        promote_threshold=mc["promote_threshold"],
        decay_rate=mc["decay_rate"],
        replay_size=mc["replay_size"],
    )


def _save_checkpoint(model: OENet, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


# ---------------------------------------------------------------------------
# Single-seed run
# ---------------------------------------------------------------------------

def run_one_seed(cfg: dict, seed: int, device: torch.device,
                 save_dir: str | None = None, verbose: bool = True) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- Data ---------------------------------------------------------------
    dataset = load_dataset(cfg["dataset"], cfg["data_root"])
    X_stat, X_temp, X_meta, y, timestamps = dataset.load()

    calib_size = 5000
    norm = OnlineNormalizer()
    X_stat[:calib_size] = norm.fit_transform(X_stat[:calib_size])
    X_stat[calib_size:] = norm.transform(X_stat[calib_size:])

    cfg = _resolve_dim(cfg, X_stat, X_temp, "encoder")
    num_classes = int(y.max()) + 1

    stream = OnlineStream(
        X_stat, X_temp, X_meta, y,
        batch_size=cfg["stream"]["batch_size"],
        label_ratio=cfg["stream"]["label_ratio"],
        calib_size=calib_size,
        seed=seed,
    )

    # ---- Model & trainer ----------------------------------------------------
    model = _make_model(cfg, num_classes)
    memory = _make_memory(cfg)
    trainer = OENetTrainer(model, memory, cfg, device)
    tracker = MetricsTracker()

    # ---- Online loop --------------------------------------------------------
    eval_interval = cfg["stream"]["eval_interval"]
    batch_size = cfg["stream"]["batch_size"]

    samples_seen = 0
    checkpoint_idx = 0
    all_preds, all_labels = [], []
    running_loss = {"loss": 0.0, "L_sup": 0.0, "L_pseudo": 0.0, "L_replay": 0.0}
    batch_count = 0

    # Per-batch latency tracking
    latencies: list[float] = []

    bar = tqdm(stream, desc=f"seed={seed}", dynamic_ncols=True, disable=not verbose)

    for batch in bar:
        x_stat, x_temp, x_meta, y_batch, labeled_mask = batch

        # --- Test before train (prequential) ---------------------------------
        preds = trainer.predict(x_stat, x_temp, x_meta)
        all_preds.append(preds)
        all_labels.append(y_batch)
        tracker.update_labeled_freq(y_batch[labeled_mask])

        samples_seen += len(y_batch)

        # Checkpoint every eval_interval samples
        if samples_seen % eval_interval < batch_size or samples_seen >= (len(stream) * batch_size):
            y_buf = np.concatenate(all_labels)
            p_buf = np.concatenate(all_preds)
            tracker.record_checkpoint(y_buf, p_buf)
            ckpt_aa = tracker.average_accuracy()
            ckpt_fm = tracker.forgetting_measure()
            if verbose:
                tqdm.write(f"  [ckpt {checkpoint_idx:03d}] samples={samples_seen:,}"
                           f"  AA={ckpt_aa*100:.2f}%  FM={ckpt_fm*100:.2f}%"
                           f"  cores={memory.core_count()}")
            if save_dir is not None:
                _save_checkpoint(model, os.path.join(save_dir, f"seed{seed}_ckpt{checkpoint_idx:03d}.pt"))
            checkpoint_idx += 1
            all_preds, all_labels = [], []

        # --- Train -----------------------------------------------------------
        t0 = time.perf_counter()
        info = trainer.update(x_stat, x_temp, x_meta, y_batch, labeled_mask)
        latencies.append(time.perf_counter() - t0)

        for k in running_loss:
            running_loss[k] += info.get(k, 0.0)
        batch_count += 1

        # Update progress bar every 20 batches
        if batch_count % 20 == 0:
            avg = {k: v / 20 for k, v in running_loss.items()}
            bar.set_postfix(
                loss=f"{avg['loss']:.4f}",
                sup=f"{avg['L_sup']:.4f}",
                psl=f"{avg['L_pseudo']:.4f}",
                rep=f"{avg['L_replay']:.4f}",
                λp=f"{info['lam_pseudo']:.2f}",
                λr=f"{info['lam_replay']:.2f}",
            )
            running_loss = {k: 0.0 for k in running_loss}

    # Flush remaining buffer
    if all_labels:
        tracker.record_checkpoint(np.concatenate(all_labels), np.concatenate(all_preds))

    results = tracker.summary()

    # Efficiency stats
    if latencies:
        mean_lat_ms = np.mean(latencies) * 1000
        throughput = cfg["stream"]["batch_size"] / np.mean(latencies)
        results["latency_ms"] = round(mean_lat_ms, 2)
        results["throughput_flows_per_s"] = round(throughput, 0)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train OE-Net on a streaming IDS benchmark.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Override num_seeds from config.")
    parser.add_argument("--save_dir", default=None,
                        help="Directory to save per-checkpoint model weights.")
    parser.add_argument("--out", default=None,
                        help="Path to write JSON results (optional).")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    n_seeds = args.seeds or cfg.get("num_seeds", 5)

    print(f"Dataset : {cfg['dataset']}")
    print(f"Device  : {device}")
    print(f"Seeds   : {n_seeds}")
    print(f"Label % : {cfg['stream']['label_ratio'] * 100:.0f}%")
    print("-" * 60)

    all_results = []
    for seed in range(n_seeds):
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
        r = run_one_seed(cfg, seed, device,
                         save_dir=args.save_dir,
                         verbose=not args.quiet)
        all_results.append(r)
        print(f"  -> AA={r['AA']*100:.2f}%  FM={r['FM']*100:.2f}%  MR={r['MR']*100:.2f}%"
              + (f"  lat={r.get('latency_ms','?')} ms  "
                 f"tput={r.get('throughput_flows_per_s','?')} fl/s"
                 if "latency_ms" in r else ""))

    # Aggregate
    aa  = np.array([r["AA"] for r in all_results]) * 100
    fm  = np.array([r["FM"] for r in all_results]) * 100
    mr  = np.array([r["MR"] for r in all_results]) * 100

    print(f"\n{'='*60}")
    print(f"OE-Net [{cfg['dataset']}]  (n={n_seeds} seeds)")
    print(f"  AA : {aa.mean():.1f} ± {aa.std():.1f}")
    print(f"  FM : {fm.mean():.1f} ± {fm.std():.1f}")
    print(f"  MR : {mr.mean():.1f} ± {mr.std():.1f}")
    if "latency_ms" in all_results[0]:
        lats = np.array([r["latency_ms"] for r in all_results])
        tputs = np.array([r["throughput_flows_per_s"] for r in all_results])
        print(f"  Latency : {lats.mean():.1f} ms/batch")
        print(f"  Throughput : {tputs.mean():.0f} flows/s")
    print(f"{'='*60}")

    if args.out:
        out_data = {
            "dataset": cfg["dataset"],
            "method": "OE-Net",
            "n_seeds": n_seeds,
            "AA_mean": round(float(aa.mean()), 3),
            "AA_std": round(float(aa.std()), 3),
            "FM_mean": round(float(fm.mean()), 3),
            "FM_std": round(float(fm.std()), 3),
            "MR_mean": round(float(mr.mean()), 3),
            "MR_std": round(float(mr.std()), 3),
            "per_seed": all_results,
        }
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"\nResults saved → {args.out}")


if __name__ == "__main__":
    main()
