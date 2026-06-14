"""
Run all baselines (ER, iCaRL, FixMatch, SSIL) on a dataset.
Uses identical stream order, label indices, batch size, and evaluation schedule as OE-Net.
"""
import argparse
import copy
import json
import os
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data import load_dataset, OnlineStream
from data.preprocessing import OnlineNormalizer
from methods.baselines import ERTrainer, iCaRLTrainer, FixMatchTrainer, SSILTrainer
from utils import MetricsTracker


# ---------------------------------------------------------------------------
# Shared MLP backbone used by all baselines
# ---------------------------------------------------------------------------

def _make_mlp(in_dim: int, num_classes: int, hidden: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(hidden // 2, num_classes),
    )


BASELINE_FACTORY = {
    "ER":       (ERTrainer,       "IL"),
    "iCaRL":    (iCaRLTrainer,    "IL"),
    "FixMatch": (FixMatchTrainer, "SSL"),
    "SSIL":     (SSILTrainer,     "IL+SSL"),
}


# ---------------------------------------------------------------------------
# Single-seed baseline run
# ---------------------------------------------------------------------------

def run_baseline_seed(
    name: str,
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
    stat_dim = X_stat.shape[1]

    stream = OnlineStream(
        X_stat, X_temp, X_meta, y,
        batch_size=cfg["stream"]["batch_size"],
        label_ratio=cfg["stream"]["label_ratio"],
        calib_size=calib_size,
        seed=seed,
    )

    model = _make_mlp(stat_dim, num_classes)
    TrainerCls, _ = BASELINE_FACTORY[name]
    trainer = TrainerCls(model, cfg, device)
    tracker = MetricsTracker()

    eval_interval = cfg["stream"]["eval_interval"]
    batch_size = cfg["stream"]["batch_size"]

    samples_seen = 0
    checkpoint_idx = 0
    all_preds, all_labels = [], []
    running_loss = 0.0
    batch_count = 0
    latencies = []

    bar = tqdm(stream, desc=f"{name} s={seed}", dynamic_ncols=True, disable=not verbose)

    for batch in bar:
        x_stat, x_temp, x_meta, y_batch, labeled_mask = batch

        preds = trainer.predict(x_stat, x_temp, x_meta)
        all_preds.append(preds)
        all_labels.append(y_batch)
        tracker.update_labeled_freq(y_batch[labeled_mask])

        samples_seen += len(y_batch)

        if samples_seen % eval_interval < batch_size:
            y_buf = np.concatenate(all_labels)
            p_buf = np.concatenate(all_preds)
            tracker.record_checkpoint(y_buf, p_buf)
            if verbose:
                aa = tracker.average_accuracy()
                fm = tracker.forgetting_measure()
                tqdm.write(f"  [{name} ckpt {checkpoint_idx:03d}] "
                           f"samples={samples_seen:,}  AA={aa*100:.2f}%  FM={fm*100:.2f}%")
            checkpoint_idx += 1
            all_preds, all_labels = [], []

        t0 = time.perf_counter()
        info = trainer.update(x_stat, x_temp, x_meta, y_batch, labeled_mask)
        latencies.append(time.perf_counter() - t0)

        running_loss += info.get("loss", 0.0)
        batch_count += 1

        if batch_count % 20 == 0:
            bar.set_postfix(loss=f"{running_loss/20:.4f}")
            running_loss = 0.0

    if all_labels:
        tracker.record_checkpoint(np.concatenate(all_labels), np.concatenate(all_preds))

    results = tracker.summary()
    if latencies:
        results["latency_ms"] = round(np.mean(latencies) * 1000, 2)
        results["throughput_flows_per_s"] = round(cfg["stream"]["batch_size"] / np.mean(latencies), 0)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run IDS baselines on a streaming benchmark.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--baselines", nargs="+", default=list(BASELINE_FACTORY.keys()),
                        help="Which baselines to run (default: all).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--out", default=None, help="Write results JSON to this path.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    n_seeds = args.seeds or cfg.get("num_seeds", 5)

    print(f"Dataset : {cfg['dataset']}")
    print(f"Device  : {device}")
    print(f"Baselines: {args.baselines}")
    print(f"Seeds   : {n_seeds}")
    print("-" * 60)

    # Load & normalize data once, shared across all baselines and seeds
    dataset = load_dataset(cfg["dataset"], cfg["data_root"])
    X_stat, X_temp, X_meta, y, _ = dataset.load()

    calib_size = 5000
    norm = OnlineNormalizer()
    X_stat[:calib_size] = norm.fit_transform(X_stat[:calib_size])
    X_stat[calib_size:] = norm.transform(X_stat[calib_size:])

    all_method_results = {}

    for name in args.baselines:
        if name not in BASELINE_FACTORY:
            print(f"[WARN] Unknown baseline '{name}', skipping.")
            continue

        print(f"\n{'='*60}\n{name}\n{'='*60}")
        seed_results = []
        for seed in range(n_seeds):
            r = run_baseline_seed(
                name, cfg, seed, X_stat, X_temp, X_meta, y, device,
                verbose=not args.quiet,
            )
            seed_results.append(r)
            print(f"  seed={seed}  AA={r['AA']*100:.2f}%  "
                  f"FM={r['FM']*100:.2f}%  MR={r['MR']*100:.2f}%")

        aa = np.array([r["AA"] for r in seed_results]) * 100
        fm = np.array([r["FM"] for r in seed_results]) * 100
        mr = np.array([r["MR"] for r in seed_results]) * 100

        all_method_results[name] = {
            "type": BASELINE_FACTORY[name][1],
            "AA_mean": round(float(aa.mean()), 3),
            "AA_std":  round(float(aa.std()),  3),
            "FM_mean": round(float(fm.mean()), 3),
            "FM_std":  round(float(fm.std()),  3),
            "MR_mean": round(float(mr.mean()), 3),
            "MR_std":  round(float(mr.std()),  3),
            "per_seed": seed_results,
        }

    # ---- Summary table -------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"{'Method':<12} {'Type':<8} {'AA':>12} {'FM':>12} {'MR':>12}")
    print(f"{'-'*70}")
    for name, res in all_method_results.items():
        aa_s = f"{res['AA_mean']:.1f}±{res['AA_std']:.1f}"
        fm_s = f"{res['FM_mean']:.1f}±{res['FM_std']:.1f}"
        mr_s = f"{res['MR_mean']:.1f}±{res['MR_std']:.1f}"
        print(f"{name:<12} {res['type']:<8} {aa_s:>12} {fm_s:>12} {mr_s:>12}")
    print(f"{'='*70}")

    if args.out:
        out_data = {
            "dataset": cfg["dataset"],
            "n_seeds": n_seeds,
            "baselines": all_method_results,
        }
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"\nResults saved → {args.out}")


if __name__ == "__main__":
    main()
