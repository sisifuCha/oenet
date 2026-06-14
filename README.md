# OE-Net

**OE-Net: An Online Elastic Learning Framework for Evolving Network Intrusion Detection**

## Setup

```bash
pip install -r requirements.txt
```

## Data Preparation

Download the datasets and place them under `data/raw/`:

- `data/raw/CIC-IDS2018/`
- `data/raw/TON_IoT/`
- `data/raw/UNSW-NB15/`

Then implement the `load()` methods in `data/datasets.py` to parse each dataset into
`(X_stat, X_temp, X_meta, y, timestamps)` arrays sorted in chronological order.

## Run OE-Net

```bash
python train.py --config configs/cicids2018.yaml
python train.py --config configs/ton_iot.yaml
python train.py --config configs/unsw_nb15.yaml
```

## Run Baselines

```bash
python run_baselines.py --config configs/cicids2018.yaml --baselines ER iCaRL FixMatch SSIL
```

## Repository Structure

```
oenet/
├── configs/            # Per-dataset hyperparameter configs
├── data/               # Dataset loaders, stream iterator, normalizer
├── memory/             # Density-guided micro-cluster prototype memory
├── models/             # Spatio-temporal encoder (graph + GRU + MLP) and OENet
├── methods/
│   ├── oenet_trainer.py      # OE-Net online update loop
│   └── baselines/            # ER, iCaRL, FixMatch, SSIL
├── utils/              # Metrics (AA/FM/MR), MMD, feature augmentations
├── train.py            # OE-Net entry point
└── run_baselines.py    # Baselines entry point
```

## Metrics

| Metric | Description |
|--------|-------------|
| AA | Average Accuracy across all online evaluation checkpoints |
| FM | Forgetting Measure: average per-class recall drop from peak to final |
| MR | Minority Recall: macro recall over minority attack classes |
