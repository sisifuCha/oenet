import os
import glob
import numpy as np
import pandas as pd
from typing import Tuple, Dict


DATASET_REGISTRY: Dict[str, type] = {}


def register(name):
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def load_dataset(name: str, root: str):
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY)}")
    return DATASET_REGISTRY[name](root)


# ---------------------------------------------------------------------------
# CIC-IDS2018
# ---------------------------------------------------------------------------

_CICIDS_TEMPORAL = [
    'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Active Mean', 'Active Std', 'Active Max', 'Active Min',
]
_CICIDS_META = ['Dst Port', 'Protocol']
_CICIDS_LABEL_COL = 'Label'
_CICIDS_TS_COL = 'Timestamp'

_CICIDS_LABEL_MAP = {
    'Benign': 0,
    'FTP-BruteForce': 1, 'FTP-Patator': 1,
    'SSH-Bruteforce': 2, 'SSH-Patator': 2,
    'DoS attacks-Hulk': 3, 'DoS-Hulk': 3,
    'DoS attacks-SlowHTTPTest': 4, 'DoS-Slowhttptest': 4,
    'DoS attacks-Slowloris': 5, 'DoS-Slowloris': 5,
    'DoS attacks-GoldenEye': 6, 'DoS-GoldenEye': 6,
    'DDoS attacks-LOIC-HTTP': 7, 'DDoS-LOIC-HTTP': 7,
    'DDOS attack-LOIC-UDP': 8, 'DDoS-LOIC-UDP': 8,
    'DDOS attack-HOIC': 9, 'DDoS-HOIC': 9,
    'Bot': 10, 'Botnet': 10,
    'Infilteration': 11, 'Infiltration': 11,
    'Brute Force -Web': 12, 'Web attacks': 12,
    'Brute Force -XSS': 13, 'XSS': 13,
    'SQL Injection': 14,
}


def _cicids_label(s: str) -> int:
    s = str(s).strip()
    return _CICIDS_LABEL_MAP.get(s, _CICIDS_LABEL_MAP.get(s.title(), -1))


@register("cicids2018")
class CICIDS2018Dataset:
    """
    CIC-IDS2018 — CICFlowMeter-generated CSVs.
    Each CSV covers one attack day.  Files are concatenated in chronological
    (filename) order then sorted by Timestamp within each file.

    Expected directory layout::
        data/raw/CIC-IDS2018/
            Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv
            Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv
            ...
    """

    def __init__(self, root: str):
        self.root = root

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        files = sorted(glob.glob(os.path.join(self.root, "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files found under {self.root}")

        chunks = []
        for path in files:
            df = pd.read_csv(path, encoding="utf-8", low_memory=False)
            df.columns = df.columns.str.strip()
            chunks.append(df)
        df = pd.concat(chunks, ignore_index=True)

        # Map labels; drop rows with unknown labels
        df[_CICIDS_LABEL_COL] = df[_CICIDS_LABEL_COL].map(
            lambda x: _CICIDS_LABEL_MAP.get(str(x).strip(), -1)
        )
        df = df[df[_CICIDS_LABEL_COL] >= 0].copy()

        # Sort chronologically
        if _CICIDS_TS_COL in df.columns:
            df[_CICIDS_TS_COL] = pd.to_datetime(df[_CICIDS_TS_COL], errors='coerce')
            df = df.sort_values(_CICIDS_TS_COL).reset_index(drop=True)
            timestamps = (df[_CICIDS_TS_COL] - df[_CICIDS_TS_COL].min()).dt.total_seconds().values
        else:
            timestamps = np.arange(len(df), dtype=np.float32)

        y = df[_CICIDS_LABEL_COL].values.astype(np.int64)

        # Meta (used for graph construction): hash IPs are unavailable in most
        # CICFlowMeter CSVs, so we use Dst Port + Protocol as proxy endpoints.
        meta_raw = df[_CICIDS_META].fillna(0).values.astype(np.int64)
        # Pad to 4 cols: [dst_port, protocol, 0, 0]
        X_meta = np.concatenate([meta_raw, np.zeros((len(df), 2), dtype=np.int64)], axis=1)

        # Temporal features
        X_temp = df[_CICIDS_TEMPORAL].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)

        # Statistical features: all numeric columns except meta, temporal, label, timestamp
        exclude = set(_CICIDS_TEMPORAL + _CICIDS_META + [_CICIDS_LABEL_COL, _CICIDS_TS_COL])
        stat_cols = [c for c in df.columns if c not in exclude and
                     pd.api.types.is_numeric_dtype(df[c])]
        X_stat = df[stat_cols].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)

        print(f"[CIC-IDS2018] N={len(df):,}  stat_dim={X_stat.shape[1]}"
              f"  temporal_dim={X_temp.shape[1]}  classes={len(np.unique(y))}")

        return X_stat, X_temp, X_meta, y, timestamps


# ---------------------------------------------------------------------------
# TON_IoT
# ---------------------------------------------------------------------------

_TONIOT_TEMPORAL = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts']
_TONIOT_META = ['id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p', 'proto']
_TONIOT_LABEL_COL = 'label'
_TONIOT_TYPE_COL = 'type'
_TONIOT_TS_COL = 'ts'

_TONIOT_LABEL_MAP = {
    'normal': 0, 'benign': 0,
    'backdoor': 1,
    'ddos': 2,
    'dos': 3,
    'injection': 4,
    'mitm': 5,
    'password': 6,
    'ransomware': 7,
    'scanning': 8,
    'xss': 9,
}

_TONIOT_PROTO_MAP = {'tcp': 0, 'udp': 1, 'icmp': 2}
_TONIOT_STATE_MAP = {'S0': 0, 'S1': 1, 'SF': 2, 'REJ': 3, 'S2': 4, 'S3': 5,
                     'RSTO': 6, 'RSTR': 7, 'RSTOS0': 8, 'RSTRH': 9, 'SH': 10, 'SHR': 11, 'OTH': 12}


@register("ton_iot")
class TONIoTDataset:
    """
    TON_IoT network traffic dataset (Zeek / Bro log format).
    Expects train_test_network.csv or individual CSV files.

    Expected directory layout::
        data/raw/TON_IoT/
            Train_Test_Network.csv     (or split files)
    """

    def __init__(self, root: str):
        self.root = root

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        candidates = (
            glob.glob(os.path.join(self.root, "*.csv")) +
            glob.glob(os.path.join(self.root, "**/*.csv"), recursive=True)
        )
        if not candidates:
            raise FileNotFoundError(f"No CSV files found under {self.root}")

        chunks = [pd.read_csv(p, low_memory=False) for p in sorted(candidates)]
        df = pd.concat(chunks, ignore_index=True)
        df.columns = df.columns.str.strip().str.lower()

        # Map attack type to integer label
        type_col = _TONIOT_TYPE_COL if _TONIOT_TYPE_COL in df.columns else _TONIOT_LABEL_COL
        df['_y'] = df[type_col].str.lower().str.strip().map(
            lambda x: _TONIOT_LABEL_MAP.get(x, -1)
        )
        df = df[df['_y'] >= 0].copy()

        # Sort chronologically
        if _TONIOT_TS_COL in df.columns:
            df[_TONIOT_TS_COL] = pd.to_numeric(df[_TONIOT_TS_COL], errors='coerce').fillna(0)
            df = df.sort_values(_TONIOT_TS_COL).reset_index(drop=True)
            timestamps = (df[_TONIOT_TS_COL] - df[_TONIOT_TS_COL].min()).values.astype(np.float64)
        else:
            timestamps = np.arange(len(df), dtype=np.float64)

        y = df['_y'].values.astype(np.int64)

        # Encode categorical meta columns
        meta_rows = np.zeros((len(df), 4), dtype=np.int64)
        for i, col in enumerate(['id.orig_h', 'id.resp_h']):
            if col in df.columns:
                cats = pd.Categorical(df[col].fillna('0').astype(str))
                meta_rows[:, i] = cats.codes
        for i, col in enumerate(['id.orig_p', 'id.resp_p']):
            if col in df.columns:
                meta_rows[:, 2 + i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values.astype(np.int64)
        X_meta = meta_rows

        # Encode proto for feature use
        if 'proto' in df.columns:
            df['proto_enc'] = df['proto'].str.lower().map(_TONIOT_PROTO_MAP).fillna(3).astype(np.float32)
        if 'conn_state' in df.columns:
            df['conn_state_enc'] = df['conn_state'].map(_TONIOT_STATE_MAP).fillna(13).astype(np.float32)

        # Temporal features
        temp_avail = [c for c in _TONIOT_TEMPORAL if c in df.columns]
        X_temp = df[temp_avail].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)
        if X_temp.shape[1] < 5:
            pad = np.zeros((len(df), 5 - X_temp.shape[1]), dtype=np.float32)
            X_temp = np.concatenate([X_temp, pad], axis=1)

        # Statistical features: remaining numeric cols
        meta_set = set(_TONIOT_META + [_TONIOT_TS_COL, 'label', 'type', '_y',
                                        'id.orig_h', 'id.resp_h', 'id.orig_p', 'id.resp_p'])
        exclude = meta_set | set(temp_avail)
        stat_cols = [c for c in df.columns if c not in exclude and
                     pd.api.types.is_numeric_dtype(df[c])]
        X_stat = df[stat_cols].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)

        print(f"[TON_IoT] N={len(df):,}  stat_dim={X_stat.shape[1]}"
              f"  temporal_dim={X_temp.shape[1]}  classes={len(np.unique(y))}")

        return X_stat, X_temp, X_meta, y, timestamps


# ---------------------------------------------------------------------------
# UNSW-NB15
# ---------------------------------------------------------------------------

_UNSW_TEMPORAL = ['Sintpkt', 'Dintpkt', 'Sjit', 'Djit', 'tcprtt', 'synack']
_UNSW_META = ['srcip', 'sport', 'dstip', 'dsport', 'proto']
_UNSW_LABEL_COL = 'label'
_UNSW_ATTACK_COL = 'attack_cat'
_UNSW_TS_COL = 'Stime'

_UNSW_ATTACK_MAP = {
    'normal': 0, '-': 0, '': 0,
    'fuzzers': 1,
    'analysis': 2,
    'backdoor': 3, 'backdoors': 3,
    'dos': 4,
    'exploits': 5,
    'generic': 6,
    'reconnaissance': 7,
    'shellcode': 8,
    'worms': 9,
}

_UNSW_PROTO_MAP = {
    'tcp': 0, 'udp': 1, 'icmp': 2, 'arp': 3, 'ospf': 4,
    'igmp': 5, 'gre': 6, 'esp': 7, 'pim': 8,
}
_UNSW_STATE_MAP = {
    'FIN': 0, 'INT': 1, 'CON': 2, 'REQ': 3, 'RST': 4,
    'CLO': 5, 'ECO': 6, 'URH': 7, 'TXD': 8, 'no': 9,
}
_UNSW_SERVICE_MAP = {
    '-': 0, 'dns': 1, 'http': 2, 'smtp': 3, 'ftp-data': 4,
    'ftp': 5, 'ssh': 6, 'pop3': 7, 'ssl': 8, 'dhcp': 9,
    'snmp': 10, 'irc': 11, 'radius': 12,
}


@register("unsw_nb15")
class UNSWNb15Dataset:
    """
    UNSW-NB15 network intrusion dataset.

    Expected directory layout::
        data/raw/UNSW-NB15/
            UNSW_NB15_training-set.csv
            UNSW_NB15_testing-set.csv
        (or any *.csv files in the directory)
    """

    def __init__(self, root: str):
        self.root = root

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        files = sorted(glob.glob(os.path.join(self.root, "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files found under {self.root}")

        chunks = [pd.read_csv(p, low_memory=False) for p in files]
        df = pd.concat(chunks, ignore_index=True)
        df.columns = df.columns.str.strip()

        # Build integer label from attack_cat if available, else from binary label
        if _UNSW_ATTACK_COL in df.columns:
            df['_y'] = (df[_UNSW_ATTACK_COL].fillna('normal')
                        .str.strip().str.lower()
                        .map(lambda x: _UNSW_ATTACK_MAP.get(x, -1)))
        else:
            df['_y'] = df[_UNSW_LABEL_COL].fillna(0).astype(int)
        df = df[df['_y'] >= 0].copy()

        # Sort chronologically
        if _UNSW_TS_COL in df.columns:
            df[_UNSW_TS_COL] = pd.to_numeric(df[_UNSW_TS_COL], errors='coerce').fillna(0)
            df = df.sort_values(_UNSW_TS_COL).reset_index(drop=True)
            timestamps = (df[_UNSW_TS_COL] - df[_UNSW_TS_COL].min()).values.astype(np.float64)
        else:
            timestamps = np.arange(len(df), dtype=np.float64)

        y = df['_y'].values.astype(np.int64)

        # Encode meta for graph construction
        meta_rows = np.zeros((len(df), 4), dtype=np.int64)
        for i, col in enumerate(['srcip', 'dstip']):
            if col in df.columns:
                cats = pd.Categorical(df[col].fillna('0').astype(str))
                meta_rows[:, i] = cats.codes
        for i, col in enumerate(['sport', 'dsport']):
            if col in df.columns:
                meta_rows[:, 2 + i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values.astype(np.int64)
        X_meta = meta_rows

        # Encode categorical columns that go into stat features
        if 'proto' in df.columns:
            df['proto_enc'] = df['proto'].str.lower().map(_UNSW_PROTO_MAP).fillna(len(_UNSW_PROTO_MAP)).astype(np.float32)
        if 'state' in df.columns:
            df['state_enc'] = df['state'].map(_UNSW_STATE_MAP).fillna(len(_UNSW_STATE_MAP)).astype(np.float32)
        if 'service' in df.columns:
            df['service_enc'] = df['service'].str.lower().map(_UNSW_SERVICE_MAP).fillna(len(_UNSW_SERVICE_MAP)).astype(np.float32)

        # Temporal features
        temp_avail = [c for c in _UNSW_TEMPORAL if c in df.columns]
        X_temp = df[temp_avail].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)
        if X_temp.shape[1] < 6:
            pad = np.zeros((len(df), 6 - X_temp.shape[1]), dtype=np.float32)
            X_temp = np.concatenate([X_temp, pad], axis=1)

        # Statistical features
        raw_meta = set(_UNSW_META + ['srcip', 'dstip', 'sport', 'dsport', 'proto'])
        drop_cols = raw_meta | set(temp_avail) | {_UNSW_LABEL_COL, _UNSW_ATTACK_COL, '_y', _UNSW_TS_COL, 'Ltime'}
        stat_cols = [c for c in df.columns if c not in drop_cols and
                     pd.api.types.is_numeric_dtype(df[c])]
        X_stat = df[stat_cols].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)

        print(f"[UNSW-NB15] N={len(df):,}  stat_dim={X_stat.shape[1]}"
              f"  temporal_dim={X_temp.shape[1]}  classes={len(np.unique(y))}")

        return X_stat, X_temp, X_meta, y, timestamps
