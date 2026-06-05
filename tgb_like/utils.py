from __future__ import annotations

import json
import os
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def add_inverse_quadruples(df: pd.DataFrame, num_rels: int | None = None) -> pd.DataFrame:
    """Mirror TGB's inverse-edge expansion for temporal KG data."""
    if "edge_type" not in df:
        raise ValueError("edge_type is required to add inverse quadruples")

    sources = np.asarray(df["u"], dtype=np.int64)
    destinations = np.asarray(df["i"], dtype=np.int64)
    timestamps = np.asarray(df["ts"], dtype=np.int64)
    edge_idxs = np.asarray(df["idx"], dtype=np.int64)
    weights = np.asarray(df["w"], dtype=np.int64)
    edge_type = np.asarray(df["edge_type"], dtype=np.int64)

    if num_rels is None:
        num_rels = int(edge_type.max()) + 1
    else:
        num_rels = int(num_rels)
    if num_rels <= int(edge_type.max()):
        raise ValueError("num_rels must be greater than every observed edge_type")
    inv_edge_type = edge_type + num_rels

    all_sources = np.concatenate([sources, destinations])
    all_destinations = np.concatenate([destinations, sources])
    all_timestamps = np.concatenate([timestamps, timestamps])
    all_edge_idxs = np.concatenate([edge_idxs, edge_idxs + edge_idxs.max() + 1])
    all_weights = np.concatenate([weights, weights])
    all_edge_types = np.concatenate([edge_type, inv_edge_type])

    return pd.DataFrame(
        {
            "u": all_sources,
            "i": all_destinations,
            "ts": all_timestamps,
            "label": np.ones(all_timestamps.shape[0], dtype=np.int64),
            "idx": all_edge_idxs,
            "w": all_weights,
            "edge_type": all_edge_types,
        }
    )


def save_pkl(obj: Any, fname: str | Path) -> None:
    path = Path(fname)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_pkl(fname: str | Path) -> Any:
    with Path(fname).open("rb") as handle:
        return pickle.load(handle)


def save_json(obj: Any, fname: str | Path) -> None:
    path = Path(fname)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def set_random_seed(random_seed: int) -> None:
    random.seed(random_seed)
    np.random.seed(random_seed)
    os.environ["PYTHONHASHSEED"] = str(random_seed)
    try:
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass
    print(f"INFO: fixed random seed: {random_seed}")


def split_by_time(data: np.ndarray) -> list[np.ndarray]:
    """Split quadruples into temporally ordered snapshots, returning (src, rel, dst)."""
    timesteps = list(set(data[:, 3]))
    timesteps.sort()
    snapshot_list: list[np.ndarray] = [None] * len(timesteps)  # type: ignore[list-item]
    for index, ts in enumerate(timesteps):
        mask = np.where(data[:, 3] == ts)[0]
        snapshot_list[index] = data[mask, :3].astype(np.int64, copy=False)
    return snapshot_list
