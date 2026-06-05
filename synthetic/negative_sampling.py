from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from tgb_like.utils import load_pkl, save_pkl


class TKGNegativeEdgeSampler:
    def __init__(
        self,
        dataset_name: str,
        first_dst_id: int,
        last_dst_id: int,
        strategy: str = "time-filtered",
    ) -> None:
        self.dataset_name = dataset_name
        self.eval_set: dict[str, dict | None] = {"val": None, "test": None}
        self.first_dst_id = first_dst_id
        self.last_dst_id = last_dst_id
        self.strategy = strategy

    def load_eval_set(self, fname: str | Path, split_mode: str = "val") -> None:
        if split_mode not in {"val", "test"}:
            raise ValueError("split_mode must be 'val' or 'test'")
        self.eval_set[split_mode] = load_pkl(fname)

    def query_batch(
        self,
        pos_src,
        pos_dst,
        pos_timestamp,
        edge_type,
        split_mode: str = "test",
    ) -> list[np.ndarray]:
        if split_mode not in {"val", "test"}:
            raise ValueError("split_mode must be 'val' or 'test'")
        if self.eval_set[split_mode] is None:
            raise ValueError(f"{split_mode} negatives were not loaded")

        if isinstance(pos_src, torch.Tensor):
            pos_src = pos_src.detach().cpu().numpy()
        if isinstance(pos_dst, torch.Tensor):
            pos_dst = pos_dst.detach().cpu().numpy()
        if isinstance(pos_timestamp, torch.Tensor):
            pos_timestamp = pos_timestamp.detach().cpu().numpy()
        if isinstance(edge_type, torch.Tensor):
            edge_type = edge_type.detach().cpu().numpy()

        pos_src = np.asarray(pos_src)
        pos_dst = np.asarray(pos_dst)
        pos_timestamp = np.asarray(pos_timestamp)
        edge_type = np.asarray(edge_type)
        del pos_dst  # kept for API parity with TGB

        neg_samples: list[np.ndarray] = []
        all_dst = np.arange(self.first_dst_id, self.last_dst_id + 1)
        conflict_dict = self.eval_set[split_mode]
        assert conflict_dict is not None

        for pos_s, pos_t, e_type in zip(pos_src, pos_timestamp, edge_type):
            key = (int(pos_t), int(pos_s), int(e_type))
            if key not in conflict_dict:
                raise ValueError(f"Missing evaluation negatives for query {key}")
            conflict_set = np.asarray(conflict_dict[key], dtype=np.int64)
            filtered_all_dst = np.setdiff1d(all_dst, conflict_set, assume_unique=False)
            neg_samples.append(filtered_all_dst.astype(np.int64, copy=False))
        return neg_samples


class TKGNegativeEdgeGenerator:
    def __init__(
        self,
        dataset_name: str,
        strategy: str = "time-filtered",
        rnd_seed: int = 1,
    ) -> None:
        self.dataset_name = dataset_name
        self.strategy = strategy
        self.rnd_seed = rnd_seed
        np.random.seed(rnd_seed)
        if strategy != "time-filtered":
            raise ValueError("Only 'time-filtered' negatives are supported for synthetic TKG runs")

    def generate_negative_samples(
        self,
        pos_edges: np.ndarray,
        split_mode: str,
        filename: str | Path,
    ) -> None:
        if split_mode not in {"val", "test"}:
            raise ValueError("split_mode must be 'val' or 'test'")
        filename = Path(filename)
        if os.path.exists(filename):
            expected_keys = self._query_keys(pos_edges)
            try:
                existing = load_pkl(filename)
            except Exception as exc:
                print(f"WARNING: failed to load existing '{split_mode}' negatives ({exc}); regenerating")
            else:
                existing_keys = set(existing) if isinstance(existing, dict) else set()
                if existing_keys == expected_keys:
                    print(f"INFO: negative samples for '{split_mode}' already exist")
                    return
                missing = len(expected_keys - existing_keys)
                extra = len(existing_keys - expected_keys)
                print(
                    f"WARNING: existing '{split_mode}' negatives do not match current split "
                    f"({missing} missing keys, {extra} stale keys); regenerating"
                )

        pos_src = pos_edges[:, 0].astype(np.int64)
        pos_dst = pos_edges[:, 1].astype(np.int64)
        pos_timestamp = pos_edges[:, 2].astype(np.int64)
        edge_type = pos_edges[:, 3].astype(np.int64)

        edge_t_dict: dict[tuple[int, int, int], dict[int, int]] = {}
        for pos_s, pos_d, pos_t, e_type in zip(pos_src, pos_dst, pos_timestamp, edge_type):
            key = (int(pos_t), int(pos_s), int(e_type))
            if key not in edge_t_dict:
                edge_t_dict[key] = {int(pos_d): 1}
            else:
                edge_t_dict[key][int(pos_d)] = 1

        conflict_dict = {
            key: np.array(list(dst_dict.keys()), dtype=np.int64)
            for key, dst_dict in edge_t_dict.items()
        }
        save_pkl(conflict_dict, filename)

    @staticmethod
    def _query_keys(pos_edges: np.ndarray) -> set[tuple[int, int, int]]:
        pos_edges = np.asarray(pos_edges)
        return {
            (int(pos_t), int(pos_s), int(e_type))
            for pos_s, _pos_d, pos_t, e_type in pos_edges
        }
