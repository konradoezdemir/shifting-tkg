from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


class EdgeBankModel:
    """Relation-aware EdgeBank adapter for synthetic temporal KG ranking."""

    def __init__(
        self,
        *,
        memory_mode: str,
        window_mode: str,
        memory_span: float,
        learn_through_time: bool,
        repo_path: str | Path | None = None,
    ) -> None:
        self.memory_mode = str(memory_mode)
        self.window_mode = str(window_mode)
        self.memory_span = float(memory_span)
        self.learn_through_time = bool(learn_through_time)
        self.repo_path = self._resolve_repo_path(repo_path)
        self.memory: dict[tuple[int, int, int], int] = {}

    @staticmethod
    def _resolve_repo_path(repo_path: str | Path | None) -> Path:
        root = (
            Path(repo_path)
            if repo_path is not None
            else Path(__file__).resolve().parents[1] / "external" / "DGB"
        )
        expected = root / "EdgeBank" / "link_pred" / "edge_bank_baseline.py"
        if not expected.exists():
            raise FileNotFoundError(
                f"EdgeBank source files were not found under {root}. "
                "Set edgebank.runtime.repo_path if the submodule checkout moved."
            )
        return root

    @staticmethod
    def _edge_key(src: int, rel: int, dst: int) -> tuple[int, int, int]:
        # Relation-aware extension: upstream EdgeBank stores (source, target).
        return int(src), int(rel), int(dst)

    def unlimited_memory(self, quads: np.ndarray) -> dict[tuple[int, int, int], int]:
        mem_edges: dict[tuple[int, int, int], int] = {}
        for src, rel, dst, _ts in quads:
            mem_edges[self._edge_key(src, rel, dst)] = 1
        return mem_edges

    def repetition_based_memory(self, quads: np.ndarray) -> dict[tuple[int, int, int], int]:
        all_seen_edges: Counter[tuple[int, int, int]] = Counter()
        for src, rel, dst, _ts in quads:
            all_seen_edges[self._edge_key(src, rel, dst)] += 1
        if not all_seen_edges:
            return {}
        threshold = float(np.mean(np.asarray(list(all_seen_edges.values()), dtype=np.float64)))
        return {
            edge: 1
            for edge, n_repeats in all_seen_edges.items()
            if n_repeats >= threshold
        }

    def time_window_memory(self, quads: np.ndarray) -> dict[tuple[int, int, int], int]:
        if len(quads) == 0:
            return {}
        timestamps = quads[:, 3]
        if self.window_mode == "fixed":
            window_start_ts = float(np.quantile(timestamps, 1.0 - self.memory_span))
            window_end_ts = float(np.max(timestamps))
        elif self.window_mode == "avg_reoccur":
            edge_timestamps: defaultdict[tuple[int, int, int], list[int]] = defaultdict(list)
            for src, rel, dst, ts in quads:
                # Relation-aware extension: recurrence intervals are per (src, rel, dst).
                edge_timestamps[self._edge_key(src, rel, dst)].append(int(ts))
            sum_t_interval = 0.0
            for ts_list in edge_timestamps.values():
                if len(ts_list) > 1:
                    ts_intervals = [ts_list[idx + 1] - ts_list[idx] for idx in range(len(ts_list) - 1)]
                    sum_t_interval += float(np.mean(ts_intervals))
            avg_t_interval = sum_t_interval / max(len(edge_timestamps), 1)
            window_end_ts = float(np.max(timestamps))
            window_start_ts = window_end_ts - avg_t_interval
        else:
            raise ValueError(f"Unsupported EdgeBank window_mode: {self.window_mode}")

        mem_mask = np.logical_and(timestamps <= window_end_ts, timestamps >= window_start_ts)
        return self.unlimited_memory(quads[mem_mask])

    def build_memory(self, history_quads: np.ndarray) -> dict[tuple[int, int, int], int]:
        if self.memory_mode == "unlim_mem":
            return self.unlimited_memory(history_quads)
        if self.memory_mode == "repeat_freq":
            return self.repetition_based_memory(history_quads)
        if self.memory_mode == "time_window":
            return self.time_window_memory(history_quads)
        raise ValueError(f"Unsupported EdgeBank memory_mode: {self.memory_mode}")

    def fit(self, train_quads: np.ndarray) -> dict[tuple[int, int, int], int]:
        self.memory = self.build_memory(train_quads.astype(np.int64, copy=False))
        return self.memory

    def score_query(
        self,
        query: np.ndarray,
        candidate_nodes: np.ndarray,
        history_quads: np.ndarray | None = None,
    ) -> np.ndarray:
        memory = self.memory if history_quads is None else self.build_memory(history_quads)
        return self.score_query_from_memory(query, candidate_nodes, memory)

    def score_query_from_memory(
        self,
        query: np.ndarray,
        candidate_nodes: np.ndarray,
        memory: dict[tuple[int, int, int], int],
    ) -> np.ndarray:
        src = int(query[0])
        rel = int(query[1])
        return np.asarray(
            [
                float(self._edge_key(src, rel, int(candidate)) in memory)
                for candidate in candidate_nodes
            ],
            dtype=np.float64,
        )

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "memory_mode": self.memory_mode,
            "window_mode": self.window_mode,
            "memory_span": self.memory_span,
            "learn_through_time": self.learn_through_time,
            "memory": [list(edge) for edge in self.memory.keys()],
        }

    def load_checkpoint(self, data: dict[str, Any]) -> None:
        self.memory = {
            self._edge_key(edge[0], edge[1], edge[2]): 1
            for edge in data.get("memory", [])
        }
