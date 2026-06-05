from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthetic.negative_sampling import TKGNegativeEdgeGenerator, TKGNegativeEdgeSampler
from tgb_like.utils import add_inverse_quadruples


class SyntheticLinkPropPredDataset:
    """Minimal TGB-like dataset wrapper for cached synthetic TKG data."""

    def __init__(
        self,
        artifact_dir: str | Path,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        name: str = "tkgl-synthetic",
    ) -> None:
        self.name = name
        self.metric = "mrr"
        self.artifact_dir = Path(artifact_dir)
        self.dir_name = self.artifact_dir.name
        self.meta_path = self.artifact_dir / "metadata.json"
        self.raw_csv_path = self.artifact_dir / f"{self.dir_name}_edgelist.csv"
        self.val_ns_path = self.artifact_dir / f"{self.dir_name}_val_ns.pkl"
        self.test_ns_path = self.artifact_dir / f"{self.dir_name}_test_ns.pkl"
        self._val_ratio = float(val_ratio)
        self._test_ratio = float(test_ratio)

        self._node_feat = None
        self._edge_feat = None
        self._full_data: dict[str, np.ndarray] | None = None
        self._edge_type: np.ndarray | None = None
        self._train_mask: np.ndarray | None = None
        self._val_mask: np.ndarray | None = None
        self._test_mask: np.ndarray | None = None

        self._metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.pre_process()

        self.ns_sampler = TKGNegativeEdgeSampler(
            dataset_name=self.name,
            first_dst_id=int(self.full_data["destinations"].min()),
            last_dst_id=int(self.full_data["destinations"].max()),
            strategy="time-filtered",
        )

    def pre_process(self) -> None:
        df = pd.read_csv(self.raw_csv_path)
        df = add_inverse_quadruples(df, num_rels=int(self._metadata["num_relations"]))

        sources = np.asarray(df["u"], dtype=np.int64)
        destinations = np.asarray(df["i"], dtype=np.int64)
        timestamps = np.asarray(df["ts"], dtype=np.int64)
        edge_idxs = np.asarray(df["idx"], dtype=np.int64)
        weights = np.asarray(df["w"], dtype=np.int64)
        edge_type = np.asarray(df["edge_type"], dtype=np.int64)

        self._edge_type = edge_type
        self._full_data = {
            "sources": sources,
            "destinations": destinations,
            "timestamps": timestamps,
            "edge_idxs": edge_idxs,
            "edge_feat": weights,
            "w": weights,
            "edge_label": np.ones(len(df), dtype=np.int64),
            "edge_type": edge_type,
        }

        train_mask, val_mask, test_mask = self.generate_splits(
            self._full_data,
            val_ratio=self._val_ratio,
            test_ratio=self._test_ratio,
        )
        self._train_mask = train_mask
        self._val_mask = val_mask
        self._test_mask = test_mask

        self._ensure_negative_samples()

    def _ensure_negative_samples(self) -> None:
        if self._full_data is None:
            raise ValueError("Dataset must be preprocessed before generating negatives")

        generator = TKGNegativeEdgeGenerator(dataset_name=self.name)
        val_edges = self._edges_for_mask(self.val_mask)
        test_edges = self._edges_for_mask(self.test_mask)
        generator.generate_negative_samples(val_edges, "val", self.val_ns_path)
        generator.generate_negative_samples(test_edges, "test", self.test_ns_path)

    def _edges_for_mask(self, mask: np.ndarray) -> np.ndarray:
        if self._full_data is None:
            raise ValueError("Dataset must be preprocessed before accessing edges")
        return np.stack(
            [
                self._full_data["sources"][mask],
                self._full_data["destinations"][mask],
                self._full_data["timestamps"][mask],
                self._full_data["edge_type"][mask],
            ],
            axis=1,
        )

    def generate_splits(
        self,
        full_data: dict[str, Any],
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        val_time, test_time = list(
            np.quantile(
                full_data["timestamps"],
                [(1 - val_ratio - test_ratio), (1 - test_ratio)],
            )
        )
        timestamps = full_data["timestamps"]
        train_mask = timestamps <= val_time
        val_mask = np.logical_and(timestamps <= test_time, timestamps > val_time)
        test_mask = timestamps > test_time
        return train_mask, val_mask, test_mask

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def eval_metric(self) -> str:
        return self.metric

    @property
    def negative_sampler(self) -> TKGNegativeEdgeSampler:
        return self.ns_sampler

    def load_val_ns(self) -> None:
        self.ns_sampler.load_eval_set(self.val_ns_path, split_mode="val")

    def load_test_ns(self) -> None:
        self.ns_sampler.load_eval_set(self.test_ns_path, split_mode="test")

    @property
    def num_nodes(self) -> int:
        return int(self._metadata["num_entities"])

    @property
    def num_rels(self) -> int:
        return int(self._metadata["num_relations"]) * 2

    @property
    def edge_type(self) -> np.ndarray:
        if self._edge_type is None:
            raise ValueError("Dataset has not been processed yet")
        return self._edge_type

    @property
    def full_data(self) -> dict[str, np.ndarray]:
        if self._full_data is None:
            raise ValueError("Dataset has not been processed yet")
        return self._full_data

    @property
    def train_mask(self) -> np.ndarray:
        if self._train_mask is None:
            raise ValueError("Training split hasn't been loaded")
        return self._train_mask

    @property
    def val_mask(self) -> np.ndarray:
        if self._val_mask is None:
            raise ValueError("Validation split hasn't been loaded")
        return self._val_mask

    @property
    def test_mask(self) -> np.ndarray:
        if self._test_mask is None:
            raise ValueError("Test split hasn't been loaded")
        return self._test_mask
