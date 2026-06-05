from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix


class CognTKEOptions(dict):
    def __getattr__(self, item: str) -> Any:
        return self[item]


class CognTKEDatasetAdapter:
    """In-memory data object matching the methods CognTKE's TRED_GNN expects."""

    def __init__(
        self,
        *,
        num_entity: int,
        base_num_relation: int,
        train_list: list[np.ndarray],
        valid_list: list[np.ndarray],
        test_list: list[np.ndarray],
    ) -> None:
        self.num_entity = int(num_entity)
        self.num_relation = int(base_num_relation)
        self.num_relation_extended = self.num_relation * 2 + 1
        self.data_splited = [
            snap.astype(np.int64, copy=False)
            for snap in (train_list + valid_list + test_list)
        ]
        self.time_length_train = len(train_list)
        self.time_length_valid = len(valid_list)
        self.time_length_test = len(test_list)
        self.time_length = len(self.data_splited)
        self.graph_extended = self.data_splited
        self.fact_sub_matrix = []
        self.time_filter: dict[int, dict[tuple[int, int], list[int]]] = {}
        for time_idx, snapshot in enumerate(self.data_splited):
            num_fact = snapshot.shape[0]
            self.fact_sub_matrix.append(
                csr_matrix(
                    (np.ones(num_fact), (np.arange(num_fact), snapshot[:, 0])),
                    shape=(num_fact, self.num_entity),
                )
            )
            self.time_filter[time_idx] = {}
            for src, rel, dst in snapshot:
                self.time_filter[time_idx].setdefault((int(src), int(rel)), []).append(int(dst))

    def get_batch(self, time_stamp: int, index) -> np.ndarray:
        return self.data_splited[time_stamp][index]

    def get_neighbors_in_period(self, nodes: np.ndarray, target_timestamp: int, step: int):
        step = min(int(step), int(target_timestamp))
        start_time_stamp = max(int(target_timestamp) - step, 0)
        node_1hot = csr_matrix(
            (np.ones(len(nodes)), (nodes[:, 1], nodes[:, 0])),
            shape=(self.num_entity, nodes.shape[0]),
        )
        edge_list = []
        for i in range(step):
            edge_1hot = self.fact_sub_matrix[start_time_stamp + i].dot(node_1hot)
            edges = np.nonzero(edge_1hot)
            timestamp = np.ones((edges[1].size, 1)) * (step - i)
            edge_list.append(
                np.concatenate(
                    [
                        np.expand_dims(edges[1], 1),
                        self.graph_extended[start_time_stamp + i][edges[0]],
                        timestamp,
                    ],
                    axis=1,
                )
            )

        idd = np.vstack(
            [
                nodes[:, 0],
                nodes[:, 1],
                np.ones(shape=(nodes.shape[0])) * (self.num_relation_extended - 1),
                nodes[:, 1],
                np.zeros(nodes[:, 1].shape),
            ]
        ).T
        edge_list.append(idd)
        sampled_edges = np.concatenate(edge_list, axis=0)
        sampled_edges = torch.LongTensor(sampled_edges).cuda()
        head_nodes, head_index = torch.unique(
            sampled_edges[:, [0, 1]],
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        tail_nodes, tail_index = torch.unique(
            sampled_edges[:, [0, 3]],
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        mask = sampled_edges[:, 2] == (self.num_relation * 2)
        _, old_idx = head_index[mask].sort()
        old_nodes_new_idx = tail_index[mask][old_idx]
        sampled_edges = torch.cat([sampled_edges, head_index.unsqueeze(1), tail_index.unsqueeze(1)], 1)
        sampled_edges[:, [4, 5, 6]] = sampled_edges[:, [5, 6, 4]]
        sampled_edges = sampled_edges.contiguous()
        return tail_nodes, sampled_edges, old_nodes_new_idx


class CognTKEModel(nn.Module):
    """Wrapper that keeps CognTKE's architecture implementation in the sibling repo."""

    def __init__(
        self,
        *,
        data: CognTKEDatasetAdapter,
        repo_path: str | Path | None,
        model_class_name: str,
        model_options: dict[str, Any],
    ) -> None:
        super().__init__()
        model_cls = self._load_model_class(repo_path, model_class_name)
        opts = CognTKEOptions(model_options)
        self.data = data
        self.net = model_cls(data, opts)

    def _load_model_class(self, repo_path: str | Path | None, model_class_name: str):
        root = (
            Path(repo_path)
            if repo_path is not None
            else Path(__file__).resolve().parents[1] / "external" / "CognTKE"
        )
        model_file = root / "models" / "TRED_GNN.py"
        layers_file = root / "models" / "layers.py"
        utils_file = root / "utils.py"
        if not model_file.exists() or not layers_file.exists() or not utils_file.exists():
            raise FileNotFoundError(
                f"CognTKE source files were not found under {root}. "
                "Set cogntke.runtime.repo_path if the submodule checkout moved."
            )

        old_utils = sys.modules.get("utils")
        old_models = sys.modules.get("models")
        old_layers = sys.modules.get("models.layers")
        old_torch_scatter = sys.modules.get("torch_scatter")
        try:
            if importlib.util.find_spec("torch_scatter") is None:
                scatter_mod = types.ModuleType("torch_scatter")

                def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
                    if reduce != "sum":
                        raise NotImplementedError("CognTKE adapter only supports scatter reduce='sum'")
                    if dim != 0:
                        raise NotImplementedError("CognTKE adapter only supports scatter dim=0")
                    if dim_size is None:
                        dim_size = int(index.max().item()) + 1 if index.numel() else 0
                    out_shape = list(src.shape)
                    out_shape[dim] = int(dim_size)
                    out = torch.zeros(*out_shape, dtype=src.dtype, device=src.device)
                    return out.index_add_(dim, index.long(), src)

                scatter_mod.scatter = scatter
                sys.modules["torch_scatter"] = scatter_mod

            utils_spec = importlib.util.spec_from_file_location("_cogntke_utils", utils_file)
            if utils_spec is None or utils_spec.loader is None:
                raise ImportError(f"Could not load CognTKE utils from {utils_file}")
            utils_mod = importlib.util.module_from_spec(utils_spec)
            utils_spec.loader.exec_module(utils_mod)
            sys.modules["utils"] = utils_mod

            models_pkg = types.ModuleType("models")
            models_pkg.__path__ = [str(root / "models")]  # type: ignore[attr-defined]
            sys.modules["models"] = models_pkg

            layers_spec = importlib.util.spec_from_file_location("models.layers", layers_file)
            if layers_spec is None or layers_spec.loader is None:
                raise ImportError(f"Could not load CognTKE layers from {layers_file}")
            layers_mod = importlib.util.module_from_spec(layers_spec)
            sys.modules["models.layers"] = layers_mod
            layers_spec.loader.exec_module(layers_mod)

            model_spec = importlib.util.spec_from_file_location("_cogntke_tred_gnn", model_file)
            if model_spec is None or model_spec.loader is None:
                raise ImportError(f"Could not load CognTKE model from {model_file}")
            model_mod = importlib.util.module_from_spec(model_spec)
            model_spec.loader.exec_module(model_mod)
            return getattr(model_mod, model_class_name)
        finally:
            if old_utils is None:
                sys.modules.pop("utils", None)
            else:
                sys.modules["utils"] = old_utils
            if old_models is None:
                sys.modules.pop("models", None)
            else:
                sys.modules["models"] = old_models
            if old_layers is None:
                sys.modules.pop("models.layers", None)
            else:
                sys.modules["models.layers"] = old_layers
            if old_torch_scatter is None:
                sys.modules.pop("torch_scatter", None)
            else:
                sys.modules["torch_scatter"] = old_torch_scatter

    def forward_scores(self, time_stamp: int, triples: torch.Tensor) -> torch.Tensor:
        return self.net(time_stamp, triples[:, 0], triples[:, 1])

    def loss(self, time_stamp: int, triples: torch.Tensor) -> torch.Tensor:
        scores = self.forward_scores(time_stamp, triples)
        return torch.nn.functional.cross_entropy(scores, triples[:, 2], reduction="mean")
