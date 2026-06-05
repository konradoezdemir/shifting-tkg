from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data


def _scatter_fallback(src, index, dim=0, dim_size=None, reduce="sum"):
    if dim < 0:
        dim = src.ndim + dim
    if dim != 0:
        raise NotImplementedError("DiMNet adapter only supports scatter along the row dimension")
    row_index = index[:, 0] if index.ndim == src.ndim else index
    row_index = row_index.long()
    if dim_size is None:
        dim_size = int(row_index.max().item()) + 1 if row_index.numel() else 0
    expanded_index = row_index.view(-1, *([1] * (src.ndim - 1))).expand_as(src)
    out = torch.zeros((int(dim_size), *src.shape[1:]), dtype=src.dtype, device=src.device)
    if reduce in {"sum", "add"}:
        return out.scatter_add_(0, expanded_index, src)
    if reduce == "mean":
        out = out.scatter_add_(0, expanded_index, src)
        counts = torch.zeros(int(dim_size), dtype=src.dtype, device=src.device)
        counts.index_add_(0, row_index, torch.ones_like(row_index, dtype=src.dtype))
        return out / counts.clamp_min(1).view(-1, *([1] * (src.ndim - 1)))
    if reduce in {"max", "min"}:
        fill_value = -torch.inf if reduce == "max" else torch.inf
        out = torch.full((int(dim_size), *src.shape[1:]), fill_value, dtype=src.dtype, device=src.device)
        scatter_reduce = "amax" if reduce == "max" else "amin"
        out = out.scatter_reduce(0, expanded_index, src, reduce=scatter_reduce, include_self=True)
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    raise NotImplementedError(f"Unsupported scatter reduce='{reduce}'")


class DiMNetModel(nn.Module):
    """Wrapper that imports DiMNet architecture code from the submodule checkout."""

    def __init__(
        self,
        *,
        num_nodes: int,
        base_num_rels: int,
        repo_path: str | Path | None,
        model_options: dict[str, Any],
    ) -> None:
        super().__init__()
        dimnet_cls = self._load_dimnet_class(repo_path)
        self.num_nodes = int(num_nodes)
        self.base_num_rels = int(base_num_rels)
        self.net = dimnet_cls(
            dim=int(model_options["input_dim"]),
            num_layer=int(model_options["num_ly"]),
            num_relation=self.base_num_rels,
            num_node=self.num_nodes,
            message_func=str(model_options["message_func"]),
            aggregate_func=str(model_options["aggregate_func"]),
            short_cut=bool(model_options["short_cut"]),
            layer_norm=bool(model_options["layer_norm"]),
            activation=str(model_options.get("activation", "rrelu")),
            history_len=int(model_options["history_len"]),
            topk=int(model_options["topk"]),
            input_dropout=float(model_options["input_dropout"]),
            hidden_dropout=float(model_options["hidden_dropout"]),
            feat_dropout=float(model_options["feat_dropout"]),
            num_head=int(model_options["num_head"]),
        )
        nn.init.xavier_uniform_(self.net.dyn_weight)

    def _load_dimnet_class(self, repo_path: str | Path | None):
        root = (
            Path(repo_path)
            if repo_path is not None
            else Path(__file__).resolve().parents[1] / "external" / "DiMNet"
        )
        src_dir = root / "src"
        model_file = src_dir / "model.py"
        layers_file = src_dir / "layers.py"
        decoder_file = src_dir / "decoder.py"
        if not model_file.exists() or not layers_file.exists() or not decoder_file.exists():
            raise FileNotFoundError(
                f"DiMNet source files were not found under {src_dir}. "
                "Set dimnet.runtime.repo_path if the submodule checkout moved."
            )

        old_scatter = sys.modules.get("torch_scatter")
        old_layers = sys.modules.get("layers")
        old_decoder = sys.modules.get("decoder")
        try:
            if importlib.util.find_spec("torch_scatter") is None:
                scatter_mod = types.ModuleType("torch_scatter")
                scatter_mod.scatter = _scatter_fallback
                sys.modules["torch_scatter"] = scatter_mod

            decoder_spec = importlib.util.spec_from_file_location("decoder", decoder_file)
            if decoder_spec is None or decoder_spec.loader is None:
                raise ImportError(f"Could not load DiMNet decoder from {decoder_file}")
            decoder_mod = importlib.util.module_from_spec(decoder_spec)
            sys.modules["decoder"] = decoder_mod
            decoder_spec.loader.exec_module(decoder_mod)

            layers_spec = importlib.util.spec_from_file_location("layers", layers_file)
            if layers_spec is None or layers_spec.loader is None:
                raise ImportError(f"Could not load DiMNet layers from {layers_file}")
            layers_mod = importlib.util.module_from_spec(layers_spec)
            sys.modules["layers"] = layers_mod
            layers_spec.loader.exec_module(layers_mod)

            model_spec = importlib.util.spec_from_file_location("_dimnet_model", model_file)
            if model_spec is None or model_spec.loader is None:
                raise ImportError(f"Could not load DiMNet model from {model_file}")
            model_mod = importlib.util.module_from_spec(model_spec)
            model_spec.loader.exec_module(model_mod)
            return model_mod.DiMNet
        finally:
            if old_scatter is None:
                sys.modules.pop("torch_scatter", None)
            else:
                sys.modules["torch_scatter"] = old_scatter
            if old_layers is not None:
                sys.modules["layers"] = old_layers
            if old_decoder is not None:
                sys.modules["decoder"] = old_decoder

    @staticmethod
    def build_graphs(
        snapshots: list[np.ndarray],
        *,
        num_nodes: int,
        base_num_rels: int,
        device: torch.device,
    ) -> list[Data]:
        graphs: list[Data] = []
        for snapshot in snapshots:
            # SyntheticLinkPropPredDataset has already added inverse edges; DiMNet's
            # upstream graph builder expects forward-only snapshots and adds inverses.
            snapshot = snapshot[snapshot[:, 1] < base_num_rels]
            torch_snapshot = torch.from_numpy(snapshot.astype(np.int64, copy=False)).long()
            src, rel, dst = torch_snapshot.transpose(0, 1)
            edge_src = torch.cat((src, dst))
            edge_dst = torch.cat((dst, src))
            edge_rel = torch.cat((rel, rel + base_num_rels))
            graph = Data(
                edge_index=torch.stack([edge_src, edge_dst]),
                edge_type=edge_rel,
                num_nodes=int(num_nodes),
                target_triplets=torch_snapshot[:, [0, 2, 1]],
            )
            graphs.append(graph.to(device))
        return graphs

    def forward_scores(self, history_graphs: list[Data], triples_hrt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(history_graphs, triples_hrt)

    def loss(self, history_graphs: list[Data], triples_hrt: torch.Tensor) -> torch.Tensor:
        scores, cl_loss = self.forward_scores(history_graphs, triples_hrt)
        pred_loss = self.net.get_loss(scores, triples_hrt[:, 1])
        return pred_loss + cl_loss
