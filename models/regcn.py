from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.upstream import load_rrgcn_module


class RecurrentRGCNREGCN(nn.Module):
    """Thin adapter around the sibling RE-GCN checkout."""

    def __init__(
        self,
        decoder_name: str,
        encoder_name: str,
        num_ents: int,
        num_rels: int,
        num_static_rels: int,
        num_words: int,
        h_dim: int,
        opn: str,
        sequence_len: int,
        *,
        repo_path: str | Path | None = None,
        num_bases: int = -1,
        num_basis: int = -1,
        num_hidden_layers: int = 1,
        dropout: float = 0,
        self_loop: bool = False,
        skip_connect: bool = False,
        layer_norm: bool = False,
        input_dropout: float = 0,
        hidden_dropout: float = 0,
        feat_dropout: float = 0,
        aggregation: str = "cat",
        weight: float = 1,
        discount: float = 0,
        angle: float = 0,
        use_static: bool = False,
        entity_prediction: bool = False,
        relation_prediction: bool = False,
        use_cuda: bool = False,
        gpu: int = 0,
        analysis: bool = False,
    ) -> None:
        super().__init__()
        module = load_rrgcn_module(
            repo_path,
            default_repo_name="RE-GCN",
            config_hint="regcn.runtime.repo_path",
            module_alias="_shifting_tkg_regcn_rrgcn",
        )
        upstream_cls = module.RecurrentRGCN
        self.net = upstream_cls(
            decoder_name,
            encoder_name,
            num_ents,
            num_rels,
            num_static_rels,
            num_words,
            h_dim,
            opn,
            sequence_len,
            num_bases=num_bases,
            num_basis=num_basis,
            num_hidden_layers=num_hidden_layers,
            dropout=dropout,
            self_loop=self_loop,
            skip_connect=skip_connect,
            layer_norm=layer_norm,
            input_dropout=input_dropout,
            hidden_dropout=hidden_dropout,
            feat_dropout=feat_dropout,
            aggregation=aggregation,
            weight=weight,
            discount=discount,
            angle=angle,
            use_static=use_static,
            entity_prediction=entity_prediction,
            relation_prediction=relation_prediction,
            use_cuda=use_cuda,
            gpu=gpu,
            analysis=analysis,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.net(*args, **kwargs)

    def score_triples(
        self,
        history_graphs: list[Any],
        triples: torch.Tensor,
        use_cuda: bool,
    ) -> torch.Tensor:
        if self.net.use_static:
            raise NotImplementedError("Static graphs are not supported in the synthetic RE-GCN adapter.")
        triples = triples.to(self.net.gpu)
        evolve_embs, _, r_emb, _, _ = self.net.forward(history_graphs, None, use_cuda)
        embedding = F.normalize(evolve_embs[-1]) if self.net.layer_norm else evolve_embs[-1]
        return self.net.decoder_ob.forward(embedding, r_emb, triples, mode="test")

    def get_loss(
        self,
        glist: list[Any],
        triples: torch.Tensor,
        static_graph: Any,
        use_cuda: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del static_graph
        if self.net.use_static:
            raise NotImplementedError("Static graphs are not supported in the synthetic RE-GCN adapter.")
        device = torch.device(f"cuda:{self.net.gpu}") if use_cuda else triples.device
        loss_ent = torch.zeros(1, device=device)
        loss_rel = torch.zeros(1, device=device)
        loss_static = torch.zeros(1, device=device)

        all_triples = triples.to(self.net.gpu)
        evolve_embs, _, r_emb, _, _ = self.net.forward(glist, None, use_cuda)
        pre_emb = F.normalize(evolve_embs[-1]) if self.net.layer_norm else evolve_embs[-1]

        if self.net.entity_prediction:
            scores_ob = self.net.decoder_ob.forward(pre_emb, r_emb, all_triples).view(-1, self.net.num_ents)
            loss_ent += F.cross_entropy(scores_ob, all_triples[:, 2], reduction="mean")
        return loss_ent, loss_rel, loss_static
