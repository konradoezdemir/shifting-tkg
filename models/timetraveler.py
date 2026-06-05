from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class TimeTravelerModel(nn.Module):
    """Adapter around TITer's TimeTraveler implementation."""

    def __init__(
        self,
        *,
        num_nodes: int,
        base_num_rels: int,
        repo_path: str | Path | None,
        model_options: dict[str, Any],
    ) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.base_num_rels = int(base_num_rels)
        self.repo_path = self._resolve_repo_path(repo_path)
        modules = self._load_modules()
        config = {
            "cuda": bool(model_options["cuda"]),
            "batch_size": int(model_options["batch_size"]),
            "num_ent": self.num_nodes,
            "num_rel": self.base_num_rels,
            "ent_dim": int(model_options["ent_dim"]),
            "rel_dim": int(model_options["rel_dim"]),
            "time_dim": int(model_options["time_dim"]),
            "state_dim": int(model_options["state_dim"]),
            "action_dim": int(model_options["ent_dim"]) + int(model_options["rel_dim"]),
            "mlp_input_dim": int(model_options["ent_dim"])
            + int(model_options["rel_dim"])
            + int(model_options["state_dim"]),
            "mlp_hidden_dim": int(model_options["hidden_dim"]),
            "path_length": int(model_options["path_length"]),
            "max_action_num": int(model_options["max_action_num"]),
            "lambda": float(model_options["Lambda"]),
            "gamma": float(model_options["Gamma"]),
            "ita": float(model_options["Ita"]),
            "zita": float(model_options["Zita"]),
            "beam_size": int(model_options["beam_size"]),
            "entities_embeds_method": str(model_options["entities_embeds_method"]),
        }
        self.config = config
        self.pg = modules["PG"](config)
        self.agent = modules["Agent"](config)
        self.env_cls = modules["Env"]
        self.episode_cls = modules["Episode"]
        self.env = None
        self.episode = None

    def _resolve_repo_path(self, repo_path: str | Path | None) -> Path:
        root = (
            Path(repo_path)
            if repo_path is not None
            else Path(__file__).resolve().parents[1] / "external" / "TITer"
        )
        if not (root / "model" / "episode.py").exists():
            raise FileNotFoundError(
                f"TITer source files were not found under {root}. "
                "Set timetraveler.runtime.repo_path if the submodule checkout moved."
            )
        return root

    def _load_modules(self) -> dict[str, Any]:
        root_str = str(self.repo_path)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from model.agent import Agent
        from model.environment import Env
        from model.episode import Episode
        from model.policyGradient import PG

        return {"Agent": Agent, "Env": Env, "Episode": Episode, "PG": PG}

    def set_environment(self, forward_train_valid_test_quads: np.ndarray) -> None:
        examples = forward_train_valid_test_quads.astype(np.int64, copy=False).tolist()
        self.env = self.env_cls(examples, self.config, state_action_space=None)
        self.episode = self.episode_cls(self.env, self.agent, self.config)
        if self.config["cuda"]:
            self.episode = self.episode.cuda()

    def forward(self, src: torch.Tensor, ts: torch.Tensor, rel: torch.Tensor):
        if self.episode is None:
            raise ValueError("TimeTraveler environment has not been initialized")
        return self.episode(src, ts, rel)

    def beam_scores(
        self,
        src: torch.Tensor,
        ts: torch.Tensor,
        rel: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.episode is None:
            raise ValueError("TimeTraveler environment has not been initialized")
        self.episode.eval()
        with torch.no_grad():
            current_entities, beam_prob = self.episode.beam_search(src, ts, rel)
        return current_entities.detach().cpu().numpy(), beam_prob.detach().cpu().numpy()

    def candidate_scores(
        self,
        src: int,
        rel: int,
        timestamp: int,
        candidate_nodes: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        src_t = torch.LongTensor([int(src)]).to(device)
        rel_t = torch.LongTensor([int(rel)]).to(device)
        ts_t = torch.LongTensor([int(timestamp)]).to(device)
        current_entities, beam_prob = self.beam_scores(src_t, ts_t, rel_t)
        score_by_entity: dict[int, float] = {}
        order = np.argsort(-beam_prob[0])
        for idx in order:
            entity = int(current_entities[0][idx])
            score = float(beam_prob[0][idx])
            score_by_entity[entity] = max(score_by_entity.get(entity, -1.0e10), score)
        return np.asarray(
            [score_by_entity.get(int(candidate), -1.0e10) for candidate in candidate_nodes],
            dtype=np.float64,
        )


class TimeTravelerQuadruplesDataset(torch.utils.data.Dataset):
    """In-memory equivalent of TITer's QuadruplesDataset."""

    def __init__(self, forward_quads: np.ndarray, base_num_rels: int) -> None:
        self.quadruples: list[list[int]] = forward_quads.astype(np.int64, copy=False).tolist()
        for src, rel, dst, ts in forward_quads.astype(np.int64, copy=False):
            self.quadruples.append([int(dst), int(rel) + int(base_num_rels) + 1, int(src), int(ts)])

    def __len__(self) -> int:
        return len(self.quadruples)

    def __getitem__(self, item: int) -> tuple[int, int, int, int]:
        src, rel, dst, ts = self.quadruples[item]
        return src, rel, dst, ts


def synthetic_rel_to_titer(rel: np.ndarray | int, base_num_rels: int):
    rel_arr = np.asarray(rel)
    mapped = np.where(rel_arr < base_num_rels, rel_arr, rel_arr + 1)
    if np.isscalar(rel):
        return int(mapped.item())
    return mapped.astype(np.int64, copy=False)


def forward_only_quads(quads: np.ndarray, base_num_rels: int) -> np.ndarray:
    return quads[quads[:, 1] < base_num_rels].astype(np.int64, copy=False)
