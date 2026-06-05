from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np


class RecurrencyBaselineModel:
    """Adapter around the upstream recurrency baseline scoring functions."""

    def __init__(
        self,
        *,
        num_nodes: int,
        num_rels: int,
        window: int,
        include_psi: bool,
        include_xi: bool,
        lmbda_psi: float,
        alpha: float,
        repo_path: str | Path | None = None,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.num_rels = int(num_rels)
        self.window = int(window)
        self.include_psi = bool(include_psi)
        self.include_xi = bool(include_xi)
        self.lmbda_psi = float(lmbda_psi)
        self.alpha = 0.99999 if float(alpha) == 1.0 and include_xi else float(alpha)
        self.lmbda_psi_by_rel: dict[int, float] = {}
        self.alpha_by_rel: dict[int, float] = {}
        self.basis_dict: dict[int, list[dict[str, Any]]] = {}
        self._modules = self._load_modules(repo_path)

    def _load_modules(self, repo_path: str | Path | None) -> dict[str, Any]:
        root = (
            Path(repo_path)
            if repo_path is not None
            else Path(__file__).resolve().parents[1] / "external" / "recurrency_baseline_tkg"
        )
        src_dir = root / "src"
        if not src_dir.exists():
            raise FileNotFoundError(
                f"Recurrency baseline source directory not found at {src_dir}. "
                "Set recurrency_baseline.runtime.repo_path if the submodule checkout moved."
            )
        src_dir_str = str(src_dir)
        if src_dir_str not in sys.path:
            sys.path.insert(0, src_dir_str)
        return {
            "baselinepsi": importlib.import_module("utils.baselinepsi"),
            "baselinexi": importlib.import_module("utils.baselinexi"),
            "utils": importlib.import_module("utils.utils"),
        }

    def fit(self, train_quads: np.ndarray) -> dict[int, list[dict[str, Any]]]:
        rels = sorted(int(rel) for rel in set(train_quads[:, 1]))
        self.basis_dict = {
            rel: [{"head_rel": rel, "body_rels": [rel], "conf": 1.0}]
            for rel in rels
        }
        return self.basis_dict

    def set_relation_params(
        self,
        rel: int,
        *,
        lmbda_psi: float | None = None,
        alpha: float | None = None,
    ) -> None:
        rel = int(rel)
        if lmbda_psi is not None:
            self.lmbda_psi_by_rel[rel] = float(lmbda_psi)
        if alpha is not None:
            self.alpha_by_rel[rel] = self._effective_alpha(float(alpha))

    def load_relation_params(
        self,
        *,
        lmbda_psi_by_rel: dict[int | str, float] | None = None,
        alpha_by_rel: dict[int | str, float] | None = None,
    ) -> None:
        self.lmbda_psi_by_rel = {
            int(rel): float(value)
            for rel, value in (lmbda_psi_by_rel or {}).items()
        }
        self.alpha_by_rel = {
            int(rel): self._effective_alpha(float(value))
            for rel, value in (alpha_by_rel or {}).items()
        }

    def _effective_alpha(self, alpha: float) -> float:
        if self.include_xi and float(alpha) == 1.0:
            return 0.99999
        return float(alpha)

    def _lmbda_psi_for_rel(self, rel: int) -> float:
        return self.lmbda_psi_by_rel.get(int(rel), self.lmbda_psi)

    def _alpha_for_rel(self, rel: int) -> float:
        return self.alpha_by_rel.get(int(rel), self._effective_alpha(self.alpha))

    def score_query(
        self,
        query: np.ndarray,
        candidate_nodes: np.ndarray,
        all_quads: np.ndarray,
        first_eval_ts: int,
    ) -> np.ndarray:
        candidate_scores = self._candidate_scores_for_query(
            query.astype(np.int64, copy=False),
            all_quads.astype(np.int64, copy=False),
            first_eval_ts,
        )
        return np.asarray(
            [candidate_scores.get(int(candidate), 0.0) for candidate in candidate_nodes],
            dtype=np.float64,
        )

    def _candidate_scores_for_query(
        self,
        query: np.ndarray,
        all_quads: np.ndarray,
        first_eval_ts: int,
    ) -> dict[int, float]:
        utils_mod = self._modules["utils"]
        baselinepsi_mod = self._modules["baselinepsi"]
        baselinexi_mod = self._modules["baselinexi"]
        cur_ts = int(query[3])
        rel = int(query[1])
        lmbda_psi = self._lmbda_psi_for_rel(rel)
        alpha = self._alpha_for_rel(rel)
        edges, window_quads = utils_mod.get_window_edges(
            all_quads,
            cur_ts,
            self.window,
            first_eval_ts,
        )

        psi_scores: dict[int, float] = {}
        if self.include_psi and rel in self.basis_dict and len(window_quads) > 0:
            sum_delta_t = baselinepsi_mod.update_delta_t(
                int(np.min(window_quads[:, 3])),
                int(np.max(window_quads[:, 3])),
                cur_ts,
                lmbda_psi,
            )
            sum_delta_t = float(np.max([sum_delta_t, 1e-15]))
            for rule in self.basis_dict[rel]:
                walk_edges = utils_mod.match_body_relations(rule, edges, int(query[0]))
                if 0 in [len(edge_set) for edge_set in walk_edges]:
                    continue
                psi_scores = baselinepsi_mod.get_candidates_psi(
                    rule,
                    walk_edges[0][:, 1:3],
                    cur_ts,
                    psi_scores,
                    baselinepsi_mod.score_psi,
                    lmbda_psi,
                    sum_delta_t,
                )

        xi_scores: dict[int, float] = {}
        if self.include_xi:
            _, rel_obj_dist = baselinexi_mod.calculate_obj_distribution(
                window_quads,
                edges,
                self.num_rels,
            )
            xi_scores = rel_obj_dist.get(rel, {})

        candidate_ids = set(psi_scores) | set(xi_scores)
        return {
            int(candidate): float(
                1000.0 * alpha * psi_scores.get(candidate, 0.0)
                + 1000.0 * (1.0 - alpha) * xi_scores.get(candidate, 0.0)
            )
            for candidate in candidate_ids
        }
