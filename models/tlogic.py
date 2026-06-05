from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


class _NoSaveRuleLearner:
    """Thin wrapper around TLogic's Rule_Learner methods without output side effects."""

    def __init__(self, rule_learner_cls: type, edges: dict, id2relation: dict, inv_relation_id: dict) -> None:
        self._impl_cls = rule_learner_cls
        self.edges = edges
        self.id2relation = id2relation
        self.inv_relation_id = inv_relation_id
        self.found_rules: list[dict[str, Any]] = []
        self.rules_dict: dict[int, list[dict[str, Any]]] = {}

    def __getattr__(self, name: str):
        attr = getattr(self._impl_cls, name)
        if callable(attr):
            return attr.__get__(self, self.__class__)
        return attr


class TLogicModel:
    """Adapter around the upstream TLogic implementation for in-memory benchmark use."""

    def __init__(
        self,
        *,
        num_nodes: int,
        num_rels: int,
        rule_lengths: list[int],
        num_walks: int,
        transition_distr: str,
        seed: int | None,
        window: int,
        top_k: int,
        min_conf: float,
        min_body_supp: int,
        score_args: list[float],
        tlogic_repo_path: str | Path | None = None,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.num_rels = int(num_rels)
        self.base_num_rels = int(num_rels // 2)
        self.rule_lengths = [int(length) for length in rule_lengths]
        self.num_walks = int(num_walks)
        self.transition_distr = str(transition_distr)
        self.seed = None if seed is None else int(seed)
        self.window = int(window)
        self.top_k = int(top_k)
        self.min_conf = float(min_conf)
        self.min_body_supp = int(min_body_supp)
        self.score_args = [float(value) for value in score_args]
        self.rules_dict: dict[int, list[dict[str, Any]]] = {}
        self._modules = self._load_modules(tlogic_repo_path)

    def _load_modules(self, tlogic_repo_path: str | Path | None) -> dict[str, Any]:
        repo_path = (
            Path(tlogic_repo_path)
            if tlogic_repo_path is not None
            else Path(__file__).resolve().parents[1] / "external" / "TLogic"
        )
        module_dir = repo_path / "mycode"
        if not module_dir.exists():
            raise FileNotFoundError(
                f"TLogic module directory not found at {module_dir}. "
                "Set tlogic.runtime.repo_path in the config if the submodule checkout moved."
            )
        module_dir_str = str(module_dir)
        if module_dir_str not in sys.path:
            sys.path.insert(0, module_dir_str)
        return {
            "temporal_walk": importlib.import_module("temporal_walk"),
            "rule_learning": importlib.import_module("rule_learning"),
            "rule_application": importlib.import_module("rule_application"),
            "score_functions": importlib.import_module("score_functions"),
        }

    def _inv_relation_id(self) -> dict[int, int]:
        return {
            rel: rel + self.base_num_rels if rel < self.base_num_rels else rel - self.base_num_rels
            for rel in range(self.num_rels)
        }

    def _id2relation(self) -> dict[int, str]:
        names = {rel: f"r{rel}" for rel in range(self.base_num_rels)}
        names.update({rel + self.base_num_rels: f"_r{rel}" for rel in range(self.base_num_rels)})
        return names

    def fit(self, train_quads: np.ndarray) -> dict[int, list[dict[str, Any]]]:
        if self.seed is not None:
            np.random.seed(self.seed)
        temporal_walk_mod = self._modules["temporal_walk"]
        rule_learning_mod = self._modules["rule_learning"]
        inv_relation_id = self._inv_relation_id()
        temporal_walk = temporal_walk_mod.Temporal_Walk(
            train_quads.astype(np.int64, copy=False),
            inv_relation_id,
            self.transition_distr,
        )
        learner = _NoSaveRuleLearner(
            rule_learning_mod.Rule_Learner,
            temporal_walk.edges,
            self._id2relation(),
            inv_relation_id,
        )
        all_relations = sorted(temporal_walk.edges)
        total_walks = len(all_relations) * len(self.rule_lengths) * self.num_walks
        with tqdm(total=total_walks, desc="tlogic fit", leave=False) as pbar:
            for rel in all_relations:
                for length in self.rule_lengths:
                    for _ in range(self.num_walks):
                        walk_successful, walk = temporal_walk.sample_walk(length + 1, rel)
                        if walk_successful:
                            learner.create_rule(walk)
                        pbar.update(1)
        learner.sort_rules_dict()
        self.rules_dict = {int(rel): rules for rel, rules in learner.rules_dict.items()}
        return self.rules_dict

    def filtered_rules(self) -> dict[int, list[dict[str, Any]]]:
        rule_application_mod = self._modules["rule_application"]
        return rule_application_mod.filter_rules(
            self.rules_dict,
            min_conf=self.min_conf,
            min_body_supp=self.min_body_supp,
            rule_lengths=self.rule_lengths,
        )

    def score_query(
        self,
        query: np.ndarray,
        candidate_nodes: np.ndarray,
        all_quads: np.ndarray,
        train_quads: np.ndarray,
        rules_dict: dict[int, list[dict[str, Any]]] | None = None,
    ) -> np.ndarray:
        rule_application_mod = self._modules["rule_application"]
        temporal_walk_mod = self._modules["temporal_walk"]
        score_func = self._modules["score_functions"].score_12
        rules = self.filtered_rules() if rules_dict is None else rules_dict
        learn_edges = temporal_walk_mod.store_edges(train_quads.astype(np.int64, copy=False))
        window_edges = rule_application_mod.get_window_edges(
            all_quads.astype(np.int64, copy=False),
            int(query[3]),
            learn_edges,
            self.window,
        )
        candidate_scores = self._candidate_scores_for_query(
            query.astype(np.int64, copy=False),
            rules,
            window_edges,
            score_func,
        )
        return np.asarray(
            [candidate_scores.get(int(candidate), 0.0) for candidate in candidate_nodes],
            dtype=np.float64,
        )

    def _candidate_scores_for_query(
        self,
        query: np.ndarray,
        rules_dict: dict[int, list[dict[str, Any]]],
        edges: dict,
        score_func,
    ) -> dict[int, float]:
        rule_application_mod = self._modules["rule_application"]
        rel = int(query[1])
        if rel not in rules_dict:
            return {}

        cands_dict: list[dict[int, list[float]]] = [dict()]
        dicts_idx = [0]
        for rule in rules_dict[rel]:
            walk_edges = rule_application_mod.match_body_relations(rule, edges, int(query[0]))
            if 0 in [len(edge_set) for edge_set in walk_edges]:
                continue
            rule_walks = rule_application_mod.get_walks(rule, walk_edges)
            if rule["var_constraints"]:
                rule_walks = rule_application_mod.check_var_constraints(
                    rule["var_constraints"],
                    rule_walks,
                )
            if rule_walks.empty:
                continue
            cands_dict = rule_application_mod.get_candidates(
                rule,
                rule_walks,
                int(query[3]),
                cands_dict,
                score_func,
                [self.score_args],
                dicts_idx,
            )
            cands_dict[0] = {
                cand: sorted(scores, reverse=True) for cand, scores in cands_dict[0].items()
            }
            cands_dict[0] = dict(
                sorted(cands_dict[0].items(), key=lambda item: item[1], reverse=True)
            )
            top_k_scores = [scores for _, scores in cands_dict[0].items()][: self.top_k]
            unique_scores = []
            for scores in top_k_scores:
                if scores not in unique_scores:
                    unique_scores.append(scores)
            if len(unique_scores) >= self.top_k:
                break

        if not cands_dict[0]:
            return {}
        return {
            int(cand): float(1.0 - np.prod(1.0 - np.asarray(scores, dtype=np.float64)))
            for cand, scores in cands_dict[0].items()
        }
