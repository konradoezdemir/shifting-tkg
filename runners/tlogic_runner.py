from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from tqdm import tqdm

from models.tlogic import TLogicModel
from runners.synthetic_base import RunnerState, SyntheticRunnerBase
from tgb_like.utils import save_json


class TLogicSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "tlogic"
    checkpoint_prefix = "TLogic"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.args = self._build_args(config)
        self._run_start_time = time.perf_counter()
        self.state: RunnerState | None = None
        self.model: TLogicModel | None = None
        self.dataset_artifact: dict[str, str] | None = None
        self.output_dir: Path | None = None
        self.saved_model_dir: Path | None = None
        self.use_cuda = False

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        tlogic_cfg = cfg.get("tlogic", {})
        learning_cfg = tlogic_cfg.get("learning", {})
        application_cfg = tlogic_cfg.get("application", {})
        runtime_cfg = tlogic_cfg.get("runtime", {})
        rule_lengths = learning_cfg.get("rule_lengths", [1, 2])
        if isinstance(rule_lengths, int):
            rule_lengths = [rule_lengths]
        score_args = application_cfg.get("score_args", [0.1, 0.5])
        if len(score_args) != 2:
            raise ValueError("tlogic.application.score_args must contain [lambda, alpha].")
        lmbda = float(application_cfg.get("lmbda", score_args[0]))
        alpha = float(application_cfg.get("alpha", score_args[1]))
        return SimpleNamespace(
            seed=int(cfg.get("seed", 42)),
            gpu=0 if cfg.get("device", "cuda") == "cuda" else -1,
            rule_lengths=[int(length) for length in rule_lengths],
            num_walks=int(learning_cfg.get("num_walks", 100)),
            transition_distr=str(learning_cfg.get("transition_distr", "exp")),
            window=int(application_cfg.get("window", -1)),
            top_k=int(application_cfg.get("top_k", 20)),
            min_conf=float(application_cfg.get("min_conf", 0.01)),
            min_body_supp=int(application_cfg.get("min_body_supp", 2)),
            lmbda=lmbda,
            alpha=alpha,
            score_args=[lmbda, alpha],
            repo_path=runtime_cfg.get("repo_path"),
        )

    def _build_model(self, state: RunnerState) -> TLogicModel:
        if self.model is not None:
            return self.model
        self.model = TLogicModel(
            num_nodes=state.num_nodes,
            num_rels=state.num_rels,
            rule_lengths=self.args.rule_lengths,
            num_walks=self.args.num_walks,
            transition_distr=self.args.transition_distr,
            seed=self.args.seed,
            window=self.args.window,
            top_k=self.args.top_k,
            min_conf=self.args.min_conf,
            min_body_supp=self.args.min_body_supp,
            score_args=self.args.score_args,
            tlogic_repo_path=self.args.repo_path,
        )
        return self.model

    def _checkpoint_path(self, state: RunnerState) -> Path:
        manual = self.config.get("checkpoint_path")
        if manual:
            return Path(manual)
        if self.saved_model_dir is None:
            raise ValueError("saved_model_dir is not initialized")
        return self.saved_model_dir / f"TLogic_{state.dataset.dir_name}_{self.args.seed}_rules.json"

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("TLogic is rule-based and does not use gradient training.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("TLogic predictions are handled by the TLogic runner.")

    def _split_quads(self, state: RunnerState) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dataset = state.dataset
        all_quads = np.stack(
            (
                dataset.full_data["sources"],
                dataset.edge_type,
                dataset.full_data["destinations"],
                dataset.full_data["timestamps"],
            ),
            axis=1,
        ).astype(np.int64, copy=False)
        return (
            all_quads,
            all_quads[dataset.train_mask],
            all_quads[dataset.val_mask],
            all_quads[dataset.test_mask],
        )

    def _save_rules(self, checkpoint_path: Path, model: TLogicModel) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(
            {
                "rules_dict": model.rules_dict,
                "rule_lengths": self.args.rule_lengths,
                "num_walks": self.args.num_walks,
                "transition_distr": self.args.transition_distr,
                "lmbda": self.args.lmbda,
                "alpha": self.args.alpha,
                "score_args": self.args.score_args,
                "seed": self.args.seed,
            },
            checkpoint_path,
        )

    def _load_rules(self, checkpoint_path: Path, model: TLogicModel) -> None:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        rules = data.get("rules_dict", data)
        model.rules_dict = {int(rel): rules_for_rel for rel, rules_for_rel in rules.items()}

    def _evaluate_tlogic_split(
        self,
        model: TLogicModel,
        state: RunnerState,
        split_mode: str,
        all_quads: np.ndarray,
        train_quads: np.ndarray,
    ):
        if split_mode == "test":
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
        else:
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig

        temporal_walk_mod = model._modules["temporal_walk"]
        rule_application_mod = model._modules["rule_application"]
        score_func = model._modules["score_functions"].score_12
        rules = model.filtered_rules()
        learn_edges = temporal_walk_mod.store_edges(train_quads)
        window_edges_by_ts: dict[int, dict] = {}
        accumulator = self._evaluation_accumulator(state)

        for time_idx, eval_snap in enumerate(
            tqdm(eval_list, desc=f"tlogic {split_mode} eval", leave=False)
        ):
            timestamp = int(ts_eval[time_idx])
            query_quads = np.column_stack(
                (
                    eval_snap[:, 0],
                    eval_snap[:, 1],
                    eval_snap[:, 2],
                    np.full(len(eval_snap), timestamp, dtype=np.int64),
                )
            ).astype(np.int64, copy=False)
            timesteps_batch = timestamp * np.ones(len(query_quads), dtype=np.int64)
            neg_samples_batch = state.dataset.negative_sampler.query_batch(
                query_quads[:, 0],
                query_quads[:, 2],
                timesteps_batch,
                edge_type=query_quads[:, 1],
                split_mode=split_mode,
            )
            if timestamp not in window_edges_by_ts:
                window_edges_by_ts[timestamp] = rule_application_mod.get_window_edges(
                    all_quads,
                    timestamp,
                    learn_edges,
                    model.window,
                )
            window_edges = window_edges_by_ts[timestamp]
            for query, neg_samples in zip(query_quads, neg_samples_batch):
                candidate_scores = model._candidate_scores_for_query(
                    query,
                    rules,
                    window_edges,
                    score_func,
                )
                pos_score = np.asarray([candidate_scores.get(int(query[2]), 0.0)], dtype=np.float64)
                neg_scores = np.asarray(
                    [candidate_scores.get(int(neg), 0.0) for neg in neg_samples],
                    dtype=np.float64,
                )
                prediction_perf = state.evaluator.eval(
                    {
                        "y_pred_pos": pos_score,
                        "y_pred_neg": neg_scores,
                        "eval_metric": [state.metric],
                    }
                )
                accumulator.add(timestamp, prediction_perf)

        return accumulator.result()

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        model = self._build_model(state)
        checkpoint_path = self._checkpoint_path(state)
        all_quads, train_quads, _, _ = self._split_quads(state)

        validation_history: list[dict[str, float]] = []
        if self.config.get("test_only", False):
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}. Train first or set checkpoint_path."
                )
            self._load_rules(checkpoint_path, model)
            val_result = self._evaluation_accumulator(state).result()
            val_mrr, val_hits1, val_hits3, val_hits10 = val_result
        else:
            model.fit(train_quads)
            self._save_rules(checkpoint_path, model)
            val_result = self._evaluate_tlogic_split(
                model,
                state,
                "val",
                all_quads,
                train_quads,
            )
            val_mrr, val_hits1, val_hits3, val_hits10 = val_result
            validation_history.append(self._validation_history_entry(0.0, val_result))
            print(
                f"Validation | MRR: {val_mrr:.6f} | Hits@1: {val_hits1:.6f} | "
                f"Hits@3: {val_hits3:.6f} | Hits@10: {val_hits10:.6f}"
            )
            print(f"Saved rules checkpoint: {checkpoint_path}")

        if self._skip_test_eval():
            print("Skipping test evaluation because skip_test_eval is enabled.")
            test_result = self._evaluation_accumulator(state).result()
        else:
            test_result = self._evaluate_tlogic_split(
                model,
                state,
                "test",
                all_quads,
                train_quads,
            )
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "tlogic",
            "dataset_id": self.dataset_artifact["dataset_id"] if self.dataset_artifact else state.dataset.dir_name,
            "variant": self.config.get("synthetic_dataset", {}).get("variant"),
            "size": self.config.get("synthetic_dataset", {}).get("size"),
            "seed": float(self.args.seed),
            "test_mrr": float(test_mrr),
            "test_hits1": float(test_hits1),
            "test_hits3": float(test_hits3),
            "test_hits10": float(test_hits10),
            "best_val_mrr": float(val_mrr),
            "best_val_hits1": float(val_hits1),
            "best_val_hits3": float(val_hits3),
            "best_val_hits10": float(val_hits10),
            "best_epoch": 0.0,
            "checkpoint_epoch": 0.0,
            "early_stopped": False,
            "patience": 0.0,
            "evaluated_epochs": 1.0 if validation_history else 0.0,
            "num_rules": float(sum(len(rules) for rules in model.rules_dict.values())),
            "test_evaluation_skipped": bool(self._skip_test_eval()),
        }
        self._add_periodicity_metrics(metrics, val_result, "best_val")
        self._add_periodicity_metrics(metrics, test_result, "test")
        return self._save_run_record(metrics, validation_history, checkpoint_path)
