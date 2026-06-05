from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from tqdm import tqdm

from models.recurrency_baseline import RecurrencyBaselineModel
from runners.synthetic_base import RunnerState, SyntheticRunnerBase
from tgb_like.utils import save_json


class RecurrencyBaselineSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "recurrency_baseline"
    checkpoint_prefix = "RecurrencyBaseline"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.args = self._build_args(config)
        self._run_start_time = time.perf_counter()
        self.state: RunnerState | None = None
        self.model: RecurrencyBaselineModel | None = None
        self.dataset_artifact: dict[str, str] | None = None
        self.output_dir: Path | None = None
        self.saved_model_dir: Path | None = None
        self.use_cuda = False

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        baseline_cfg = cfg.get("recurrency_baseline", {})
        scoring_cfg = baseline_cfg.get("scoring", {})
        tuning_cfg = baseline_cfg.get("tuning", {})
        runtime_cfg = baseline_cfg.get("runtime", {})
        return SimpleNamespace(
            seed=int(cfg.get("seed", 42)),
            gpu=0 if cfg.get("device", "cuda") == "cuda" else -1,
            window=int(scoring_cfg.get("window", 0)),
            include_psi=self._as_bool(scoring_cfg.get("include_psi", True)),
            include_xi=self._as_bool(scoring_cfg.get("include_xi", True)),
            lmbda_psi=float(scoring_cfg.get("lmbda_psi", 0.1)),
            alpha=float(scoring_cfg.get("alpha", 0.99999)),
            learn_lmbda_psi=self._as_bool(tuning_cfg.get("learn_lmbda_psi", False)),
            learn_alpha=self._as_bool(tuning_cfg.get("learn_alpha", False)),
            lmbda_psi_grid=self._as_float_list(
                tuning_cfg.get(
                    "lmbda_psi_grid",
                    [0, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.5, 0.9, 1.0001],
                )
            ),
            alpha_grid=self._as_float_list(
                tuning_cfg.get(
                    "alpha_grid",
                    [0, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 1],
                )
            ),
            repo_path=runtime_cfg.get("repo_path"),
        )

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    @staticmethod
    def _as_float_list(value: Any) -> list[float]:
        if value is None:
            return []
        if isinstance(value, str):
            return [float(part.strip()) for part in value.split(",") if part.strip()]
        return [float(item) for item in value]

    def _build_model(self, state: RunnerState) -> RecurrencyBaselineModel:
        if self.model is not None:
            return self.model
        self.model = RecurrencyBaselineModel(
            num_nodes=state.num_nodes,
            num_rels=state.num_rels,
            window=self.args.window,
            include_psi=self.args.include_psi,
            include_xi=self.args.include_xi,
            lmbda_psi=self.args.lmbda_psi,
            alpha=self.args.alpha,
            repo_path=self.args.repo_path,
        )
        return self.model

    def _checkpoint_path(self, state: RunnerState) -> Path:
        manual = self.config.get("checkpoint_path")
        if manual:
            return Path(manual)
        if self.saved_model_dir is None:
            raise ValueError("saved_model_dir is not initialized")
        return self.saved_model_dir / f"RecurrencyBaseline_{state.dataset.dir_name}_{self.args.seed}_rules.json"

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("The recurrency baseline is rule-based and does not use gradient training.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("Recurrency baseline predictions are handled by the runner.")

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

    def _save_rules(
        self,
        checkpoint_path: Path,
        model: RecurrencyBaselineModel,
        tuning_history: list[dict[str, Any]] | None = None,
    ) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(
            {
                "basis_dict": model.basis_dict,
                "window": self.args.window,
                "include_psi": self.args.include_psi,
                "include_xi": self.args.include_xi,
                "lmbda_psi": self.args.lmbda_psi,
                "alpha": self.args.alpha,
                "lmbda_psi_by_rel": model.lmbda_psi_by_rel,
                "alpha_by_rel": model.alpha_by_rel,
                "tuning_history": tuning_history or [],
                "seed": self.args.seed,
            },
            checkpoint_path,
        )

    def _load_rules(self, checkpoint_path: Path, model: RecurrencyBaselineModel) -> None:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        rules = data.get("basis_dict", data)
        model.basis_dict = {int(rel): rules_for_rel for rel, rules_for_rel in rules.items()}
        model.load_relation_params(
            lmbda_psi_by_rel=data.get("lmbda_psi_by_rel"),
            alpha_by_rel=data.get("alpha_by_rel"),
        )

    def _evaluate_recurrency_split(
        self,
        model: RecurrencyBaselineModel,
        state: RunnerState,
        split_mode: str,
        all_quads: np.ndarray,
        relation: int | None = None,
        desc: str | None = None,
    ):
        if split_mode == "test":
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
        else:
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig

        first_eval_ts = int(ts_eval[0])
        accumulator = self._evaluation_accumulator(state)
        for time_idx, eval_snap in enumerate(
            tqdm(eval_list, desc=desc or f"recurrency {split_mode} eval", leave=False)
        ):
            if relation is not None:
                eval_snap = eval_snap[eval_snap[:, 1] == int(relation)]
                if len(eval_snap) == 0:
                    continue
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
            for query, neg_samples in zip(query_quads, neg_samples_batch):
                candidate_nodes = np.concatenate(
                    ([int(query[2])], np.asarray(neg_samples, dtype=np.int64)),
                    axis=0,
                )
                scores = model.score_query(
                    query,
                    candidate_nodes,
                    all_quads,
                    first_eval_ts,
                )
                prediction_perf = state.evaluator.eval(
                    {
                        "y_pred_pos": np.asarray([scores[0]], dtype=np.float64),
                        "y_pred_neg": np.asarray(scores[1:], dtype=np.float64),
                        "eval_metric": [state.metric],
                    }
                )
                accumulator.add(timestamp, prediction_perf)

        return accumulator.result()

    def _relations_to_tune(self, model: RecurrencyBaselineModel, val_quads: np.ndarray) -> list[int]:
        val_rels = {int(rel) for rel in val_quads[:, 1]} if len(val_quads) else set()
        return sorted(val_rels & set(model.basis_dict))

    def _select_best_value(
        self,
        candidates: list[float],
        scores: list[float],
        default_value: float,
    ) -> tuple[float, float]:
        best_value = float(default_value)
        best_score = float("-inf")
        for candidate, score in zip(candidates, scores):
            if np.isnan(score):
                continue
            if score > best_score:
                best_value = float(candidate)
                best_score = float(score)
        if best_score == float("-inf"):
            return best_value, float("nan")
        return best_value, best_score

    def _tune_recurrency_params(
        self,
        model: RecurrencyBaselineModel,
        state: RunnerState,
        all_quads: np.ndarray,
        val_quads: np.ndarray,
    ) -> list[dict[str, Any]]:
        tune_lmbda = self.args.learn_lmbda_psi and self.args.include_psi
        tune_alpha = self.args.learn_alpha and self.args.include_psi and self.args.include_xi
        if not tune_lmbda and not tune_alpha:
            return []

        relations = self._relations_to_tune(model, val_quads)
        if not relations:
            return []

        original_include_psi = model.include_psi
        original_include_xi = model.include_xi
        tuning_history: list[dict[str, Any]] = []
        try:
            for rel in relations:
                if tune_lmbda:
                    model.include_psi = True
                    model.include_xi = False
                    lmbda_scores: list[float] = []
                    for lmbda_psi in self.args.lmbda_psi_grid:
                        model.set_relation_params(rel, lmbda_psi=lmbda_psi)
                        val_mrr, _, _, _ = self._evaluate_recurrency_split(
                            model,
                            state,
                            "val",
                            all_quads,
                            relation=rel,
                            desc=f"recurrency tune lambda rel={rel}",
                        )
                        lmbda_scores.append(float(val_mrr))
                    best_lmbda, best_lmbda_mrr = self._select_best_value(
                        self.args.lmbda_psi_grid,
                        lmbda_scores,
                        self.args.lmbda_psi,
                    )
                    model.set_relation_params(rel, lmbda_psi=best_lmbda)
                    tuning_history.append(
                        {
                            "relation": int(rel),
                            "parameter": "lmbda_psi",
                            "best_value": float(best_lmbda),
                            "best_val_mrr": float(best_lmbda_mrr),
                            "grid": [float(value) for value in self.args.lmbda_psi_grid],
                            "val_mrrs": lmbda_scores,
                        }
                    )

                if tune_alpha:
                    model.include_psi = True
                    model.include_xi = True
                    alpha_scores: list[float] = []
                    for alpha in self.args.alpha_grid:
                        model.set_relation_params(rel, alpha=alpha)
                        val_mrr, _, _, _ = self._evaluate_recurrency_split(
                            model,
                            state,
                            "val",
                            all_quads,
                            relation=rel,
                            desc=f"recurrency tune alpha rel={rel}",
                        )
                        alpha_scores.append(float(val_mrr))
                    best_alpha, best_alpha_mrr = self._select_best_value(
                        self.args.alpha_grid,
                        alpha_scores,
                        self.args.alpha,
                    )
                    model.set_relation_params(rel, alpha=best_alpha)
                    tuning_history.append(
                        {
                            "relation": int(rel),
                            "parameter": "alpha",
                            "best_value": float(best_alpha),
                            "best_val_mrr": float(best_alpha_mrr),
                            "grid": [float(value) for value in self.args.alpha_grid],
                            "val_mrrs": alpha_scores,
                        }
                    )
        finally:
            model.include_psi = original_include_psi
            model.include_xi = original_include_xi

        return tuning_history

    def _tuned_param_metric_summary(self, model: RecurrencyBaselineModel) -> dict[str, float]:
        lmbdas = list(model.lmbda_psi_by_rel.values())
        alphas = list(model.alpha_by_rel.values())
        return {
            "tuned_lmbda_psi_count": float(len(lmbdas)),
            "tuned_lmbda_psi_mean": float(np.mean(lmbdas)) if lmbdas else float(self.args.lmbda_psi),
            "tuned_alpha_count": float(len(alphas)),
            "tuned_alpha_mean": float(np.mean(alphas)) if alphas else float(self.args.alpha),
        }

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        model = self._build_model(state)
        checkpoint_path = self._checkpoint_path(state)
        all_quads, train_quads, val_quads, _ = self._split_quads(state)

        validation_history: list[dict[str, float]] = []
        tuning_history: list[dict[str, Any]] = []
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
            tuning_history = self._tune_recurrency_params(model, state, all_quads, val_quads)
            self._save_rules(checkpoint_path, model, tuning_history)
            val_result = self._evaluate_recurrency_split(
                model,
                state,
                "val",
                all_quads,
            )
            val_mrr, val_hits1, val_hits3, val_hits10 = val_result
            validation_history.append(self._validation_history_entry(0.0, val_result))
            print(
                f"Validation | MRR: {val_mrr:.6f} | Hits@1: {val_hits1:.6f} | "
                f"Hits@3: {val_hits3:.6f} | Hits@10: {val_hits10:.6f}"
            )
            if tuning_history:
                tuned_lmbdas = sum(1 for item in tuning_history if item["parameter"] == "lmbda_psi")
                tuned_alphas = sum(1 for item in tuning_history if item["parameter"] == "alpha")
                print(
                    f"Tuned recurrency params | lmbda_psi relations: {tuned_lmbdas} | "
                    f"alpha relations: {tuned_alphas}"
                )
            print(f"Saved recurrency baseline checkpoint: {checkpoint_path}")

        if self._skip_test_eval():
            print("Skipping test evaluation because skip_test_eval is enabled.")
            test_result = self._evaluation_accumulator(state).result()
        else:
            test_result = self._evaluate_recurrency_split(
                model,
                state,
                "test",
                all_quads,
            )
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "recurrency_baseline",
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
            "num_rules": float(sum(len(rules) for rules in model.basis_dict.values())),
            "test_evaluation_skipped": bool(self._skip_test_eval()),
        }
        metrics.update(self._tuned_param_metric_summary(model))
        self._add_periodicity_metrics(metrics, val_result, "best_val")
        self._add_periodicity_metrics(metrics, test_result, "test")
        return self._save_run_record(metrics, validation_history, checkpoint_path)
