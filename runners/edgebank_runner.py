from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from tqdm import tqdm

from models.edgebank import EdgeBankModel
from runners.synthetic_base import RunnerState, SyntheticRunnerBase
from tgb_like.utils import save_json


class EdgeBankSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "edgebank"
    checkpoint_prefix = "EdgeBank"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.args = self._build_args(config)
        self._run_start_time = time.perf_counter()
        self.state: RunnerState | None = None
        self.model: EdgeBankModel | None = None
        self.dataset_artifact: dict[str, str] | None = None
        self.output_dir: Path | None = None
        self.saved_model_dir: Path | None = None
        self.use_cuda = False

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        edgebank_cfg = cfg.get("edgebank", {})
        memory_cfg = edgebank_cfg.get("memory", {})
        runtime_cfg = edgebank_cfg.get("runtime", {})
        return SimpleNamespace(
            seed=int(cfg.get("seed", 42)),
            gpu=-1,
            memory_mode=str(memory_cfg.get("memory_mode", "unlim_mem")),
            window_mode=str(memory_cfg.get("window_mode", "fixed")),
            memory_span=float(memory_cfg.get("memory_span", 0.15)),
            learn_through_time=self._as_bool(memory_cfg.get("learn_through_time", True)),
            repo_path=runtime_cfg.get("repo_path"),
        )

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    def _build_model(self, state: RunnerState) -> EdgeBankModel:
        del state
        if self.model is not None:
            return self.model
        self.model = EdgeBankModel(
            memory_mode=self.args.memory_mode,
            window_mode=self.args.window_mode,
            memory_span=self.args.memory_span,
            learn_through_time=self.args.learn_through_time,
            repo_path=self.args.repo_path,
        )
        return self.model

    def _checkpoint_path(self, state: RunnerState) -> Path:
        manual = self.config.get("checkpoint_path")
        if manual:
            return Path(manual)
        if self.saved_model_dir is None:
            raise ValueError("saved_model_dir is not initialized")
        return self.saved_model_dir / f"EdgeBank_{state.dataset.dir_name}_{self.args.seed}_memory.json"

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("EdgeBank is a memorization baseline and does not use gradient training.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("EdgeBank predictions are handled by the EdgeBank runner.")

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

    def _save_memory(self, checkpoint_path: Path, model: EdgeBankModel) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(
            {
                **model.to_checkpoint(),
                "seed": self.args.seed,
            },
            checkpoint_path,
        )

    def _load_memory(self, checkpoint_path: Path, model: EdgeBankModel) -> None:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        model.load_checkpoint(data)

    def _evaluate_edgebank_split(
        self,
        model: EdgeBankModel,
        state: RunnerState,
        split_mode: str,
        train_quads: np.ndarray,
        val_quads: np.ndarray,
    ):
        if split_mode == "test":
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
            fixed_history = np.concatenate([train_quads, val_quads], axis=0)
        else:
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig
            fixed_history = train_quads

        history_quads = fixed_history
        accumulator = self._evaluation_accumulator(state)
        for time_idx, eval_snap in enumerate(
            tqdm(eval_list, desc=f"edgebank {split_mode} eval", leave=False)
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
            if model.learn_through_time:
                history_quads = np.concatenate([fixed_history, *self._previous_eval_quads(eval_list, ts_eval, time_idx)])
            memory = model.build_memory(history_quads)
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
                scores = model.score_query_from_memory(query, candidate_nodes, memory)
                prediction_perf = state.evaluator.eval(
                    {
                        "y_pred_pos": np.asarray([scores[0]], dtype=np.float64),
                        "y_pred_neg": np.asarray(scores[1:], dtype=np.float64),
                        "eval_metric": [state.metric],
                    }
                )
                accumulator.add(timestamp, prediction_perf)

        return accumulator.result()

    @staticmethod
    def _previous_eval_quads(
        eval_list: list[np.ndarray],
        ts_eval: list[int],
        end_idx: int,
    ) -> list[np.ndarray]:
        previous_quads: list[np.ndarray] = []
        for idx in range(end_idx):
            snap = eval_list[idx]
            previous_quads.append(
                np.column_stack(
                    (
                        snap[:, 0],
                        snap[:, 1],
                        snap[:, 2],
                        np.full(len(snap), int(ts_eval[idx]), dtype=np.int64),
                    )
                ).astype(np.int64, copy=False)
            )
        return previous_quads

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        model = self._build_model(state)
        checkpoint_path = self._checkpoint_path(state)
        _all_quads, train_quads, val_quads, _test_quads = self._split_quads(state)

        validation_history: list[dict[str, float]] = []
        if self.config.get("test_only", False):
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}. Train first or set checkpoint_path."
                )
            self._load_memory(checkpoint_path, model)
            val_result = self._evaluation_accumulator(state).result()
            val_mrr, val_hits1, val_hits3, val_hits10 = val_result
        else:
            model.fit(train_quads)
            self._save_memory(checkpoint_path, model)
            val_result = self._evaluate_edgebank_split(
                model,
                state,
                "val",
                train_quads,
                val_quads,
            )
            val_mrr, val_hits1, val_hits3, val_hits10 = val_result
            validation_history.append(self._validation_history_entry(0.0, val_result))
            print(
                f"Validation | MRR: {val_mrr:.6f} | Hits@1: {val_hits1:.6f} | "
                f"Hits@3: {val_hits3:.6f} | Hits@10: {val_hits10:.6f}"
            )
            print(f"Saved EdgeBank checkpoint: {checkpoint_path}")

        test_result = self._evaluate_edgebank_split(
            model,
            state,
            "test",
            train_quads,
            val_quads,
        )
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "edgebank",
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
            "memory_size": float(len(model.memory)),
        }
        self._add_periodicity_metrics(metrics, val_result, "best_val")
        self._add_periodicity_metrics(metrics, test_result, "test")
        return self._save_run_record(metrics, validation_history, checkpoint_path)
