from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm

from models.dimnet import DiMNetModel
from runners.synthetic_base import EarlyStopping, RunnerState, SyntheticRunnerBase


class DiMNetSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "dimnet"
    checkpoint_prefix = "DiMNet"

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        dimnet_cfg = cfg.get("dimnet", {})
        model_cfg = dimnet_cfg.get("model", {})
        training_cfg = dimnet_cfg.get("training", {})
        runtime_cfg = dimnet_cfg.get("runtime", {})
        return SimpleNamespace(
            seed=int(cfg.get("seed", 42)),
            gpu=0 if cfg.get("device", "cuda") == "cuda" else -1,
            n_epochs=int(training_cfg.get("n_epochs", 100)),
            patience=int(training_cfg.get("patience", 20)),
            evaluate_every=int(training_cfg.get("evaluate_every", 1)),
            grad_norm=float(training_cfg.get("grad_norm", 1.0)),
            lr=float(training_cfg.get("lr", 0.001)),
            decay=float(training_cfg.get("decay", 0.0001)),
            history_len=int(model_cfg.get("history_len", 10)),
            input_dim=int(model_cfg.get("input_dim", 128)),
            num_ly=int(model_cfg.get("num_ly", 3)),
            num_head=int(model_cfg.get("num_head", 4)),
            topk=int(model_cfg.get("topk", 50)),
            message_func=str(model_cfg.get("message_func", "transe")),
            aggregate_func=str(model_cfg.get("aggregate_func", "pna")),
            short_cut=self._as_bool(model_cfg.get("short_cut", True)),
            layer_norm=self._as_bool(model_cfg.get("layer_norm", True)),
            activation=str(model_cfg.get("activation", "rrelu")),
            input_dropout=float(model_cfg.get("input_dropout", 0.2)),
            hidden_dropout=float(model_cfg.get("hidden_dropout", 0.2)),
            feat_dropout=float(model_cfg.get("feat_dropout", 0.2)),
            repo_path=runtime_cfg.get("repo_path"),
        )

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    def _build_model(self, state: RunnerState) -> DiMNetModel:
        if self.model is not None:
            return self.model  # type: ignore[return-value]
        model = DiMNetModel(
            num_nodes=state.num_nodes,
            base_num_rels=int(state.num_rels / 2),
            repo_path=self.args.repo_path,
            model_options={
                "input_dim": self.args.input_dim,
                "num_ly": self.args.num_ly,
                "message_func": self.args.message_func,
                "aggregate_func": self.args.aggregate_func,
                "short_cut": self.args.short_cut,
                "layer_norm": self.args.layer_norm,
                "activation": self.args.activation,
                "history_len": self.args.history_len,
                "topk": min(self.args.topk, state.num_nodes),
                "input_dropout": self.args.input_dropout,
                "hidden_dropout": self.args.hidden_dropout,
                "feat_dropout": self.args.feat_dropout,
                "num_head": self.args.num_head,
            },
        )
        torch.cuda.set_device(self.args.gpu)
        model.cuda()
        self.model = model
        return model

    def _checkpoint_path(self, state: RunnerState) -> Path:
        manual = self.config.get("checkpoint_path")
        if manual:
            return Path(manual)
        if self.saved_model_dir is None:
            raise ValueError("saved_model_dir is not initialized")
        return self.saved_model_dir / f"DiMNet_{state.dataset.dir_name}_{self.args.seed}.pt"

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("DiMNet uses its own graph-list training loop.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("DiMNet predictions are handled by the DiMNet runner.")

    def _build_graph_lists(self, state: RunnerState) -> tuple[list[Data], list[Data], list[Data]]:
        device = torch.device(f"cuda:{self.args.gpu}")
        base_num_rels = int(state.num_rels / 2)
        return (
            DiMNetModel.build_graphs(
                state.train_list,
                num_nodes=state.num_nodes,
                base_num_rels=base_num_rels,
                device=device,
            ),
            DiMNetModel.build_graphs(
                state.valid_list,
                num_nodes=state.num_nodes,
                base_num_rels=base_num_rels,
                device=device,
            ),
            DiMNetModel.build_graphs(
                state.test_list,
                num_nodes=state.num_nodes,
                base_num_rels=base_num_rels,
                device=device,
            ),
        )

    def _history(self, graphs: list[Data], end_idx: int) -> list[Data]:
        start_idx = max(0, end_idx - self.args.history_len)
        history = graphs[start_idx:end_idx]
        if not history:
            raise ValueError("DiMNet requires at least one historical snapshot.")
        return history

    def _train_epoch(self, model: DiMNetModel, train_graphs: list[Data], optimizer: torch.optim.Optimizer) -> float:
        model.train()
        losses: list[float] = []
        idx = list(range(1, len(train_graphs)))
        random.shuffle(idx)
        for future_sample_id in tqdm(idx, desc="dimnet train", leave=False):
            future_graph = train_graphs[future_sample_id]
            future_triple = torch.cat(
                (future_graph.edge_index, future_graph.edge_type.unsqueeze(0)),
            ).t()
            history_list = self._history(train_graphs, future_sample_id)
            pred, cl_loss = model.forward_scores(history_list, future_triple)
            pred_loss = model.net.get_loss(pred, future_triple[:, 1])
            loss = pred_loss + cl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else float("nan")

    def _evaluate_dimnet_split(
        self,
        model: DiMNetModel,
        state: RunnerState,
        split_mode: str,
        train_graphs: list[Data],
        valid_graphs: list[Data],
        test_graphs: list[Data],
    ):
        model.eval()
        if split_mode == "test":
            eval_graphs = test_graphs
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
            prefix_graphs = train_graphs + valid_graphs
        else:
            eval_graphs = valid_graphs
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig
            prefix_graphs = train_graphs

        accumulator = self._evaluation_accumulator(state)
        with torch.no_grad():
            for time_idx, eval_snap in enumerate(tqdm(eval_list, desc=f"{split_mode} eval", leave=False)):
                timestamp = int(ts_eval[time_idx])
                query_triples = eval_snap[:, [0, 2, 1]].astype(np.int64, copy=False)
                timesteps_batch = timestamp * np.ones(len(eval_snap), dtype=np.int64)
                neg_samples_batch = state.dataset.negative_sampler.query_batch(
                    eval_snap[:, 0],
                    eval_snap[:, 2],
                    timesteps_batch,
                    edge_type=eval_snap[:, 1],
                    split_mode=split_mode,
                )
                history_list = (prefix_graphs + eval_graphs)[: len(prefix_graphs) + time_idx]
                history_list = self._history(history_list, len(history_list))
                triples_t = torch.LongTensor(query_triples).cuda()
                scores, _ = model.forward_scores(history_list, triples_t)
                for row_idx, neg_samples in enumerate(neg_samples_batch):
                    pos = int(query_triples[row_idx, 1])
                    neg = np.asarray(neg_samples, dtype=np.int64)
                    input_dict = {
                        "y_pred_pos": np.asarray(
                            [float(scores[row_idx, pos].detach().cpu().item())],
                            dtype=np.float64,
                        ),
                        "y_pred_neg": np.asarray(
                            scores[row_idx, neg].detach().cpu().numpy(),
                            dtype=np.float64,
                        ),
                        "eval_metric": [state.metric],
                    }
                    prediction_perf = state.evaluator.eval(input_dict)
                    accumulator.add(timestamp, prediction_perf)
        return accumulator.result()

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        model = self._build_model(state)
        train_graphs, valid_graphs, test_graphs = self._build_graph_lists(state)
        checkpoint_path = self._checkpoint_path(state)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=self.args.decay)

        validation_history: list[dict[str, float]] = []
        best_val_hits1 = float("-inf")
        best_val_hits3 = float("-inf")
        best_val_hits10 = float("-inf")
        best_val_periodicity_mrr_by_label: dict[str, float] = {}
        stopper = EarlyStopping(patience=int(self.args.patience))
        evaluated_epochs = 0

        if not self.config.get("test_only", False):
            for epoch in range(self.args.n_epochs):
                mean_loss = self._train_epoch(model, train_graphs, optimizer)
                print(f"Epoch {epoch:04d} | Ave Loss: {mean_loss:.4f}")
                if epoch and epoch % self.args.evaluate_every == 0:
                    evaluated_epochs += 1
                    val_result = self._evaluate_dimnet_split(
                        model,
                        state,
                        "val",
                        train_graphs,
                        valid_graphs,
                        test_graphs,
                    )
                    val_mrr, val_hits1, val_hits3, val_hits10 = val_result
                    validation_history.append(self._validation_history_entry(float(epoch), val_result))
                    print(
                        f"Validation @ epoch {epoch:04d} | "
                        f"MRR: {val_mrr:.6f} | Hits@1: {val_hits1:.6f} | "
                        f"Hits@3: {val_hits3:.6f} | Hits@10: {val_hits10:.6f}"
                    )
                    if stopper.update(val_mrr, epoch):
                        best_val_hits1 = float(val_hits1)
                        best_val_hits3 = float(val_hits3)
                        best_val_hits10 = float(val_hits10)
                        best_val_periodicity_mrr_by_label = dict(val_result.periodicity_mrr_by_label or {})
                        torch.save({"state_dict": model.state_dict(), "epoch": epoch}, checkpoint_path)
                        print(f"Saved best checkpoint: {checkpoint_path} (val_mrr={val_mrr:.6f})")
                    elif stopper.stopped:
                        print(
                            f"Early stopping at epoch {epoch:04d}: validation MRR did not improve "
                            f"for {self.args.patience} evaluated epochs."
                        )
                        break

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. Train first or set checkpoint_path."
            )
        checkpoint = torch.load(
            checkpoint_path,
            map_location=torch.device(f"cuda:{self.args.gpu}"),
            weights_only=False,
        )
        model.load_state_dict(checkpoint["state_dict"])
        if self._skip_test_eval():
            print("Skipping test evaluation because skip_test_eval is enabled.")
            test_result = self._evaluation_accumulator(state).result()
        else:
            test_result = self._evaluate_dimnet_split(
                model,
                state,
                "test",
                train_graphs,
                valid_graphs,
                test_graphs,
            )
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "dimnet",
            "dataset_id": self.dataset_artifact["dataset_id"] if self.dataset_artifact else state.dataset.dir_name,
            "variant": self.config.get("synthetic_dataset", {}).get("variant"),
            "size": self.config.get("synthetic_dataset", {}).get("size"),
            "seed": float(self.args.seed),
            "test_mrr": float(test_mrr),
            "test_hits1": float(test_hits1),
            "test_hits3": float(test_hits3),
            "test_hits10": float(test_hits10),
            "best_val_mrr": float(stopper.best_value),
            "best_val_hits1": float(best_val_hits1),
            "best_val_hits3": float(best_val_hits3),
            "best_val_hits10": float(best_val_hits10),
            "best_epoch": float(stopper.best_epoch if stopper.best_epoch >= 0 else checkpoint.get("epoch", -1)),
            "checkpoint_epoch": float(checkpoint.get("epoch", -1)),
            "early_stopped": bool(stopper.stopped),
            "patience": float(self.args.patience),
            "evaluated_epochs": float(evaluated_epochs),
            "test_evaluation_skipped": bool(self._skip_test_eval()),
        }
        self._add_periodicity_metric_mapping(metrics, best_val_periodicity_mrr_by_label, "best_val")
        self._add_periodicity_metrics(metrics, test_result, "test")
        return self._save_run_record(metrics, validation_history, checkpoint_path)
