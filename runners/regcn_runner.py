from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from models.regcn import RecurrentRGCNREGCN
from runners.synthetic_base import EarlyStopping, RunnerState, SyntheticRunnerBase


class RegcnSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "regcn"
    checkpoint_prefix = "REGCN"

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        regcn_cfg = cfg.get("regcn", {})
        model_cfg = regcn_cfg.get("model", {})
        training_cfg = regcn_cfg.get("training", {})
        dropout_cfg = regcn_cfg.get("dropout", {})
        architecture_cfg = regcn_cfg.get("architecture", {})
        regularization_cfg = regcn_cfg.get("regularization", {})
        logging_cfg = regcn_cfg.get("logging", {})
        runtime_cfg = regcn_cfg.get("runtime", {})
        return SimpleNamespace(
            dataset="tkgl-synthetic",
            seed=int(cfg.get("seed", 42)),
            gpu=0 if cfg.get("device", "cuda") == "cuda" else -1,
            decoder=str(model_cfg.get("decoder", "convtranse")),
            encoder=str(model_cfg.get("encoder", "uvrgcn")),
            n_hidden=int(model_cfg.get("n_hidden", 200)),
            n_layers=int(model_cfg.get("n_layers", 2)),
            n_bases=int(model_cfg.get("n_bases", 100)),
            n_basis=int(model_cfg.get("n_basis", 100)),
            dropout=float(model_cfg.get("dropout", 0.2)),
            n_epochs=int(training_cfg.get("n_epochs", 100)),
            train_history_len=int(training_cfg.get("train_history_len", 3)),
            test_history_len=int(training_cfg.get("test_history_len", 3)),
            evaluate_every=int(training_cfg.get("evaluate_every", 1)),
            grad_norm=float(training_cfg.get("grad_norm", 1.0)),
            lr=float(training_cfg.get("lr", 0.001)),
            task_weight=float(training_cfg.get("task_weight", 0.7)),
            patience=int(training_cfg.get("patience", 20)),
            input_dropout=float(dropout_cfg.get("input_dropout", 0.2)),
            hidden_dropout=float(dropout_cfg.get("hidden_dropout", 0.2)),
            feat_dropout=float(dropout_cfg.get("feat_dropout", 0.2)),
            self_loop=self._as_bool(architecture_cfg.get("self_loop", True)),
            skip_connect=self._as_bool(architecture_cfg.get("skip_connect", False)),
            layer_norm=self._as_bool(architecture_cfg.get("layer_norm", True)),
            aggregation=str(architecture_cfg.get("aggregation", "none")),
            weight=float(regularization_cfg.get("weight", 0.5)),
            discount=float(regularization_cfg.get("discount", 1.0)),
            angle=float(regularization_cfg.get("angle", 10)),
            log_per_rel=self._as_bool(logging_cfg.get("log_per_rel", False)),
            batch_size=int(runtime_cfg.get("batch_size", 1)),
            test=self._as_bool(runtime_cfg.get("test", False)),
            run_analysis=self._as_bool(runtime_cfg.get("run_analysis", False)),
            run_statistic=self._as_bool(runtime_cfg.get("run_statistic", False)),
            multi_step=self._as_bool(runtime_cfg.get("multi_step", False)),
            topk=int(runtime_cfg.get("topk", 10)),
            add_static_graph=self._as_bool(runtime_cfg.get("add_static_graph", False)),
            add_rel_word=self._as_bool(runtime_cfg.get("add_rel_word", False)),
            relation_evaluation=self._as_bool(runtime_cfg.get("relation_evaluation", False)),
            relation_prediction=self._as_bool(runtime_cfg.get("relation_prediction", False)),
            entity_prediction=self._as_bool(runtime_cfg.get("entity_prediction", True)),
            split_by_relation=self._as_bool(runtime_cfg.get("split_by_relation", False)),
            dilate_len=int(runtime_cfg.get("dilate_len", 1)),
            grid_search=self._as_bool(runtime_cfg.get("grid_search", False)),
            tune=str(runtime_cfg.get("tune", "n_hidden,n_layers,dropout,n_bases")),
            num_k=int(runtime_cfg.get("num_k", 500)),
            run_nr=int(runtime_cfg.get("run_nr", 1)),
            opn=str(runtime_cfg.get("opn", "sub")),
            repo_path=runtime_cfg.get("repo_path"),
        )

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    def _build_model(self, state: RunnerState) -> RecurrentRGCNREGCN:
        if self.model is not None:
            return self.model  # type: ignore[return-value]

        model = RecurrentRGCNREGCN(
            self.args.decoder,
            self.args.encoder,
            state.num_nodes,
            int(state.num_rels / 2),
            0,
            0,
            self.args.n_hidden,
            self.args.opn,
            sequence_len=self.args.train_history_len,
            repo_path=self.args.repo_path,
            num_bases=self.args.n_bases,
            num_basis=self.args.n_basis,
            num_hidden_layers=self.args.n_layers,
            dropout=self.args.dropout,
            self_loop=self.args.self_loop,
            skip_connect=self.args.skip_connect,
            layer_norm=self.args.layer_norm,
            input_dropout=self.args.input_dropout,
            hidden_dropout=self.args.hidden_dropout,
            feat_dropout=self.args.feat_dropout,
            aggregation=self.args.aggregation,
            weight=self.args.weight,
            discount=self.args.discount,
            angle=self.args.angle,
            use_static=self.args.add_static_graph,
            entity_prediction=self.args.entity_prediction,
            relation_prediction=self.args.relation_prediction,
            use_cuda=self.use_cuda,
            gpu=self.args.gpu,
            analysis=self.args.run_analysis,
        )
        if self.use_cuda:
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
        return self.saved_model_dir / f"REGCN_{state.dataset.dir_name}_{self.args.seed}.pt"

    def _training_loss(
        self,
        model: torch.nn.Module,
        history_glist: list[Any],
        output: torch.Tensor,
    ) -> torch.Tensor:
        loss_e, loss_r, loss_static = model.get_loss(
            history_glist,
            output,
            None,
            self.use_cuda,
        )
        return self.args.task_weight * loss_e + (1 - self.args.task_weight) * loss_r + loss_static

    def _predict(
        self,
        model: torch.nn.Module,
        history_glist: list[Any],
        state: RunnerState,
        eval_triples_input: torch.Tensor,
        neg_samples_batch: list[np.ndarray],
        pos_samples_batch: torch.Tensor,
    ) -> tuple[Any, list[float], list[float], list[float], list[float]]:
        with torch.no_grad():
            scores = model.score_triples(history_glist, eval_triples_input, self.use_cuda)
        perf_list = []
        hits1_list = []
        hits3_list = []
        hits10_list = []
        for row_idx, neg_samples in enumerate(neg_samples_batch):
            pos = int(pos_samples_batch[row_idx].detach().cpu().item())
            neg = torch.as_tensor(neg_samples, dtype=torch.long, device=scores.device)
            input_dict = {
                "y_pred_pos": np.asarray([float(scores[row_idx, pos].detach().cpu().item())], dtype=np.float64),
                "y_pred_neg": np.asarray(scores[row_idx, neg].detach().cpu().numpy(), dtype=np.float64),
                "eval_metric": [state.metric],
            }
            prediction_perf = state.evaluator.eval(input_dict)
            perf_list.append(prediction_perf[state.metric])
            hits1_list.append(prediction_perf["hits@1"])
            hits3_list.append(prediction_perf["hits@3"])
            hits10_list.append(prediction_perf["hits@10"])
        return scores, perf_list, hits1_list, hits3_list, hits10_list

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        model = self._build_model(state)
        checkpoint_path = self._checkpoint_path(state)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=1e-5)

        validation_history: list[dict[str, float]] = []
        best_val_hits1 = float("-inf")
        best_val_hits3 = float("-inf")
        best_val_hits10 = float("-inf")
        best_val_periodicity_mrr_by_label: dict[str, float] = {}
        stopper = EarlyStopping(patience=int(self.args.patience))
        evaluated_epochs = 0

        if not self.config.get("test_only", False):
            for epoch in range(self.args.n_epochs):
                model.train()
                losses: list[float] = []
                idx = list(range(len(state.train_list)))
                random.shuffle(idx)
                for train_sample_num in tqdm(idx, desc=f"epoch {epoch:04d}", leave=False):
                    if train_sample_num == 0:
                        continue
                    output = state.train_list[train_sample_num : train_sample_num + 1]
                    if train_sample_num - self.args.train_history_len < 0:
                        input_list = state.train_list[0:train_sample_num]
                    else:
                        input_list = state.train_list[
                            train_sample_num - self.args.train_history_len : train_sample_num
                        ]
                    history_glist = self._history_graphs(state, input_list)
                    output_t = (
                        [torch.from_numpy(_).long().cuda() for _ in output]
                        if self.use_cuda
                        else [torch.from_numpy(_).long() for _ in output]
                    )
                    loss = self._training_loss(model, history_glist, output_t[0])
                    losses.append(float(loss.item()))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_norm)
                    optimizer.step()
                    optimizer.zero_grad()

                mean_loss = float(np.mean(losses)) if losses else float("nan")
                print(f"Epoch {epoch:04d} | Ave Loss: {mean_loss:.4f}")

                if epoch and epoch % self.args.evaluate_every == 0:
                    evaluated_epochs += 1
                    val_result = self._evaluate_split(
                        model,
                        state,
                        "val",
                        state.train_list,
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
            map_location=torch.device(f"cuda:{self.args.gpu}") if self.use_cuda else torch.device("cpu"),
            weights_only=False,
        )
        model.load_state_dict(checkpoint["state_dict"])
        if self._skip_test_eval():
            print("Skipping test evaluation because skip_test_eval is enabled.")
            test_result = self._evaluation_accumulator(state).result()
        else:
            test_result = self._evaluate_split(
                model,
                state,
                "test",
                state.train_list + state.valid_list,
            )
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "regcn",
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
