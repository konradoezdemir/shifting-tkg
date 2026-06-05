from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from models.cogntke import CognTKEDatasetAdapter, CognTKEModel
from runners.synthetic_base import EarlyStopping, RunnerState, SyntheticRunnerBase


class CognTKESyntheticRunner(SyntheticRunnerBase):
    model_config_key = "cogntke"
    checkpoint_prefix = "CognTKE"

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        cogntke_cfg = cfg.get("cogntke", {})
        model_cfg = cogntke_cfg.get("model", {})
        training_cfg = cogntke_cfg.get("training", {})
        runtime_cfg = cogntke_cfg.get("runtime", {})
        return SimpleNamespace(
            seed=int(cfg.get("seed", 42)),
            gpu=0 if cfg.get("device", "cuda") == "cuda" else -1,
            n_epochs=int(training_cfg.get("n_epochs", 100)),
            patience=int(training_cfg.get("patience", 20)),
            evaluate_every=int(training_cfg.get("evaluate_every", 1)),
            batch_size=int(training_cfg.get("batch_size", 128)),
            lr=float(training_cfg.get("lr", 0.005)),
            grad_norm=float(training_cfg.get("grad_norm", 1.0)),
            n_layer=int(model_cfg.get("n_layer", 3)),
            window_size=int(model_cfg.get("window_size", 10)),
            hidden_dim=int(model_cfg.get("hidden_dim", 64)),
            max_global_window_size=int(model_cfg.get("max_global_window_size", 5000)),
            attention_dim=int(model_cfg.get("attention_dim", 5)),
            act=str(model_cfg.get("act", "idd")),
            dropout=float(model_cfg.get("dropout", 0.25)),
            time_dim=int(model_cfg.get("time_dim", 16)),
            lamb=float(model_cfg.get("lamb", 0.00012)),
            model_class_name=str(model_cfg.get("model_class_name", "TRED_GNN20")),
            repo_path=runtime_cfg.get("repo_path"),
        )

    def _build_cogntke_data(self, state: RunnerState) -> CognTKEDatasetAdapter:
        return CognTKEDatasetAdapter(
            num_entity=state.num_nodes,
            base_num_relation=int(state.num_rels / 2),
            train_list=state.train_list,
            valid_list=state.valid_list,
            test_list=state.test_list,
        )

    def _build_model(self, state: RunnerState) -> CognTKEModel:
        if self.model is not None:
            return self.model  # type: ignore[return-value]
        data = self._build_cogntke_data(state)
        model = CognTKEModel(
            data=data,
            repo_path=self.args.repo_path,
            model_class_name=self.args.model_class_name,
            model_options={
                "n_layer": self.args.n_layer,
                "window_size": self.args.window_size,
                "hidden_dim": self.args.hidden_dim,
                "max_global_window_size": self.args.max_global_window_size,
                "attention_dim": self.args.attention_dim,
                "act": self.args.act,
                "dropout": self.args.dropout,
                "time_dim": self.args.time_dim,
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
        return self.saved_model_dir / f"CognTKE_{state.dataset.dir_name}_{self.args.seed}.pt"

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("CognTKE uses its own temporal index based training loop.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("CognTKE predictions are handled by the CognTKE runner.")

    def _train_epoch(self, model: CognTKEModel, optimizer: torch.optim.Optimizer) -> float:
        model.train()
        losses: list[float] = []
        train_times = list(range(self.args.n_layer, model.data.time_length_train))
        random.shuffle(train_times)
        for time_stamp in tqdm(train_times, desc="cogntke train", leave=False):
            snapshot = model.data.data_splited[time_stamp]
            if snapshot.size == 0:
                continue
            idx = np.arange(snapshot.shape[0])
            np.random.shuffle(idx)
            for start in range(0, len(idx), self.args.batch_size):
                batch_idx = idx[start : start + self.args.batch_size]
                triples = torch.LongTensor(model.data.get_batch(time_stamp, batch_idx)).cuda()
                optimizer.zero_grad()
                loss = model.loss(time_stamp, triples)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_norm)
                optimizer.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else float("nan")

    def _evaluate_cogntke_split(
        self,
        model: CognTKEModel,
        state: RunnerState,
        split_mode: str,
    ):
        model.eval()
        if split_mode == "test":
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
            time_offset = model.data.time_length_train + model.data.time_length_valid
        else:
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig
            time_offset = model.data.time_length_train

        accumulator = self._evaluation_accumulator(state)
        with torch.no_grad():
            for time_idx, eval_snap in enumerate(tqdm(eval_list, desc=f"{split_mode} eval", leave=False)):
                timestamp = int(ts_eval[time_idx])
                model_time = time_offset + time_idx
                query_triples = eval_snap.astype(np.int64, copy=False)
                timesteps_batch = timestamp * np.ones(len(query_triples), dtype=np.int64)
                neg_samples_batch = state.dataset.negative_sampler.query_batch(
                    query_triples[:, 0],
                    query_triples[:, 2],
                    timesteps_batch,
                    edge_type=query_triples[:, 1],
                    split_mode=split_mode,
                )
                for start in range(0, len(query_triples), self.args.batch_size):
                    batch = query_triples[start : start + self.args.batch_size]
                    neg_batch = neg_samples_batch[start : start + self.args.batch_size]
                    triples_t = torch.LongTensor(batch).cuda()
                    scores = model.forward_scores(model_time, triples_t)
                    for row_idx, neg_samples in enumerate(neg_batch):
                        pos = int(batch[row_idx, 2])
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
        checkpoint_path = self._checkpoint_path(state)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=self.args.lamb)

        validation_history: list[dict[str, float]] = []
        best_val_hits1 = float("-inf")
        best_val_hits3 = float("-inf")
        best_val_hits10 = float("-inf")
        best_val_periodicity_mrr_by_label: dict[str, float] = {}
        stopper = EarlyStopping(patience=int(self.args.patience))
        evaluated_epochs = 0

        if not self.config.get("test_only", False):
            for epoch in range(self.args.n_epochs):
                mean_loss = self._train_epoch(model, optimizer)
                print(f"Epoch {epoch:04d} | Ave Loss: {mean_loss:.4f}")
                if epoch and epoch % self.args.evaluate_every == 0:
                    evaluated_epochs += 1
                    val_result = self._evaluate_cogntke_split(model, state, "val")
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
        test_result = self._evaluate_cogntke_split(model, state, "test")
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "cogntke",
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
        }
        self._add_periodicity_metric_mapping(metrics, best_val_periodicity_mrr_by_label, "best_val")
        self._add_periodicity_metrics(metrics, test_result, "test")
        return self._save_run_record(metrics, validation_history, checkpoint_path)
