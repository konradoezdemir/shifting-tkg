from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.timetraveler import (
    TimeTravelerModel,
    TimeTravelerQuadruplesDataset,
    forward_only_quads,
    synthetic_rel_to_titer,
)
from runners.synthetic_base import EarlyStopping, RunnerState, SyntheticRunnerBase


class TimeTravelerSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "timetraveler"
    checkpoint_prefix = "TimeTraveler"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.args = self._build_args(config)
        self._run_start_time = time.perf_counter()
        self.state: RunnerState | None = None
        self.model: TimeTravelerModel | None = None
        self.dataset_artifact: dict[str, str] | None = None
        self.output_dir: Path | None = None
        self.saved_model_dir: Path | None = None
        self.use_cuda = self.args.gpu >= 0 and torch.cuda.is_available()
        if self.args.gpu >= 0 and not self.use_cuda:
            raise RuntimeError(
                "CUDA is required for the synthetic TimeTraveler pipeline when device: cuda, "
                "but no GPU is available."
            )

    def _build_args(self, cfg: dict[str, Any]) -> SimpleNamespace:
        tt_cfg = cfg.get("timetraveler", {})
        model_cfg = tt_cfg.get("model", {})
        training_cfg = tt_cfg.get("training", {})
        runtime_cfg = tt_cfg.get("runtime", {})
        return SimpleNamespace(
            seed=int(cfg.get("seed", 42)),
            gpu=0 if cfg.get("device", "cuda") == "cuda" else -1,
            n_epochs=int(training_cfg.get("n_epochs", 100)),
            patience=int(training_cfg.get("patience", 20)),
            evaluate_every=int(training_cfg.get("evaluate_every", 1)),
            batch_size=int(training_cfg.get("batch_size", 512)),
            lr=float(training_cfg.get("lr", 0.001)),
            clip_gradient=float(training_cfg.get("clip_gradient", 10.0)),
            num_workers=int(training_cfg.get("num_workers", 0)),
            ent_dim=int(model_cfg.get("ent_dim", 100)),
            rel_dim=int(model_cfg.get("rel_dim", 100)),
            state_dim=int(model_cfg.get("state_dim", 100)),
            hidden_dim=int(model_cfg.get("hidden_dim", 100)),
            time_dim=int(model_cfg.get("time_dim", 20)),
            entities_embeds_method=str(model_cfg.get("entities_embeds_method", "dynamic")),
            path_length=int(model_cfg.get("path_length", 3)),
            max_action_num=int(model_cfg.get("max_action_num", 50)),
            beam_size=int(model_cfg.get("beam_size", 100)),
            Lambda=float(model_cfg.get("Lambda", 0.0)),
            Gamma=float(model_cfg.get("Gamma", 0.95)),
            Ita=float(model_cfg.get("Ita", 0.01)),
            Zita=float(model_cfg.get("Zita", 0.9)),
            repo_path=runtime_cfg.get("repo_path"),
        )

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

    def _build_model(self, state: RunnerState) -> TimeTravelerModel:
        if self.model is not None:
            return self.model
        base_num_rels = int(state.num_rels / 2)
        model = TimeTravelerModel(
            num_nodes=state.num_nodes,
            base_num_rels=base_num_rels,
            repo_path=self.args.repo_path,
            model_options={
                "cuda": self.use_cuda,
                "batch_size": self.args.batch_size,
                "ent_dim": self.args.ent_dim,
                "rel_dim": self.args.rel_dim,
                "state_dim": self.args.state_dim,
                "hidden_dim": self.args.hidden_dim,
                "time_dim": self.args.time_dim,
                "entities_embeds_method": self.args.entities_embeds_method,
                "path_length": self.args.path_length,
                "max_action_num": self.args.max_action_num,
                "beam_size": self.args.beam_size,
                "Lambda": self.args.Lambda,
                "Gamma": self.args.Gamma,
                "Ita": self.args.Ita,
                "Zita": self.args.Zita,
            },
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
        return self.saved_model_dir / f"TimeTraveler_{state.dataset.dir_name}_{self.args.seed}.pt"

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("TimeTraveler uses a policy-gradient training loop.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("TimeTraveler predictions are handled by the TimeTraveler runner.")

    def _train_epoch(
        self,
        model: TimeTravelerModel,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ):
        model.train()
        total_loss = 0.0
        total_reward = 0.0
        counter = 0
        for src_batch, rel_batch, dst_batch, time_batch in tqdm(dataloader, desc="timetraveler train", leave=False):
            if model.config["cuda"]:
                src_batch = src_batch.cuda()
                rel_batch = rel_batch.cuda()
                dst_batch = dst_batch.cuda()
                time_batch = time_batch.cuda()
            all_loss, all_logits, _, current_entities, _current_time = model(src_batch, time_batch, rel_batch)
            reward = model.pg.get_reward(current_entities, dst_batch)
            cum_discounted_reward = model.pg.calc_cum_discounted_reward(reward)
            reinforce_loss = model.pg.calc_reinforce_loss(all_loss, all_logits, cum_discounted_reward)
            model.pg.baseline.update(torch.mean(cum_discounted_reward))
            model.pg.now_epoch += 1

            optimizer.zero_grad()
            reinforce_loss.backward()
            if self.args.clip_gradient:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.clip_gradient)
            optimizer.step()
            total_loss += float(reinforce_loss.detach().cpu().item())
            total_reward += float(torch.mean(reward).detach().cpu().item())
            counter += 1
        if counter == 0:
            return float("nan"), float("nan")
        return total_loss / counter, total_reward / counter

    def _evaluate_timetraveler_split(
        self,
        model: TimeTravelerModel,
        state: RunnerState,
        split_mode: str,
    ):
        model.eval()
        if split_mode == "test":
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
        else:
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig

        base_num_rels = int(state.num_rels / 2)
        accumulator = self._evaluation_accumulator(state)
        device = torch.device(f"cuda:{self.args.gpu}") if model.config["cuda"] else torch.device("cpu")
        for time_idx, eval_snap in enumerate(tqdm(eval_list, desc=f"timetraveler {split_mode} eval", leave=False)):
            timestamp = int(ts_eval[time_idx])
            timesteps_batch = timestamp * np.ones(len(eval_snap), dtype=np.int64)
            neg_samples_batch = state.dataset.negative_sampler.query_batch(
                eval_snap[:, 0],
                eval_snap[:, 2],
                timesteps_batch,
                edge_type=eval_snap[:, 1],
                split_mode=split_mode,
            )
            titer_rels = synthetic_rel_to_titer(eval_snap[:, 1], base_num_rels)
            src_t = torch.LongTensor(eval_snap[:, 0]).to(device)
            rel_t = torch.LongTensor(titer_rels).to(device)
            ts_t = torch.LongTensor(timesteps_batch).to(device)
            current_entities, beam_prob = model.beam_scores(src_t, ts_t, rel_t)
            for row_idx, neg_samples in enumerate(neg_samples_batch):
                candidate_nodes = np.concatenate(
                    ([int(eval_snap[row_idx, 2])], np.asarray(neg_samples, dtype=np.int64)),
                    axis=0,
                )
                score_by_entity: dict[int, float] = {}
                order = np.argsort(-beam_prob[row_idx])
                for idx in order:
                    entity = int(current_entities[row_idx][idx])
                    score = float(beam_prob[row_idx][idx])
                    score_by_entity[entity] = max(score_by_entity.get(entity, -1.0e10), score)
                scores = np.asarray(
                    [score_by_entity.get(int(candidate), -1.0e10) for candidate in candidate_nodes],
                    dtype=np.float64,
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

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        model = self._build_model(state)
        checkpoint_path = self._checkpoint_path(state)
        all_quads, train_quads, _val_quads, _test_quads = self._split_quads(state)
        base_num_rels = int(state.num_rels / 2)
        model.set_environment(forward_only_quads(all_quads, base_num_rels))

        train_forward = forward_only_quads(train_quads, base_num_rels)
        train_dataset = TimeTravelerQuadruplesDataset(train_forward, base_num_rels)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=0.00001)
        validation_history: list[dict[str, float]] = []
        best_val_hits1 = float("-inf")
        best_val_hits3 = float("-inf")
        best_val_hits10 = float("-inf")
        best_val_periodicity_mrr_by_label: dict[str, float] = {}
        stopper = EarlyStopping(patience=int(self.args.patience))
        evaluated_epochs = 0

        if not self.config.get("test_only", False):
            for epoch in range(self.args.n_epochs):
                mean_loss, mean_reward = self._train_epoch(model, train_dataloader, optimizer)
                print(f"Epoch {epoch:04d} | Loss: {mean_loss:.4f} | Reward: {mean_reward:.4f}")
                if epoch % self.args.evaluate_every == 0:
                    evaluated_epochs += 1
                    val_result = self._evaluate_timetraveler_split(model, state, "val")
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
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "epoch": epoch,
                            },
                            checkpoint_path,
                        )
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
        checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if self._skip_test_eval():
            print("Skipping test evaluation because skip_test_eval is enabled.")
            test_result = self._evaluation_accumulator(state).result()
        else:
            test_result = self._evaluate_timetraveler_split(model, state, "test")
        test_mrr, test_hits1, test_hits3, test_hits10 = test_result
        metrics = {
            "model": "timetraveler",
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
