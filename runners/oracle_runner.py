from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from runners.synthetic_base import RunnerState, SyntheticRunnerBase
from synthetic.oracle import write_oracle_metrics
from tgb_like.utils import save_json


class OracleSyntheticRunner(SyntheticRunnerBase):
    model_config_key = "oracle"
    checkpoint_prefix = "Oracle"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.args = self._build_args(config)
        self._run_start_time = time.perf_counter()
        self.state: RunnerState | None = None
        self.model = None
        self.dataset_artifact: dict[str, str] | None = None
        self.output_dir: Path | None = None
        self.saved_model_dir: Path | None = None
        self.use_cuda = False

    def _build_args(self, config: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(seed=int(config.get("seed", 42)), gpu=-1, test_history_len=0)

    def _build_model(self, state: RunnerState) -> None:
        del state
        return None

    def _training_loss(self, *args, **kwargs):
        raise NotImplementedError("The oracle runner does not train a model.")

    def _predict(self, *args, **kwargs):
        raise NotImplementedError("The oracle runner scores candidates directly from generator metadata.")

    def run(self) -> dict[str, Any]:
        state = self._prepare_state()
        if self.output_dir is None:
            raise ValueError("output_dir is not initialized")

        oracle_artifact = write_oracle_metrics(state, self.output_dir)
        elapsed_minutes = (time.perf_counter() - self._run_start_time) / 60.0
        metrics = {
            "model": "oracle",
            "variant": self.config.get("synthetic_dataset", {}).get("variant"),
            "size": self.config.get("synthetic_dataset", {}).get("size"),
            "seed": self.args.seed,
            "runtime_minutes": float(elapsed_minutes),
            **oracle_artifact["metrics"],
        }
        validation_history: list[dict[str, float]] = []

        save_json(metrics, self.output_dir / "metrics.json")
        save_json(validation_history, self.output_dir / "validation_history.json")
        run_record = {
            "metrics": metrics,
            "oracle_artifact": oracle_artifact,
            "dataset_artifact": self.dataset_artifact,
            "dataset_metadata": state.dataset.metadata,
            "config": self.config,
            "validation_history": validation_history,
            "checkpoint_path": "",
        }
        save_json(run_record, self.output_dir / "run_record.json")
        return run_record
