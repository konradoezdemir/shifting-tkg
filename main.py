#!/usr/bin/env python3
"""YAML-driven orchestrator for synthetic TKG experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

import runners  # noqa: F401 - imports register available model runners
from runners.registry import available_runners, get_runner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a synthetic TKG benchmark.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/regcn.yaml",
        help="Path to YAML run config",
    )
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Top-level config must be a mapping/object.")
    return data


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    model_name = str(config.get("model", "regcn")).strip().lower()
    runner_cls = get_runner(model_name)
    print(f"Running model '{model_name}'. Available models: {', '.join(available_runners())}")
    runner = runner_cls(config)
    results = runner.run()
    print("Final run record:")
    print(json.dumps(results["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
