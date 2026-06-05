#!/usr/bin/env python3
"""Generate a synthetic TKG dataset from a YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from synthetic.generation import ensure_dataset_generated


def load_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Top-level config must be a mapping/object.")
    return data


def dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    if "synthetic_dataset" in config:
        dataset_cfg = config["synthetic_dataset"]
    else:
        dataset_cfg = config
    if not isinstance(dataset_cfg, dict):
        raise ValueError("synthetic_dataset must be a mapping/object.")
    return dataset_cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic temporal knowledge graph.")
    parser.add_argument("--config", default="configs/generation.yaml", help="YAML config path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = ensure_dataset_generated(dataset_config(load_yaml(args.config)))
    print(json.dumps(artifact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
