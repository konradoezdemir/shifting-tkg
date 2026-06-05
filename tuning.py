from __future__ import annotations

import copy
import itertools
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml


TUNING_META_KEY = "tuning"


def as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def load_tune_config(path: str | Path) -> dict[str, Any]:
    tune_path = Path(path)
    if not tune_path.exists():
        raise FileNotFoundError(f"Tune config not found: {tune_path}")
    data = yaml.safe_load(tune_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level tune config must be a mapping: {tune_path}")
    return data


def tune_config_path(sweep_cfg: dict[str, Any]) -> Path:
    base = sweep_cfg.get("base", {})
    if not isinstance(base, dict):
        return Path("configs/tune.yaml")
    return Path(str(base.get("tune_config", "configs/tune.yaml")))


def tuning_enabled(sweep_cfg: dict[str, Any]) -> bool:
    base = sweep_cfg.get("base", {})
    return as_bool(base.get("tune", False)) if isinstance(base, dict) else False


def tune_seed(sweep_cfg: dict[str, Any]) -> int:
    base = sweep_cfg.get("base", {})
    if isinstance(base, dict) and "tune_seed" in base:
        return int(base["tune_seed"])
    matrix = sweep_cfg.get("matrix", {})
    seeds = matrix.get("seeds", [1]) if isinstance(matrix, dict) else [1]
    if not seeds:
        return 1
    return int(seeds[0])


def annotate_loop_tuning_config(
    config: dict[str, Any],
    tune_cfg_path: str | Path,
    candidate_count: int,
) -> dict[str, Any]:
    annotated = copy.deepcopy(config)
    dataset = annotated.get("synthetic_dataset", {})
    annotated[TUNING_META_KEY] = {
        "enabled": True,
        "mode": "loop",
        "label": "loop",
        "candidate_count": int(candidate_count),
        "tune_config": str(tune_cfg_path),
        "parameters": {},
        "group_key": {
            "model": annotated.get("model"),
            "variant": dataset.get("variant") if isinstance(dataset, dict) else None,
            "size": dataset.get("size") if isinstance(dataset, dict) else None,
            "seed": annotated.get("seed"),
        },
    }
    return annotated


def loop_tuning_enabled(config: dict[str, Any]) -> bool:
    tuning = config.get(TUNING_META_KEY, {})
    return (
        isinstance(tuning, dict)
        and bool(tuning.get("enabled", False))
        and str(tuning.get("mode", "")).strip().lower() == "loop"
    )


def expand_tuned_configs(
    config: dict[str, Any],
    tune_cfg: dict[str, Any] | None,
    enabled: bool,
) -> Iterable[dict[str, Any]]:
    """Yield one or more run configs for the already selected sweep model."""
    model = str(config.get("model", "")).strip().lower()
    if not enabled or not tune_cfg or model == "oracle":
        yield annotate_tuning(config, enabled=False, parameters={}, label="default")
        return

    model_tune_cfg = tune_cfg.get(model)
    if model_tune_cfg is None:
        yield annotate_tuning(config, enabled=False, parameters={}, label="default")
        return
    if not isinstance(model_tune_cfg, dict):
        raise ValueError(f"Tune block for model '{model}' must be a mapping.")

    patches = list(model_tune_patches(model, model_tune_cfg))
    if not patches:
        yield annotate_tuning(config, enabled=False, parameters={}, label="default")
        return

    for parameters in patches:
        tuned = copy.deepcopy(config)
        apply_tune_parameters(tuned, model, parameters)
        label = tune_label(parameters)
        yield annotate_tuning(tuned, enabled=True, parameters=parameters, label=label)


def candidate_configs_for_base(config: dict[str, Any], tune_cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
    model = str(config.get("model", "")).strip().lower()
    if model == "oracle":
        return [annotate_tuning(config, enabled=False, parameters={}, label="default")]
    return list(expand_tuned_configs(config, tune_cfg, enabled=True))


def model_tune_patches(model: str, model_tune_cfg: dict[str, Any]) -> Iterable[dict[str, Any]]:
    supported = supported_tune_keys(model)
    unknown = sorted(set(model_tune_cfg) - set(supported))
    if unknown:
        raise ValueError(f"Unsupported tune key(s) for model '{model}': {', '.join(unknown)}")

    if model == "recurrency_baseline":
        parameters = {
            key: bool(model_tune_cfg[key])
            for key in ("learn_lmbda_psi", "learn_alpha")
            if key in model_tune_cfg
        }
        if parameters:
            yield parameters
        return

    keys = [key for key in supported if key in model_tune_cfg]
    if not keys:
        return

    grids = [as_grid(model_tune_cfg[key]) for key in keys]
    for values in itertools.product(*grids):
        yield dict(zip(keys, values))


def supported_tune_keys(model: str) -> tuple[str, ...]:
    return {
        "regcn": ("n_layers", "history_len"),
        "tlogic": ("num_walks", "transition_distr", "rule_lengths", "window", "top_k", "alpha", "lmbda"),
        "dimnet": ("history_len", "num_ly", "num_head"),
        "timetraveler": ("max_action_num",),
        "recurrency_baseline": ("learn_lmbda_psi", "learn_alpha"),
    }.get(model, ())


def as_grid(value: Any) -> list[Any]:
    if isinstance(value, list):
        return copy.deepcopy(value)
    return [copy.deepcopy(value)]


def annotate_tuning(
    config: dict[str, Any],
    *,
    enabled: bool,
    parameters: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    tuned = copy.deepcopy(config)
    dataset = tuned.get("synthetic_dataset", {})
    tuned[TUNING_META_KEY] = {
        "enabled": bool(enabled),
        "label": label,
        "parameters": copy.deepcopy(parameters),
        "group_key": {
            "model": tuned.get("model"),
            "variant": dataset.get("variant") if isinstance(dataset, dict) else None,
            "size": dataset.get("size") if isinstance(dataset, dict) else None,
            "seed": tuned.get("seed"),
        },
    }
    return tuned


def apply_tune_parameters(config: dict[str, Any], model: str, parameters: dict[str, Any]) -> None:
    if model == "regcn":
        if "n_layers" in parameters:
            set_nested(config, ("regcn", "model", "n_layers"), parameters["n_layers"])
        if "history_len" in parameters:
            set_nested(config, ("regcn", "training", "train_history_len"), parameters["history_len"])
            set_nested(config, ("regcn", "training", "test_history_len"), parameters["history_len"])
        return

    if model == "tlogic":
        if "num_walks" in parameters:
            set_nested(config, ("tlogic", "learning", "num_walks"), parameters["num_walks"])
        if "transition_distr" in parameters:
            set_nested(config, ("tlogic", "learning", "transition_distr"), parameters["transition_distr"])
        if "rule_lengths" in parameters:
            set_nested(config, ("tlogic", "learning", "rule_lengths"), parameters["rule_lengths"])
        if "window" in parameters:
            set_nested(config, ("tlogic", "application", "window"), parameters["window"])
        if "top_k" in parameters:
            set_nested(config, ("tlogic", "application", "top_k"), parameters["top_k"])
        if "lmbda" in parameters:
            set_nested(config, ("tlogic", "application", "lmbda"), parameters["lmbda"])
        if "alpha" in parameters:
            set_nested(config, ("tlogic", "application", "alpha"), parameters["alpha"])
        sync_tlogic_score_args(config)
        return

    if model == "dimnet":
        for key in ("history_len", "num_ly", "num_head"):
            if key in parameters:
                set_nested(config, ("dimnet", "model", key), parameters[key])
        return

    if model == "timetraveler":
        if "max_action_num" in parameters:
            set_nested(config, ("timetraveler", "model", "max_action_num"), parameters["max_action_num"])
        return

    if model == "recurrency_baseline":
        for key in ("learn_lmbda_psi", "learn_alpha"):
            if key in parameters:
                set_nested(config, ("recurrency_baseline", "tuning", key), bool(parameters[key]))
        return

    if parameters:
        raise ValueError(f"Model '{model}' has tune parameters but no mapping.")


def sweep_override_from_parameters(model: str, parameters: dict[str, Any]) -> dict[str, Any]:
    override = {model: {}}
    apply_tune_parameters(override, model, parameters)
    return override


def sync_tlogic_score_args(config: dict[str, Any]) -> None:
    application = config.setdefault("tlogic", {}).setdefault("application", {})
    score_args = application.get("score_args", [0.1, 0.5])
    if not isinstance(score_args, list) or len(score_args) != 2:
        raise ValueError("tlogic.application.score_args must contain [lambda, alpha].")
    lmbda = float(application.get("lmbda", score_args[0]))
    alpha = float(application.get("alpha", score_args[1]))
    application["lmbda"] = lmbda
    application["alpha"] = alpha
    application["score_args"] = [lmbda, alpha]


def set_nested(config: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = config
    for key in path[:-1]:
        next_value = current.setdefault(key, {})
        if not isinstance(next_value, dict):
            raise ValueError(f"Cannot set nested config path {'.'.join(path)} through non-mapping '{key}'.")
        current = next_value
    current[path[-1]] = copy.deepcopy(value)


def tune_label(parameters: dict[str, Any]) -> str:
    if not parameters:
        return "default"
    parts = [f"{short_key(key)}_{format_label_value(parameters[key])}" for key in sorted(parameters)]
    return sanitize_label("__".join(parts))


def short_key(key: str) -> str:
    return {
        "history_len": "hist",
        "n_layers": "layers",
        "num_walks": "walks",
        "transition_distr": "trans",
        "rule_lengths": "rules",
        "window": "win",
        "top_k": "topk",
        "alpha": "alpha",
        "lmbda": "lmbda",
        "num_ly": "ly",
        "num_head": "head",
        "max_action_num": "actions",
        "learn_lmbda_psi": "learn_lmbda",
        "learn_alpha": "learn_alpha",
    }.get(key, key)


def format_label_value(value: Any) -> str:
    if isinstance(value, float):
        text = f"{value:.12g}"
    elif isinstance(value, list):
        text = "-".join(format_label_value(item) for item in value)
    else:
        text = str(value)
    return text.replace(".", "p").replace("-", "m")


def sanitize_label(label: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    return label.strip("_") or "default"


def format_tune_parameters(parameters: dict[str, Any]) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))
