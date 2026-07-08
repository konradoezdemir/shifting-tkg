from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import numpy as np

from synthetic.generation import (
    DEFAULT_OBSERVATION_DENSITY,
)


DATASET_SIZE_PRESETS: dict[str, dict[str, int]] = {
    "large": {"time_span": 100, "n_entities": 2500, "n_relations": 16},
}


GeneratorFn = Callable[[dict[str, Any]], list[np.ndarray]]


def _reject_variant_keys(generation_cfg: dict[str, Any], variant: str, keys: set[str], reason: str) -> None:
    present = sorted(key for key in keys if key in generation_cfg)
    if present:
        raise ValueError(f"{variant} {reason}: {', '.join(present)}.")


def _reject_keys(generation_cfg: dict[str, Any], variant: str, keys: set[str]) -> None:
    _reject_variant_keys(
        generation_cfg,
        variant,
        keys,
        "is a persistent variant and does not accept break-only parameter(s)",
    )


def _generate_fixed_null(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    from synthetic.generation import generate_fixed_null_tkg

    return generate_fixed_null_tkg(generation_cfg)


def _generate_homophily(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    from synthetic.generation import generate_homophily_tkg

    return generate_homophily_tkg(generation_cfg)


def _generate_recurrence(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    from synthetic.generation import generate_recurrence_tkg

    return generate_recurrence_tkg(generation_cfg)


def _generate_periodicity(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    from synthetic.generation import generate_periodicity_tkg

    return generate_periodicity_tkg(generation_cfg)


VARIANT_MECHANISMS: dict[str, str] = {
    "fixed_null": "fixed_null",
    "homophily_persistent": "homophily",
    "homophily_break": "homophily",
    "recurrence_persistent": "recurrence",
    "recurrence_break": "recurrence",
    "periodicity_persistent": "periodicity",
    "periodicity_break": "periodicity",
}


GENERATOR_REGISTRY: dict[str, GeneratorFn] = {
    "fixed_null": _generate_fixed_null,
    "homophily_persistent": _generate_homophily,
    "homophily_break": _generate_homophily,
    "recurrence_persistent": _generate_recurrence,
    "recurrence_break": _generate_recurrence,
    "periodicity_persistent": _generate_periodicity,
    "periodicity_break": _generate_periodicity,
}


CONTROLLED_VARIANTS = set(GENERATOR_REGISTRY)


def available_variants() -> tuple[str, ...]:
    return tuple(sorted(CONTROLLED_VARIANTS))


def resolve_synthetic_dataset_config(dataset_cfg: dict[str, Any]) -> dict[str, Any]:
    resolved = deepcopy(dataset_cfg)
    size = str(resolved.get("size", "small")).strip().lower()
    if size in DATASET_SIZE_PRESETS:
        generation = dict(DATASET_SIZE_PRESETS[size])
        generation.update(resolved.get("generation", {}))
        resolved["generation"] = generation
        resolved["size"] = size
    elif "generation" not in resolved:
        raise ValueError(
            f"Unknown synthetic_dataset.size='{size}'. Use one of: "
            f"{', '.join(sorted(DATASET_SIZE_PRESETS))}, or provide synthetic_dataset.generation."
        )

    variant = str(resolved.get("variant", resolved.get("name", "fixed_null"))).strip().lower()
    if variant not in GENERATOR_REGISTRY:
        raise ValueError(
            f"Unsupported synthetic variant '{variant}'. Implemented variants: "
            f"{', '.join(available_variants())}."
        )
    resolved["variant"] = variant
    resolved.setdefault("name", f"{variant}_{resolved.get('size', 'custom')}")

    generation_cfg = resolved["generation"]
    generation_cfg.setdefault("seed", 0)
    if variant in CONTROLLED_VARIANTS:
        if "edge_budget" not in generation_cfg and "edges_per_ts" not in generation_cfg:
            generation_cfg.setdefault("observation_density", DEFAULT_OBSERVATION_DENSITY)
        generation_cfg.setdefault("allow_self_loops", False)
        mechanism = VARIANT_MECHANISMS[variant]
        mode = "break" if variant.endswith("_break") else "persistent"
        generation_cfg["effect_mode"] = mode
        if mechanism == "homophily":
            generation_cfg.setdefault("n_classes", 5)
            if mode == "break":
                generation_cfg.setdefault("shift_ts", int(generation_cfg["time_span"]) // 2)
                _reject_variant_keys(
                    generation_cfg,
                    variant,
                    {"gamma_pre", "gamma_post"},
                    "uses class reallocation at the break and does not accept legacy gamma phase parameter(s)",
                )
                generation_cfg.setdefault("gamma", 2.0)
                generation_cfg.setdefault("class_dissolving_share", 0.5)
            else:
                _reject_keys(generation_cfg, variant, {"gamma_pre", "gamma_post", "shift_ts", "class_dissolving_share"})
                generation_cfg.setdefault("gamma", 2.0)
        elif mechanism == "recurrence":
            generation_cfg.setdefault("recurrence_mode", "decayed")
            if mode == "break":
                generation_cfg.setdefault("shift_ts", int(generation_cfg["time_span"]) // 2)
                _reject_variant_keys(
                    generation_cfg,
                    variant,
                    {"rho_pre", "rho_post"},
                    "uses memory loss at the break and does not accept legacy rho phase parameter(s)",
                )
                generation_cfg.setdefault("rho", 2.0)
                generation_cfg.setdefault("memory_loss_share", 0.5)
            else:
                _reject_keys(generation_cfg, variant, {"rho_pre", "rho_post", "shift_ts", "memory_loss_share"})
                generation_cfg.setdefault("rho", 2.0)
            generation_cfg.setdefault("decay", 0.9)
        elif mechanism == "periodicity":
            periodic_break_keys = {
                "seasonality_period_pre",
                "seasonality_period_post",
                "seasonality_duration_pre",
                "seasonality_duration_post",
                "subset_entities_pre",
                "subset_entities_post",
                "subset_relations_pre",
                "subset_relations_post",
                "seasonality_pattern_pre",
                "seasonality_pattern_post",
                "H_pre",
                "H_post",
                "L_pre",
                "L_post",
                "shift_ts",
            }
            legacy_periodicity_keys = {
                "seasonality_period",
                "seasonality_duration",
                "subset_entities",
                "subset_relations",
                "seasonality_period_pre",
                "seasonality_period_post",
                "seasonality_duration_pre",
                "seasonality_duration_post",
                "subset_entities_pre",
                "subset_entities_post",
                "subset_relations_pre",
                "subset_relations_post",
            }
            if mode == "break":
                _reject_variant_keys(
                    generation_cfg,
                    variant,
                    legacy_periodicity_keys | {"seasonality_pattern", "H", "L"},
                    "uses the pattern-based periodicity schema and does not accept legacy or persistent-only key(s)",
                )
                generation_cfg.setdefault("shift_ts", int(generation_cfg["time_span"]) // 2)
                generation_cfg.setdefault("seasonality_pattern_pre", ["H", "N"])
                generation_cfg.setdefault("seasonality_pattern_post", ["H", "L", "N", "N"])
                generation_cfg.setdefault("H_pre", {"subset_entities": 1.0 / 3.0, "subset_relations": 1.0 / 100.0})
                generation_cfg.setdefault("H_post", {"subset_entities": 0.5, "subset_relations": 0.1})
                generation_cfg.setdefault("L_pre", {"subset_entities": 1.0 / 6.0, "subset_relations": 1.0 / 100.0})
                generation_cfg.setdefault("L_post", {"subset_entities": 1.0 / 4.0, "subset_relations": 0.1})
            else:
                _reject_keys(generation_cfg, variant, periodic_break_keys | legacy_periodicity_keys)
                generation_cfg.setdefault("seasonality_pattern", ["H", "N"])
                generation_cfg.setdefault("H", {"subset_entities": 1.0 / 3.0, "subset_relations": 1.0 / 100.0})
                generation_cfg.setdefault("L", {"subset_entities": 1.0 / 6.0, "subset_relations": 1.0 / 100.0})
    return resolved


def generate_variant_snapshots(dataset_cfg: dict[str, Any]) -> list[np.ndarray]:
    variant = str(dataset_cfg["variant"]).strip().lower()
    try:
        generator = GENERATOR_REGISTRY[variant]
    except KeyError as exc:
        raise ValueError(f"Unsupported synthetic variant '{variant}'.") from exc
    return generator(dataset_cfg["generation"])


def generation_metadata(dataset_cfg: dict[str, Any]) -> dict[str, Any]:
    dataset_cfg = resolve_synthetic_dataset_config(dataset_cfg)
    variant = str(dataset_cfg["variant"]).strip().lower()
    if variant not in CONTROLLED_VARIANTS:
        return {}
    from synthetic.generation import controlled_generation_metadata

    return controlled_generation_metadata(variant, dataset_cfg["generation"])
