from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tgb_like.utils import save_json


DEFAULT_OBSERVATION_DENSITY = 1e-4
REMOVED_EDGE_DENSITY_KEYS = {
    "edge_density",
    "edge_density_pre",
    "edge_density_post",
    "edge_density_start",
    "edge_density_end",
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def admissible_triple_count(
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool = False,
) -> int:
    if n_entities <= 1:
        raise ValueError("n_entities must be greater than 1")
    if n_relations <= 0:
        raise ValueError("n_relations must be positive")
    tails_per_source = n_entities if allow_self_loops else n_entities - 1
    return int(n_entities * n_relations * tails_per_source)


def observation_count_from_density(admissible_count: int, observation_density: float) -> int:
    if admissible_count < 0:
        raise ValueError("admissible_count must be non-negative")
    if not (0.0 <= observation_density <= 1.0):
        raise ValueError(f"observation_density must lie in [0, 1], got {observation_density}")
    return int(round(admissible_count * observation_density))


def distribute_observations(total_observations: int, time_span: int) -> list[int]:
    if total_observations < 0:
        raise ValueError("total_observations must be non-negative")
    if time_span <= 0:
        raise ValueError("time_span must be positive")
    base, remainder = divmod(int(total_observations), int(time_span))
    return [base + (1 if ts < remainder else 0) for ts in range(time_span)]


def budget_from_observation_density(
    admissible_count: int,
    observation_density: float,
    time_span: int,
) -> list[int]:
    return distribute_observations(
        observation_count_from_density(admissible_count, observation_density),
        time_span,
    )


def reject_removed_edge_density_keys(generation_cfg: dict[str, Any]) -> None:
    present = sorted(key for key in REMOVED_EDGE_DENSITY_KEYS if key in generation_cfg)
    if present:
        raise ValueError(
            "edge_density generation controls have been removed; use observation_density "
            "for dataset-level budget sizing or explicit edges_per_ts/edge_budget. "
            f"Unsupported key(s): {', '.join(present)}"
        )


def build_admissible_triples(
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool = False,
) -> np.ndarray:
    total = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    return triple_indices_to_quads(
        np.arange(total, dtype=np.int64),
        n_entities=n_entities,
        n_relations=n_relations,
        allow_self_loops=allow_self_loops,
    )[:, :3]


def triple_indices_to_quads(
    indices: np.ndarray,
    *,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool = False,
    timestamp: int | None = None,
) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    tails_per_source = n_entities if allow_self_loops else n_entities - 1
    triples_per_source = n_relations * tails_per_source
    src = indices // triples_per_source
    remainder = indices % triples_per_source
    rel = remainder // tails_per_source
    dst_slot = remainder % tails_per_source
    if allow_self_loops:
        dst = dst_slot
    else:
        dst = dst_slot + (dst_slot >= src)
    if timestamp is None:
        return np.stack([src, rel, dst], axis=1).astype(np.int64, copy=False)
    ts = np.full(indices.shape[0], int(timestamp), dtype=np.int64)
    return np.stack([src, rel, dst, ts], axis=1).astype(np.int64, copy=False)


def triple_to_index(
    src: int,
    rel: int,
    dst: int,
    *,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool = False,
) -> int:
    if not (0 <= src < n_entities and 0 <= dst < n_entities):
        raise ValueError("triple contains invalid entity IDs")
    if not (0 <= rel < n_relations):
        raise ValueError("triple contains an invalid relation ID")
    if not allow_self_loops and src == dst:
        raise ValueError("self-loops are not admissible")
    tails_per_source = n_entities if allow_self_loops else n_entities - 1
    dst_slot = dst if allow_self_loops or dst < src else dst - 1
    return int(src * n_relations * tails_per_source + rel * tails_per_source + dst_slot)


def resolve_edge_budget(
    time_span: int,
    generation_cfg: dict[str, Any],
    admissible_count: int,
    *,
    default_edges_per_ts: int | None = None,
    default_observation_density: float = DEFAULT_OBSERVATION_DENSITY,
) -> list[int]:
    if time_span <= 0:
        raise ValueError("time_span must be positive")
    reject_removed_edge_density_keys(generation_cfg)

    if "edge_budget" in generation_cfg and generation_cfg["edge_budget"] is not None:
        edge_budget = [int(x) for x in generation_cfg["edge_budget"]]
        if len(edge_budget) != time_span:
            raise ValueError(
                f"edge_budget length must equal time_span ({time_span}); got {len(edge_budget)}"
            )
    else:
        if "edges_per_ts" in generation_cfg and generation_cfg["edges_per_ts"] is not None:
            edges_per_ts = int(generation_cfg["edges_per_ts"])
        elif default_edges_per_ts is not None:
            edges_per_ts = int(default_edges_per_ts)
        elif "observation_density" in generation_cfg and generation_cfg["observation_density"] is not None:
            edge_budget = budget_from_observation_density(
                admissible_count,
                float(generation_cfg["observation_density"]),
                time_span,
            )
            edges_per_ts = None
        else:
            edge_budget = budget_from_observation_density(admissible_count, default_observation_density, time_span)
            edges_per_ts = None
        if edges_per_ts is not None:
            edge_budget = [edges_per_ts for _ in range(time_span)]

    for idx, budget in enumerate(edge_budget):
        if budget < 0:
            raise ValueError(f"edge budget at timestamp {idx} is negative: {budget}")
        if budget > admissible_count:
            raise ValueError(
                f"edge budget at timestamp {idx} ({budget}) exceeds admissible triple "
                f"count ({admissible_count})"
            )
    return edge_budget


def validate_shift_ts(shift_ts: int, time_span: int) -> None:
    if not (0 <= shift_ts < time_span):
        raise ValueError(f"shift_ts must be in [0, {time_span - 1}], got {shift_ts}")


def sample_uniform_snapshot_indices(
    admissible_count: int,
    m_t: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if m_t == 0:
        return np.empty(0, dtype=np.int64)
    return rng.choice(admissible_count, size=int(m_t), replace=False).astype(np.int64, copy=False)


def _stable_exp(value: float | np.ndarray) -> float | np.ndarray:
    return np.exp(np.clip(value, -700.0, 700.0))


def sample_uniform_snapshot(
    n_entities: int,
    n_relations: int,
    m_t: int,
    rng: np.random.Generator,
    *,
    allow_self_loops: bool = False,
    timestamp: int,
) -> np.ndarray:
    admissible_count = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    indices = sample_uniform_snapshot_indices(admissible_count, m_t, rng)
    return triple_indices_to_quads(
        indices,
        n_entities=n_entities,
        n_relations=n_relations,
        allow_self_loops=allow_self_loops,
        timestamp=timestamp,
    )


def _sample_from_members(
    members: np.ndarray,
    forbidden: int,
    rng: np.random.Generator,
) -> int:
    if members.size == 0:
        raise ValueError("cannot sample from an empty entity stratum")
    if members.size == 1 and int(members[0]) == forbidden:
        raise ValueError("entity stratum only contains the forbidden self-loop")
    while True:
        candidate = int(members[int(rng.integers(0, members.size))])
        if candidate != forbidden:
            return candidate


def _build_class_members(latent_classes: np.ndarray, n_classes: int) -> list[np.ndarray]:
    return [np.where(latent_classes == class_id)[0].astype(np.int64) for class_id in range(n_classes)]


def _homophily_break_rng(seed: int, *parts: str) -> np.random.Generator:
    token = "|".join([str(seed), "homophily_break", *parts])
    digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def recurrence_break_rng(seed: int, *parts: str) -> np.random.Generator:
    token = "|".join([str(seed), "recurrence_break", *parts])
    digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def sample_latent_classes(
    n_entities: int,
    n_classes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if not (1 < n_classes <= n_entities):
        raise ValueError("n_classes must be greater than 1 and no larger than n_entities")
    classes = np.arange(n_entities, dtype=np.int64) % n_classes
    rng.shuffle(classes)
    return classes


def reallocate_homophily_classes(
    latent_classes: np.ndarray,
    n_classes: int,
    class_dissolving_share: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 <= class_dissolving_share <= 1.0):
        raise ValueError(f"class_dissolving_share must lie in [0, 1], got {class_dissolving_share}")
    dissolved_count = int(round(n_classes * class_dissolving_share))
    if dissolved_count == 0:
        return latent_classes.copy(), np.empty(0, dtype=np.int64)

    dissolved_classes = np.sort(rng.choice(n_classes, size=dissolved_count, replace=False).astype(np.int64))
    dissolved_mask = np.isin(latent_classes, dissolved_classes)
    dissolved_entities = np.where(dissolved_mask)[0]
    reassigned = latent_classes.copy()

    replacement_classes = np.resize(dissolved_classes, dissolved_entities.size).astype(np.int64, copy=False)
    rng.shuffle(replacement_classes)
    reassigned[dissolved_entities] = replacement_classes
    return reassigned, dissolved_classes


def _sample_homophily_index(
    *,
    latent_classes: np.ndarray,
    class_members: list[np.ndarray],
    class_counts: np.ndarray,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool,
    same_class: bool,
    rng: np.random.Generator,
) -> int:
    if same_class:
        per_src_counts = class_counts[latent_classes] - (0 if allow_self_loops else 1)
    else:
        per_src_counts = n_entities - class_counts[latent_classes]
    valid_sources = np.where(per_src_counts > 0)[0]
    weights = per_src_counts[valid_sources].astype(np.float64)
    source = int(rng.choice(valid_sources, p=weights / weights.sum()))
    rel = int(rng.integers(0, n_relations))
    source_class = int(latent_classes[source])
    if same_class:
        dst = _sample_from_members(class_members[source_class], source, rng) if not allow_self_loops else int(
            rng.choice(class_members[source_class])
        )
    else:
        other_classes = np.where(np.arange(len(class_counts)) != source_class)[0]
        class_weights = class_counts[other_classes].astype(np.float64)
        dst_class = int(rng.choice(other_classes, p=class_weights / class_weights.sum()))
        dst = int(rng.choice(class_members[dst_class]))
    return triple_to_index(
        source,
        rel,
        dst,
        n_entities=n_entities,
        n_relations=n_relations,
        allow_self_loops=allow_self_loops,
    )


def sample_homophily_snapshot_indices(
    *,
    latent_classes: np.ndarray,
    n_classes: int,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool,
    m_t: int,
    gamma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if m_t == 0:
        return np.empty(0, dtype=np.int64)
    class_members = _build_class_members(latent_classes, n_classes)
    class_counts = np.asarray([len(members) for members in class_members], dtype=np.int64)
    same_total = int(sum(count * (count if allow_self_loops else count - 1) for count in class_counts) * n_relations)
    total = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    diff_total = total - same_total
    same_weight = float(_stable_exp(gamma))
    used: set[int] = set()
    used_same = 0
    used_diff = 0
    chosen: list[int] = []

    while len(chosen) < m_t:
        same_mass = max(0, same_total - used_same) * same_weight
        diff_mass = max(0, diff_total - used_diff)
        if same_mass + diff_mass <= 0:
            raise ValueError("edge budget exceeds available homophily strata")
        pick_same = bool(rng.uniform() < same_mass / (same_mass + diff_mass))
        for _ in range(10_000):
            idx = _sample_homophily_index(
                latent_classes=latent_classes,
                class_members=class_members,
                class_counts=class_counts,
                n_entities=n_entities,
                n_relations=n_relations,
                allow_self_loops=allow_self_loops,
                same_class=pick_same,
                rng=rng,
            )
            if idx not in used:
                break
        else:
            pick_same = not pick_same
            idx = _sample_homophily_index(
                latent_classes=latent_classes,
                class_members=class_members,
                class_counts=class_counts,
                n_entities=n_entities,
                n_relations=n_relations,
                allow_self_loops=allow_self_loops,
                same_class=pick_same,
                rng=rng,
            )
            if idx in used:
                continue
        used.add(idx)
        chosen.append(idx)
        if pick_same:
            used_same += 1
        else:
            used_diff += 1
    return np.asarray(chosen, dtype=np.int64)


def _sample_nonrecurrent_index(
    admissible_count: int,
    recurrent: set[int],
    used: set[int],
    rng: np.random.Generator,
) -> int:
    for _ in range(100_000):
        idx = int(rng.integers(0, admissible_count))
        if idx not in recurrent and idx not in used:
            return idx
    candidates = np.setdiff1d(
        np.arange(admissible_count, dtype=np.int64),
        np.fromiter(recurrent | used, dtype=np.int64),
        assume_unique=False,
    )
    if candidates.size == 0:
        raise ValueError("no non-recurrent triples are available")
    return int(candidates[int(rng.integers(0, candidates.size))])


def sample_recurrence_snapshot_indices(
    *,
    admissible_count: int,
    m_t: int,
    rho: float,
    recurrence_scores: dict[int, float],
    recurrence_mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if m_t == 0:
        return np.empty(0, dtype=np.int64)
    recurrent = set(recurrence_scores)
    used: set[int] = set()
    chosen: list[int] = []
    recurrent_weight = float(_stable_exp(rho))

    while len(chosen) < m_t:
        available_recurrent = [idx for idx in recurrent if idx not in used]
        if recurrence_mode == "decayed":
            recurrent_weights = np.asarray(
                [_stable_exp(rho * recurrence_scores[idx]) for idx in available_recurrent],
                dtype=np.float64,
            )
            recurrent_mass = float(recurrent_weights.sum())
        else:
            recurrent_weights = np.empty(0, dtype=np.float64)
            recurrent_mass = len(available_recurrent) * recurrent_weight
        nonrecurrent_mass = float(admissible_count - len(recurrent) - sum(1 for idx in used if idx not in recurrent))

        if recurrent_mass + nonrecurrent_mass <= 0:
            raise ValueError("edge budget exceeds available recurrence strata")
        pick_recurrent = bool(available_recurrent) and rng.uniform() < recurrent_mass / (
            recurrent_mass + nonrecurrent_mass
        )
        if pick_recurrent:
            if recurrence_mode == "decayed":
                probs = recurrent_weights / recurrent_weights.sum()
                idx = int(rng.choice(np.asarray(available_recurrent, dtype=np.int64), p=probs))
            else:
                idx = int(available_recurrent[int(rng.integers(0, len(available_recurrent)))])
        else:
            idx = _sample_nonrecurrent_index(admissible_count, recurrent, used, rng)
        used.add(idx)
        chosen.append(idx)
    return np.asarray(chosen, dtype=np.int64)


def apply_recurrence_memory_loss(
    recurrence_scores: dict[int, float],
    memory_loss_share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not (0.0 <= memory_loss_share <= 1.0):
        raise ValueError(f"memory_loss_share must lie in [0, 1], got {memory_loss_share}")
    removal_count = int(round(len(recurrence_scores) * memory_loss_share))
    if removal_count == 0:
        return np.empty(0, dtype=np.int64)

    memory_keys = np.asarray(sorted(recurrence_scores), dtype=np.int64)
    removed = np.sort(rng.choice(memory_keys, size=removal_count, replace=False).astype(np.int64))
    for idx in removed:
        recurrence_scores.pop(int(idx), None)
    return removed


def _fractional_count(total: int, fraction: float, label: str) -> int:
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"{label} must lie in (0, 1]")
    return max(1, int(np.floor(total * fraction)))


def _proper_fractional_count(total: int, fraction: float, label: str) -> int:
    if not (0.0 < fraction < 1.0):
        raise ValueError(f"{label} must lie in (0, 1)")
    count = max(1, int(np.floor(total * fraction)))
    if count >= total:
        raise ValueError(f"{label} must leave a non-empty complement")
    return count


PERIODICITY_SIGNAL_LABELS = ("H", "L")
PERIODICITY_PATTERN_LABELS = ("H", "L", "N")


def _periodicity_rng(seed: int, *parts: str) -> np.random.Generator:
    token = "|".join([str(seed), *parts])
    digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def _normalise_periodicity_pattern(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list containing only H, L, or N")
    pattern = [str(item).strip().upper() for item in value]
    invalid = sorted(set(pattern) - set(PERIODICITY_PATTERN_LABELS))
    if invalid:
        raise ValueError(f"{label} contains unsupported label(s): {', '.join(invalid)}")
    return pattern


def _periodicity_pattern(
    generation_cfg: dict[str, Any],
    *,
    phase: str | None = None,
) -> list[str]:
    key = "seasonality_pattern" if phase is None else f"seasonality_pattern_{phase}"
    default = ["H", "N"] if phase != "post" else ["H", "L", "N", "N"]
    return _normalise_periodicity_pattern(generation_cfg.get(key, default), key)


def _periodicity_signal_config(
    generation_cfg: dict[str, Any],
    signal_label: str,
    *,
    phase: str | None = None,
) -> dict[str, Any]:
    key = signal_label if phase is None else f"{signal_label}_{phase}"
    cfg = generation_cfg.get(key)
    if not isinstance(cfg, dict):
        raise ValueError(f"{key} must define subset_entities and subset_relations")
    return cfg


def _periodicity_fraction(
    generation_cfg: dict[str, Any],
    signal_label: str,
    field: str,
    default: float,
    *,
    phase: str | None = None,
) -> float:
    cfg = _periodicity_signal_config(generation_cfg, signal_label, phase=phase)
    return float(cfg.get(field, default))


def _periodicity_base_context(generation_cfg: dict[str, Any]) -> dict[str, int | bool]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    allow_self_loops = _as_bool(generation_cfg.get("allow_self_loops", False))
    return {
        "allow_self_loops": allow_self_loops,
        "n_entities": n_entities,
        "n_relations": n_relations,
    }


def _build_periodicity_signal_subset(
    *,
    generation_cfg: dict[str, Any],
    signal_label: str,
    phase: str | None = None,
    entity_perm: np.ndarray | None = None,
    relation_perm: np.ndarray | None = None,
) -> dict[str, np.ndarray | int | bool | float]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    seed = int(generation_cfg.get("seed", 0))
    context = _periodicity_base_context(generation_cfg)
    subset_key = signal_label if phase is None else f"{signal_label}_{phase}"
    entity_fraction = _periodicity_fraction(
        generation_cfg,
        signal_label,
        "subset_entities",
        1.0 / 3.0 if signal_label == "H" else 1.0 / 6.0,
        phase=phase,
    )
    relation_fraction = _periodicity_fraction(
        generation_cfg,
        signal_label,
        "subset_relations",
        1.0 / 100.0,
        phase=phase,
    )
    entity_count = _proper_fractional_count(
        n_entities,
        entity_fraction,
        f"{subset_key}.subset_entities",
    )
    relation_count = _proper_fractional_count(
        n_relations,
        relation_fraction,
        f"{subset_key}.subset_relations",
    )

    if entity_perm is None or relation_perm is None:
        rng = _periodicity_rng(seed, signal_label, "persistent" if phase is None else phase)
        entity_perm = rng.permutation(n_entities).astype(np.int64)
        relation_perm = rng.permutation(n_relations).astype(np.int64)
    subset_entities = np.sort(entity_perm[:entity_count])
    subset_relations = np.sort(relation_perm[:relation_count])
    return {
        **context,
        "subset_entities_fraction": entity_fraction,
        "subset_relations_fraction": relation_fraction,
        "subset_entities": subset_entities,
        "subset_relations": subset_relations,
    }


def resolve_periodicity_label_subsets(
    generation_cfg: dict[str, Any],
    *,
    phase: str | None = None,
) -> dict[str, dict[str, np.ndarray | int | bool | float]]:
    return {
        label: _build_periodicity_signal_subset(
            generation_cfg=generation_cfg,
            signal_label=label,
            phase=phase,
        )
        for label in PERIODICITY_SIGNAL_LABELS
    }


def resolve_periodicity_break_label_subsets(
    generation_cfg: dict[str, Any],
) -> tuple[
    dict[str, dict[str, np.ndarray | int | bool | float]],
    dict[str, dict[str, np.ndarray | int | bool | float]],
]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    seed = int(generation_cfg.get("seed", 0))
    pre: dict[str, dict[str, np.ndarray | int | bool | float]] = {}
    post: dict[str, dict[str, np.ndarray | int | bool | float]] = {}
    for label in PERIODICITY_SIGNAL_LABELS:
        rng = _periodicity_rng(seed, label, "break")
        entity_perm = rng.permutation(n_entities).astype(np.int64)
        relation_perm = rng.permutation(n_relations).astype(np.int64)
        pre[label] = _build_periodicity_signal_subset(
            generation_cfg=generation_cfg,
            signal_label=label,
            phase="pre",
            entity_perm=entity_perm,
            relation_perm=relation_perm,
        )
        post[label] = _build_periodicity_signal_subset(
            generation_cfg=generation_cfg,
            signal_label=label,
            phase="post",
            entity_perm=entity_perm,
            relation_perm=relation_perm,
        )
    return pre, post


def _periodicity_universe_count(
    entities: np.ndarray,
    relations: np.ndarray,
    *,
    allow_self_loops: bool,
) -> int:
    tails_per_source = entities.size if allow_self_loops else entities.size - 1
    return int(entities.size * relations.size * max(0, tails_per_source))


def _periodicity_label_at(pattern: list[str], ts: int) -> str:
    return pattern[int(ts) % len(pattern)]


def _periodicity_label_support_count(
    label: str,
    subsets: dict[str, dict[str, np.ndarray | int | bool | float]],
    *,
    admissible_count: int,
) -> int:
    if label == "N":
        return int(admissible_count)
    signal_subset = subsets[label]
    return _periodicity_universe_count(
        signal_subset["subset_entities"],
        signal_subset["subset_relations"],
        allow_self_loops=bool(signal_subset["allow_self_loops"]),
    )


def _periodicity_support_counts(
    *,
    pattern: list[str],
    subsets: dict[str, dict[str, np.ndarray | int | bool | float]],
    time_span: int,
    admissible_count: int,
) -> list[int]:
    return [
        _periodicity_label_support_count(
            _periodicity_label_at(pattern, ts),
            subsets,
            admissible_count=admissible_count,
        )
        for ts in range(time_span)
    ]


def _periodicity_position_to_triple(
    position: int,
    *,
    entities: np.ndarray,
    relations: np.ndarray,
    allow_self_loops: bool,
) -> tuple[int, int, int]:
    tails_per_source = entities.size if allow_self_loops else entities.size - 1
    triples_per_source = relations.size * tails_per_source
    source_slot = position // triples_per_source
    remainder = position % triples_per_source
    rel_slot = remainder // tails_per_source
    dst_slot = remainder % tails_per_source
    src = int(entities[source_slot])
    if allow_self_loops:
        dst = int(entities[dst_slot])
    else:
        dst_slot = int(dst_slot + (dst_slot >= source_slot))
        dst = int(entities[dst_slot])
    return src, int(relations[rel_slot]), dst


def sample_periodicity_snapshot(
    *,
    subsets: dict[str, dict[str, np.ndarray | int | bool | float]],
    n_entities: int,
    n_relations: int,
    m_t: int,
    rng: np.random.Generator,
    timestamp: int,
    active_label: str,
    allow_self_loops: bool,
) -> np.ndarray:
    if m_t == 0:
        return np.empty((0, 4), dtype=np.int64)
    if active_label == "N":
        return sample_uniform_snapshot(
            n_entities,
            n_relations,
            m_t,
            rng,
            allow_self_loops=allow_self_loops,
            timestamp=timestamp,
        )
    active_subset = subsets[active_label]
    active_entities = active_subset["subset_entities"]
    active_relations = active_subset["subset_relations"]
    support_count = _periodicity_universe_count(
        active_entities,
        active_relations,
        allow_self_loops=allow_self_loops,
    )
    if m_t > support_count:
        raise ValueError(
            f"edge budget at timestamp {timestamp} ({m_t}) exceeds periodicity support count ({support_count})"
        )
    positions = sample_uniform_snapshot_indices(support_count, m_t, rng)
    quads = np.empty((positions.shape[0], 4), dtype=np.int64)
    for row_idx, position in enumerate(positions):
        src, rel, dst = _periodicity_position_to_triple(
            int(position),
            entities=active_entities,
            relations=active_relations,
            allow_self_loops=allow_self_loops,
        )
        quads[row_idx] = (src, rel, dst, int(timestamp))
    return quads


def generate_fixed_null_tkg(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    time_span = int(generation_cfg["time_span"])
    seed = int(generation_cfg.get("seed", 0))
    allow_self_loops = _as_bool(generation_cfg.get("allow_self_loops", False))
    admissible_count = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    edge_budget = resolve_edge_budget(time_span, generation_cfg, admissible_count)
    rng = np.random.default_rng(seed)
    return [
        sample_uniform_snapshot(
            n_entities,
            n_relations,
            m_t,
            rng,
            allow_self_loops=allow_self_loops,
            timestamp=ts,
        )
        for ts, m_t in enumerate(edge_budget)
    ]


def generate_homophily_tkg(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    time_span = int(generation_cfg["time_span"])
    seed = int(generation_cfg.get("seed", 0))
    allow_self_loops = _as_bool(generation_cfg.get("allow_self_loops", False))
    n_classes = int(generation_cfg.get("n_classes", 5))
    if not (1 < n_classes <= n_entities):
        raise ValueError("n_classes must be greater than 1 and no larger than n_entities")
    effect_mode = str(generation_cfg.get("effect_mode", "persistent")).strip().lower()
    gamma = float(generation_cfg.get("gamma", 2.0))
    if effect_mode == "break":
        shift_ts = int(generation_cfg.get("shift_ts", time_span // 2))
        validate_shift_ts(shift_ts, time_span)
        class_dissolving_share = float(generation_cfg.get("class_dissolving_share", 0.5))
    admissible_count = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    edge_budget = resolve_edge_budget(time_span, generation_cfg, admissible_count)
    rng = np.random.default_rng(seed)
    latent_classes = sample_latent_classes(n_entities, n_classes, rng)
    if effect_mode == "break":
        post_latent_classes, _dissolved_classes = reallocate_homophily_classes(
            latent_classes,
            n_classes,
            class_dissolving_share,
            _homophily_break_rng(seed, "classes"),
        )
    else:
        post_latent_classes = latent_classes
    snapshots: list[np.ndarray] = []
    for ts, m_t in enumerate(edge_budget):
        if effect_mode == "break":
            active_latent_classes = latent_classes if ts < shift_ts else post_latent_classes
        else:
            active_latent_classes = latent_classes
        indices = sample_homophily_snapshot_indices(
            latent_classes=active_latent_classes,
            n_classes=n_classes,
            n_entities=n_entities,
            n_relations=n_relations,
            allow_self_loops=allow_self_loops,
            m_t=m_t,
            gamma=gamma,
            rng=rng,
        )
        snapshots.append(
            triple_indices_to_quads(
                indices,
                n_entities=n_entities,
                n_relations=n_relations,
                allow_self_loops=allow_self_loops,
                timestamp=ts,
            )
        )
    return snapshots


def generate_recurrence_tkg(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    time_span = int(generation_cfg["time_span"])
    seed = int(generation_cfg.get("seed", 0))
    allow_self_loops = _as_bool(generation_cfg.get("allow_self_loops", False))
    effect_mode = str(generation_cfg.get("effect_mode", "persistent")).strip().lower()
    rho = float(generation_cfg.get("rho", 2.0))
    if effect_mode == "break":
        shift_ts = int(generation_cfg.get("shift_ts", time_span // 2))
        validate_shift_ts(shift_ts, time_span)
        memory_loss_share = float(generation_cfg.get("memory_loss_share", 0.5))
        if not (0.0 <= memory_loss_share <= 1.0):
            raise ValueError(f"memory_loss_share must lie in [0, 1], got {memory_loss_share}")
    recurrence_mode = str(generation_cfg.get("recurrence_mode", "decayed")).strip().lower()
    if recurrence_mode not in {"binary", "decayed"}:
        raise ValueError("recurrence_mode must be one of: binary, decayed")
    decay = float(generation_cfg.get("decay", 0.9))
    if recurrence_mode == "decayed" and not (0.0 < decay <= 1.0):
        raise ValueError("decay must lie in (0, 1] for decayed recurrence")
    admissible_count = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    edge_budget = resolve_edge_budget(time_span, generation_cfg, admissible_count)
    rng = np.random.default_rng(seed)
    recurrence_scores: dict[int, float] = {}
    snapshots: list[np.ndarray] = []
    for ts, m_t in enumerate(edge_budget):
        if recurrence_mode == "decayed" and ts > 0:
            recurrence_scores = {
                idx: score * decay
                for idx, score in recurrence_scores.items()
                if score * decay > 1e-12
            }
        if effect_mode == "break" and ts == shift_ts:
            apply_recurrence_memory_loss(
                recurrence_scores,
                memory_loss_share,
                recurrence_break_rng(seed, "memory_loss"),
            )
        indices = sample_recurrence_snapshot_indices(
            admissible_count=admissible_count,
            m_t=m_t,
            rho=rho,
            recurrence_scores=recurrence_scores,
            recurrence_mode=recurrence_mode,
            rng=rng,
        )
        snapshots.append(
            triple_indices_to_quads(
                indices,
                n_entities=n_entities,
                n_relations=n_relations,
                allow_self_loops=allow_self_loops,
                timestamp=ts,
            )
        )
        for idx in indices:
            recurrence_scores[int(idx)] = recurrence_scores.get(int(idx), 0.0) + 1.0
    return snapshots


def generate_periodicity_tkg(generation_cfg: dict[str, Any]) -> list[np.ndarray]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    time_span = int(generation_cfg["time_span"])
    seed = int(generation_cfg.get("seed", 0))
    allow_self_loops = _as_bool(generation_cfg.get("allow_self_loops", False))
    admissible_count = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    edge_budget = resolve_edge_budget(time_span, generation_cfg, admissible_count)

    effect_mode = str(generation_cfg.get("effect_mode", "persistent")).strip().lower()
    if effect_mode == "break":
        shift_ts = int(generation_cfg.get("shift_ts", time_span // 2))
        validate_shift_ts(shift_ts, time_span)
        pre_pattern = _periodicity_pattern(generation_cfg, phase="pre")
        post_pattern = _periodicity_pattern(generation_cfg, phase="post")
        pre_subsets, post_subsets = resolve_periodicity_break_label_subsets(generation_cfg)
        active_labels = [
            _periodicity_label_at(pre_pattern if ts < shift_ts else post_pattern, ts)
            for ts in range(time_span)
        ]
        support_counts = [
            _periodicity_label_support_count(
                active_labels[ts],
                pre_subsets if ts < shift_ts else post_subsets,
                admissible_count=admissible_count,
            )
            for ts in range(time_span)
        ]
    else:
        pattern = _periodicity_pattern(generation_cfg)
        subsets = resolve_periodicity_label_subsets(generation_cfg)
        active_labels = [_periodicity_label_at(pattern, ts) for ts in range(time_span)]
        support_counts = _periodicity_support_counts(
            pattern=pattern,
            subsets=subsets,
            time_span=time_span,
            admissible_count=admissible_count,
        )

    for ts, budget in enumerate(edge_budget):
        if budget > support_counts[ts]:
            raise ValueError(
                f"edge budget at timestamp {ts} ({budget}) exceeds periodicity support count ({support_counts[ts]})"
            )
    rng = np.random.default_rng(seed + 1)
    snapshots: list[np.ndarray] = []
    for ts, m_t in enumerate(edge_budget):
        if effect_mode == "break":
            active_subsets = pre_subsets if ts < shift_ts else post_subsets
        else:
            active_subsets = subsets
        snapshots.append(
            sample_periodicity_snapshot(
                subsets=active_subsets,
                n_entities=n_entities,
                n_relations=n_relations,
                m_t=m_t,
                rng=rng,
                timestamp=ts,
                active_label=active_labels[ts],
                allow_self_loops=allow_self_loops,
            )
        )
    return snapshots


def _periodicity_signal_metadata(
    subset: dict[str, np.ndarray | int | bool | float],
) -> dict[str, Any]:
    return {
        "subset_entities_fraction": float(subset["subset_entities_fraction"]),
        "subset_relations_fraction": float(subset["subset_relations_fraction"]),
        "subset_entities": subset["subset_entities"].tolist(),
        "subset_relations": subset["subset_relations"].tolist(),
    }


def _periodicity_phase_metadata(
    *,
    pattern: list[str],
    subsets: dict[str, dict[str, np.ndarray | int | bool | float]],
    support_counts: list[int] | None = None,
    active_labels: list[str] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "seasonality_pattern": pattern,
        "H": _periodicity_signal_metadata(subsets["H"]),
        "L": _periodicity_signal_metadata(subsets["L"]),
    }
    if support_counts is not None:
        metadata["support_counts"] = support_counts
    if active_labels is not None:
        metadata["active_labels"] = active_labels
    return metadata


def controlled_generation_metadata(variant: str, generation_cfg: dict[str, Any]) -> dict[str, Any]:
    n_entities = int(generation_cfg["n_entities"])
    n_relations = int(generation_cfg["n_relations"])
    time_span = int(generation_cfg["time_span"])
    allow_self_loops = _as_bool(generation_cfg.get("allow_self_loops", False))
    mechanism = str(generation_cfg.get("mechanism", "")).strip().lower()
    if not mechanism:
        if variant.startswith("homophily_"):
            mechanism = "homophily"
        elif variant.startswith("recurrence_"):
            mechanism = "recurrence"
        elif variant.startswith("periodicity_"):
            mechanism = "periodicity"
        else:
            mechanism = variant
    admissible_count = admissible_triple_count(n_entities, n_relations, allow_self_loops)
    edge_budget = resolve_edge_budget(time_span, generation_cfg, admissible_count)
    metadata: dict[str, Any] = {
        "variant": variant,
        "mechanism": mechanism,
        "effect_mode": generation_cfg.get("effect_mode"),
        "edge_budget": edge_budget,
        "allow_self_loops": allow_self_loops,
        "n_entities": n_entities,
        "n_relations": n_relations,
        "admissible_triple_count": admissible_count,
    }
    if mechanism == "homophily":
        effect_mode = str(generation_cfg.get("effect_mode", "persistent")).strip().lower()
        n_classes = int(generation_cfg.get("n_classes", 5))
        if not (1 < n_classes <= n_entities):
            raise ValueError("n_classes must be greater than 1 and no larger than n_entities")
        rng = np.random.default_rng(int(generation_cfg.get("seed", 0)))
        latent_classes = sample_latent_classes(n_entities, n_classes, rng)
        metadata.update(
            {
                "n_classes": n_classes,
                "latent_classes": latent_classes.tolist(),
            }
        )
        if effect_mode == "break":
            class_dissolving_share = float(generation_cfg.get("class_dissolving_share", 0.5))
            post_latent_classes, dissolved_classes = reallocate_homophily_classes(
                latent_classes,
                n_classes,
                class_dissolving_share,
                _homophily_break_rng(int(generation_cfg.get("seed", 0)), "classes"),
            )
            metadata.update(
                {
                    "shift_ts": int(generation_cfg.get("shift_ts", time_span // 2)),
                    "gamma": float(generation_cfg.get("gamma", 2.0)),
                    "class_dissolving_share": class_dissolving_share,
                    "dissolved_classes": dissolved_classes.tolist(),
                    "latent_classes_pre": latent_classes.tolist(),
                    "latent_classes_post": post_latent_classes.tolist(),
                }
            )
        else:
            metadata["gamma"] = float(generation_cfg.get("gamma", 2.0))
    elif mechanism == "recurrence":
        effect_mode = str(generation_cfg.get("effect_mode", "persistent")).strip().lower()
        metadata.update(
            {
                "recurrence_mode": str(generation_cfg.get("recurrence_mode", "decayed")).strip().lower(),
                "decay": float(generation_cfg.get("decay", 0.9)),
            }
        )
        if effect_mode == "break":
            shift_ts = int(generation_cfg.get("shift_ts", time_span // 2))
            validate_shift_ts(shift_ts, time_span)
            memory_loss_share = float(generation_cfg.get("memory_loss_share", 0.5))
            if not (0.0 <= memory_loss_share <= 1.0):
                raise ValueError(f"memory_loss_share must lie in [0, 1], got {memory_loss_share}")
            metadata.update(
                {
                    "shift_ts": shift_ts,
                    "rho": float(generation_cfg.get("rho", 2.0)),
                    "memory_loss_share": memory_loss_share,
                }
            )
        else:
            metadata["rho"] = float(generation_cfg.get("rho", 2.0))
    elif mechanism == "periodicity":
        effect_mode = str(generation_cfg.get("effect_mode", "persistent")).strip().lower()
        if effect_mode == "break":
            shift_ts = int(generation_cfg.get("shift_ts", time_span // 2))
            validate_shift_ts(shift_ts, time_span)
            pre_pattern = _periodicity_pattern(generation_cfg, phase="pre")
            post_pattern = _periodicity_pattern(generation_cfg, phase="post")
            pre_subsets, post_subsets = resolve_periodicity_break_label_subsets(generation_cfg)
            active_labels = [
                _periodicity_label_at(pre_pattern if ts < shift_ts else post_pattern, ts)
                for ts in range(time_span)
            ]
            support_counts = [
                _periodicity_label_support_count(
                    active_labels[ts],
                    pre_subsets if ts < shift_ts else post_subsets,
                    admissible_count=admissible_count,
                )
                for ts in range(time_span)
            ]
            pre_support_counts = support_counts[:shift_ts]
            post_support_counts = support_counts[shift_ts:]
            pre_metadata = _periodicity_phase_metadata(
                pattern=pre_pattern,
                subsets=pre_subsets,
                support_counts=pre_support_counts,
                active_labels=active_labels[:shift_ts],
            )
            post_metadata = _periodicity_phase_metadata(
                pattern=post_pattern,
                subsets=post_subsets,
                support_counts=post_support_counts,
                active_labels=active_labels[shift_ts:],
            )
            metadata.update(
                {
                    "shift_ts": shift_ts,
                    "seasonality_pattern_pre": pre_pattern,
                    "seasonality_pattern_post": post_pattern,
                    "H_pre": pre_metadata["H"],
                    "H_post": post_metadata["H"],
                    "L_pre": pre_metadata["L"],
                    "L_post": post_metadata["L"],
                    "pre": pre_metadata,
                    "post": post_metadata,
                    "support_counts": support_counts,
                    "active_labels": active_labels,
                    "H_timestamps": [ts for ts, label in enumerate(active_labels) if label == "H"],
                    "L_timestamps": [ts for ts, label in enumerate(active_labels) if label == "L"],
                    "N_timestamps": [ts for ts, label in enumerate(active_labels) if label == "N"],
                }
            )
        else:
            pattern = _periodicity_pattern(generation_cfg)
            subsets = resolve_periodicity_label_subsets(generation_cfg)
            active_labels = [_periodicity_label_at(pattern, ts) for ts in range(time_span)]
            support_counts = _periodicity_support_counts(
                pattern=pattern,
                subsets=subsets,
                time_span=time_span,
                admissible_count=admissible_count,
            )
            phase_metadata = _periodicity_phase_metadata(
                pattern=pattern,
                subsets=subsets,
                support_counts=support_counts,
                active_labels=active_labels,
            )
            metadata.update(
                {
                    **phase_metadata,
                    "H_timestamps": [ts for ts, label in enumerate(active_labels) if label == "H"],
                    "L_timestamps": [ts for ts, label in enumerate(active_labels) if label == "L"],
                    "N_timestamps": [ts for ts, label in enumerate(active_labels) if label == "N"],
                }
            )
    return metadata


def snapshots_to_dataframe(snapshots: list[np.ndarray]) -> pd.DataFrame:
    if len(snapshots) == 0:
        quads = np.empty((0, 4), dtype=np.int64)
    else:
        quads = np.concatenate(snapshots, axis=0).astype(np.int64, copy=False)

    n_edges = quads.shape[0]
    edge_idxs = np.arange(1, n_edges + 1, dtype=np.int64)
    return pd.DataFrame(
        {
            "u": quads[:, 0],
            "i": quads[:, 2],
            "ts": quads[:, 3],
            "label": np.ones(n_edges, dtype=np.int64),
            "idx": edge_idxs,
            "w": np.ones(n_edges, dtype=np.int64),
            "edge_type": quads[:, 1],
        }
    )


def dataset_id_from_config(dataset_cfg: dict) -> str:
    from synthetic.variants import resolve_synthetic_dataset_config

    dataset_cfg = resolve_synthetic_dataset_config(dataset_cfg)
    generation_cfg = dataset_cfg["generation"]
    digest = hashlib.sha1(
        json.dumps(generation_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    variant = str(dataset_cfg.get("name", "synthetic")).replace(" ", "_").lower()
    return f"{variant}_{digest}"


def ensure_dataset_generated(dataset_cfg: dict) -> dict[str, str]:
    from synthetic.variants import (
        generate_variant_snapshots,
        generation_metadata,
        resolve_synthetic_dataset_config,
    )

    dataset_cfg = resolve_synthetic_dataset_config(dataset_cfg)
    root_dir = Path(dataset_cfg.get("root_dir", "synthetic_data"))
    dataset_id = dataset_id_from_config(dataset_cfg)
    dataset_dir = root_dir / dataset_id
    raw_csv_path = dataset_dir / f"{dataset_id}_edgelist.csv"
    metadata_path = dataset_dir / "metadata.json"

    if raw_csv_path.exists() and metadata_path.exists():
        print(f"Synthetic dataset already exists at {dataset_dir}; skipping generation.")
        return {
            "dataset_id": dataset_id,
            "dataset_dir": str(dataset_dir),
            "raw_csv_path": str(raw_csv_path),
            "metadata_path": str(metadata_path),
        }

    dataset_dir.mkdir(parents=True, exist_ok=True)
    generation_cfg = dataset_cfg["generation"]
    snapshots = generate_variant_snapshots(dataset_cfg)
    df = snapshots_to_dataframe(snapshots)
    df.to_csv(raw_csv_path, index=False)
    mechanism_metadata = generation_metadata(dataset_cfg)

    metadata = {
        "dataset_id": dataset_id,
        "dataset_name": dataset_cfg.get("name", "synthetic"),
        "variant": dataset_cfg.get("variant", "fixed_null"),
        "size": dataset_cfg.get("size", "custom"),
        "artifact_dir": str(dataset_dir),
        "raw_csv_path": str(raw_csv_path),
        "num_rows": int(len(df)),
        "num_entities": int(generation_cfg["n_entities"]),
        "num_relations": int(generation_cfg["n_relations"]),
        "time_span": int(generation_cfg["time_span"]),
        "generation": generation_cfg,
        "mechanism": mechanism_metadata,
        "split": dataset_cfg.get("split", {}),
    }
    save_json(metadata, metadata_path)
    print(f"Generated synthetic dataset at {dataset_dir}")
    return {
        "dataset_id": dataset_id,
        "dataset_dir": str(dataset_dir),
        "raw_csv_path": str(raw_csv_path),
        "metadata_path": str(metadata_path),
    }
