from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from synthetic.generation import apply_recurrence_memory_loss, recurrence_break_rng, triple_to_index
from tgb_like.utils import save_json

if TYPE_CHECKING:
    from runners.synthetic_base import RunnerState


PERIODICITY_TIME_METRIC_FIELDS = [
    "source",
    "variant",
    "dataset_id",
    "split",
    "timestamp",
    "signal_label",
    "n_queries",
    "mrr",
    "hits1",
    "hits3",
    "hits10",
]


def _raw_original_quads(state: RunnerState) -> np.ndarray:
    metadata = state.dataset.metadata
    n_relations = int(metadata["num_relations"])
    all_quads = np.stack(
        (
            state.dataset.full_data["sources"],
            state.dataset.edge_type,
            state.dataset.full_data["destinations"],
            state.dataset.full_data["timestamps"],
        ),
        axis=1,
    ).astype(np.int64, copy=False)
    return all_quads[all_quads[:, 1] < n_relations]


def _history_indices(
    history_quads: np.ndarray,
    *,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool,
) -> set[int]:
    indices: set[int] = set()
    for src, rel, dst, _ts in history_quads:
        try:
            indices.add(
                triple_to_index(
                    int(src),
                    int(rel),
                    int(dst),
                    n_entities=n_entities,
                    n_relations=n_relations,
                    allow_self_loops=allow_self_loops,
                )
            )
        except ValueError:
            continue
    return indices


def _decayed_history_scores(
    history_quads: np.ndarray,
    *,
    query_ts: int,
    decay: float,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool,
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for src, rel, dst, ts in history_quads:
        try:
            idx = triple_to_index(
                int(src),
                int(rel),
                int(dst),
                n_entities=n_entities,
                n_relations=n_relations,
                allow_self_loops=allow_self_loops,
            )
        except ValueError:
            continue
        scores[idx] = scores.get(idx, 0.0) + float(decay ** (query_ts - int(ts)))
    return scores


def _candidate_triple_index(
    *,
    query_src: int,
    query_rel: int,
    candidate: int,
    is_inverse: bool,
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool,
) -> tuple[int, int, int, int] | None:
    base_rel = query_rel - n_relations if is_inverse else query_rel
    orig_src = int(candidate) if is_inverse else query_src
    orig_dst = query_src if is_inverse else int(candidate)
    try:
        triple_idx = triple_to_index(
            orig_src,
            base_rel,
            orig_dst,
            n_entities=n_entities,
            n_relations=n_relations,
            allow_self_loops=allow_self_loops,
        )
    except ValueError:
        return None
    return orig_src, base_rel, orig_dst, triple_idx


def _edge_budget_at(metadata: dict[str, Any], ts: int) -> int:
    edge_budget = metadata.get("mechanism", {}).get("edge_budget", [])
    if not edge_budget:
        return int(metadata.get("num_rows", 0) // max(1, int(metadata["time_span"])))
    if not (0 <= ts < len(edge_budget)):
        return 0
    return int(edge_budget[ts])


def _homophily_log_normalizer(
    *,
    latent_classes: np.ndarray,
    n_classes: int,
    n_relations: int,
    allow_self_loops: bool,
    gamma: float,
    admissible_count: int,
) -> float:
    class_counts = np.bincount(latent_classes, minlength=n_classes).astype(np.int64)
    same_total = int(
        sum(count * (count if allow_self_loops else count - 1) for count in class_counts) * n_relations
    )
    diff_total = int(admissible_count - same_total)
    total_mass = same_total * float(np.exp(gamma)) + diff_total
    return float(np.log(total_mass))


def _recurrence_log_normalizer(
    *,
    recurrence_scores: dict[int, float],
    recurrence_mode: str,
    rho: float,
    admissible_count: int,
) -> float:
    if recurrence_mode == "decayed":
        recurrent_mass = float(sum(np.exp(rho * score) for score in recurrence_scores.values()))
    else:
        recurrent_mass = len(recurrence_scores) * float(np.exp(rho))
    nonrecurrent_mass = float(admissible_count - len(recurrence_scores))
    return float(np.log(recurrent_mass + nonrecurrent_mass))


def _recurrence_scores_at(
    history_quads: np.ndarray,
    *,
    query_ts: int,
    metadata: dict[str, Any],
    mechanism: dict[str, Any],
    n_entities: int,
    n_relations: int,
    allow_self_loops: bool,
) -> dict[int, float]:
    recurrence_mode = str(mechanism.get("recurrence_mode", "decayed")).strip().lower()
    decay = float(mechanism.get("decay", 0.9))
    effect_mode = str(mechanism.get("effect_mode", "persistent")).strip().lower()
    shift_ts = int(mechanism.get("shift_ts", -1))
    seed = int(metadata.get("generation", {}).get("seed", 0))
    memory_loss_share = float(mechanism.get("memory_loss_share", 0.0))
    recurrence_scores: dict[int, float] = {}

    for ts in range(int(query_ts) + 1):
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
        if ts == query_ts:
            break

        for src, rel, dst, _ts in history_quads[history_quads[:, 3] == ts]:
            try:
                triple_idx = triple_to_index(
                    int(src),
                    int(rel),
                    int(dst),
                    n_entities=n_entities,
                    n_relations=n_relations,
                    allow_self_loops=allow_self_loops,
                )
            except ValueError:
                continue
            recurrence_scores[triple_idx] = recurrence_scores.get(triple_idx, 0.0) + 1.0

    return recurrence_scores


def _periodicity_supported(
    *,
    src: int,
    rel: int,
    dst: int,
    mechanism: dict[str, Any],
    label: str,
) -> bool:
    if label == "N":
        return True
    label_metadata = mechanism.get(label, {})
    if not isinstance(label_metadata, dict):
        return False
    entities = set(int(x) for x in label_metadata.get("subset_entities", []))
    relations = set(int(x) for x in label_metadata.get("subset_relations", []))
    return src in entities and dst in entities and rel in relations


def _active_periodicity_metadata(mechanism: dict[str, Any], ts: int) -> dict[str, Any]:
    if mechanism.get("effect_mode") != "break":
        return mechanism
    shift_ts = int(mechanism.get("shift_ts", 0))
    phase = "pre" if ts < shift_ts else "post"
    phase_metadata = mechanism.get(phase)
    if isinstance(phase_metadata, dict):
        return phase_metadata
    return mechanism


def _periodicity_timestamp_label(metadata: dict[str, Any], timestamp: int) -> str | None:
    mechanism = metadata.get("mechanism", {})
    if not isinstance(mechanism, dict):
        return None
    mechanism_name = str(mechanism.get("mechanism", metadata.get("variant", ""))).strip().lower()
    if mechanism_name.startswith("periodicity_"):
        mechanism_name = "periodicity"
    if mechanism_name != "periodicity":
        return None
    ts = int(timestamp)
    active_labels = mechanism.get("active_labels", [])
    if not isinstance(active_labels, list) or not (0 <= ts < len(active_labels)):
        return None
    label = str(active_labels[ts]).strip().upper()
    return label if label in {"H", "L", "N"} else None


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _append_periodicity_time_metric(
    rows_by_source_ts: dict[tuple[str, int], dict[str, list[float]]],
    *,
    source: str,
    timestamp: int,
    metrics: dict[str, float],
    state: RunnerState,
) -> None:
    if _periodicity_timestamp_label(state.dataset.metadata, timestamp) is None:
        return
    row_metrics = rows_by_source_ts[(source, int(timestamp))]
    row_metrics["mrr"].append(float(metrics[state.metric]))
    row_metrics["hits1"].append(float(metrics["hits@1"]))
    row_metrics["hits3"].append(float(metrics["hits@3"]))
    row_metrics["hits10"].append(float(metrics["hits@10"]))


def _periodicity_time_metric_rows(
    rows_by_source_ts: dict[tuple[str, int], dict[str, list[float]]],
    *,
    state: RunnerState,
    split_mode: str,
) -> list[dict[str, Any]]:
    metadata = state.dataset.metadata
    rows: list[dict[str, Any]] = []
    for (source, timestamp), values in sorted(rows_by_source_ts.items()):
        if not values["mrr"]:
            continue
        label = _periodicity_timestamp_label(metadata, timestamp)
        if label is None:
            continue
        rows.append(
            {
                "source": source,
                "variant": metadata.get("variant", ""),
                "dataset_id": metadata.get("dataset_id", ""),
                "split": split_mode,
                "timestamp": timestamp,
                "signal_label": label,
                "n_queries": len(values["mrr"]),
                "mrr": _mean(values["mrr"]),
                "hits1": _mean(values["hits1"]),
                "hits3": _mean(values["hits3"]),
                "hits10": _mean(values["hits10"]),
            }
        )
    return rows


def _write_periodicity_time_metric_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PERIODICITY_TIME_METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _oracle_scores(
    query: np.ndarray,
    candidates: np.ndarray,
    *,
    metadata: dict[str, Any],
    history_quads: np.ndarray,
) -> np.ndarray:
    mechanism = metadata.get("mechanism", {})
    variant = str(metadata.get("variant", "fixed_null"))
    mechanism_name = str(mechanism.get("mechanism", variant)).strip().lower()
    if mechanism_name.startswith("homophily_"):
        mechanism_name = "homophily"
    elif mechanism_name.startswith("recurrence_"):
        mechanism_name = "recurrence"
    elif mechanism_name.startswith("periodicity_"):
        mechanism_name = "periodicity"
    n_entities = int(metadata["num_entities"])
    n_relations = int(metadata["num_relations"])
    allow_self_loops = bool(mechanism.get("allow_self_loops", False))
    admissible_count = int(mechanism.get("admissible_triple_count", n_entities * n_relations * (n_entities - 1)))
    src = int(query[0])
    rel = int(query[1])
    ts = int(query[3])
    is_inverse = rel >= n_relations

    scores = np.full(candidates.shape[0], float("-inf"), dtype=np.float64)
    candidate_triples = [
        _candidate_triple_index(
            query_src=src,
            query_rel=rel,
            candidate=int(candidate),
            is_inverse=is_inverse,
            n_entities=n_entities,
            n_relations=n_relations,
            allow_self_loops=allow_self_loops,
        )
        for candidate in candidates
    ]

    if mechanism_name == "fixed_null":
        edge_budget = _edge_budget_at(metadata, ts)
        if edge_budget <= 0:
            return scores
        uniform_log_prob = float(np.log(edge_budget) - np.log(admissible_count))
        for idx, triple in enumerate(candidate_triples):
            if triple is not None:
                scores[idx] = uniform_log_prob
        return scores

    if mechanism_name == "periodicity":
        edge_budget = _edge_budget_at(metadata, ts)
        support_counts = mechanism.get("support_counts", [])
        support_count = int(support_counts[ts]) if 0 <= ts < len(support_counts) else 0
        if edge_budget <= 0 or support_count <= 0:
            return scores
        active_periodicity = _active_periodicity_metadata(mechanism, ts)
        active_label = _periodicity_timestamp_label(metadata, ts)
        if active_label is None:
            return scores
        uniform_log_prob = float(np.log(edge_budget) - np.log(support_count))
        for idx, triple in enumerate(candidate_triples):
            if triple is None:
                continue
            orig_src, base_rel, orig_dst, _triple_idx = triple
            if _periodicity_supported(
                src=orig_src,
                rel=base_rel,
                dst=orig_dst,
                mechanism=active_periodicity,
                label=active_label,
            ):
                scores[idx] = uniform_log_prob
        return scores

    if mechanism_name == "homophily":
        if mechanism.get("effect_mode") == "break":
            shift_ts = int(mechanism.get("shift_ts", 0))
            class_key = "latent_classes_pre" if ts < shift_ts else "latent_classes_post"
            latent_classes = np.asarray(mechanism.get(class_key, mechanism["latent_classes"]), dtype=np.int64)
        else:
            latent_classes = np.asarray(mechanism["latent_classes"], dtype=np.int64)
        n_classes = int(mechanism.get("n_classes", int(np.max(latent_classes)) + 1))
        gamma = float(mechanism.get("gamma", 2.0))
        log_normalizer = _homophily_log_normalizer(
            latent_classes=latent_classes,
            n_classes=n_classes,
            n_relations=n_relations,
            allow_self_loops=allow_self_loops,
            gamma=gamma,
            admissible_count=admissible_count,
        )
        for idx, triple in enumerate(candidate_triples):
            if triple is None:
                continue
            orig_src, _base_rel, orig_dst, _triple_idx = triple
            log_weight = gamma if latent_classes[orig_src] == latent_classes[orig_dst] else 0.0
            scores[idx] = float(log_weight - log_normalizer)
        return scores

    if mechanism_name != "recurrence":
        for idx, triple in enumerate(candidate_triples):
            if triple is not None:
                scores[idx] = 0.0
        return scores

    rho = float(mechanism.get("rho", 2.0))
    recurrence_mode = str(mechanism.get("recurrence_mode", "decayed")).strip().lower()
    recurrence_scores = _recurrence_scores_at(
        history_quads,
        query_ts=ts,
        metadata=metadata,
        mechanism=mechanism,
        n_entities=n_entities,
        n_relations=n_relations,
        allow_self_loops=allow_self_loops,
    )
    if recurrence_mode == "decayed":
        log_normalizer = _recurrence_log_normalizer(
            recurrence_scores=recurrence_scores,
            recurrence_mode=recurrence_mode,
            rho=rho,
            admissible_count=admissible_count,
        )
        for idx, triple in enumerate(candidate_triples):
            if triple is None:
                continue
            _orig_src, _base_rel, _orig_dst, triple_idx = triple
            log_weight = rho * recurrence_scores.get(triple_idx, 0.0)
            scores[idx] = float(log_weight - log_normalizer)
        return scores

    log_normalizer = _recurrence_log_normalizer(
        recurrence_scores=recurrence_scores,
        recurrence_mode=recurrence_mode,
        rho=rho,
        admissible_count=admissible_count,
    )
    for idx, triple in enumerate(candidate_triples):
        if triple is None:
            continue
        _orig_src, _base_rel, _orig_dst, triple_idx = triple
        log_weight = rho if triple_idx in recurrence_scores else 0.0
        scores[idx] = float(log_weight - log_normalizer)
    return scores


def _evaluate_reference_split(
    state: RunnerState,
    split_mode: str,
    raw_quads: np.ndarray,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    if split_mode == "test":
        eval_list = state.test_list
        ts_eval = state.test_timestamps_orig
    else:
        eval_list = state.valid_list
        ts_eval = state.val_timestamps_orig

    oracle_mrr: list[float] = []
    oracle_hits1: list[float] = []
    oracle_hits3: list[float] = []
    oracle_hits10: list[float] = []
    random_mrr: list[float] = []
    random_hits1: list[float] = []
    random_hits3: list[float] = []
    random_hits10: list[float] = []
    oracle_mrr_by_label: dict[str, list[float]] = {label: [] for label in ("H", "L", "N")}
    random_mrr_by_label: dict[str, list[float]] = {label: [] for label in ("H", "L", "N")}
    periodicity_time_metrics: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(
        lambda: {"mrr": [], "hits1": [], "hits3": [], "hits10": []}
    )

    for time_idx, eval_snap in enumerate(eval_list):
        timestamp = int(ts_eval[time_idx])
        history_quads = raw_quads[raw_quads[:, 3] < timestamp]
        query_quads = np.column_stack(
            (
                eval_snap[:, 0],
                eval_snap[:, 1],
                eval_snap[:, 2],
                np.full(len(eval_snap), timestamp, dtype=np.int64),
            )
        ).astype(np.int64, copy=False)
        timesteps_batch = timestamp * np.ones(len(query_quads), dtype=np.int64)
        neg_samples_batch = state.dataset.negative_sampler.query_batch(
            query_quads[:, 0],
            query_quads[:, 2],
            timesteps_batch,
            edge_type=query_quads[:, 1],
            split_mode=split_mode,
        )
        for query, neg_samples in zip(query_quads, neg_samples_batch):
            candidates = np.concatenate(([int(query[2])], np.asarray(neg_samples, dtype=np.int64)), axis=0)
            oracle_scores = _oracle_scores(
                query,
                candidates,
                metadata=state.dataset.metadata,
                history_quads=history_quads,
            )
            oracle_perf = state.evaluator.eval(
                {
                    "y_pred_pos": np.asarray([oracle_scores[0]], dtype=np.float64),
                    "y_pred_neg": np.asarray(oracle_scores[1:], dtype=np.float64),
                    "eval_metric": [state.metric],
                }
            )
            random_perf = state.evaluator.eval(
                {
                    "y_pred_pos": np.zeros(1, dtype=np.float64),
                    "y_pred_neg": np.zeros(len(candidates) - 1, dtype=np.float64),
                    "eval_metric": [state.metric],
                }
            )
            oracle_mrr.append(oracle_perf[state.metric])
            oracle_hits1.append(oracle_perf["hits@1"])
            oracle_hits3.append(oracle_perf["hits@3"])
            oracle_hits10.append(oracle_perf["hits@10"])
            random_mrr.append(random_perf[state.metric])
            random_hits1.append(random_perf["hits@1"])
            random_hits3.append(random_perf["hits@3"])
            random_hits10.append(random_perf["hits@10"])
            label = _periodicity_timestamp_label(state.dataset.metadata, timestamp)
            if label is not None:
                oracle_mrr_by_label[label].append(oracle_perf[state.metric])
                random_mrr_by_label[label].append(random_perf[state.metric])
                _append_periodicity_time_metric(
                    periodicity_time_metrics,
                    source="oracle",
                    timestamp=timestamp,
                    metrics=oracle_perf,
                    state=state,
                )
                _append_periodicity_time_metric(
                    periodicity_time_metrics,
                    source="random",
                    timestamp=timestamp,
                    metrics=random_perf,
                    state=state,
                )

    metrics = {
        f"{split_mode}_oracle_mrr": float(np.mean(oracle_mrr)),
        f"{split_mode}_oracle_hits1": float(np.mean(oracle_hits1)),
        f"{split_mode}_oracle_hits3": float(np.mean(oracle_hits3)),
        f"{split_mode}_oracle_hits10": float(np.mean(oracle_hits10)),
        f"{split_mode}_random_mrr": float(np.mean(random_mrr)),
        f"{split_mode}_random_hits1": float(np.mean(random_hits1)),
        f"{split_mode}_random_hits3": float(np.mean(random_hits3)),
        f"{split_mode}_random_hits10": float(np.mean(random_hits10)),
    }
    for label in ("H", "L", "N"):
        if oracle_mrr_by_label[label]:
            metrics[f"{split_mode}_oracle_{label}_mrr"] = float(np.mean(oracle_mrr_by_label[label]))
            metrics[f"{split_mode}_random_{label}_mrr"] = float(np.mean(random_mrr_by_label[label]))
    return metrics, _periodicity_time_metric_rows(
        periodicity_time_metrics,
        state=state,
        split_mode=split_mode,
    )


def write_oracle_metrics(state: RunnerState, output_dir: str | Path) -> dict[str, Any]:
    raw_quads = _raw_original_quads(state)
    metrics: dict[str, Any] = {
        "variant": state.dataset.metadata.get("variant"),
        "dataset_id": state.dataset.metadata.get("dataset_id"),
        "oracle_type": "full_generator_weight",
        "note": (
            "Reference metrics reuse the same validation/test splits and filtered negatives as model evaluation. "
            "Oracle scores are the known per-triple log weights from the timestamp's controlled generator."
        ),
    }
    val_metrics, _val_time_rows = _evaluate_reference_split(state, "val", raw_quads)
    test_metrics, test_time_rows = _evaluate_reference_split(state, "test", raw_quads)
    metrics.update(val_metrics)
    metrics.update(test_metrics)
    path = Path(output_dir) / "oracle_metrics.json"
    save_json(metrics, path)
    time_metrics_path = Path(output_dir) / "oracle_test_periodicity_time_metrics.csv"
    _write_periodicity_time_metric_csv(test_time_rows, time_metrics_path)
    return {
        "path": str(path),
        "metrics": metrics,
        "periodicity_time_metrics_path": str(time_metrics_path) if test_time_rows else None,
    }
