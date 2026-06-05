"""TGB-style ranking evaluator for temporal link prediction."""

from __future__ import annotations

import numpy as np

from tgb_like.info import DATA_EVAL_METRIC_DICT


class Evaluator:
    VALID_TIE_HANDLING = {"expected_rank", "mean_rank"}

    def __init__(
        self,
        name: str,
        k_value: int = 10,
        tie_handling: str = "expected_rank",
    ):
        self.name = name
        self.k_value = k_value
        self.tie_handling = tie_handling
        self.valid_metric_list = ["hits@", "mrr"]
        if self.name not in DATA_EVAL_METRIC_DICT:
            raise NotImplementedError(f"Dataset '{self.name}' is not supported")
        if self.tie_handling not in self.VALID_TIE_HANDLING:
            options = ", ".join(sorted(self.VALID_TIE_HANDLING))
            raise ValueError(f"Unsupported tie_handling {self.tie_handling!r}; expected one of: {options}")

    def _parse_and_check_input(self, input_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        if "eval_metric" not in input_dict:
            raise RuntimeError("Missing key of eval_metric!")

        for eval_metric in input_dict["eval_metric"]:
            if eval_metric not in self.valid_metric_list:
                raise ValueError(f"Unsupported eval metric {eval_metric}")
            if "y_pred_pos" not in input_dict:
                raise RuntimeError("Missing key of y_pred_pos")
            if "y_pred_neg" not in input_dict:
                raise RuntimeError("Missing key of y_pred_neg")

        y_pred_pos = input_dict["y_pred_pos"]
        y_pred_neg = input_dict["y_pred_neg"]
        if not isinstance(y_pred_pos, np.ndarray) or not isinstance(y_pred_neg, np.ndarray):
            raise RuntimeError("Evaluator arguments must be numpy ndarrays")
        return y_pred_pos, y_pred_neg

    def _eval_hits_and_mrr(
        self,
        y_pred_pos: np.ndarray,
        y_pred_neg: np.ndarray,
        k_value: int | list[int],
    ) -> dict[str, float]:
        y_pred_pos = y_pred_pos.reshape(-1, 1)
        better_count = (y_pred_neg > y_pred_pos).sum(axis=1)
        tied_negative_count = (y_pred_neg == y_pred_pos).sum(axis=1)
        first_tied_rank = better_count + 1
        tie_group_size = tied_negative_count + 1

        if self.tie_handling == "mean_rank":
            return self._eval_mean_rank(first_tied_rank, tie_group_size, k_value)
        return self._eval_expected_rank(first_tied_rank, tie_group_size, k_value)

    def _eval_expected_rank(
        self,
        first_tied_rank: np.ndarray,
        tie_group_size: np.ndarray,
        k_value: int | list[int],
    ) -> dict[str, float]:
        results_dict: dict[str, float] = {}
        if isinstance(k_value, list):
            for k in k_value:
                hits_k_list = self._expected_hits_at_k(first_tied_rank, tie_group_size, k)
                results_dict[f"hits@{k}"] = float(hits_k_list.mean())
        else:
            hits_k_list = self._expected_hits_at_k(first_tied_rank, tie_group_size, k_value)
            results_dict[f"hits@{k_value}"] = float(hits_k_list.mean())

        mrr_list = self._expected_reciprocal_rank(first_tied_rank, tie_group_size)
        results_dict["mrr"] = float(mrr_list.mean())
        return results_dict

    def _eval_mean_rank(
        self,
        first_tied_rank: np.ndarray,
        tie_group_size: np.ndarray,
        k_value: int | list[int],
    ) -> dict[str, float]:
        ranking_list = first_tied_rank.astype(np.float64) + (tie_group_size.astype(np.float64) - 1.0) / 2.0 #b + 1 + t/2
        results_dict: dict[str, float] = {}
        if isinstance(k_value, list):
            for k in k_value:
                hits_k_list = (ranking_list <= k).astype(np.float64)
                results_dict[f"hits@{k}"] = float(hits_k_list.mean())
        else:
            hits_k_list = (ranking_list <= k_value).astype(np.float64)
            results_dict[f"hits@{k_value}"] = float(hits_k_list.mean())

        results_dict["mrr"] = float((1.0 / ranking_list).mean())
        return results_dict

    @staticmethod
    def _expected_hits_at_k(
        first_tied_rank: np.ndarray,
        tie_group_size: np.ndarray,
        k_value: int,
    ) -> np.ndarray:
        last_hit_offset = np.asarray(k_value - first_tied_rank + 1, dtype=np.float64)
        hit_positions = np.clip(last_hit_offset, 0.0, tie_group_size.astype(np.float64))
        return hit_positions / tie_group_size.astype(np.float64)

    @staticmethod
    def _expected_reciprocal_rank(
        first_tied_rank: np.ndarray,
        tie_group_size: np.ndarray,
    ) -> np.ndarray:
        values = []
        for start, size in zip(first_tied_rank.astype(np.int64), tie_group_size.astype(np.int64)):
            tied_ranks = np.arange(start, start + size, dtype=np.float64)
            values.append(float(np.mean(1.0 / tied_ranks)))
        return np.asarray(values, dtype=np.float64)

    def eval(self, input_dict: dict, verbose: bool = False) -> dict[str, float]:
        del verbose
        y_pred_pos, y_pred_neg = self._parse_and_check_input(input_dict)
        return self._eval_hits_and_mrr(y_pred_pos, y_pred_neg, self.k_value)
