"""Train one frozen LightGBM model and diagnose temporal feature failure.

The experiment deliberately separates four uses of labels:

* an internal fit period selects the number of trees;
* an internal early-stop period supplies average precision for early stopping;
* a final development period refits exactly one model;
* a calibration period selects exactly one F1-optimal threshold.

The final model, preprocessing, class weight, and threshold are then frozen for
all quarterly tests.  No future quarter is sampled, refitted, or recalibrated.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault(
    "MPLCONFIGDIR",
    "/private/tmp/exception_log_code_models_matplotlib",
)

import duckdb
import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from run_lightgbm_feature_ablation import (
    Partition,
    PartitionData,
    discover_feature_columns,
    fetch_partition,
    json_ready,
    partition_stats,
    relation_sql,
    transform_numeric_matrix_in_place,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


EXPECTED_POSITIVE_ROWS = 4_637
EXPECTED_DOWN_EVENTS = 206
TRAIN_END = pd.Timestamp("2018-06-29 00:00:00")
FIRST_TEST_START = pd.Timestamp("2019-01-01 00:00:00")
ROLE_ORDER = (
    "inner_fit",
    "inner_purge_gap",
    "inner_early_stop",
    "train_calibration_purge_gap",
    "calibration",
    "calibration_test_purge_gap",
    "frozen_test",
    "distribution_only",
)
EXPECTED_SPLIT_COUNTS = {
    "inner_fit": (252_690, 1_739),
    "inner_purge_gap": (230, 20),
    "inner_early_stop": (47_573, 100),
    "final_train": (300_493, 1_859),
    "train_calibration_purge_gap": (1_006, 0),
    "calibration": (39_485, 89),
    "calibration_test_purge_gap": (381, 0),
}


@dataclass(frozen=True)
class PeriodSpec:
    name: str
    role: str
    start: pd.Timestamp
    end: pd.Timestamp
    calculate_f1: bool
    quarter_index: int | None

    @property
    def where_sql(self) -> str:
        return (
            f"sample_time >= TIMESTAMP '{self.start}' "
            f"AND sample_time < TIMESTAMP '{self.end}'"
        )

    @property
    def calendar_days(self) -> int:
        return int((self.end - self.start) / pd.Timedelta(days=1))

    @property
    def distance_days_from_train_end(self) -> int:
        return int((self.start - TRAIN_END) / pd.Timedelta(days=1))


@dataclass(frozen=True)
class DriftReference:
    edges: dict[str, np.ndarray]
    proportions: dict[str, np.ndarray]


class DownEventIndex:
    """Map positive rows to the next down event in the 48-hour label horizon."""

    def __init__(self, down_path: Path) -> None:
        down = pd.read_csv(down_path)
        time_column = (
            "down_start_time"
            if "down_start_time" in down.columns
            else "down_time"
        )
        required = {"nc_ip", time_column}
        missing = sorted(required - set(down.columns))
        if missing:
            raise ValueError(f"宕机事件文件缺少字段：{missing}")
        down[time_column] = pd.to_datetime(down[time_column])
        if down[time_column].isna().any():
            raise ValueError("宕机事件文件存在无法解析的时间")
        if "is_active" in down.columns:
            active_mask = (
                down["is_active"].astype(str).str.lower().eq("true")
            )
        else:
            active_mask = pd.Series(True, index=down.index)

        down["_event_key"] = [
            self.event_key(server, event_time)
            for server, event_time in zip(
                down["nc_ip"],
                down[time_column],
                strict=True,
            )
        ]
        if down["_event_key"].duplicated().any():
            duplicates = down.loc[
                down["_event_key"].duplicated(keep=False), "_event_key"
            ].tolist()
            raise ValueError(f"宕机事件键不唯一：{duplicates[:5]}")
        self.total_events = int(len(down))
        self.active_events = int(active_mask.sum())
        self.inactive_events = self.total_events - self.active_events
        self._all = self._build_index(down, time_column)
        self._active = self._build_index(
            down.loc[active_mask].copy(),
            time_column,
        )

    @staticmethod
    def event_key(server: object, event_time: object) -> str:
        stamp = pd.Timestamp(event_time)
        return f"{server}|{stamp.isoformat()}"

    @staticmethod
    def _build_index(
        frame: pd.DataFrame,
        time_column: str,
    ) -> dict[str, np.ndarray]:
        return {
            str(server): np.sort(
                group[time_column].to_numpy(dtype="datetime64[ns]")
            )
            for server, group in frame.groupby("nc_ip")
        }

    def map_positive_rows(
        self,
        identifiers: pd.DataFrame,
        *,
        active_only: bool,
    ) -> np.ndarray:
        event_index = self._active if active_only else self._all
        keys = np.full(len(identifiers), "", dtype=object)
        labels = identifiers["nc_down_label"].to_numpy(dtype=bool)
        grace = np.timedelta64(5, "m")
        horizon = np.timedelta64(48, "h") + grace
        for row_index in np.flatnonzero(labels):
            row = identifiers.iloc[row_index]
            server = str(row["nc_ip"])
            sample_time = np.datetime64(row["sample_time"])
            candidates = event_index.get(server)
            if candidates is None:
                continue
            position = int(
                np.searchsorted(
                    candidates,
                    sample_time - grace,
                    side="left",
                )
            )
            if position >= candidates.size:
                continue
            event_time = candidates[position]
            if event_time - sample_time <= horizon:
                keys[row_index] = self.event_key(server, event_time)
        return keys


def period_specs() -> list[PeriodSpec]:
    specs = [
        PeriodSpec(
            "calibration",
            "calibration",
            pd.Timestamp("2018-07-01"),
            pd.Timestamp("2018-12-29"),
            True,
            None,
        )
    ]
    index = 0
    for year in (2019, 2020):
        for quarter in range(1, 5):
            start = pd.Timestamp(
                year=year,
                month=1 + (quarter - 1) * 3,
                day=1,
            )
            if quarter == 4:
                end = pd.Timestamp(year=year + 1, month=1, day=1)
            else:
                end = pd.Timestamp(
                    year=year,
                    month=1 + quarter * 3,
                    day=1,
                )
            specs.append(
                PeriodSpec(
                    f"{year}Q{quarter}",
                    "frozen_test",
                    start,
                    end,
                    True,
                    index,
                )
            )
            index += 1
    specs.append(
        PeriodSpec(
            "2021Q1",
            "distribution_only",
            pd.Timestamp("2021-01-01"),
            pd.Timestamp("2021-04-01"),
            False,
            8,
        )
    )
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "训练一个冻结的 LightGBM B 配置模型并分析逐季度时间漂移"
        )
    )
    parser.add_argument(
        "--features-glob",
        default=(
            "data/processed/window_features_48h_quarterly/"
            "quarter_*.parquet"
        ),
    )
    parser.add_argument(
        "--down-path",
        type=Path,
        default=Path("data/round1_train_nc_down.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/lightgbm_temporal_drift"),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/lightgbm_temporal_drift"),
    )
    parser.add_argument("--n-estimators", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--min-child-samples", type=int, default=50)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--top-features", type=int, default=30)
    parser.add_argument("--psi-bins", type=int, default=10)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.down_path.is_file():
        raise FileNotFoundError(f"找不到宕机事件文件：{args.down_path}")
    positive_fields = (
        "n_estimators",
        "early_stopping_rounds",
        "top_features",
        "psi_bins",
        "permutation_repeats",
        "jobs",
        "threads",
    )
    for field in positive_fields:
        if int(getattr(args, field)) < 1:
            raise ValueError(f"--{field.replace('_', '-')} 必须大于 0")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_parameters(
    args: argparse.Namespace,
    n_estimators: int,
    scale_pos_weight: float,
) -> dict[str, Any]:
    return {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": int(n_estimators),
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_child_samples": args.min_child_samples,
        "subsample": args.subsample,
        "subsample_freq": 1,
        "colsample_bytree": args.colsample_bytree,
        "reg_alpha": args.reg_alpha,
        "reg_lambda": args.reg_lambda,
        "scale_pos_weight": float(scale_pos_weight),
        "importance_type": "gain",
        "random_state": args.random_state,
        "n_jobs": args.jobs,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }


def best_f1_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float]:
    """Return threshold, F1, and recall; ties prefer recall then threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if thresholds.size == 0:
        return 0.5, 0.0, 0.0
    precision = precision[:-1]
    recall = recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    candidates = np.flatnonzero(
        np.isclose(f1, np.max(f1), rtol=0.0, atol=1e-12)
    )
    best_recall = np.max(recall[candidates])
    candidates = candidates[
        np.isclose(
            recall[candidates],
            best_recall,
            rtol=0.0,
            atol=1e-12,
        )
    ]
    selected = int(candidates[np.argmin(thresholds[candidates])])
    return (
        float(thresholds[selected]),
        float(f1[selected]),
        float(recall[selected]),
    )


def safe_probability_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    positives = int(np.sum(labels))
    negatives = int(np.sum(~labels))
    positive_rate = float(np.mean(labels)) if len(labels) else math.nan
    if positives and negatives:
        average_precision = float(average_precision_score(labels, scores))
        roc_auc = float(roc_auc_score(labels, scores))
        lift = average_precision / positive_rate
    else:
        average_precision = math.nan
        roc_auc = math.nan
        lift = math.nan
    return {
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "positive_rate": positive_rate,
        "average_precision_lift": lift,
    }


def fixed_threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    calculate_f1: bool,
) -> dict[str, Any]:
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[False, True],
    ).ravel()
    if calculate_f1 and tp + fp + fn:
        precision = float(
            precision_score(labels, predictions, zero_division=0)
        )
        recall = float(recall_score(labels, predictions, zero_division=0))
        f1 = float(f1_score(labels, predictions, zero_division=0))
    else:
        precision = math.nan
        recall = math.nan
        f1 = math.nan
    return {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_positive_rows": int(np.sum(predictions)),
        "predicted_positive_rate": float(np.mean(predictions)),
    }


def active_event_metrics(
    identifiers: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    event_index: DownEventIndex,
) -> dict[str, Any]:
    labels = identifiers["nc_down_label"].to_numpy(dtype=bool)
    keys = event_index.map_positive_rows(
        identifiers,
        active_only=True,
    )
    positive_keys = {
        str(value) for value in keys[labels] if str(value)
    }
    detected_keys = {
        str(value)
        for value in keys[labels & (scores >= threshold)]
        if str(value)
    }
    mapped_positive_rows = int(np.sum(labels & (keys != "")))
    return {
        "active_mapped_positive_rows": mapped_positive_rows,
        "active_unmapped_positive_rows": int(np.sum(labels))
        - mapped_positive_rows,
        "active_events": len(positive_keys),
        "detected_active_events": len(detected_keys),
        "active_event_recall": (
            len(detected_keys) / len(positive_keys)
            if positive_keys
            else math.nan
        ),
    }


def role_for_time(timestamp: pd.Timestamp) -> str:
    if timestamp < pd.Timestamp("2017-12-30"):
        return "inner_fit"
    if timestamp < pd.Timestamp("2018-01-01"):
        return "inner_purge_gap"
    if timestamp < pd.Timestamp("2018-06-29"):
        return "inner_early_stop"
    if timestamp < pd.Timestamp("2018-07-01"):
        return "train_calibration_purge_gap"
    if timestamp < pd.Timestamp("2018-12-29"):
        return "calibration"
    if timestamp < pd.Timestamp("2019-01-01"):
        return "calibration_test_purge_gap"
    if timestamp < pd.Timestamp("2021-01-01"):
        return "frozen_test"
    if timestamp < pd.Timestamp("2021-04-01"):
        return "distribution_only"
    return "outside_scope"


def audit_event_isolation(
    positive_identifiers: pd.DataFrame,
    event_index: DownEventIndex,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if len(positive_identifiers) != EXPECTED_POSITIVE_ROWS:
        raise RuntimeError(
            "正样本总数与实验契约不符："
            f"{len(positive_identifiers):,} != {EXPECTED_POSITIVE_ROWS:,}"
        )
    all_keys = event_index.map_positive_rows(
        positive_identifiers,
        active_only=False,
    )
    active_keys = event_index.map_positive_rows(
        positive_identifiers,
        active_only=True,
    )
    unmapped = int(np.sum(all_keys == ""))
    if unmapped:
        raise RuntimeError(f"仍有 {unmapped} 条正样本未映射到宕机事件")

    roles = positive_identifiers["sample_time"].map(role_for_time).to_numpy()
    governed_roles = {
        "inner_fit",
        "inner_early_stop",
        "calibration",
        "frozen_test",
        "distribution_only",
    }
    event_roles: dict[str, set[str]] = {}
    for key, role in zip(all_keys, roles, strict=True):
        if role in governed_roles:
            event_roles.setdefault(str(key), set()).add(str(role))
    overlaps = {
        key: sorted(values)
        for key, values in event_roles.items()
        if len(values) > 1
    }
    if overlaps:
        sample = list(overlaps.items())[:5]
        raise RuntimeError(f"宕机事件跨越多个实验角色：{sample}")

    rows = []
    for role in ROLE_ORDER:
        mask = roles == role
        rows.append(
            {
                "role": role,
                "positive_rows": int(np.sum(mask)),
                "all_events": len(
                    {str(value) for value in all_keys[mask] if str(value)}
                ),
                "active_mapped_positive_rows": int(
                    np.sum(mask & (active_keys != ""))
                ),
                "active_events": len(
                    {
                        str(value)
                        for value in active_keys[mask]
                        if str(value)
                    }
                ),
            }
        )
    summary = {
        "positive_rows": len(positive_identifiers),
        "mapped_positive_rows_all_events": int(np.sum(all_keys != "")),
        "unmapped_positive_rows_all_events": unmapped,
        "mapped_positive_rows_active_events": int(np.sum(active_keys != "")),
        "unmapped_positive_rows_active_events": int(
            np.sum(active_keys == "")
        ),
        "down_events": event_index.total_events,
        "active_down_events": event_index.active_events,
        "inactive_down_events": event_index.inactive_events,
        "mapped_distinct_events": len(set(all_keys)),
        "governed_role_event_overlap_count": len(overlaps),
        "governed_roles": sorted(governed_roles),
    }
    return pd.DataFrame(rows), summary


def validate_split_counts(split_frame: pd.DataFrame) -> None:
    indexed = split_frame.set_index("name")
    for name, (expected_rows, expected_positives) in (
        EXPECTED_SPLIT_COUNTS.items()
    ):
        actual_rows = int(indexed.loc[name, "rows"])
        actual_positives = int(indexed.loc[name, "positives"])
        if (actual_rows, actual_positives) != (
            expected_rows,
            expected_positives,
        ):
            raise RuntimeError(
                f"{name} 切分数量不符："
                f"{(actual_rows, actual_positives)} != "
                f"{(expected_rows, expected_positives)}"
            )


def quantile_edges(values: np.ndarray, bins: int) -> np.ndarray:
    quantiles = np.quantile(
        values.astype(np.float64, copy=False),
        np.linspace(0.0, 1.0, bins + 1),
    )
    unique = np.unique(quantiles)
    if unique.size == 1:
        center = float(unique[0])
        lower = np.nextafter(center, -np.inf)
        upper = np.nextafter(center, np.inf)
        return np.array([-np.inf, lower, upper, np.inf])
    internal = np.unique(quantiles[1:-1])
    return np.concatenate(([-np.inf], internal, [np.inf])).astype(float)


def smoothed_bin_proportions(
    values: np.ndarray,
    edges: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    smoothed = counts.astype(np.float64) + epsilon
    return smoothed / float(np.sum(smoothed))


def fit_drift_reference(
    matrix: np.ndarray,
    feature_names: list[str],
    bins: int,
) -> DriftReference:
    edges: dict[str, np.ndarray] = {}
    proportions: dict[str, np.ndarray] = {}
    for index, feature in enumerate(feature_names):
        feature_edges = quantile_edges(matrix[:, index], bins)
        edges[feature] = feature_edges
        proportions[feature] = smoothed_bin_proportions(
            matrix[:, index],
            feature_edges,
        )
    return DriftReference(edges, proportions)


def psi_value(
    values: np.ndarray,
    feature: str,
    reference: DriftReference,
) -> float:
    observed = smoothed_bin_proportions(
        values,
        reference.edges[feature],
    )
    expected = reference.proportions[feature]
    return float(
        np.sum((observed - expected) * np.log(observed / expected))
    )


def univariate_separation(
    matrix: np.ndarray,
    labels: np.ndarray,
    feature_indices: Iterable[int],
) -> dict[int, dict[str, float]]:
    if int(np.sum(labels)) == 0 or int(np.sum(~labels)) == 0:
        return {
            int(index): {
                "univariate_roc_auc": math.nan,
                "auc_direction": math.nan,
                "positive_negative_ks": math.nan,
            }
            for index in feature_indices
        }
    rows: dict[int, dict[str, float]] = {}
    for index in feature_indices:
        values = matrix[:, index]
        auc = float(roc_auc_score(labels, values))
        if auc > 0.5:
            direction = 1.0
        elif auc < 0.5:
            direction = -1.0
        else:
            direction = 0.0
        ks = float(
            ks_2samp(
                values[labels],
                values[~labels],
                method="auto",
            ).statistic
        )
        rows[int(index)] = {
            "univariate_roc_auc": auc,
            "auc_direction": direction,
            "positive_negative_ks": ks,
        }
    return rows


def stable_permutation_seed(
    random_state: int,
    period: str,
    feature: str,
    repeat: int,
) -> int:
    payload = (
        f"{random_state}|{period}|{feature}|{repeat}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def permutation_importance_f1(
    model: LGBMClassifier,
    matrix: np.ndarray,
    labels: np.ndarray,
    baseline_scores: np.ndarray,
    threshold: float,
    feature_names: list[str],
    feature_indices: list[int],
    period: str,
    repeats: int,
    random_state: int,
) -> dict[int, dict[str, Any]]:
    baseline_f1 = float(
        f1_score(
            labels,
            baseline_scores >= threshold,
            zero_division=0,
        )
    )
    results: dict[int, dict[str, Any]] = {}
    row_count = matrix.shape[0]
    for order, index in enumerate(feature_indices, start=1):
        feature = feature_names[index]
        original = matrix[:, index].copy()
        deltas: list[float] = []
        seeds: list[int] = []
        try:
            for repeat in range(repeats):
                seed = stable_permutation_seed(
                    random_state,
                    period,
                    feature,
                    repeat,
                )
                seeds.append(seed)
                permutation = np.random.default_rng(seed).permutation(
                    row_count
                )
                matrix[:, index] = original[permutation]
                shuffled_scores = model.predict_proba(matrix)[:, 1]
                shuffled_f1 = float(
                    f1_score(
                        labels,
                        shuffled_scores >= threshold,
                        zero_division=0,
                    )
                )
                deltas.append(baseline_f1 - shuffled_f1)
        finally:
            matrix[:, index] = original
        results[index] = {
            "baseline_f1": baseline_f1,
            "permutation_delta_f1_mean": float(np.mean(deltas)),
            "permutation_delta_f1_std": float(np.std(deltas, ddof=0)),
            "permutation_delta_f1_min": float(np.min(deltas)),
            "permutation_delta_f1_max": float(np.max(deltas)),
            "permutation_repeats": repeats,
            "permutation_seeds": ";".join(str(seed) for seed in seeds),
        }
        if order % 5 == 0 or order == len(feature_indices):
            print(
                f"    permutation: {order}/{len(feature_indices)} 个特征",
                flush=True,
            )
    return results


def build_feature_rows(
    *,
    period: str,
    role: str,
    matrix: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    top_indices: list[int],
    importance: pd.DataFrame,
    reference: DriftReference,
    separation: dict[int, dict[str, float]],
    permutation: dict[int, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    importance_map = importance.set_index("feature").to_dict("index")
    rows: list[dict[str, Any]] = []
    for rank, index in enumerate(top_indices, start=1):
        feature = feature_names[index]
        permutation_row = (
            permutation[index]
            if permutation is not None
            else {
                "baseline_f1": math.nan,
                "permutation_delta_f1_mean": math.nan,
                "permutation_delta_f1_std": math.nan,
                "permutation_delta_f1_min": math.nan,
                "permutation_delta_f1_max": math.nan,
                "permutation_repeats": 0,
                "permutation_seeds": "",
            }
        )
        rows.append(
            {
                "period": period,
                "role": role,
                "feature": feature,
                "gain_rank": rank,
                "gain_importance": importance_map[feature][
                    "gain_importance"
                ],
                "psi": (
                    0.0
                    if period == "final_train"
                    else psi_value(matrix[:, index], feature, reference)
                ),
                **separation[index],
                **permutation_row,
                "rows": len(labels),
                "positives": int(np.sum(labels)),
                "negatives": int(np.sum(~labels)),
            }
        )
    return rows


def period_metric_row(
    spec: PeriodSpec,
    identifiers: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    event_index: DownEventIndex,
    model_sha256: str,
) -> dict[str, Any]:
    labels = identifiers["nc_down_label"].to_numpy(dtype=bool)
    threshold_values = fixed_threshold_metrics(
        labels,
        scores,
        threshold,
        calculate_f1=spec.calculate_f1,
    )
    return {
        "period": spec.name,
        "role": spec.role,
        "start": spec.start.isoformat(),
        "end_exclusive": spec.end.isoformat(),
        "calendar_days": spec.calendar_days,
        "quarter_index_from_2019Q1": spec.quarter_index,
        "distance_days_from_train_end": (
            spec.distance_days_from_train_end
        ),
        "rows": len(labels),
        "positives": int(np.sum(labels)),
        "negatives": int(np.sum(~labels)),
        **safe_probability_metrics(labels, scores),
        **threshold_values,
        "alerts_per_day": (
            threshold_values["predicted_positive_rows"]
            / spec.calendar_days
        ),
        **active_event_metrics(
            identifiers,
            scores,
            threshold,
            event_index,
        ),
        "f1_defined": spec.calculate_f1,
        "threshold": threshold,
        "threshold_selection_role": "calibration",
        "model_sha256": model_sha256,
    }


def make_feature_importance(
    model: LGBMClassifier,
    feature_names: list[str],
    top_count: int,
) -> pd.DataFrame:
    gain = model.booster_.feature_importance(
        importance_type="gain"
    ).astype(float)
    split = model.booster_.feature_importance(
        importance_type="split"
    ).astype(int)
    total = float(np.sum(gain))
    normalized = gain / total if total else gain
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "gain": gain,
            "gain_importance": normalized,
            "split_importance": split,
        }
    ).sort_values(
        ["gain_importance", "feature"],
        ascending=[False, True],
        ignore_index=True,
    )
    frame.insert(0, "gain_rank", np.arange(1, len(frame) + 1))
    frame["top_feature"] = frame["gain_rank"] <= top_count
    return frame


def identify_failure_candidates(
    feature_drift: pd.DataFrame,
    importance: pd.DataFrame,
) -> pd.DataFrame:
    future_order = [f"{year}Q{quarter}" for year in (2019, 2020) for quarter in range(1, 5)]
    rows: list[dict[str, Any]] = []
    for feature in importance.loc[
        importance["top_feature"], "feature"
    ].tolist():
        subset = feature_drift.loc[
            feature_drift["feature"] == feature
        ].set_index("period")
        calibration_delta = float(
            subset.loc["calibration", "permutation_delta_f1_mean"]
        )
        calibration_direction = float(
            subset.loc["calibration", "auc_direction"]
        )
        cutoff = (
            0.2 * calibration_delta
            if calibration_delta > 0
            else math.nan
        )
        weak_periods = []
        first_pair = ""
        if calibration_delta > 0:
            for period in future_order:
                value = float(
                    subset.loc[period, "permutation_delta_f1_mean"]
                )
                weak_periods.append(bool(value <= cutoff or value <= 0.0))
            for index in range(len(future_order) - 1):
                if weak_periods[index] and weak_periods[index + 1]:
                    first_pair = (
                        f"{future_order[index]}–{future_order[index + 1]}"
                    )
                    break
        candidate = bool(first_pair)
        future_directions = subset.loc[
            future_order, "auc_direction"
        ].astype(float)
        flipped = [
            period
            for period, direction in future_directions.items()
            if (
                np.isfinite(calibration_direction)
                and calibration_direction != 0
                and np.isfinite(direction)
                and direction != 0
                and direction != calibration_direction
            )
        ]
        importance_row = importance.loc[
            importance["feature"] == feature
        ].iloc[0]
        rows.append(
            {
                "feature": feature,
                "gain_rank": int(importance_row["gain_rank"]),
                "gain_importance": float(
                    importance_row["gain_importance"]
                ),
                "calibration_permutation_delta_f1": calibration_delta,
                "failure_cutoff_20pct": cutoff,
                "candidate_failure": candidate,
                "first_two_consecutive_weak_quarters": first_pair,
                "weak_future_quarter_count": int(sum(weak_periods)),
                "calibration_auc_direction": calibration_direction,
                "auc_direction_flip_support": bool(flipped),
                "auc_direction_flip_quarters": ";".join(flipped),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["candidate_failure", "gain_rank"],
        ascending=[False, True],
        ignore_index=True,
    )


def trend_diagnostics(period_metrics: pd.DataFrame) -> dict[str, Any]:
    tests = period_metrics.loc[
        period_metrics["role"] == "frozen_test"
    ].sort_values("quarter_index_from_2019Q1")
    f1_values = tests["f1"].to_numpy(dtype=float)
    distances = tests["distance_days_from_train_end"].to_numpy(dtype=float)
    differences = np.diff(f1_values)
    correlation = spearmanr(distances, f1_values)
    decline_steps = int(np.sum(differences < -1e-12))
    non_increasing = bool(np.all(differences <= 1e-12))
    decline_fraction = decline_steps / max(len(differences), 1)
    sufficient = bool(
        non_increasing
        or (
            correlation.statistic < 0
            and correlation.pvalue < 0.05
            and decline_fraction >= 0.75
        )
    )
    prevalence_correlation = spearmanr(
        tests["positive_rate"].to_numpy(dtype=float),
        f1_values,
    )
    return {
        "quarters": len(tests),
        "strictly_non_increasing_f1": non_increasing,
        "declining_steps": decline_steps,
        "available_steps": max(len(differences), 0),
        "declining_step_fraction": decline_fraction,
        "spearman_distance_vs_f1": float(correlation.statistic),
        "spearman_distance_vs_f1_pvalue": float(correlation.pvalue),
        "spearman_positive_rate_vs_f1": float(
            prevalence_correlation.statistic
        ),
        "spearman_positive_rate_vs_f1_pvalue": float(
            prevalence_correlation.pvalue
        ),
        "sufficient_evidence_of_sustained_decline": sufficient,
        "conclusion": (
            "存在持续下降证据"
            if sufficient
            else "无充分证据"
        ),
    }


def validate_outputs(
    period_metrics: pd.DataFrame,
    feature_drift: pd.DataFrame,
    threshold: float,
    model_sha256: str,
    random_state: int,
) -> dict[str, Any]:
    if period_metrics["model_sha256"].nunique() != 1:
        raise RuntimeError("季度指标中出现了多个模型哈希")
    if period_metrics["model_sha256"].iloc[0] != model_sha256:
        raise RuntimeError("季度指标模型哈希与冻结模型不一致")
    if not np.allclose(
        period_metrics["threshold"].to_numpy(dtype=float),
        threshold,
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("季度指标中出现了多个阈值")

    f1_rows = period_metrics.loc[period_metrics["f1_defined"]]
    recomputed = (
        2.0
        * f1_rows["true_positives"]
        / (
            2.0 * f1_rows["true_positives"]
            + f1_rows["false_positives"]
            + f1_rows["false_negatives"]
        )
    ).fillna(0.0)
    if not np.allclose(
        recomputed.to_numpy(dtype=float),
        f1_rows["f1"].to_numpy(dtype=float),
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError("F1 与混淆矩阵重新计算结果不一致")
    if not np.isfinite(feature_drift["psi"]).all():
        raise RuntimeError("PSI 结果中存在非有限值")

    first = feature_drift.loc[
        (feature_drift["period"] == "calibration")
        & (feature_drift["gain_rank"] == 1)
    ].iloc[0]
    seeds = [
        int(value)
        for value in str(first["permutation_seeds"]).split(";")
        if value
    ]
    expected = [
        stable_permutation_seed(
            random_state,
            "calibration",
            str(first["feature"]),
            repeat,
        )
        for repeat in range(len(seeds))
    ]
    if seeds != expected:
        raise RuntimeError("permutation 随机种子不满足确定性约定")
    return {
        "single_model_hash": True,
        "single_threshold": True,
        "f1_recomputed_from_confusion_matrix": True,
        "psi_all_finite": True,
        "permutation_seed_schedule_reproducible": True,
        "threshold_selection_role": "calibration",
    }


def plot_performance(
    period_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    tests = period_metrics.loc[
        period_metrics["role"] == "frozen_test"
    ].sort_values("quarter_index_from_2019Q1")
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    palette = {
        "F1": ("#1F5A94", "o", "-"),
        "Precision": ("#D7832F", "s", "--"),
        "Recall": ("#50545A", "^", "-."),
    }
    for label, column in (
        ("F1", "f1"),
        ("Precision", "precision"),
        ("Recall", "recall"),
    ):
        color, marker, style = palette[label]
        ax.plot(
            tests["period"],
            tests[column],
            color=color,
            marker=marker,
            linestyle=style,
            linewidth=2.2,
            markersize=6,
            label=label,
        )
    fig.suptitle(
        "Frozen-threshold classification metrics by quarter",
        x=0.075,
        y=0.975,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color="#202328",
    )
    fig.text(
        0.075,
        0.925,
        (
            "One model and one 2018 calibration threshold; "
            "2019Q1–2020Q4 row-level metrics; y-axis focused to 0–0.35"
        ),
        fontsize=10,
        color="#666A70",
        ha="left",
    )
    ax.set_ylabel("Metric value")
    ax.set_xlabel("Frozen test quarter")
    ax.set_ylim(0.0, 0.35)
    ax.grid(axis="y", color="#D9DDE2", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_feature_drift(
    feature_drift: pd.DataFrame,
    output_path: Path,
) -> None:
    periods = [
        "calibration",
        "2019Q1",
        "2019Q2",
        "2019Q3",
        "2019Q4",
        "2020Q1",
        "2020Q2",
        "2020Q3",
        "2020Q4",
        "2021Q1",
    ]
    features = (
        feature_drift.loc[
            feature_drift["period"] == "final_train"
        ]
        .sort_values("gain_rank")
        .head(15)["feature"]
        .tolist()
    )
    psi = (
        feature_drift.loc[
            feature_drift["period"].isin(periods)
            & feature_drift["feature"].isin(features)
        ]
        .pivot(index="feature", columns="period", values="psi")
        .reindex(index=features, columns=periods)
    )
    permutation_periods = periods[:-1]
    delta = (
        feature_drift.loc[
            feature_drift["period"].isin(permutation_periods)
            & feature_drift["feature"].isin(features)
        ]
        .pivot(
            index="feature",
            columns="period",
            values="permutation_delta_f1_mean",
        )
        .reindex(index=features, columns=permutation_periods)
    )

    figure_height = max(8.5, 0.44 * len(features) + 3.2)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, figure_height),
        gridspec_kw={"width_ratios": [1.08, 1.0]},
    )
    psi_values = psi.to_numpy(dtype=float)
    image_psi = axes[0].imshow(
        psi_values,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list(
            "psi_blue",
            ["#F4F7FA", "#9AB8D3", "#1F5A94"],
        ),
        vmin=0.0,
    )
    axes[0].set_title(
        "Input PSI from final-train reference",
        loc="left",
        fontweight="bold",
    )
    axes[0].set_xticks(range(len(periods)), periods, rotation=45, ha="right")
    axes[0].set_yticks(range(len(features)), features)
    fig.colorbar(image_psi, ax=axes[0], fraction=0.025, pad=0.02)

    delta_values = delta.to_numpy(dtype=float)
    finite = np.abs(delta_values[np.isfinite(delta_values)])
    limit = float(np.max(finite)) if finite.size else 1.0
    limit = max(limit, 1e-6)
    signed_map = LinearSegmentedColormap.from_list(
        "signed_orange_blue",
        ["#D7832F", "#FAFAFA", "#1F5A94"],
    )
    image_delta = axes[1].imshow(
        delta_values,
        aspect="auto",
        cmap=signed_map,
        vmin=-limit,
        vmax=limit,
    )
    axes[1].set_title(
        "Permutation importance at frozen F1 threshold",
        loc="left",
        fontweight="bold",
    )
    axes[1].set_xticks(
        range(len(permutation_periods)),
        permutation_periods,
        rotation=45,
        ha="right",
    )
    axes[1].set_yticks(range(len(features)), [""] * len(features))
    fig.colorbar(image_delta, ax=axes[1], fraction=0.025, pad=0.02)

    for ax in axes:
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(
        "Top-15 training features: distribution drift and predictive utility",
        x=0.055,
        y=0.995,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color="#202328",
    )
    fig.text(
        0.055,
        0.965,
        (
            "PSI uses frozen transformed-input quantile bins; "
            "permutation values are baseline F1 minus shuffled F1"
        ),
        ha="left",
        fontsize=10,
        color="#666A70",
    )
    fig.tight_layout(rect=(0.04, 0.03, 1.0, 0.94))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_metrics_table(period_metrics: pd.DataFrame) -> list[str]:
    columns = [
        "period",
        "distance_days_from_train_end",
        "rows",
        "positives",
        "positive_rate",
        "f1",
        "precision",
        "recall",
        "average_precision",
        "alerts_per_day",
        "active_event_recall",
    ]
    rows = [
        (
            "| 时段 | 距训练截止日 | 行数 | 正样本 | 正样本率 | F1 | "
            "Precision | Recall | AP | 日均告警 | Active-event recall |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, item in period_metrics[columns].iterrows():
        def value(name: str, digits: int = 4) -> str:
            number = item[name]
            return (
                "N/A"
                if not np.isfinite(number)
                else f"{float(number):.{digits}f}"
            )

        rows.append(
            "| "
            + " | ".join(
                [
                    str(item["period"]),
                    f"{int(item['distance_days_from_train_end']):,} 天",
                    f"{int(item['rows']):,}",
                    f"{int(item['positives']):,}",
                    value("positive_rate"),
                    value("f1"),
                    value("precision"),
                    value("recall"),
                    value("average_precision"),
                    value("alerts_per_day", 2),
                    value("active_event_recall"),
                ]
            )
            + " |"
        )
    return rows


def markdown_split_table(split_summary: pd.DataFrame) -> list[str]:
    rows = [
        "| 角色 | 行数 | 正样本 | 负样本 | 最早时间 | 最晚时间 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for item in split_summary.itertuples(index=False):
        rows.append(
            "| "
            + " | ".join(
                [
                    str(item.name),
                    f"{int(item.rows):,}",
                    f"{int(item.positives):,}",
                    f"{int(item.negatives):,}",
                    str(item.min_time),
                    str(item.max_time),
                ]
            )
            + " |"
        )
    return rows


def write_report(
    output_dir: Path,
    period_metrics: pd.DataFrame,
    candidates: pd.DataFrame,
    split_summary: pd.DataFrame,
    event_summary: dict[str, Any],
    trend: dict[str, Any],
    best_iteration: int,
    scale_pos_weight: float,
    threshold: float,
    model_sha256: str,
    elapsed_seconds: float,
    args: argparse.Namespace,
) -> None:
    test_rows = period_metrics.loc[
        period_metrics["role"] == "frozen_test"
    ]
    best = test_rows.loc[test_rows["f1"].idxmax()]
    worst = test_rows.loc[test_rows["f1"].idxmin()]
    candidate_rows = candidates.loc[candidates["candidate_failure"]]
    if candidate_rows.empty:
        failure_lines = [
            "按预注册规则，没有 top-30 特征被标记为候选失效特征。"
        ]
    else:
        failure_lines = [
            (
                f"- `{row.feature}`（gain rank {int(row.gain_rank)}）："
                f"首次连续低效季度 {row.first_two_consecutive_weak_quarters}"
                + (
                    f"，AUC 方向翻转见 {row.auc_direction_flip_quarters}"
                    if row.auc_direction_flip_support
                    else "，未观察到 AUC 方向翻转增强证据"
                )
                + "。"
            )
            for row in candidate_rows.itertuples()
        ]

    trend_sentence = (
        "逐季度 F1 满足本实验的持续下降证据标准。"
        if trend["sufficient_evidence_of_sustained_decline"]
        else (
            "逐季度 F1 没有满足预注册的单调/显著下降条件，"
            "因此结论是“无充分证据”，不能把波动直接解释成持续时间漂移。"
        )
    )
    lines = [
        "# LightGBM 时间漂移与特征失效实验",
        "",
        "## 结论摘要",
        "",
        (
            f"- 冻结测试中，最高 F1 为 {best.f1:.4f}（{best.period}），"
            f"最低为 {worst.f1:.4f}（{worst.period}）。{trend_sentence}"
        ),
        (
            f"- 距训练期时间与 F1 的 Spearman ρ="
            f"{trend['spearman_distance_vs_f1']:.3f}，"
            f"p={trend['spearman_distance_vs_f1_pvalue']:.4f}；"
            f"{trend['declining_steps']}/{trend['available_steps']} 个相邻季度下降。"
        ),
        (
            f"- 正样本率与 F1 的 Spearman ρ="
            f"{trend['spearman_positive_rate_vs_f1']:.3f}，"
            f"p={trend['spearman_positive_rate_vs_f1_pvalue']:.4f}。"
            "F1 会随类别基线和阈值共同变化，因此不能只凭 F1 下降认定特征失效。"
        ),
        (
            f"- top-30 中共有 {len(candidate_rows)} 个特征满足候选失效规则；"
            "PSI 只表示输入分布变化，只有结合固定阈值 permutation ΔF1、"
            "单变量 AUC 方向和 KS 才作为失效证据。"
        ),
        "",
        "## 固定实验口径",
        "",
        (
            f"- 最终模型：原始 299 维、全量样本、LightGBM B 配置，"
            f"最佳树数 {best_iteration}，"
            f"`scale_pos_weight={scale_pos_weight:.10f}`。"
        ),
        (
            f"- 唯一阈值 `{threshold:.12g}` 只由 2018-07-01 至 "
            "2018-12-28 校准标签按 F1 最大化选择；并列时优先 recall。"
        ),
        (
            f"- 冻结模型 SHA-256：`{model_sha256}`。所有季度指标均核对为"
            "同一个模型哈希和同一个阈值。"
        ),
        (
            "- 2019Q1–2020Q4 不重训、不重新预处理、不调整类别权重、"
            "不重新选阈值。2021Q1 无正样本，只报告负样本告警率与 PSI。"
        ),
        "",
        "## 时间切分与事件隔离",
        "",
        (
            "- 内部训练与早停之间 48 小时、最终训练与校准之间 48 小时、"
            "校准与测试之间 72 小时。最终训练重用早停日前的全部历史，"
            "但早停选择和最终冻结评估仍是不同阶段。"
        ),
        (
            f"- {event_summary['mapped_positive_rows_all_events']:,}/"
            f"{event_summary['positive_rows']:,} 条正样本映射到全部 "
            f"{event_summary['down_events']} 个宕机事件；"
            f"跨实验角色事件数为 "
            f"{event_summary['governed_role_event_overlap_count']}。"
        ),
        (
            f"- active-event recall 仅使用 {event_summary['active_down_events']} "
            "个 `is_active=true` 事件；事件隔离则使用全部事件，二者口径分开。"
        ),
        "",
        *markdown_split_table(split_summary),
        "",
        "## 冻结模型逐期表现",
        "",
        *markdown_metrics_table(period_metrics),
        "",
        "![逐季度冻结指标](figures/performance_over_time.png)",
        "",
        "## 候选失效特征",
        "",
        *failure_lines,
        "",
        "![特征漂移与 permutation 重要性](figures/feature_drift_heatmap.png)",
        "",
        "完整明细见：",
        "",
        "- `feature_importance.csv`：最终训练期全部 299 维 gain/split importance。",
        "- `feature_drift.csv`：top-30 的 PSI、permutation ΔF1、单变量 AUC 方向与 KS。",
        "- `feature_failure_summary.csv`：预注册失效规则及 AUC 方向翻转证据。",
        "- `period_metrics.csv`：固定阈值逐期混淆矩阵、F1/AP、告警量和事件召回。",
        "",
        "## 解释边界",
        "",
        (
            "本实验识别的是同一冻结模型在未来季度的外推稳定性。"
            "PSI 高不等于失效，permutation ΔF1 下降也可能受季度正样本数和"
            "类别基线影响；候选失效特征需要在更多事件或滚动起点上复验。"
        ),
        (
            "季度仅有少量事件时，行级指标可能被单个长事件主导。"
            "因此同时保留 active-event recall，但它不替代主指标行级 F1。"
        ),
        "",
        "## 复现",
        "",
        "```bash",
        (
            "python tools/run_lightgbm_temporal_drift.py "
            f"--jobs {args.jobs} --threads {args.threads}"
        ),
        "```",
        "",
        f"本次完整运行耗时 {elapsed_seconds / 60:.2f} 分钟。",
    ]
    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    print("1/7 建立时间切分并检查数据质量……", flush=True)
    connection = duckdb.connect()
    connection.execute(f"SET threads = {int(args.threads)}")
    connection.execute("SET preserve_insertion_order = false")
    connection.execute(
        f"""
        CREATE TEMP VIEW all_features AS
        SELECT *
        FROM {relation_sql(args.features_glob)}
        """
    )
    numeric_columns, specific_columns = discover_feature_columns(connection)
    if len(numeric_columns) != 299:
        raise RuntimeError(
            f"原始动态特征应为 299 维，实际为 {len(numeric_columns)}"
        )
    if args.top_features > len(numeric_columns):
        raise ValueError("--top-features 不能超过特征维数")

    quality = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (WHERE sample_time IS NULL)::BIGINT,
            COUNT(*) FILTER (WHERE nc_down_label IS NULL)::BIGINT,
            COUNT(*) FILTER (WHERE nc_down_label)::BIGINT,
            MIN(sample_time),
            MAX(sample_time)
        FROM all_features
        """
    ).fetchone()
    duplicate_keys = int(
        connection.execute(
            """
            SELECT COUNT(*)::BIGINT
            FROM (
                SELECT nc_ip, sample_time
                FROM all_features
                GROUP BY nc_ip, sample_time
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )
    if int(quality[1]) or int(quality[2]) or duplicate_keys:
        raise RuntimeError(
            "数据质量检查失败：存在空时间、空标签或重复样本键"
        )

    split_partitions = [
        Partition(
            "inner_fit",
            "sample_time < TIMESTAMP '2017-12-30 00:00:00'",
        ),
        Partition(
            "inner_purge_gap",
            "sample_time >= TIMESTAMP '2017-12-30 00:00:00' "
            "AND sample_time < TIMESTAMP '2018-01-01 00:00:00'",
        ),
        Partition(
            "inner_early_stop",
            "sample_time >= TIMESTAMP '2018-01-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2018-06-29 00:00:00'",
        ),
        Partition(
            "final_train",
            "sample_time < TIMESTAMP '2018-06-29 00:00:00'",
        ),
        Partition(
            "train_calibration_purge_gap",
            "sample_time >= TIMESTAMP '2018-06-29 00:00:00' "
            "AND sample_time < TIMESTAMP '2018-07-01 00:00:00'",
        ),
        Partition(
            "calibration",
            "sample_time >= TIMESTAMP '2018-07-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2018-12-29 00:00:00'",
        ),
        Partition(
            "calibration_test_purge_gap",
            "sample_time >= TIMESTAMP '2018-12-29 00:00:00' "
            "AND sample_time < TIMESTAMP '2019-01-01 00:00:00'",
        ),
    ]
    split_summary = pd.DataFrame(
        [partition_stats(connection, item) for item in split_partitions]
    )
    validate_split_counts(split_summary)
    split_summary.to_csv(
        args.output_dir / "split_summary.csv",
        index=False,
    )

    positive_identifiers = connection.execute(
        """
        SELECT nc_ip, sample_time, nc_down_label
        FROM all_features
        WHERE nc_down_label
        ORDER BY sample_time, nc_ip
        """
    ).fetchdf()
    positive_identifiers["sample_time"] = pd.to_datetime(
        positive_identifiers["sample_time"]
    )
    positive_identifiers["nc_down_label"] = True
    event_index = DownEventIndex(args.down_path)
    if event_index.total_events != EXPECTED_DOWN_EVENTS:
        raise RuntimeError(
            f"宕机事件数不符：{event_index.total_events} "
            f"!= {EXPECTED_DOWN_EVENTS}"
        )
    event_role_summary, event_summary = audit_event_isolation(
        positive_identifiers,
        event_index,
    )
    event_role_summary.to_csv(
        args.output_dir / "event_role_summary.csv",
        index=False,
    )
    del positive_identifiers
    gc.collect()

    manifest_path = args.output_dir / "run_manifest.json"
    manifest: dict[str, Any] = {
        "status": "running",
        "experiment": "lightgbm_temporal_drift_B",
        "primary_metric": "quarterly row-level F1 at one frozen threshold",
        "auxiliary_metrics": [
            "precision",
            "recall",
            "average_precision",
            "alerts_per_day",
            "active_event_recall",
        ],
        "features_glob": args.features_glob,
        "down_path": str(args.down_path),
        "feature_dimensions": len(numeric_columns),
        "specific_exception_feature_count": len(specific_columns),
        "splits": split_summary.to_dict("records"),
        "purge_gaps_hours": {
            "inner_fit_to_early_stop": 48,
            "final_train_to_calibration": 48,
            "calibration_to_frozen_test": 72,
        },
        "data_quality": {
            "rows": int(quality[0]),
            "positive_rows": int(quality[3]),
            "min_time": quality[4].isoformat(sep=" "),
            "max_time": quality[5].isoformat(sep=" "),
            "null_sample_time": int(quality[1]),
            "null_label": int(quality[2]),
            "duplicate_nc_ip_sample_time_keys": duplicate_keys,
        },
        "event_integrity": event_summary,
        "threshold_selection": {
            "role": "calibration",
            "objective": "maximize row-level F1",
            "tie_break": "higher recall, then lower threshold",
            "uses_future_test_labels": False,
        },
        "feature_failure_rule": (
            "calibration permutation delta F1 > 0 and two consecutive future "
            "quarters <= 20% of calibration delta (or <= 0); AUC direction "
            "flip is supporting evidence"
        ),
        "arguments": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output_dir", "artifact_dir", "down_path"}
        },
    }
    manifest_path.write_text(
        json.dumps(json_ready(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("2/7 内部训练并以 AP 选择树数……", flush=True)
    inner_fit = fetch_partition(
        connection,
        split_partitions[0],
        numeric_columns,
        negative_limit=None,
    )
    inner_early_stop = fetch_partition(
        connection,
        split_partitions[2],
        numeric_columns,
        negative_limit=None,
    )
    transform_numeric_matrix_in_place(inner_fit.matrix, numeric_columns)
    transform_numeric_matrix_in_place(
        inner_early_stop.matrix,
        numeric_columns,
    )
    inner_weight = float(
        np.sum(~inner_fit.labels) / np.sum(inner_fit.labels)
    )
    early_parameters = model_parameters(
        args,
        args.n_estimators,
        inner_weight,
    )
    early_history: dict[str, dict[str, list[float]]] = {}
    selector = LGBMClassifier(**early_parameters)
    selection_started = time.monotonic()
    selector.fit(
        inner_fit.matrix,
        inner_fit.labels,
        eval_X=inner_early_stop.matrix,
        eval_y=inner_early_stop.labels,
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=args.early_stopping_rounds,
                first_metric_only=True,
                verbose=False,
            ),
            lgb.record_evaluation(early_history),
            lgb.log_evaluation(period=0),
        ],
    )
    selection_seconds = time.monotonic() - selection_started
    best_iteration = int(selector.best_iteration_ or args.n_estimators)
    if not 1 <= best_iteration <= args.n_estimators:
        raise RuntimeError(f"非法最佳树数：{best_iteration}")
    del selector, inner_fit, inner_early_stop
    gc.collect()
    print(
        f"  最佳树数={best_iteration}，内部训练权重={inner_weight:.6f}",
        flush=True,
    )

    print("3/7 使用最终训练期重训唯一模型……", flush=True)
    final_train = fetch_partition(
        connection,
        split_partitions[3],
        numeric_columns,
        negative_limit=None,
    )
    transform_numeric_matrix_in_place(final_train.matrix, numeric_columns)
    final_positives = int(np.sum(final_train.labels))
    final_negatives = int(np.sum(~final_train.labels))
    scale_pos_weight = final_negatives / final_positives
    expected_weight = 298_634 / 1_859
    if not math.isclose(
        scale_pos_weight,
        expected_weight,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            f"最终类别权重不符：{scale_pos_weight} != {expected_weight}"
        )
    final_parameters = model_parameters(
        args,
        best_iteration,
        scale_pos_weight,
    )
    model = LGBMClassifier(**final_parameters)
    final_training_started = time.monotonic()
    model.fit(final_train.matrix, final_train.labels)
    final_training_seconds = time.monotonic() - final_training_started

    importance = make_feature_importance(
        model,
        numeric_columns,
        args.top_features,
    )
    importance.to_csv(
        args.output_dir / "feature_importance.csv",
        index=False,
    )
    top_features = importance.loc[
        importance["top_feature"], "feature"
    ].tolist()
    top_indices = [numeric_columns.index(item) for item in top_features]
    drift_reference = fit_drift_reference(
        final_train.matrix[:, top_indices],
        top_features,
        args.psi_bins,
    )
    final_separation_local = univariate_separation(
        final_train.matrix[:, top_indices],
        final_train.labels,
        range(len(top_indices)),
    )
    final_separation = {
        top_indices[local_index]: values
        for local_index, values in final_separation_local.items()
    }
    reference_for_full_indices = DriftReference(
        edges={
            feature: drift_reference.edges[feature]
            for feature in top_features
        },
        proportions={
            feature: drift_reference.proportions[feature]
            for feature in top_features
        },
    )
    feature_rows = build_feature_rows(
        period="final_train",
        role="final_train",
        matrix=final_train.matrix,
        labels=final_train.labels,
        feature_names=numeric_columns,
        top_indices=top_indices,
        importance=importance,
        reference=reference_for_full_indices,
        separation=final_separation,
        permutation=None,
    )
    del final_train
    gc.collect()

    print("4/7 只用校准期选择唯一 F1 阈值并冻结模型……", flush=True)
    calibration_spec = period_specs()[0]
    calibration = fetch_partition(
        connection,
        Partition("calibration", calibration_spec.where_sql),
        numeric_columns,
        negative_limit=None,
    )
    transform_numeric_matrix_in_place(
        calibration.matrix,
        numeric_columns,
    )
    calibration_scores = model.predict_proba(calibration.matrix)[:, 1]
    threshold, searched_f1, searched_recall = best_f1_threshold(
        calibration.labels,
        calibration_scores,
    )

    model_path = args.artifact_dir / "frozen_model.joblib"
    booster_path = args.artifact_dir / "frozen_model.txt"
    preprocessing_path = (
        args.artifact_dir / "preprocessing_metadata.json"
    )
    preprocessing = {
        "schema_version": 1,
        "feature_count": len(numeric_columns),
        "feature_columns": numeric_columns,
        "feature_scope": (
            "original dynamic numeric exception-window features only"
        ),
        "transformations": {
            "seconds_since_last_exception": {
                "nonfinite_fill_seconds": 172_800,
                "clip_min": 0.0,
                "transform": "log1p",
            },
            "ratio_features": {
                "columns": [
                    "exception_ratio_6h_in_48h",
                    "exception_ratio_12h_in_48h",
                    "exception_ratio_24h_in_48h",
                ],
                "nonfinite_fill": 0.0,
                "transform": "identity",
            },
            "all_other_features": {
                "nonfinite_fill": 0.0,
                "clip_min": 0.0,
                "transform": "log1p",
            },
        },
        "fitted_preprocessing_parameters": False,
        "fit_role": "final_train",
        "uses_future_test_data": False,
    }
    preprocessing_path.write_text(
        json.dumps(
            json_ready(preprocessing),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    model.booster_.save_model(str(booster_path))
    artifact = {
        "model": model,
        "feature_columns": numeric_columns,
        "preprocessing_metadata": str(preprocessing_path),
        "selected_threshold": threshold,
        "threshold_selection_role": "calibration",
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": best_iteration,
        "model_configuration": "B_full_balanced_loss",
        "preprocessing": {
            "exception_count_features": "clip to >=0, fill nonfinite with 0, log1p",
            "seconds_since_last_exception": (
                "fill nonfinite with 172800 seconds, clip to >=0, log1p"
            ),
            "ratio_features": "fill nonfinite with 0",
            "fitted_parameters": "none",
        },
        "time_roles": split_summary.to_dict("records"),
        "training_uses_future_test_labels": False,
    }
    joblib.dump(artifact, model_path, compress=3)
    model_sha256 = sha256_path(model_path)
    booster_sha256 = sha256_path(booster_path)
    print(
        f"  阈值={threshold:.12g}，校准 F1={searched_f1:.4f}，"
        f"recall={searched_recall:.4f}",
        flush=True,
    )

    print("5/7 逐期冻结评估并计算 top-30 特征诊断……", flush=True)
    period_rows: list[dict[str, Any]] = []
    calibration_separation = univariate_separation(
        calibration.matrix,
        calibration.labels,
        top_indices,
    )
    print("  calibration:", flush=True)
    calibration_permutation = permutation_importance_f1(
        model,
        calibration.matrix,
        calibration.labels,
        calibration_scores,
        threshold,
        numeric_columns,
        top_indices,
        calibration_spec.name,
        args.permutation_repeats,
        args.random_state,
    )
    feature_rows.extend(
        build_feature_rows(
            period=calibration_spec.name,
            role=calibration_spec.role,
            matrix=calibration.matrix,
            labels=calibration.labels,
            feature_names=numeric_columns,
            top_indices=top_indices,
            importance=importance,
            reference=reference_for_full_indices,
            separation=calibration_separation,
            permutation=calibration_permutation,
        )
    )
    period_rows.append(
        period_metric_row(
            calibration_spec,
            calibration.identifiers,
            calibration_scores,
            threshold,
            event_index,
            model_sha256,
        )
    )
    del calibration, calibration_scores
    gc.collect()

    for spec in period_specs()[1:]:
        print(f"  {spec.name}:", flush=True)
        data = fetch_partition(
            connection,
            Partition(spec.name, spec.where_sql),
            numeric_columns,
            negative_limit=None,
        )
        transform_numeric_matrix_in_place(data.matrix, numeric_columns)
        scores = model.predict_proba(data.matrix)[:, 1]
        separation = univariate_separation(
            data.matrix,
            data.labels,
            top_indices,
        )
        permutation = None
        if spec.calculate_f1:
            permutation = permutation_importance_f1(
                model,
                data.matrix,
                data.labels,
                scores,
                threshold,
                numeric_columns,
                top_indices,
                spec.name,
                args.permutation_repeats,
                args.random_state,
            )
        feature_rows.extend(
            build_feature_rows(
                period=spec.name,
                role=spec.role,
                matrix=data.matrix,
                labels=data.labels,
                feature_names=numeric_columns,
                top_indices=top_indices,
                importance=importance,
                reference=reference_for_full_indices,
                separation=separation,
                permutation=permutation,
            )
        )
        period_rows.append(
            period_metric_row(
                spec,
                data.identifiers,
                scores,
                threshold,
                event_index,
                model_sha256,
            )
        )
        del data, scores
        gc.collect()
    connection.close()

    print("6/7 汇总失效特征并验证不变量……", flush=True)
    period_metrics = pd.DataFrame(period_rows)
    feature_drift = pd.DataFrame(feature_rows)
    candidates = identify_failure_candidates(feature_drift, importance)
    trend = trend_diagnostics(period_metrics)
    validation = validate_outputs(
        period_metrics,
        feature_drift,
        threshold,
        model_sha256,
        args.random_state,
    )
    period_metrics.to_csv(
        args.output_dir / "period_metrics.csv",
        index=False,
    )
    feature_drift.to_csv(
        args.output_dir / "feature_drift.csv",
        index=False,
    )
    candidates.to_csv(
        args.output_dir / "feature_failure_summary.csv",
        index=False,
    )

    print("7/7 绘图并生成 Markdown 报告……", flush=True)
    performance_path = figures_dir / "performance_over_time.png"
    feature_drift_path = figures_dir / "feature_drift_heatmap.png"
    plot_performance(period_metrics, performance_path)
    plot_feature_drift(feature_drift, feature_drift_path)
    elapsed_seconds = time.monotonic() - started
    write_report(
        args.output_dir,
        period_metrics,
        candidates,
        split_summary,
        event_summary,
        trend,
        best_iteration,
        scale_pos_weight,
        threshold,
        model_sha256,
        elapsed_seconds,
        args,
    )

    manifest.update(
        {
            "status": "complete",
            "best_iteration": best_iteration,
            "inner_scale_pos_weight": inner_weight,
            "final_scale_pos_weight": scale_pos_weight,
            "selected_threshold": threshold,
            "calibration_threshold_search_f1": searched_f1,
            "calibration_threshold_search_recall": searched_recall,
            "model_artifact": {
                "joblib_path": str(model_path),
                "joblib_sha256": model_sha256,
                "booster_path": str(booster_path),
                "booster_sha256": booster_sha256,
                "preprocessing_metadata": str(preprocessing_path),
            },
            "early_stopping": {
                "metric": "average_precision",
                "best_iteration": best_iteration,
                "max_iterations": args.n_estimators,
                "patience": args.early_stopping_rounds,
                "selection_seconds": selection_seconds,
                "history": early_history,
            },
            "final_training_seconds": final_training_seconds,
            "feature_diagnostics": {
                "gain_top_features": args.top_features,
                "psi_reference": "final_train transformed model inputs",
                "psi_quantile_bins": args.psi_bins,
                "permutation_repeats": args.permutation_repeats,
                "permutation_metric": (
                    "baseline F1 minus shuffled F1 at frozen threshold"
                ),
            },
            "trend_diagnostics": trend,
            "validation": validation,
            "candidate_failure_feature_count": int(
                candidates["candidate_failure"].sum()
            ),
            "elapsed_seconds": elapsed_seconds,
            "versions": {
                "python": platform.python_version(),
                "duckdb": duckdb.__version__,
                "lightgbm": lgb.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "outputs": {
                "period_metrics": str(
                    args.output_dir / "period_metrics.csv"
                ),
                "feature_importance": str(
                    args.output_dir / "feature_importance.csv"
                ),
                "feature_drift": str(
                    args.output_dir / "feature_drift.csv"
                ),
                "feature_failure_summary": str(
                    args.output_dir / "feature_failure_summary.csv"
                ),
                "split_summary": str(
                    args.output_dir / "split_summary.csv"
                ),
                "event_role_summary": str(
                    args.output_dir / "event_role_summary.csv"
                ),
                "performance_figure": str(performance_path),
                "feature_drift_figure": str(feature_drift_path),
                "report": str(args.output_dir / "report.md"),
                "preprocessing_metadata": str(preprocessing_path),
            },
        }
    )
    manifest_path.write_text(
        json.dumps(json_ready(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"完成：{args.output_dir}；冻结模型：{model_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
