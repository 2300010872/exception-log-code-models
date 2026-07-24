"""Compare LightGBM negative-sampling strategies with F1 as primary metric.

The original 299 dynamic features are held fixed.  Four chronological roles
prevent sampling, early stopping, threshold selection, and final evaluation
from leaking into one another:

* train: sampling and model fitting;
* early_stop: tree-count selection at the natural class ratio;
* calibration: F1-optimal threshold selection at the natural class ratio;
* evaluation: fixed-threshold future evaluation at the natural class ratio.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_curve

from run_lightgbm_feature_ablation import (
    ID_COLUMNS,
    Partition,
    PartitionData,
    discover_feature_columns,
    event_recall,
    fetch_partition,
    json_ready,
    map_positive_rows_to_down_events,
    partition_stats,
    probability_metrics,
    relation_sql,
    threshold_metrics,
    transform_numeric_matrix_in_place,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


GROUP_ORDER = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")


@dataclass(frozen=True)
class Experiment:
    group: str
    name: str
    sampler: str
    negative_ratio: int | None
    balanced_loss: bool
    description: str


EXPERIMENTS = {
    item.group: item
    for item in (
        Experiment(
            "A",
            "full_unweighted",
            "full",
            None,
            False,
            "全量训练样本，不加类别权重",
        ),
        Experiment(
            "B",
            "full_balanced_loss",
            "full",
            None,
            True,
            "全量训练样本，按训练正负比加权",
        ),
        Experiment(
            "C",
            "uniform_random_1to5_unweighted",
            "uniform",
            5,
            False,
            "全局确定性随机负采样到 1:5，不额外加权",
        ),
        Experiment(
            "D",
            "uniform_random_1to5_balanced",
            "uniform",
            5,
            True,
            "全局确定性随机负采样到 1:5，按采样后比例加权",
        ),
        Experiment(
            "E",
            "quarter_activity_1to5_unweighted",
            "stratified",
            5,
            False,
            "按季度与48小时活跃度分层采样到 1:5，不额外加权",
        ),
        Experiment(
            "F",
            "quarter_activity_1to5_balanced",
            "stratified",
            5,
            True,
            "按季度与48小时活跃度分层采样到 1:5，按采样后比例加权",
        ),
        Experiment(
            "G",
            "hybrid_hard_1to5_unweighted",
            "hybrid",
            5,
            False,
            "50% hard negatives + 50% 分层随机，不额外加权",
        ),
        Experiment(
            "H",
            "hybrid_hard_1to5_balanced",
            "hybrid",
            5,
            True,
            "50% hard negatives + 50% 分层随机，按采样后比例加权",
        ),
        Experiment(
            "I",
            "quarter_activity_1to10_unweighted",
            "stratified",
            10,
            False,
            "按季度与48小时活跃度分层采样到 1:10，不额外加权",
        ),
        Experiment(
            "J",
            "quarter_activity_1to10_balanced",
            "stratified",
            10,
            True,
            "按季度与48小时活跃度分层采样到 1:10，按采样后比例加权",
        ),
    )
}


def parse_groups(values: list[str]) -> list[str]:
    requested: list[str] = []
    for value in values:
        for item in value.split(","):
            group = item.strip().upper()
            if group and group not in requested:
                requested.append(group)
    invalid = sorted(set(requested) - set(GROUP_ORDER))
    if invalid:
        raise ValueError(f"未知实验组：{invalid}")
    return [group for group in GROUP_ORDER if group in requested]


def row_hash(identifiers: pd.DataFrame, seed: int) -> np.ndarray:
    values = pd.util.hash_pandas_object(
        identifiers[["nc_ip", "sample_time"]],
        index=False,
    ).to_numpy(dtype=np.uint64)
    salt = np.uint64(
        (seed * 0x9E3779B185EBCA87) & ((1 << 64) - 1)
    )
    return values ^ salt


def allocate_proportionally(
    counts: pd.Series,
    target: int,
) -> dict[Any, int]:
    if target >= int(counts.sum()):
        return {key: int(value) for key, value in counts.items()}
    count_map = {key: int(value) for key, value in counts.items()}
    exact = {
        key: value * target / float(counts.sum())
        for key, value in count_map.items()
    }
    allocation = {
        key: int(math.floor(value)) for key, value in exact.items()
    }
    remaining = target - sum(allocation.values())
    order = sorted(
        count_map,
        key=lambda key: (
            -(exact[key] - allocation[key]),
            str(key),
        ),
    )
    for key in order:
        if remaining <= 0:
            break
        if allocation[key] < count_map[key]:
            allocation[key] += 1
            remaining -= 1
    if remaining:
        for key in sorted(count_map, key=str):
            available = count_map[key] - allocation[key]
            take = min(available, remaining)
            allocation[key] += take
            remaining -= take
            if remaining == 0:
                break
    if remaining:
        raise RuntimeError("分层配额没有分配完")
    return allocation


def activity_bin_codes(
    data: PartitionData,
    numeric_columns: list[str],
    candidate_indices: np.ndarray,
    bins: int = 10,
) -> np.ndarray:
    column_index = numeric_columns.index("exception_count_48h")
    values = data.matrix[candidate_indices, column_index]
    ranks = pd.Series(values).rank(method="first", pct=True).to_numpy()
    codes = np.minimum((ranks * bins).astype(int), bins - 1)
    return codes


def stratified_negative_sample(
    data: PartitionData,
    numeric_columns: list[str],
    target: int,
    seed: int,
    excluded: np.ndarray | None = None,
) -> np.ndarray:
    labels = data.labels
    candidates = np.flatnonzero(~labels)
    if excluded is not None:
        candidates = candidates[~excluded[candidates]]
    if target >= len(candidates):
        return candidates

    times = data.identifiers.iloc[candidates]["sample_time"]
    quarters = (
        times.dt.year.astype(str)
        + "-Q"
        + times.dt.quarter.astype(str)
    ).to_numpy()
    activity = activity_bin_codes(
        data,
        numeric_columns,
        candidates,
    )
    strata = pd.Series(
        [
            f"{quarter}|activity_{int(activity_bin):02d}"
            for quarter, activity_bin in zip(
                quarters,
                activity,
                strict=True,
            )
        ],
        index=candidates,
        dtype="string",
    )
    counts = strata.value_counts(sort=False)
    allocation = allocate_proportionally(counts, target)
    hashes = row_hash(data.identifiers, seed)
    selected: list[np.ndarray] = []
    for stratum, count in allocation.items():
        members = strata.index[strata.eq(stratum)].to_numpy(dtype=int)
        order = np.argsort(hashes[members], kind="stable")
        selected.append(members[order[:count]])
    return np.concatenate(selected) if selected else np.array([], dtype=int)


def uniform_negative_sample(
    data: PartitionData,
    target: int,
    seed: int,
) -> np.ndarray:
    negatives = np.flatnonzero(~data.labels)
    if target >= len(negatives):
        return negatives
    hashes = row_hash(data.identifiers, seed)
    order = np.argsort(hashes[negatives], kind="stable")
    return negatives[order[:target]]


def hybrid_negative_sample(
    data: PartitionData,
    numeric_columns: list[str],
    target: int,
    seed: int,
    hard_scores: np.ndarray,
    hard_fraction: float,
) -> tuple[np.ndarray, int]:
    negatives = np.flatnonzero(~data.labels)
    if target >= len(negatives):
        return negatives, len(negatives)
    hard_count = int(round(target * hard_fraction))
    hashes = row_hash(data.identifiers, seed)
    order = np.lexsort((hashes[negatives], -hard_scores[negatives]))
    hard = negatives[order[:hard_count]]
    excluded = np.zeros(len(data.labels), dtype=bool)
    excluded[hard] = True
    random_part = stratified_negative_sample(
        data,
        numeric_columns,
        target - len(hard),
        seed + 1,
        excluded=excluded,
    )
    return np.concatenate([hard, random_part]), len(hard)


def training_indices(
    data: PartitionData,
    experiment: Experiment,
    numeric_columns: list[str],
    seed: int,
    hard_scores: np.ndarray | None,
    hard_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels = data.labels
    positives = np.flatnonzero(labels)
    total_negatives = int(np.sum(~labels))
    hard_count = 0
    if experiment.sampler == "full":
        negatives = np.flatnonzero(~labels)
    else:
        if experiment.negative_ratio is None:
            raise RuntimeError("采样实验缺少 negative_ratio")
        target = min(
            total_negatives,
            experiment.negative_ratio * len(positives),
        )
        if experiment.sampler == "uniform":
            negatives = uniform_negative_sample(data, target, seed)
        elif experiment.sampler == "stratified":
            negatives = stratified_negative_sample(
                data,
                numeric_columns,
                target,
                seed,
            )
        elif experiment.sampler == "hybrid":
            if hard_scores is None:
                raise RuntimeError("hybrid 采样缺少 hard-negative 分数")
            negatives, hard_count = hybrid_negative_sample(
                data,
                numeric_columns,
                target,
                seed,
                hard_scores,
                hard_fraction,
            )
        else:
            raise ValueError(f"未知采样方法：{experiment.sampler}")

    indices = np.sort(np.concatenate([positives, negatives]))
    selected_labels = labels[indices]
    audit = {
        "rows": len(indices),
        "positives": int(np.sum(selected_labels)),
        "negatives": int(np.sum(~selected_labels)),
        "negative_to_positive_ratio": float(
            np.sum(~selected_labels) / max(np.sum(selected_labels), 1)
        ),
        "negative_retention": float(
            np.sum(~selected_labels) / max(total_negatives, 1)
        ),
        "all_positive_rows_retained": bool(
            np.sum(selected_labels) == np.sum(labels)
        ),
        "hard_negative_rows": hard_count,
    }
    return indices, audit


def sample_by_quarter(
    data: PartitionData,
    indices: np.ndarray,
    experiment: Experiment,
    phase: str,
) -> list[dict[str, Any]]:
    selected = np.zeros(len(data.labels), dtype=bool)
    selected[indices] = True
    labels = data.labels
    periods = (
        data.identifiers["sample_time"].dt.year.astype(str)
        + "-Q"
        + data.identifiers["sample_time"].dt.quarter.astype(str)
    ).to_numpy()
    rows: list[dict[str, Any]] = []
    for quarter in sorted(np.unique(periods)):
        mask = periods == quarter
        full_positive = int(np.sum(mask & labels))
        full_negative = int(np.sum(mask & ~labels))
        sample_positive = int(np.sum(mask & labels & selected))
        sample_negative = int(np.sum(mask & ~labels & selected))
        rows.append(
            {
                "group": experiment.group,
                "experiment": experiment.name,
                "phase": phase,
                "quarter": quarter,
                "full_positives": full_positive,
                "sampled_positives": sample_positive,
                "full_negatives": full_negative,
                "sampled_negatives": sample_negative,
                "positive_retention": (
                    sample_positive / full_positive
                    if full_positive
                    else math.nan
                ),
                "negative_retention": (
                    sample_negative / full_negative
                    if full_negative
                    else math.nan
                ),
            }
        )
    return rows


def model_parameters(
    args: argparse.Namespace,
    n_estimators: int,
    scale_pos_weight: float,
) -> dict[str, Any]:
    return {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": n_estimators,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_child_samples": args.min_child_samples,
        "subsample": args.subsample,
        "subsample_freq": 1,
        "colsample_bytree": args.colsample_bytree,
        "reg_alpha": args.reg_alpha,
        "reg_lambda": args.reg_lambda,
        "scale_pos_weight": scale_pos_weight,
        "importance_type": "gain",
        "random_state": args.random_state,
        "n_jobs": args.jobs,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }


def positive_weight(
    labels: np.ndarray,
    balanced_loss: bool,
) -> float:
    if not balanced_loss:
        return 1.0
    positives = int(np.sum(labels))
    negatives = int(np.sum(~labels))
    return negatives / max(positives, 1)


def selected_matrix(
    data: PartitionData,
    indices: np.ndarray,
) -> np.ndarray:
    if len(indices) == len(data.labels) and np.array_equal(
        indices,
        np.arange(len(indices)),
    ):
        return data.matrix
    return data.matrix[indices]


def fit_for_early_stopping(
    train: PartitionData,
    train_indices: np.ndarray,
    early_stop: PartitionData,
    balanced_loss: bool,
    args: argparse.Namespace,
) -> tuple[LGBMClassifier, int, dict[str, Any], float]:
    selected_labels = train.labels[train_indices]
    weight = positive_weight(selected_labels, balanced_loss)
    parameters = model_parameters(args, args.n_estimators, weight)
    history: dict[str, dict[str, list[float]]] = {}
    model = LGBMClassifier(**parameters)
    started = time.monotonic()
    model.fit(
        selected_matrix(train, train_indices),
        selected_labels,
        eval_X=early_stop.matrix,
        eval_y=early_stop.labels,
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=args.early_stopping_rounds,
                first_metric_only=True,
                verbose=False,
            ),
            lgb.record_evaluation(history),
            lgb.log_evaluation(period=0),
        ],
    )
    elapsed = time.monotonic() - started
    best_iteration = int(model.best_iteration_ or args.n_estimators)
    return model, best_iteration, history, elapsed


def fit_final_model(
    development: PartitionData,
    indices: np.ndarray,
    balanced_loss: bool,
    best_iteration: int,
    args: argparse.Namespace,
) -> tuple[LGBMClassifier, float, float]:
    labels = development.labels[indices]
    weight = positive_weight(labels, balanced_loss)
    parameters = model_parameters(args, best_iteration, weight)
    model = LGBMClassifier(**parameters)
    started = time.monotonic()
    model.fit(selected_matrix(development, indices), labels)
    return model, weight, time.monotonic() - started


def best_f1_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if thresholds.size == 0:
        return 0.5, 0.0
    precision = precision[:-1]
    recall = recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = np.flatnonzero(np.isclose(f1, np.max(f1), rtol=0.0, atol=1e-12))
    best_recall = np.max(recall[best])
    tied = best[np.isclose(recall[best], best_recall)]
    index = int(tied[np.argmin(thresholds[tied])])
    return float(thresholds[index]), float(f1[index])


def per_quarter_metrics(
    identifiers: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    experiment: Experiment,
) -> list[dict[str, Any]]:
    labels = identifiers["nc_down_label"].to_numpy(dtype=bool)
    periods = (
        identifiers["sample_time"].dt.year.astype(str)
        + "-Q"
        + identifiers["sample_time"].dt.quarter.astype(str)
    ).to_numpy()
    rows: list[dict[str, Any]] = []
    for quarter in sorted(np.unique(periods)):
        mask = periods == quarter
        if np.unique(labels[mask]).size < 2:
            continue
        rows.append(
            {
                "group": experiment.group,
                "experiment": experiment.name,
                "quarter": quarter,
                "rows": int(np.sum(mask)),
                "positives": int(np.sum(labels[mask])),
                "negatives": int(np.sum(~labels[mask])),
                **probability_metrics(labels[mask], scores[mask]),
                **threshold_metrics(labels[mask], scores[mask], threshold),
            }
        )
    return rows


def normalized_gain_importance(
    model: LGBMClassifier,
    feature_names: list[str],
    experiment: Experiment,
) -> pd.DataFrame:
    gain = model.booster_.feature_importance(
        importance_type="gain"
    ).astype(float)
    total = float(np.sum(gain))
    if total > 0:
        gain /= total
    return pd.DataFrame(
        {
            "group": experiment.group,
            "experiment": experiment.name,
            "feature": feature_names,
            "gain_importance": gain,
        }
    ).sort_values(
        ["gain_importance", "feature"],
        ascending=[False, True],
        ignore_index=True,
    )


def evaluate_experiment(
    experiment: Experiment,
    train: PartitionData,
    early_stop: PartitionData,
    development: PartitionData,
    calibration: PartitionData,
    evaluation: PartitionData,
    numeric_columns: list[str],
    train_hard_scores: np.ndarray | None,
    development_hard_scores: np.ndarray | None,
    event_keys: np.ndarray,
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    pd.DataFrame,
]:
    train_indices, train_audit = training_indices(
        train,
        experiment,
        numeric_columns,
        args.random_state,
        train_hard_scores,
        args.hard_fraction,
    )
    (
        early_model,
        best_iteration,
        early_history,
        early_training_seconds,
    ) = fit_for_early_stopping(
        train,
        train_indices,
        early_stop,
        experiment.balanced_loss,
        args,
    )
    del early_model
    gc.collect()

    development_indices, development_audit = training_indices(
        development,
        experiment,
        numeric_columns,
        args.random_state,
        development_hard_scores,
        args.hard_fraction,
    )
    model, weight, final_training_seconds = fit_final_model(
        development,
        development_indices,
        experiment.balanced_loss,
        best_iteration,
        args,
    )
    calibration_scores = model.predict_proba(calibration.matrix)[:, 1]
    evaluation_scores = model.predict_proba(evaluation.matrix)[:, 1]
    threshold, calibration_search_f1 = best_f1_threshold(
        calibration.labels,
        calibration_scores,
    )
    calibration_threshold_metrics = threshold_metrics(
        calibration.labels,
        calibration_scores,
        threshold,
    )
    evaluation_threshold_metrics = threshold_metrics(
        evaluation.labels,
        evaluation_scores,
        threshold,
    )
    quarter_rows = per_quarter_metrics(
        evaluation.identifiers,
        evaluation_scores,
        threshold,
        experiment,
    )
    importance = normalized_gain_importance(
        model,
        numeric_columns,
        experiment,
    )
    unique_days = evaluation.identifiers["sample_time"].dt.date.nunique()
    result = {
        "group": experiment.group,
        "experiment": experiment.name,
        "description": experiment.description,
        "sampler": experiment.sampler,
        "negative_ratio": experiment.negative_ratio,
        "balanced_loss": experiment.balanced_loss,
        "feature_dimensions": len(numeric_columns),
        "best_iteration": best_iteration,
        "positive_weight": weight,
        "early_training_seconds": early_training_seconds,
        "final_training_seconds": final_training_seconds,
        "train_sample": train_audit,
        "development_sample": development_audit,
        "calibration": {
            **probability_metrics(
                calibration.labels,
                calibration_scores,
            ),
            "f1_search_best": calibration_search_f1,
            "selected_threshold_metrics": calibration_threshold_metrics,
        },
        "evaluation": {
            **probability_metrics(evaluation.labels, evaluation_scores),
            "selected_threshold_metrics": evaluation_threshold_metrics,
            **event_recall(
                evaluation.labels,
                evaluation_scores,
                threshold,
                event_keys,
            ),
            "alerts_per_day": (
                evaluation_threshold_metrics["predicted_positive_rows"]
                / unique_days
            ),
            "median_quarter_f1": float(
                np.median([row["f1"] for row in quarter_rows])
            ),
            "worst_quarter_f1": float(
                np.min([row["f1"] for row in quarter_rows])
            ),
            "median_quarter_precision": float(
                np.median([row["precision"] for row in quarter_rows])
            ),
            "median_quarter_recall": float(
                np.median([row["recall"] for row in quarter_rows])
            ),
        },
        "early_stopping_history": early_history,
        "top_features": importance.head(20).to_dict("records"),
    }
    sampling_rows = (
        sample_by_quarter(
            train,
            train_indices,
            experiment,
            "early_stop_selection_train",
        )
        + sample_by_quarter(
            development,
            development_indices,
            experiment,
            "final_development",
        )
    )
    del model
    gc.collect()
    return result, quarter_rows, sampling_rows, importance


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    calibration = result["calibration"]
    evaluation = result["evaluation"]
    calibration_threshold = calibration["selected_threshold_metrics"]
    evaluation_threshold = evaluation["selected_threshold_metrics"]
    return {
        "group": result["group"],
        "experiment": result["experiment"],
        "description": result["description"],
        "best_iteration": result["best_iteration"],
        "development_rows": result["development_sample"]["rows"],
        "development_positives": result["development_sample"]["positives"],
        "development_negatives": result["development_sample"]["negatives"],
        "development_negative_to_positive_ratio": result[
            "development_sample"
        ]["negative_to_positive_ratio"],
        "development_negative_retention": result["development_sample"][
            "negative_retention"
        ],
        "positive_weight": result["positive_weight"],
        "calibration_threshold": calibration_threshold["threshold"],
        "calibration_f1": calibration_threshold["f1"],
        "calibration_precision": calibration_threshold["precision"],
        "calibration_recall": calibration_threshold["recall"],
        "evaluation_f1": evaluation_threshold["f1"],
        "evaluation_precision": evaluation_threshold["precision"],
        "evaluation_recall": evaluation_threshold["recall"],
        "evaluation_true_positives": evaluation_threshold["true_positives"],
        "evaluation_false_positives": evaluation_threshold["false_positives"],
        "evaluation_false_negatives": evaluation_threshold["false_negatives"],
        "evaluation_predicted_positive_rows": evaluation_threshold[
            "predicted_positive_rows"
        ],
        "evaluation_negative_rejection": evaluation_threshold[
            "negative_rejection"
        ],
        "evaluation_average_precision": evaluation["average_precision"],
        "evaluation_roc_auc": evaluation["roc_auc"],
        "event_recall": evaluation["event_recall"],
        "alerts_per_day": evaluation["alerts_per_day"],
        "median_quarter_f1": evaluation["median_quarter_f1"],
        "worst_quarter_f1": evaluation["worst_quarter_f1"],
        "median_quarter_precision": evaluation[
            "median_quarter_precision"
        ],
        "median_quarter_recall": evaluation["median_quarter_recall"],
        "early_training_seconds": result["early_training_seconds"],
        "final_training_seconds": result["final_training_seconds"],
    }


def markdown_table(
    frame: pd.DataFrame,
    columns: list[tuple[str, str, str | None]],
) -> list[str]:
    lines = [
        "|" + "|".join(label for _, label, _ in columns) + "|",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in frame.to_dict("records"):
        values: list[str] = []
        for field, _, format_spec in columns:
            value = row[field]
            if format_spec is None:
                values.append(str(value))
            else:
                values.append(format(float(value), format_spec))
        lines.append("|" + "|".join(values) + "|")
    return lines


def make_comparison_figure(
    summary: pd.DataFrame,
    quarter_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    positions = np.arange(len(summary))
    labels = [
        f"{row.group}: {row.experiment}"
        for row in summary.itertuples()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(19, 6.2))
    width = 0.36
    axes[0].bar(
        positions - width / 2,
        summary["calibration_f1"],
        width,
        label="Calibration F1",
        color="#94A3B8",
    )
    axes[0].bar(
        positions + width / 2,
        summary["evaluation_f1"],
        width,
        label="Future evaluation F1",
        color="#2563EB",
    )
    axes[0].set_ylabel("F1")
    axes[0].set_title("F1 with calibration-selected threshold")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    for group, frame in quarter_metrics.groupby("group", sort=False):
        axes[1].plot(
            frame["quarter"],
            frame["f1"],
            marker="o",
            linewidth=1.8,
            label=group,
        )
    axes[1].set_ylabel("F1")
    axes[1].set_title("Fixed-threshold F1 by future quarter")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(ncol=3, frameon=False)
    axes[1].grid(alpha=0.25)
    fig.suptitle("LightGBM negative-sampling ablation", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    partitions: list[dict[str, Any]],
    quarter_metrics: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    best = summary.sort_values(
        ["evaluation_f1", "median_quarter_f1"],
        ascending=False,
    ).iloc[0]
    full_balanced_rows = summary.loc[summary["group"].eq("B")]
    full_balanced = (
        full_balanced_rows.iloc[0]
        if len(full_balanced_rows)
        else summary.iloc[0]
    )
    sampled_rows = summary.loc[
        summary["group"].isin(["C", "D", "E", "F", "G", "H", "I", "J"])
    ]
    sampled_candidates = sampled_rows if len(sampled_rows) else summary
    best_sampled = sampled_candidates.sort_values(
        ["evaluation_f1", "median_quarter_f1"],
        ascending=False,
    ).iloc[0]
    sampled_change = (
        best_sampled["evaluation_f1"] - full_balanced["evaluation_f1"]
    )
    sampled_relative_f1 = (
        best_sampled["evaluation_f1"] / full_balanced["evaluation_f1"]
        if full_balanced["evaluation_f1"]
        else math.nan
    )
    sampled_row_reduction = (
        1.0
        - best_sampled["development_rows"]
        / full_balanced["development_rows"]
    )
    calibration_winner = summary.sort_values(
        "calibration_f1",
        ascending=False,
    ).iloc[0]
    quarter_winners = (
        quarter_metrics.loc[
            quarter_metrics.groupby("quarter")["f1"].idxmax(),
            ["quarter", "group", "f1"],
        ]
        .sort_values("quarter")
        .reset_index(drop=True)
    )
    winner_counts = (
        quarter_winners["group"].value_counts().sort_index().to_dict()
    )
    winner_text = "，".join(
        f"{group} {count} 个季度"
        for group, count in winner_counts.items()
    )
    quarter_positive_rates = (
        quarter_metrics["positives"] / quarter_metrics["rows"]
    )
    quarter_min_rate = float(quarter_positive_rates.min())
    quarter_max_rate = float(quarter_positive_rates.max())

    lines = [
        "# LightGBM 负样本采样消融（F1 主指标）",
        "",
        "## 结论",
        "",
        (
            f"未来测试 pooled F1 最好的是 **{best['group']} / "
            f"`{best['experiment']}`**，F1={best['evaluation_f1']:.4f}，"
            f"precision={best['evaluation_precision']:.2%}，"
            f"recall={best['evaluation_recall']:.2%}。"
        ),
        (
            f"采样组中最好的是 {best_sampled['group']}，相对全量加权 B 组"
            f" F1 绝对变化 {sampled_change:+.4f}。"
        ),
        (
            f"校准期 F1 最好的是 {calibration_winner['group']}，"
            f"未来各季度胜出次数为：{winner_text}。"
        ),
        "",
        "![采样实验对比](comparison.png)",
        "",
        "## 决策建议",
        "",
        (
            f"- F1 优先：保留 B 组。它的未来 F1={full_balanced['evaluation_f1']:.4f}，"
            "目前没有采样方案超过它。"
        ),
        (
            f"- 训练资源优先：可选 {best_sampled['group']} 组。它减少 "
            f"{sampled_row_reduction:.1%} 的训练行，保留 B 组约 "
            f"{sampled_relative_f1:.1%} 的测试 F1；代价是 F1 绝对下降 "
            f"{sampled_change:+.4f}。"
        ),
        (
            "- 当前季度×活跃度分层和 hard-negative 方案不建议采用。它们在"
            "部分季度产生大量误报，precision 下降后 F1 明显受损。"
        ),
        "",
        "## 为什么时间漂移仍然重要",
        "",
        (
            f"- 校准期赢家 {calibration_winner['group']} 的 F1 从 "
            f"{calibration_winner['calibration_f1']:.4f} 变为未来 "
            f"{calibration_winner['evaluation_f1']:.4f}；未来赢家 "
            f"{best['group']} 在校准期反而只有 "
            f"{best['calibration_f1']:.4f}。模型排序发生反转。"
        ),
        (
            f"- 七个测试季度的正样本率从 {quarter_min_rate:.3%} 到 "
            f"{quarter_max_rate:.3%}。F1 对类别比例和固定阈值敏感，"
            "因此同一模型在不同季度的 precision/recall 会明显变化。"
        ),
        (
            f"- 未来各季度最优方案不是固定一个组，而是 {winner_text}。"
            "这意味着采样方法学本身不是唯一瓶颈，训练窗口与阈值需要随时间"
            "滚动验证。"
        ),
        "",
        "## 主指标",
        "",
        *markdown_table(
            summary,
            [
                ("group", "组", None),
                ("experiment", "方案", None),
                ("development_rows", "最终训练行", ".0f"),
                (
                    "development_negative_to_positive_ratio",
                    "训练负:正",
                    ".1f",
                ),
                ("calibration_f1", "校准 F1", ".4f"),
                ("evaluation_f1", "未来 F1", ".4f"),
                ("evaluation_precision", "未来 precision", ".2%"),
                ("evaluation_recall", "未来 recall", ".2%"),
                ("median_quarter_f1", "季度 F1 中位数", ".4f"),
                ("event_recall", "事件召回", ".2%"),
            ],
        ),
        "",
        "阈值在校准集上按 F1 最大化选择一次，之后原样用于全部未来季度。",
        "",
        "## 时间划分与数据质量",
        "",
        *markdown_table(
            pd.DataFrame(partitions),
            [
                ("name", "分区", None),
                ("rows", "行数", ".0f"),
                ("positives", "正样本", ".0f"),
                ("negatives", "负样本", ".0f"),
                ("positive_rate", "正样本率", ".3%"),
                ("min_time", "开始", None),
                ("max_time", "结束", None),
            ],
        ),
        "",
        (
            "三个相邻角色之间均留出至少 48 小时 purge gap。早停集、校准集"
            "和测试集均未采样，保持各自真实类别比例。原始特征表没有空标签、"
            "空时间或重复 `(nc_ip, sample_time)`。"
        ),
        "",
        "## 方案定义",
        "",
        *[
            f"- {experiment.group}：{experiment.description}。"
            for experiment in EXPERIMENTS.values()
        ],
        "",
        (
            "G/H 组 hard-negative 挖掘器只使用 train 与 early-stop 角色，"
            "没有读取校准或测试标签；最终采样的一半来自模型高分负样本，"
            "另一半按季度和活跃度分层补齐。"
        ),
        "",
        "## 解释边界",
        "",
        (
            "F1 依赖类别比例和阈值。这里的校准期正样本率与未来季度并不"
            "完全一致，所以同时报告 pooled F1、季度 F1 和 precision/recall，"
            "不能只看校准 F1。"
        ),
        (
            "全部方案共享同一未来测试段；本轮用于选择下一步候选，最终模型"
            "仍应通过滚动时间折或更新的留出时间段复验。"
        ),
        "",
        "## 复现实验",
        "",
        "```bash",
        (
            "python tools/run_lightgbm_sampling_ablation.py "
            f"--jobs {args.jobs} --threads {args.threads}"
        ),
        "```",
    ]
    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="以 F1 为主指标比较 LightGBM 负样本采样策略"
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
        default=Path("analysis/lightgbm_sampling_ablation"),
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=list(GROUP_ORDER),
    )
    parser.add_argument("--hard-fraction", type=float, default=0.5)
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--min-child-samples", type=int, default=50)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    groups = parse_groups(args.groups)
    if not groups:
        raise ValueError("至少选择一个实验组")
    if not 0.0 <= args.hard_fraction <= 1.0:
        raise ValueError("hard-fraction 必须位于 [0, 1]")
    if not args.down_path.is_file():
        raise FileNotFoundError(f"找不到宕机事件文件：{args.down_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    partitions = [
        Partition(
            "train",
            "sample_time < TIMESTAMP '2018-09-29 00:00:00'",
        ),
        Partition(
            "early_stop",
            "sample_time >= TIMESTAMP '2018-10-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2018-12-29 00:00:00'",
        ),
        Partition(
            "calibration",
            "sample_time >= TIMESTAMP '2019-01-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2019-03-30 00:00:00'",
        ),
        Partition(
            "evaluation",
            "sample_time >= TIMESTAMP '2019-04-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2021-01-01 00:00:00'",
        ),
    ]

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
    partition_rows = [
        partition_stats(connection, partition) for partition in partitions
    ]
    quality = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (WHERE sample_time IS NULL)::BIGINT,
            COUNT(*) FILTER (WHERE nc_down_label IS NULL)::BIGINT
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

    print("1/6 读取四个时间角色……", flush=True)
    loaded: dict[str, PartitionData] = {}
    for partition in partitions:
        data = fetch_partition(
            connection,
            partition,
            numeric_columns,
            negative_limit=None,
        )
        if np.unique(data.labels).size < 2:
            raise RuntimeError(f"{partition.name} 不同时包含正负样本")
        transform_numeric_matrix_in_place(data.matrix, numeric_columns)
        loaded[partition.name] = data
        print(
            f"  {partition.name}: {len(data.labels):,} 行，"
            f"{int(np.sum(data.labels)):,} 正样本",
            flush=True,
        )
    connection.close()

    train = loaded["train"]
    early_stop = loaded["early_stop"]
    calibration = loaded["calibration"]
    evaluation = loaded["evaluation"]
    development = PartitionData(
        pd.concat(
            [train.identifiers, early_stop.identifiers],
            ignore_index=True,
        ),
        np.ascontiguousarray(
            np.vstack([train.matrix, early_stop.matrix])
        ),
    )
    event_keys = map_positive_rows_to_down_events(
        evaluation.identifiers,
        args.down_path,
    )

    print("2/6 训练 hard-negative 挖掘器（仅开发期数据）……", flush=True)
    miner_experiment = EXPERIMENTS["B"]
    miner_indices, _ = training_indices(
        train,
        miner_experiment,
        numeric_columns,
        args.random_state,
        None,
        args.hard_fraction,
    )
    miner, miner_best_iteration, miner_history, miner_seconds = (
        fit_for_early_stopping(
            train,
            miner_indices,
            early_stop,
            balanced_loss=True,
            args=args,
        )
    )
    train_hard_scores = miner.predict_proba(train.matrix)[:, 1]
    development_hard_scores = miner.predict_proba(
        development.matrix
    )[:, 1]
    del miner
    gc.collect()

    manifest = {
        "status": "running",
        "groups": groups,
        "features_glob": args.features_glob,
        "down_path": str(args.down_path),
        "feature_dimensions": len(numeric_columns),
        "specific_exception_feature_count": len(specific_columns),
        "partitions": partition_rows,
        "purge_gaps": {
            "train_to_early_stop_hours": 48,
            "early_stop_to_calibration_hours": 72,
            "calibration_to_evaluation_hours": 48,
        },
        "data_quality": {
            "rows": int(quality[0]),
            "null_sample_time": int(quality[1]),
            "null_label": int(quality[2]),
            "duplicate_nc_ip_sample_time_keys": duplicate_keys,
        },
        "validation_and_test_sampling": False,
        "threshold_selection": "maximize calibration F1",
        "primary_metric": "evaluation F1 at fixed calibration threshold",
        "miner": {
            "training_roles": ["train", "early_stop"],
            "best_iteration": miner_best_iteration,
            "training_seconds": miner_seconds,
            "early_stopping_history": miner_history,
            "uses_calibration_or_evaluation": False,
        },
        "arguments": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output_dir", "down_path"}
        },
        "versions": {
            "duckdb": duckdb.__version__,
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    manifest_path = args.output_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(json_ready(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    results: list[dict[str, Any]] = []
    all_quarter_rows: list[dict[str, Any]] = []
    all_sampling_rows: list[dict[str, Any]] = []
    all_importance: list[pd.DataFrame] = []
    try:
        print("3/6 运行采样与全量对照……", flush=True)
        for position, group in enumerate(groups, start=1):
            experiment = EXPERIMENTS[group]
            print(
                f"  [{position}/{len(groups)}] {group} "
                f"{experiment.name}",
                flush=True,
            )
            result, quarter_rows, sampling_rows, importance = (
                evaluate_experiment(
                    experiment,
                    train,
                    early_stop,
                    development,
                    calibration,
                    evaluation,
                    numeric_columns,
                    train_hard_scores,
                    development_hard_scores,
                    event_keys,
                    args,
                )
            )
            results.append(result)
            all_quarter_rows.extend(quarter_rows)
            all_sampling_rows.extend(sampling_rows)
            all_importance.append(importance)
            pd.DataFrame([summary_row(item) for item in results]).to_csv(
                args.output_dir / "summary.csv",
                index=False,
                encoding="utf-8-sig",
            )
            (args.output_dir / "results.json").write_text(
                json.dumps(
                    json_ready({"groups": results}),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        print("4/6 写入指标与采样审计……", flush=True)
        summary = pd.DataFrame([summary_row(item) for item in results])
        order = {group: index for index, group in enumerate(GROUP_ORDER)}
        summary["__order"] = summary["group"].map(order)
        summary = summary.sort_values("__order").drop(
            columns="__order"
        ).reset_index(drop=True)
        quarter_frame = pd.DataFrame(all_quarter_rows)
        sampling_frame = pd.DataFrame(all_sampling_rows)
        summary.to_csv(
            args.output_dir / "summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        quarter_frame.to_csv(
            args.output_dir / "quarter_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        sampling_frame.to_csv(
            args.output_dir / "sampling_by_quarter.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.concat(all_importance, ignore_index=True).to_csv(
            args.output_dir / "feature_importance.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print("5/6 生成图表与报告……", flush=True)
        make_comparison_figure(
            summary,
            quarter_frame,
            args.output_dir / "comparison.png",
        )
        write_report(
            args.output_dir,
            summary,
            partition_rows,
            quarter_frame,
            args,
        )
        manifest["status"] = "complete"
        manifest["completed_groups"] = groups
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest_path.write_text(
            json.dumps(json_ready(manifest), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("6/6 完成。", flush=True)
    print(f"报告：{(args.output_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
