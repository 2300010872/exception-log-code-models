"""使用嵌套季度滚动验证调优 LightGBM，并独立校准分类阈值。"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_curve

from train_decision_tree import (
    classification_metrics,
    load_dataset,
    load_metadata,
    probability_metrics,
    write_feature_importance,
)
from train_lightgbm import normalized_gain_importance
from tune_lightgbm_rolling import CANDIDATES, Candidate, scale_pos_weight


@dataclass(frozen=True)
class TimeSlice:
    period: str
    train_end: int
    validation_start: int
    validation_end: int
    purge_rows: int
    train_rows: int
    train_positives: int
    validation_rows: int
    validation_positives: int
    validation_start_time: str
    validation_end_time: str


@dataclass(frozen=True)
class NestedTimePlan:
    inner_slices: tuple[TimeSlice, ...]
    calibration_slice: TimeSlice


def quarter_codes(sample_times: np.ndarray) -> np.ndarray:
    """把时间转换为连续季度编号。"""
    months = sample_times.astype("datetime64[M]").astype(np.int64)
    return months // 3


def quarter_label(code: int) -> str:
    quarter_start_month = code * 3
    year = 1970 + quarter_start_month // 12
    quarter = quarter_start_month % 12 // 3 + 1
    return f"{year}-Q{quarter}"


def make_time_slice(
    code: int,
    codes: np.ndarray,
    sample_times: np.ndarray,
    labels: np.ndarray,
    purge_hours: int,
) -> TimeSlice | None:
    validation_start = int(np.searchsorted(codes, code, side="left"))
    validation_end = int(np.searchsorted(codes, code, side="right"))
    if validation_start == validation_end:
        return None

    cutoff = sample_times[validation_start] - np.timedelta64(
        purge_hours, "h"
    )
    train_end = int(np.searchsorted(sample_times, cutoff, side="left"))
    if train_end == 0:
        return None
    if np.unique(labels[:train_end]).size != 2:
        return None
    if np.unique(labels[validation_start:validation_end]).size != 2:
        return None

    return TimeSlice(
        period=quarter_label(code),
        train_end=train_end,
        validation_start=validation_start,
        validation_end=validation_end,
        purge_rows=validation_start - train_end,
        train_rows=train_end,
        train_positives=int(labels[:train_end].sum()),
        validation_rows=validation_end - validation_start,
        validation_positives=int(
            labels[validation_start:validation_end].sum()
        ),
        validation_start_time=str(sample_times[validation_start]),
        validation_end_time=str(sample_times[validation_end - 1]),
    )


def build_nested_time_plan(
    sample_times: np.ndarray,
    labels: np.ndarray,
    inner_folds: int,
    purge_hours: int,
) -> NestedTimePlan:
    """构造多个内部季度折，并保留最近季度作为阈值校准集。"""
    times = np.asarray(sample_times).astype("datetime64[us]", copy=False)
    if times.size != labels.size:
        raise ValueError("样本时间和标签行数不一致")
    if np.any(times[1:] < times[:-1]):
        raise ValueError("嵌套时间验证要求训练样本按时间升序排列")

    codes = quarter_codes(times)
    available_codes = np.unique(codes)
    if available_codes.size < inner_folds + 2:
        raise ValueError(
            "可用季度不足：至少需要内部折数 + 校准季度 + 一个历史训练季度"
        )

    calibration_code = int(available_codes[-1])
    calibration_slice = make_time_slice(
        calibration_code,
        codes,
        times,
        labels,
        purge_hours,
    )
    if calibration_slice is None:
        raise RuntimeError(
            f"最近季度 {quarter_label(calibration_code)} 无法作为校准集"
        )

    selected: list[TimeSlice] = []
    for code in reversed(available_codes[:-1]):
        time_slice = make_time_slice(
            int(code), codes, times, labels, purge_hours
        )
        if time_slice is not None:
            selected.append(time_slice)
        if len(selected) == inner_folds:
            break
    if len(selected) != inner_folds:
        raise RuntimeError(
            f"仅找到 {len(selected)} 个有效内部季度折，要求 {inner_folds} 个"
        )
    selected.reverse()
    return NestedTimePlan(tuple(selected), calibration_slice)


def model_parameters(
    candidate: Candidate,
    labels: np.ndarray,
    n_estimators: int,
    learning_rate: float,
    random_state: int,
    jobs: int,
) -> dict[str, Any]:
    return {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": candidate.num_leaves,
        "max_depth": candidate.max_depth,
        "min_child_samples": candidate.min_child_samples,
        "subsample": candidate.subsample,
        "subsample_freq": 1,
        "colsample_bytree": candidate.colsample_bytree,
        "reg_alpha": candidate.reg_alpha,
        "reg_lambda": candidate.reg_lambda,
        "scale_pos_weight": scale_pos_weight(
            labels, candidate.positive_weight_factor
        ),
        "importance_type": "gain",
        "random_state": random_state,
        "n_jobs": jobs,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }


def best_f1_threshold_with_tiebreak(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """按 F1、召回率、精确率的顺序选择校准阈值。"""
    precision, recall, thresholds = precision_recall_curve(
        labels, probabilities
    )
    if thresholds.size == 0:
        metrics = classification_metrics(labels, probabilities, 0.5)
        return 0.5, metrics

    denominator = precision[:-1] + recall[:-1]
    f1_scores = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = max(
        range(thresholds.size),
        key=lambda index: (
            float(f1_scores[index]),
            float(recall[index]),
            float(precision[index]),
            float(thresholds[index]),
        ),
    )
    threshold = float(thresholds[best_index])
    return threshold, classification_metrics(
        labels, probabilities, threshold
    )


def evaluate_candidates(
    train_matrix: np.ndarray,
    train_labels: np.ndarray,
    time_plan: NestedTimePlan,
    tree_counts: tuple[int, ...],
    learning_rate: float,
    random_state: int,
    jobs: int,
) -> tuple[Candidate, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """在内部季度折上按 Macro-F1 选择参数与树数。"""
    max_trees = max(tree_counts)
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for candidate in CANDIDATES:
        started = time.perf_counter()
        candidate_rows: list[dict[str, Any]] = []
        for inner_fold, time_slice in enumerate(
            time_plan.inner_slices, start=1
        ):
            inner_labels = train_labels[: time_slice.train_end]
            parameters = model_parameters(
                candidate,
                inner_labels,
                max_trees,
                learning_rate,
                random_state,
                jobs,
            )
            model = LGBMClassifier(**parameters)
            model.fit(
                train_matrix[: time_slice.train_end], inner_labels
            )
            validation_matrix = train_matrix[
                time_slice.validation_start : time_slice.validation_end
            ]
            validation_labels = train_labels[
                time_slice.validation_start : time_slice.validation_end
            ]
            for tree_count in tree_counts:
                probabilities = model.predict_proba(
                    validation_matrix,
                    num_iteration=tree_count,
                )[:, 1]
                threshold_metrics = classification_metrics(
                    validation_labels, probabilities, 0.5
                )
                ranking_metrics = probability_metrics(
                    validation_labels, probabilities
                )
                row = {
                    "candidate": candidate.name,
                    "tree_count": tree_count,
                    "inner_fold": inner_fold,
                    "validation_period": time_slice.period,
                    "train_rows": time_slice.train_rows,
                    "train_positives": time_slice.train_positives,
                    "purge_rows": time_slice.purge_rows,
                    "validation_rows": time_slice.validation_rows,
                    "validation_positives": (
                        time_slice.validation_positives
                    ),
                    "scale_pos_weight": parameters["scale_pos_weight"],
                    "f1_at_0_5": threshold_metrics["f1"],
                    "recall_at_0_5": threshold_metrics["recall"],
                    "precision_at_0_5": threshold_metrics["precision"],
                    "predicted_positives_at_0_5": threshold_metrics[
                        "predicted_positives"
                    ],
                    "average_precision": ranking_metrics[
                        "average_precision"
                    ],
                    "roc_auc": ranking_metrics["roc_auc"],
                }
                candidate_rows.append(row)
                detail_rows.append(row)
            del model
            gc.collect()

        for tree_count in tree_counts:
            rows = [
                row
                for row in candidate_rows
                if int(row["tree_count"]) == tree_count
            ]
            f1_values = [float(row["f1_at_0_5"]) for row in rows]
            summary_rows.append(
                {
                    **asdict(candidate),
                    "tree_count": tree_count,
                    "inner_folds": len(rows),
                    "macro_f1": fmean(f1_values),
                    "f1_std": pstdev(f1_values),
                    "macro_recall": fmean(
                        float(row["recall_at_0_5"]) for row in rows
                    ),
                    "macro_precision": fmean(
                        float(row["precision_at_0_5"]) for row in rows
                    ),
                    "macro_average_precision": fmean(
                        float(row["average_precision"]) for row in rows
                    ),
                    "macro_roc_auc": fmean(
                        float(row["roc_auc"]) for row in rows
                    ),
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )

        best_for_candidate = max(
            (
                row
                for row in summary_rows
                if row["name"] == candidate.name
            ),
            key=lambda row: float(row["macro_f1"]),
        )
        print(
            f"  {candidate.name}: 最佳树数 "
            f"{best_for_candidate['tree_count']}，"
            f"内部 Macro-F1={best_for_candidate['macro_f1']:.4f}"
        )

    summary_rows.sort(
        key=lambda row: (
            -float(row["macro_f1"]),
            -float(row["macro_recall"]),
            -float(row["macro_precision"]),
            int(row["tree_count"]),
            int(row["max_depth"]),
            int(row["num_leaves"]),
            -int(row["min_child_samples"]),
            str(row["name"]),
        )
    )
    selected = summary_rows[0]
    selected_candidate = next(
        candidate
        for candidate in CANDIDATES
        if candidate.name == selected["name"]
    )
    return (
        selected_candidate,
        int(selected["tree_count"]),
        summary_rows,
        detail_rows,
    )


def write_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    output_path: Path,
    identifiers: dict[str, np.ndarray],
    labels: np.ndarray,
    probabilities: np.ndarray,
    calibrated_threshold: float,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sample_id",
                "nc_ip",
                "sample_time",
                "nc_down_label",
                "positive_probability",
                "prediction_at_0_5",
                "prediction_at_calibrated_threshold",
            ]
        )
        for index, probability in enumerate(probabilities):
            writer.writerow(
                [
                    int(identifiers["sample_id"][index]),
                    str(identifiers["nc_ip"][index]),
                    str(identifiers["sample_time"][index]),
                    int(labels[index]),
                    f"{float(probability):.12g}",
                    int(probability >= 0.5),
                    int(probability >= calibrated_threshold),
                ]
            )


def validation_period(sample_times: np.ndarray) -> str:
    codes = quarter_codes(
        np.asarray(sample_times).astype("datetime64[us]", copy=False)
    )
    unique_codes = np.unique(codes)
    if unique_codes.size != 1:
        raise ValueError("外部验证集不是单一季度")
    return quarter_label(int(unique_codes[0]))


def tune_fold(
    fold_number: int,
    baseline_result_dir: Path,
    output_dir: Path,
    inner_folds: int,
    tree_counts: tuple[int, ...],
    learning_rate: float,
    purge_hours: int,
    random_state: int,
    jobs: int,
) -> dict[str, Any]:
    baseline_fold_dir = baseline_result_dir / f"fold_{fold_number:02d}"
    model_ready_dir = baseline_fold_dir / "model_ready"
    train_path = model_ready_dir / "train_features.parquet"
    validation_path = model_ready_dir / "validation_features.parquet"
    metadata_path = model_ready_dir / "preprocessing_metadata.json"
    baseline_metrics_path = baseline_fold_dir / "lightgbm" / "metrics.json"
    for path in (
        train_path,
        validation_path,
        metadata_path,
        baseline_metrics_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"找不到调优输入：{path}")

    metadata = load_metadata(metadata_path)
    feature_columns = list(metadata["model_feature_columns"])
    connection = duckdb.connect()
    try:
        train_matrix, train_labels, train_identifiers = load_dataset(
            connection, train_path, feature_columns
        )
        validation_matrix, validation_labels, validation_identifiers = (
            load_dataset(connection, validation_path, feature_columns)
        )
    finally:
        connection.close()

    time_plan = build_nested_time_plan(
        train_identifiers["sample_time"],
        train_labels,
        inner_folds,
        purge_hours,
    )
    calibration = time_plan.calibration_slice

    # 只根据最终拟合区删除恒定列，校准集和外部验证集不参与判断。
    keep_mask = (
        np.ptp(train_matrix[: calibration.train_end], axis=0) > 0
    )
    kept_columns = [
        column
        for column, keep in zip(feature_columns, keep_mask)
        if keep
    ]
    dropped_columns = [
        column
        for column, keep in zip(feature_columns, keep_mask)
        if not keep
    ]
    if not kept_columns:
        raise RuntimeError("删除零方差列后没有可用于训练的特征")
    train_matrix = train_matrix[:, keep_mask]
    validation_matrix = validation_matrix[:, keep_mask]

    print(f"Fold {fold_number:02d} 内部季度：")
    for time_slice in time_plan.inner_slices:
        print(
            f"  {time_slice.period}: 训练 {time_slice.train_rows:,} 行/"
            f"{time_slice.train_positives:,} 正，"
            f"purge {time_slice.purge_rows:,} 行，验证 "
            f"{time_slice.validation_rows:,} 行/"
            f"{time_slice.validation_positives:,} 正"
        )
    print(
        f"  校准 {calibration.period}: 模型训练 "
        f"{calibration.train_rows:,} 行/{calibration.train_positives:,} 正，"
        f"purge {calibration.purge_rows:,} 行，校准 "
        f"{calibration.validation_rows:,} 行/"
        f"{calibration.validation_positives:,} 正"
    )

    (
        selected_candidate,
        selected_tree_count,
        candidate_summaries,
        inner_detail_rows,
    ) = evaluate_candidates(
        train_matrix,
        train_labels,
        time_plan,
        tree_counts,
        learning_rate,
        random_state,
        jobs,
    )

    final_train_labels = train_labels[: calibration.train_end]
    final_parameters = model_parameters(
        selected_candidate,
        final_train_labels,
        selected_tree_count,
        learning_rate,
        random_state,
        jobs,
    )
    final_model = LGBMClassifier(**final_parameters)
    final_model.fit(
        train_matrix[: calibration.train_end], final_train_labels
    )

    calibration_matrix = train_matrix[
        calibration.validation_start : calibration.validation_end
    ]
    calibration_labels = train_labels[
        calibration.validation_start : calibration.validation_end
    ]
    calibration_probabilities = final_model.predict_proba(
        calibration_matrix
    )[:, 1]
    calibrated_threshold, calibration_selected_metrics = (
        best_f1_threshold_with_tiebreak(
            calibration_labels, calibration_probabilities
        )
    )
    calibration_fixed_metrics = classification_metrics(
        calibration_labels, calibration_probabilities, 0.5
    )
    calibration_probability_metrics = probability_metrics(
        calibration_labels, calibration_probabilities
    )

    validation_probabilities = final_model.predict_proba(
        validation_matrix
    )[:, 1]
    fixed_metrics = classification_metrics(
        validation_labels, validation_probabilities, 0.5
    )
    calibrated_metrics = classification_metrics(
        validation_labels,
        validation_probabilities,
        calibrated_threshold,
    )
    outer_probability_metrics = probability_metrics(
        validation_labels, validation_probabilities
    )
    baseline_metrics = json.loads(
        baseline_metrics_path.read_text(encoding="utf-8")
    )

    output_fold_dir = output_dir / f"fold_{fold_number:02d}"
    output_fold_dir.mkdir(parents=True, exist_ok=True)
    write_rows(
        output_fold_dir / "candidate_summary.csv", candidate_summaries
    )
    write_rows(
        output_fold_dir / "inner_fold_metrics.csv", inner_detail_rows
    )
    write_predictions(
        output_fold_dir / "validation_predictions.csv",
        validation_identifiers,
        validation_labels,
        validation_probabilities,
        calibrated_threshold,
    )
    feature_importance = write_feature_importance(
        output_fold_dir / "feature_importance.csv",
        kept_columns,
        normalized_gain_importance(final_model),
    )

    outer_period = validation_period(
        validation_identifiers["sample_time"]
    )
    baseline_f1 = float(
        baseline_metrics["threshold_0_5"]["f1"]
    )
    metrics = {
        "model": "LGBMClassifier",
        "fold": fold_number,
        "validation_period": outer_period,
        "versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "selection": {
            "primary_metric": "f1",
            "parameter_selection_metric": "inner_macro_f1_at_0_5",
            "tie_break_order": ["recall", "precision", "complexity"],
            "inner_folds": inner_folds,
            "inner_slices": [
                asdict(time_slice)
                for time_slice in time_plan.inner_slices
            ],
            "purge_hours": purge_hours,
            "tree_counts": list(tree_counts),
            "selected_candidate": selected_candidate.name,
            "selected_tree_count": selected_tree_count,
            "selected_inner_macro_f1": candidate_summaries[0][
                "macro_f1"
            ],
            "uses_outer_validation_labels": False,
        },
        "calibration": {
            **asdict(calibration),
            "threshold": calibrated_threshold,
            "probability_metrics": calibration_probability_metrics,
            "threshold_0_5": calibration_fixed_metrics,
            "selected_threshold_metrics": calibration_selected_metrics,
            "model_retrained_after_threshold_selection": False,
        },
        "selected_parameters": final_parameters,
        "train": {
            "available_rows": int(train_labels.size),
            "model_fit_rows": calibration.train_end,
            "model_fit_positives": int(final_train_labels.sum()),
            "calibration_rows_excluded_from_fit": (
                calibration.validation_rows
            ),
        },
        "validation": {
            "rows": int(validation_labels.size),
            "positives": int(validation_labels.sum()),
            "negatives": int(
                validation_labels.size - validation_labels.sum()
            ),
        },
        "features": {
            "input_count": len(feature_columns),
            "used_count": len(kept_columns),
            "zero_variance_dropped": dropped_columns,
        },
        "probability_metrics": outer_probability_metrics,
        "threshold_0_5": fixed_metrics,
        "calibrated_threshold": calibrated_metrics,
        "baseline": {
            "f1_at_0_5": baseline_f1,
            "average_precision": baseline_metrics[
                "probability_metrics"
            ]["average_precision"],
            "roc_auc": baseline_metrics["probability_metrics"][
                "roc_auc"
            ],
        },
        "candidate_summaries": candidate_summaries,
        "top_features": feature_importance[:20],
    }
    (output_fold_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": kept_columns,
            "zero_variance_dropped": dropped_columns,
            "selected_candidate": asdict(selected_candidate),
            "selected_tree_count": selected_tree_count,
            "calibrated_threshold": calibrated_threshold,
            "calibration_period": calibration.period,
            "preprocessing_metadata": str(metadata_path.resolve()),
        },
        output_fold_dir / "lightgbm_nested_f1.joblib",
    )

    row = {
        "fold": fold_number,
        "validation_period": outer_period,
        "selected_candidate": selected_candidate.name,
        "selected_tree_count": selected_tree_count,
        "inner_macro_f1": candidate_summaries[0]["macro_f1"],
        "calibration_period": calibration.period,
        "calibrated_threshold": calibrated_threshold,
        "calibration_f1": calibration_selected_metrics["f1"],
        "validation_rows": int(validation_labels.size),
        "validation_positives": int(validation_labels.sum()),
        "baseline_f1_at_0_5": baseline_f1,
        "tuned_f1_at_0_5": fixed_metrics["f1"],
        "tuned_f1_at_calibrated_threshold": calibrated_metrics["f1"],
        "tuned_precision_at_calibrated_threshold": calibrated_metrics[
            "precision"
        ],
        "tuned_recall_at_calibrated_threshold": calibrated_metrics[
            "recall"
        ],
        "tuned_average_precision": outer_probability_metrics[
            "average_precision"
        ],
        "tuned_roc_auc": outer_probability_metrics["roc_auc"],
        "metrics_path": str((output_fold_dir / "metrics.json").resolve()),
    }
    print(
        f"Fold {fold_number:02d} 完成：{selected_candidate.name}，"
        f"树数={selected_tree_count}，阈值={calibrated_threshold:.6f}，"
        f"外部 F1 {baseline_f1:.4f} -> "
        f"{calibrated_metrics['f1']:.4f}"
    )
    del final_model, train_matrix, validation_matrix
    gc.collect()
    return row


def available_folds(baseline_result_dir: Path) -> list[int]:
    return sorted(
        int(path.name.split("_")[1])
        for path in baseline_result_dir.glob("fold_[0-9][0-9]")
        if path.is_dir()
    )


def write_summary(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    metric_names = (
        "baseline_f1_at_0_5",
        "tuned_f1_at_0_5",
        "tuned_f1_at_calibrated_threshold",
        "tuned_precision_at_calibrated_threshold",
        "tuned_recall_at_calibrated_threshold",
        "tuned_average_precision",
        "tuned_roc_auc",
    )
    summary: dict[str, Any] = {"folds": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = fmean(values)
        summary[f"{name}_std"] = pstdev(values)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_tuning(
    baseline_result_dir: Path,
    output_dir: Path,
    start_fold: int,
    max_folds: int | None,
    inner_folds: int,
    tree_counts: tuple[int, ...],
    learning_rate: float,
    purge_hours: int,
    random_state: int,
    jobs: int,
) -> list[dict[str, Any]]:
    folds = [
        fold
        for fold in available_folds(baseline_result_dir)
        if fold >= start_fold
    ]
    if max_folds is not None:
        folds = folds[:max_folds]
    if not folds:
        raise ValueError("没有可用于调优的外部滚动折")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "running",
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_folds": folds,
        "completed_folds": [],
        "inner_folds": inner_folds,
        "calibration_strategy": "latest_training_quarter",
        "purge_hours": purge_hours,
        "selection_metric": "inner_macro_f1_at_0_5",
        "threshold_metric": "calibration_f1",
        "tie_break_order": ["recall", "precision", "complexity"],
        "tree_counts": list(tree_counts),
        "learning_rate": learning_rate,
        "candidate_count": len(CANDIDATES),
        "candidates": [asdict(candidate) for candidate in CANDIDATES],
        "uses_outer_validation_labels_for_selection": False,
        "retrain_after_threshold_selection": False,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    try:
        for fold in folds:
            rows.append(
                tune_fold(
                    fold,
                    baseline_result_dir,
                    output_dir,
                    inner_folds,
                    tree_counts,
                    learning_rate,
                    purge_hours,
                    random_state,
                    jobs,
                )
            )
            write_rows(output_dir / "fold_metrics.csv", rows)
            write_summary(output_dir, rows)
            manifest["completed_folds"] = [
                int(row["fold"]) for row in rows
            ]
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise

    manifest["status"] = "completed"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rows


def parse_tree_counts(value: str) -> tuple[int, ...]:
    try:
        values = tuple(sorted({int(item) for item in value.split(",")}))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "tree-counts 必须是逗号分隔的正整数"
        ) from error
    if not values or values[0] < 1:
        raise argparse.ArgumentTypeError("tree-counts 必须全部大于等于1")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用内部多季度滚动验证和独立校准集调优 LightGBM"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_tuning_nested_f1_pilot"),
    )
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=1)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument(
        "--tree-counts",
        type=parse_tree_counts,
        default=parse_tree_counts("50,100,200,400"),
    )
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--purge-hours", type=int, default=48)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_fold < 1:
        raise ValueError("start-fold 必须大于等于1")
    if args.max_folds < 0:
        raise ValueError("max-folds 不能小于0")
    if args.inner_folds < 2:
        raise ValueError("inner-folds 必须大于等于2")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate 必须大于0")
    if args.purge_hours < 0:
        raise ValueError("purge-hours 不能小于0")
    if args.jobs == 0:
        raise ValueError("jobs 不能等于0")
    run_tuning(
        baseline_result_dir=args.baseline_result_dir,
        output_dir=args.output_dir,
        start_fold=args.start_fold,
        max_folds=args.max_folds or None,
        inner_folds=args.inner_folds,
        tree_counts=args.tree_counts,
        learning_rate=args.learning_rate,
        purge_hours=args.purge_hours,
        random_state=args.random_state,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
