"""固定原 LightGBM 模型概率，只用训练期校准季度选择 F1 阈值。"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import duckdb
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_curve

from train_decision_tree import (
    classification_metrics,
    load_dataset,
    probability_metrics,
)
from tune_lightgbm_class_weight import (
    WEIGHT_CANDIDATES,
    candidate_parameters,
)
from tune_lightgbm_nested_rolling import (
    build_nested_time_plan,
    validation_period,
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_baseline_predictions(
    path: Path,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到原基线预测：{path}")
    sample_ids: list[int] = []
    nc_ips: list[str] = []
    sample_times: list[str] = []
    labels: list[int] = []
    probabilities: list[float] = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            sample_ids.append(int(row["sample_id"]))
            nc_ips.append(row["nc_ip"])
            sample_times.append(row["sample_time"])
            labels.append(int(row["nc_down_label"]))
            probabilities.append(float(row["positive_probability"]))
    if not labels:
        raise ValueError(f"原基线预测文件为空：{path}")
    identifiers = {
        "sample_id": np.asarray(sample_ids, dtype=np.int64),
        "nc_ip": np.asarray(nc_ips, dtype=object),
        "sample_time": np.asarray(sample_times, dtype=object),
    }
    return (
        identifiers,
        np.asarray(labels, dtype=np.int8),
        np.asarray(probabilities, dtype=np.float64),
    )


def same_classification_metrics(
    actual: dict[str, Any], expected: dict[str, Any]
) -> bool:
    scalar_names = ("precision", "recall", "f1", "predicted_positives")
    for name in scalar_names:
        if not np.isclose(
            float(actual[name]), float(expected[name]), rtol=0.0, atol=1e-12
        ):
            return False
    return actual["confusion_matrix"] == expected["confusion_matrix"]


def select_f1_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """F1 优先，精确率、召回率和较高阈值依次作为平局规则。"""
    precision, recall, thresholds = precision_recall_curve(
        labels, probabilities
    )
    if thresholds.size == 0:
        metrics = classification_metrics(labels, probabilities, 0.5)
        return 0.5, metrics, []
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = max(
        range(thresholds.size),
        key=lambda index: (
            float(f1_values[index]),
            float(precision[index]),
            float(recall[index]),
            float(thresholds[index]),
        ),
    )
    ranked_indices = sorted(
        range(thresholds.size),
        key=lambda index: (
            -float(f1_values[index]),
            -float(precision[index]),
            -float(recall[index]),
            -float(thresholds[index]),
        ),
    )[:100]
    candidate_rows = [
        {
            "rank": rank,
            "threshold": float(thresholds[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1_values[index]),
        }
        for rank, index in enumerate(ranked_indices, start=1)
    ]
    threshold = float(thresholds[best_index])
    metrics = classification_metrics(labels, probabilities, threshold)
    return threshold, metrics, candidate_rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"不能写入空结果：{path}")
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    path: Path,
    identifiers: dict[str, np.ndarray],
    labels: np.ndarray,
    probabilities: np.ndarray,
    selected_threshold: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sample_id",
                "nc_ip",
                "sample_time",
                "nc_down_label",
                "positive_probability",
                "prediction_at_0_5",
                "prediction_at_selected_threshold",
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
                    int(probability >= selected_threshold),
                ]
            )


def tune_fold(
    fold_number: int,
    baseline_result_dir: Path,
    output_dir: Path,
    inner_folds: int,
    purge_hours: int,
    jobs: int,
) -> dict[str, Any]:
    baseline_fold_dir = baseline_result_dir / f"fold_{fold_number:02d}"
    model_ready_dir = baseline_fold_dir / "model_ready"
    train_path = model_ready_dir / "train_features.parquet"
    baseline_model_dir = baseline_fold_dir / "lightgbm"
    baseline_model_path = baseline_model_dir / "lightgbm.joblib"
    baseline_metrics_path = baseline_model_dir / "metrics.json"
    baseline_predictions_path = (
        baseline_model_dir / "validation_predictions.csv"
    )
    for path in (
        train_path,
        baseline_model_path,
        baseline_metrics_path,
        baseline_predictions_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"找不到阈值试验输入：{path}")

    baseline_metrics = load_json(baseline_metrics_path)
    baseline_artifact = joblib.load(baseline_model_path)
    feature_columns = list(baseline_artifact["feature_columns"])
    if len(feature_columns) != int(baseline_metrics["features"]["used_count"]):
        raise RuntimeError("原基线模型特征数与指标文件不一致")
    connection = duckdb.connect()
    try:
        train_matrix, train_labels, train_identifiers = load_dataset(
            connection, train_path, feature_columns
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
    baseline_parameters = dict(baseline_metrics["parameters"])
    balanced_candidate = WEIGHT_CANDIDATES[0]
    calibration_parameters = candidate_parameters(
        baseline_parameters, balanced_candidate, jobs
    )
    calibration_model = LGBMClassifier(**calibration_parameters)
    calibration_model.fit(
        train_matrix[: calibration.train_end],
        train_labels[: calibration.train_end],
    )
    calibration_matrix = train_matrix[
        calibration.validation_start : calibration.validation_end
    ]
    calibration_labels = train_labels[
        calibration.validation_start : calibration.validation_end
    ]
    calibration_probabilities = calibration_model.predict_proba(
        calibration_matrix
    )[:, 1]
    calibration_fixed = classification_metrics(
        calibration_labels, calibration_probabilities, 0.5
    )
    calibration_probability_metrics = probability_metrics(
        calibration_labels, calibration_probabilities
    )
    (
        selected_threshold,
        calibration_selected,
        threshold_candidate_rows,
    ) = select_f1_threshold(calibration_labels, calibration_probabilities)

    identifiers, validation_labels, validation_probabilities = (
        load_baseline_predictions(baseline_predictions_path)
    )
    reproduced_fixed = classification_metrics(
        validation_labels, validation_probabilities, 0.5
    )
    baseline_fixed = baseline_metrics["threshold_0_5"]
    if not same_classification_metrics(reproduced_fixed, baseline_fixed):
        raise RuntimeError(
            "保存的原基线概率不能在0.5阈值下复现原指标，停止阈值试验"
        )
    validation_selected = classification_metrics(
        validation_labels,
        validation_probabilities,
        selected_threshold,
    )

    fold_dir = output_dir / f"fold_{fold_number:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    write_rows(
        fold_dir / "threshold_candidates_top100.csv",
        threshold_candidate_rows,
    )
    write_predictions(
        fold_dir / "validation_predictions.csv",
        identifiers,
        validation_labels,
        validation_probabilities,
        selected_threshold,
    )
    outer_period = validation_period(
        np.asarray(identifiers["sample_time"]).astype("datetime64[us]")
    )
    metrics = {
        "fold": fold_number,
        "validation_period": outer_period,
        "selection": {
            "primary_metric": "calibration_f1",
            "tie_break_order": ["precision", "recall", "higher_threshold"],
            "selected_threshold": selected_threshold,
            "calibration_slice": calibration.__dict__,
            "purge_hours": purge_hours,
            "uses_outer_validation_labels_for_selection": False,
        },
        "controlled_variables": {
            "same_original_features": True,
            "same_baseline_model": True,
            "same_validation_probabilities": True,
            "same_class_weight_balanced": True,
            "same_tree_parameters": True,
            "only_classification_threshold_changes": True,
        },
        "calibration_model_parameters": calibration_parameters,
        "calibration": {
            "rows": int(calibration_labels.size),
            "positives": int(calibration_labels.sum()),
            "positive_rate": float(calibration_labels.mean()),
            "threshold_0_5": calibration_fixed,
            "selected_threshold": calibration_selected,
            "probability_metrics": calibration_probability_metrics,
        },
        "external_validation": {
            "rows": int(validation_labels.size),
            "positives": int(validation_labels.sum()),
            "positive_rate": float(validation_labels.mean()),
            "threshold_0_5": reproduced_fixed,
            "selected_threshold": validation_selected,
            "probability_metrics_unchanged": baseline_metrics[
                "probability_metrics"
            ],
        },
        "f1_absolute_change": (
            float(validation_selected["f1"])
            - float(reproduced_fixed["f1"])
        ),
        "baseline_model_path": str(baseline_model_path.resolve()),
        "baseline_predictions_path": str(
            baseline_predictions_path.resolve()
        ),
    }
    metrics_path = fold_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    threshold_config = {
        "model_path": str(baseline_model_path.resolve()),
        "threshold": selected_threshold,
        "selected_without_outer_validation_labels": True,
        "calibration_period": calibration.period,
        "metrics_path": str(metrics_path.resolve()),
    }
    (fold_dir / "threshold_config.json").write_text(
        json.dumps(threshold_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    row = {
        "fold": fold_number,
        "validation_period": outer_period,
        "calibration_period": calibration.period,
        "calibration_rows": calibration.validation_rows,
        "calibration_positives": calibration.validation_positives,
        "selected_threshold": selected_threshold,
        "calibration_precision_at_0_5": calibration_fixed["precision"],
        "calibration_recall_at_0_5": calibration_fixed["recall"],
        "calibration_f1_at_0_5": calibration_fixed["f1"],
        "calibration_precision_at_selected_threshold": (
            calibration_selected["precision"]
        ),
        "calibration_recall_at_selected_threshold": (
            calibration_selected["recall"]
        ),
        "calibration_f1_at_selected_threshold": calibration_selected["f1"],
        "baseline_precision_at_0_5": reproduced_fixed["precision"],
        "experiment_precision_at_selected_threshold": (
            validation_selected["precision"]
        ),
        "precision_absolute_change": (
            float(validation_selected["precision"])
            - float(reproduced_fixed["precision"])
        ),
        "baseline_recall_at_0_5": reproduced_fixed["recall"],
        "experiment_recall_at_selected_threshold": (
            validation_selected["recall"]
        ),
        "recall_absolute_change": (
            float(validation_selected["recall"])
            - float(reproduced_fixed["recall"])
        ),
        "baseline_f1_at_0_5": reproduced_fixed["f1"],
        "experiment_f1_at_selected_threshold": validation_selected["f1"],
        "f1_absolute_change": metrics["f1_absolute_change"],
        "baseline_predicted_positives": reproduced_fixed[
            "predicted_positives"
        ],
        "experiment_predicted_positives": validation_selected[
            "predicted_positives"
        ],
        "metrics_path": str(metrics_path.resolve()),
    }
    print(
        f"Fold {fold_number:02d}：校准季度{calibration.period}选择阈值"
        f"{selected_threshold:.6f}；外部 Precision "
        f"{float(reproduced_fixed['precision']):.4f} -> "
        f"{float(validation_selected['precision']):.4f}，Recall "
        f"{float(reproduced_fixed['recall']):.4f} -> "
        f"{float(validation_selected['recall']):.4f}，F1 "
        f"{float(reproduced_fixed['f1']):.4f} -> "
        f"{float(validation_selected['f1']):.4f}"
    )
    del calibration_model, train_matrix
    gc.collect()
    return row


def load_existing_rows(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / "fold_metrics.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def merge_fold_row(
    rows: list[dict[str, Any]], row: dict[str, Any]
) -> list[dict[str, Any]]:
    fold = int(row["fold"])
    merged = [item for item in rows if int(item["fold"]) != fold]
    merged.append(row)
    return sorted(merged, key=lambda item: int(item["fold"]))


def write_summary(
    output_dir: Path, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    metric_pairs = {
        "precision": (
            "baseline_precision_at_0_5",
            "experiment_precision_at_selected_threshold",
        ),
        "recall": (
            "baseline_recall_at_0_5",
            "experiment_recall_at_selected_threshold",
        ),
        "f1": (
            "baseline_f1_at_0_5",
            "experiment_f1_at_selected_threshold",
        ),
    }
    summary: dict[str, Any] = {
        "folds": len(rows),
        "fold_numbers": [int(row["fold"]) for row in rows],
        "selected_thresholds": {
            str(row["fold"]): float(row["selected_threshold"])
            for row in rows
        },
    }
    for metric, (baseline_name, experiment_name) in metric_pairs.items():
        baseline_values = [float(row[baseline_name]) for row in rows]
        experiment_values = [float(row[experiment_name]) for row in rows]
        summary[f"baseline_{metric}_mean"] = fmean(baseline_values)
        summary[f"baseline_{metric}_std"] = pstdev(baseline_values)
        summary[f"experiment_{metric}_mean"] = fmean(experiment_values)
        summary[f"experiment_{metric}_std"] = pstdev(experiment_values)
        summary[f"{metric}_absolute_change_mean"] = (
            fmean(experiment_values) - fmean(baseline_values)
        )
    changes = [float(row["f1_absolute_change"]) for row in rows]
    improved_folds = sum(change > 0 for change in changes)
    required_improved_folds = math.ceil(len(rows) * 2 / 3)
    summary["improved_folds"] = improved_folds
    summary["unchanged_folds"] = sum(change == 0 for change in changes)
    summary["declined_folds"] = sum(change < 0 for change in changes)
    summary["worst_fold_f1_change"] = min(changes)
    summary["required_improved_folds"] = required_improved_folds
    summary["pilot_pass_criteria"] = {
        "mean_f1_change_at_least_0_01": fmean(changes) >= 0.01,
        "at_least_two_thirds_folds_improve": (
            len(rows) >= 3 and improved_folds >= required_improved_folds
        ),
        "no_fold_declines_more_than_0_03": min(changes) >= -0.03,
    }
    criteria = summary["pilot_pass_criteria"]
    summary["pilot_passed"] = len(rows) >= 3 and all(criteria.values())
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def run_experiment(
    baseline_result_dir: Path,
    output_dir: Path,
    start_fold: int,
    max_folds: int,
    inner_folds: int,
    purge_hours: int,
    jobs: int,
) -> list[dict[str, Any]]:
    available = sorted(
        int(path.name.split("_")[1])
        for path in baseline_result_dir.glob("fold_[0-9][0-9]")
        if path.is_dir()
    )
    folds = [fold for fold in available if fold >= start_fold][:max_folds]
    if not folds:
        raise ValueError("没有可运行的外部季度折")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(output_dir)
    requested_folds = sorted(
        set(folds).union(int(row["fold"]) for row in rows)
    )
    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "status": "running",
        "experiment": "lightgbm_threshold_only",
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_folds": requested_folds,
        "previously_completed_folds": [int(row["fold"]) for row in rows],
        "class_weight_fixed_at": "balanced",
        "inner_folds_for_time_plan": inner_folds,
        "purge_hours": purge_hours,
        "threshold_selection_metric": "calibration_f1",
        "threshold_tie_break_order": [
            "precision",
            "recall",
            "higher_threshold",
        ],
        "uses_original_baseline_validation_probabilities": True,
        "uses_outer_validation_labels_for_selection": False,
        "primary_metric": "f1",
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    try:
        for fold in folds:
            row = tune_fold(
                fold,
                baseline_result_dir,
                output_dir,
                inner_folds,
                purge_hours,
                jobs,
            )
            rows = merge_fold_row(rows, row)
            write_rows(output_dir / "fold_metrics.csv", rows)
            write_summary(output_dir, rows)
            manifest["completed_folds"] = [
                int(item["fold"]) for item in rows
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="固定原LightGBM模型与概率，只用训练期季度选择F1阈值"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_threshold_pilot"),
    )
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=1)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--purge-hours", type=int, default=48)
    parser.add_argument("--jobs", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_fold < 1 or args.max_folds < 1:
        raise ValueError("start-fold和max-folds必须大于等于1")
    if args.inner_folds < 1:
        raise ValueError("inner-folds必须大于等于1")
    if args.purge_hours < 0:
        raise ValueError("purge-hours不能为负数")
    run_experiment(
        baseline_result_dir=args.baseline_result_dir,
        output_dir=args.output_dir,
        start_fold=args.start_fold,
        max_folds=args.max_folds,
        inner_folds=args.inner_folds,
        purge_hours=args.purge_hours,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
