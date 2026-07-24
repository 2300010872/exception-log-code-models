"""只调整 LightGBM 类别权重，固定原特征、树参数和 0.5 阈值。"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
from lightgbm import LGBMClassifier

from train_decision_tree import (
    classification_metrics,
    load_dataset,
    load_metadata,
    probability_metrics,
    remove_zero_variance_features,
    write_feature_importance,
)
from train_lightgbm import normalized_gain_importance
from tune_lightgbm_nested_rolling import (
    NestedTimePlan,
    build_nested_time_plan,
    validation_period,
)


@dataclass(frozen=True)
class WeightCandidate:
    name: str
    class_weight: str | None
    scale_pos_weight: float | None


WEIGHT_CANDIDATES = (
    WeightCandidate("current_balanced", "balanced", None),
    WeightCandidate("scale_pos_weight_1", None, 1.0),
    WeightCandidate("scale_pos_weight_3", None, 3.0),
    WeightCandidate("scale_pos_weight_5", None, 5.0),
    WeightCandidate("scale_pos_weight_10", None, 10.0),
    WeightCandidate("scale_pos_weight_20", None, 20.0),
    WeightCandidate("scale_pos_weight_40", None, 40.0),
    WeightCandidate("scale_pos_weight_80", None, 80.0),
)


def candidate_parameters(
    baseline_parameters: dict[str, Any],
    candidate: WeightCandidate,
    jobs: int,
) -> dict[str, Any]:
    """复制原基线树参数，只替换类别权重。"""
    controlled_names = (
        "objective",
        "boosting_type",
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "subsample",
        "subsample_freq",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
        "importance_type",
        "random_state",
        "verbosity",
        "deterministic",
        "force_col_wise",
    )
    missing = [
        name for name in controlled_names if name not in baseline_parameters
    ]
    if missing:
        raise ValueError(f"原基线缺少受控参数：{missing}")
    parameters = {
        name: baseline_parameters[name] for name in controlled_names
    }
    parameters["n_jobs"] = jobs
    if candidate.class_weight is not None:
        parameters["class_weight"] = candidate.class_weight
    elif candidate.scale_pos_weight is not None:
        parameters["scale_pos_weight"] = candidate.scale_pos_weight
    else:
        raise ValueError(f"类别权重候选未配置：{candidate.name}")
    return parameters


def effective_positive_weight_ratio(
    candidate: WeightCandidate,
    labels: np.ndarray,
) -> float:
    if candidate.scale_pos_weight is not None:
        return float(candidate.scale_pos_weight)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("类别权重训练集必须同时包含正负样本")
    return negatives / positives


def evaluate_weight_candidates(
    train_matrix: np.ndarray,
    train_labels: np.ndarray,
    time_plan: NestedTimePlan,
    baseline_parameters: dict[str, Any],
    jobs: int,
) -> tuple[
    WeightCandidate,
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    candidate_order = {
        candidate.name: index
        for index, candidate in enumerate(WEIGHT_CANDIDATES)
    }

    for candidate in WEIGHT_CANDIDATES:
        candidate_rows: list[dict[str, Any]] = []
        for inner_fold, time_slice in enumerate(
            time_plan.inner_slices, start=1
        ):
            fit_labels = train_labels[: time_slice.train_end]
            parameters = candidate_parameters(
                baseline_parameters, candidate, jobs
            )
            model = LGBMClassifier(**parameters)
            model.fit(train_matrix[: time_slice.train_end], fit_labels)
            validation_matrix = train_matrix[
                time_slice.validation_start : time_slice.validation_end
            ]
            validation_labels = train_labels[
                time_slice.validation_start : time_slice.validation_end
            ]
            probabilities = model.predict_proba(validation_matrix)[:, 1]
            fixed_metrics = classification_metrics(
                validation_labels, probabilities, 0.5
            )
            ranking_metrics = probability_metrics(
                validation_labels, probabilities
            )
            row = {
                "candidate": candidate.name,
                "class_weight": candidate.class_weight or "",
                "scale_pos_weight": (
                    candidate.scale_pos_weight
                    if candidate.scale_pos_weight is not None
                    else ""
                ),
                "effective_positive_weight_ratio": (
                    effective_positive_weight_ratio(candidate, fit_labels)
                ),
                "inner_fold": inner_fold,
                "validation_period": time_slice.period,
                "train_rows": time_slice.train_rows,
                "train_positives": time_slice.train_positives,
                "purge_rows": time_slice.purge_rows,
                "validation_rows": time_slice.validation_rows,
                "validation_positives": time_slice.validation_positives,
                "precision_at_0_5": fixed_metrics["precision"],
                "recall_at_0_5": fixed_metrics["recall"],
                "f1_at_0_5": fixed_metrics["f1"],
                "predicted_positives_at_0_5": fixed_metrics[
                    "predicted_positives"
                ],
                "true_negative": fixed_metrics["confusion_matrix"][
                    "true_negative"
                ],
                "false_positive": fixed_metrics["confusion_matrix"][
                    "false_positive"
                ],
                "false_negative": fixed_metrics["confusion_matrix"][
                    "false_negative"
                ],
                "true_positive": fixed_metrics["confusion_matrix"][
                    "true_positive"
                ],
                "average_precision": ranking_metrics["average_precision"],
                "roc_auc": ranking_metrics["roc_auc"],
            }
            candidate_rows.append(row)
            detail_rows.append(row)
            del model
            gc.collect()

        f1_values = [float(row["f1_at_0_5"]) for row in candidate_rows]
        summary = {
            "candidate": candidate.name,
            "class_weight": candidate.class_weight or "",
            "scale_pos_weight": (
                candidate.scale_pos_weight
                if candidate.scale_pos_weight is not None
                else ""
            ),
            "inner_folds": len(candidate_rows),
            "macro_precision_at_0_5": fmean(
                float(row["precision_at_0_5"])
                for row in candidate_rows
            ),
            "macro_recall_at_0_5": fmean(
                float(row["recall_at_0_5"])
                for row in candidate_rows
            ),
            "macro_f1_at_0_5": fmean(f1_values),
            "f1_std": pstdev(f1_values),
            "minimum_fold_f1": min(f1_values),
            "macro_average_precision": fmean(
                float(row["average_precision"])
                for row in candidate_rows
            ),
            "macro_roc_auc": fmean(
                float(row["roc_auc"]) for row in candidate_rows
            ),
        }
        summary_rows.append(summary)
        print(
            f"  {candidate.name}: Precision="
            f"{summary['macro_precision_at_0_5']:.4f}，Recall="
            f"{summary['macro_recall_at_0_5']:.4f}，F1="
            f"{summary['macro_f1_at_0_5']:.4f}"
        )

    summary_rows.sort(
        key=lambda row: (
            -float(row["macro_f1_at_0_5"]),
            -float(row["minimum_fold_f1"]),
            -float(row["macro_precision_at_0_5"]),
            -float(row["macro_recall_at_0_5"]),
            candidate_order[str(row["candidate"])],
        )
    )
    selected_name = str(summary_rows[0]["candidate"])
    selected_candidate = next(
        candidate
        for candidate in WEIGHT_CANDIDATES
        if candidate.name == selected_name
    )
    return selected_candidate, summary_rows, detail_rows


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
                ]
            )


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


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
            raise FileNotFoundError(f"找不到类别权重试验输入：{path}")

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

    (
        train_matrix,
        validation_matrix,
        kept_columns,
        dropped_columns,
    ) = remove_zero_variance_features(
        train_matrix,
        validation_matrix,
        feature_columns,
    )
    baseline_metrics = load_json(baseline_metrics_path)
    baseline_parameters = dict(baseline_metrics["parameters"])
    if int(baseline_metrics["features"]["used_count"]) != len(kept_columns):
        raise RuntimeError("类别权重试验使用特征数与原基线不一致")

    time_plan = build_nested_time_plan(
        train_identifiers["sample_time"],
        train_labels,
        inner_folds,
        purge_hours,
    )
    print(
        f"Fold {fold_number:02d}：固定树数 "
        f"{baseline_parameters['n_estimators']}，内部季度"
    )
    for time_slice in time_plan.inner_slices:
        print(
            f"  {time_slice.period}: 训练{time_slice.train_rows:,}/"
            f"正类{time_slice.train_positives:,}，验证"
            f"{time_slice.validation_rows:,}/正类"
            f"{time_slice.validation_positives:,}，purge="
            f"{time_slice.purge_rows:,}"
        )
    print(
        f"  为下一步阈值校准保留："
        f"{time_plan.calibration_slice.period}"
    )

    selected, candidate_summaries, inner_detail_rows = (
        evaluate_weight_candidates(
            train_matrix,
            train_labels,
            time_plan,
            baseline_parameters,
            jobs,
        )
    )
    final_parameters = candidate_parameters(
        baseline_parameters, selected, jobs
    )
    final_model = LGBMClassifier(**final_parameters)
    final_model.fit(train_matrix, train_labels)
    validation_probabilities = final_model.predict_proba(
        validation_matrix
    )[:, 1]
    experiment_fixed = classification_metrics(
        validation_labels, validation_probabilities, 0.5
    )
    experiment_probability = probability_metrics(
        validation_labels, validation_probabilities
    )
    baseline_fixed = baseline_metrics["threshold_0_5"]
    baseline_probability = baseline_metrics["probability_metrics"]

    fold_dir = output_dir / f"fold_{fold_number:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    write_rows(fold_dir / "candidate_summary.csv", candidate_summaries)
    write_rows(fold_dir / "inner_fold_metrics.csv", inner_detail_rows)
    write_predictions(
        fold_dir / "validation_predictions.csv",
        validation_identifiers,
        validation_labels,
        validation_probabilities,
    )
    feature_importance = write_feature_importance(
        fold_dir / "feature_importance.csv",
        kept_columns,
        normalized_gain_importance(final_model),
    )
    effective_ratio = effective_positive_weight_ratio(
        selected, train_labels
    )
    outer_period = validation_period(validation_identifiers["sample_time"])
    fold_metrics = {
        "fold": fold_number,
        "validation_period": outer_period,
        "selection": {
            "primary_metric": "inner_macro_f1_at_0_5",
            "threshold_fixed_at": 0.5,
            "selected_candidate": selected.name,
            "selected_class_weight": selected.class_weight,
            "selected_scale_pos_weight": selected.scale_pos_weight,
            "effective_positive_weight_ratio": effective_ratio,
            "inner_folds": inner_folds,
            "inner_slices": [
                time_slice.__dict__
                for time_slice in time_plan.inner_slices
            ],
            "reserved_threshold_calibration_slice": (
                time_plan.calibration_slice.__dict__
            ),
            "uses_outer_validation_labels_for_selection": False,
        },
        "controlled_variables": {
            "same_original_features": True,
            "same_zero_variance_rule": True,
            "same_tree_parameters": True,
            "same_n_estimators_as_baseline": True,
            "same_random_state": True,
            "same_threshold_0_5": True,
            "only_class_weight_changes": True,
        },
        "parameters": final_parameters,
        "train": {
            "rows": int(train_labels.size),
            "positives": int(train_labels.sum()),
        },
        "validation": {
            "rows": int(validation_labels.size),
            "positives": int(validation_labels.sum()),
        },
        "features": {
            "used_count": len(kept_columns),
            "zero_variance_dropped": dropped_columns,
        },
        "baseline_threshold_0_5": baseline_fixed,
        "experiment_threshold_0_5": experiment_fixed,
        "baseline_probability_metrics": baseline_probability,
        "experiment_probability_metrics": experiment_probability,
        "f1_absolute_change": (
            float(experiment_fixed["f1"])
            - float(baseline_fixed["f1"])
        ),
        "top_features": feature_importance[:20],
    }
    (fold_dir / "metrics.json").write_text(
        json.dumps(fold_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": kept_columns,
            "selected_candidate": selected.name,
            "effective_positive_weight_ratio": effective_ratio,
            "threshold": 0.5,
            "metrics_path": str((fold_dir / "metrics.json").resolve()),
        },
        fold_dir / "lightgbm_class_weight.joblib",
    )
    row = {
        "fold": fold_number,
        "validation_period": outer_period,
        "selected_candidate": selected.name,
        "selected_class_weight": selected.class_weight or "",
        "selected_scale_pos_weight": (
            selected.scale_pos_weight
            if selected.scale_pos_weight is not None
            else ""
        ),
        "effective_positive_weight_ratio": effective_ratio,
        "baseline_precision_at_0_5": baseline_fixed["precision"],
        "experiment_precision_at_0_5": experiment_fixed["precision"],
        "precision_absolute_change": (
            float(experiment_fixed["precision"])
            - float(baseline_fixed["precision"])
        ),
        "baseline_recall_at_0_5": baseline_fixed["recall"],
        "experiment_recall_at_0_5": experiment_fixed["recall"],
        "recall_absolute_change": (
            float(experiment_fixed["recall"])
            - float(baseline_fixed["recall"])
        ),
        "baseline_f1_at_0_5": baseline_fixed["f1"],
        "experiment_f1_at_0_5": experiment_fixed["f1"],
        "f1_absolute_change": fold_metrics["f1_absolute_change"],
        "baseline_predicted_positives": baseline_fixed[
            "predicted_positives"
        ],
        "experiment_predicted_positives": experiment_fixed[
            "predicted_positives"
        ],
        "baseline_average_precision": baseline_probability[
            "average_precision"
        ],
        "experiment_average_precision": experiment_probability[
            "average_precision"
        ],
        "metrics_path": str((fold_dir / "metrics.json").resolve()),
    }
    print(
        f"Fold {fold_number:02d} 选择 {selected.name}："
        f"Precision {float(baseline_fixed['precision']):.4f} -> "
        f"{float(experiment_fixed['precision']):.4f}，Recall "
        f"{float(baseline_fixed['recall']):.4f} -> "
        f"{float(experiment_fixed['recall']):.4f}，F1 "
        f"{float(baseline_fixed['f1']):.4f} -> "
        f"{float(experiment_fixed['f1']):.4f}"
    )
    del final_model, train_matrix, validation_matrix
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
    numeric_metrics = (
        "baseline_precision_at_0_5",
        "experiment_precision_at_0_5",
        "baseline_recall_at_0_5",
        "experiment_recall_at_0_5",
        "baseline_f1_at_0_5",
        "experiment_f1_at_0_5",
        "f1_absolute_change",
        "baseline_average_precision",
        "experiment_average_precision",
    )
    summary: dict[str, Any] = {
        "folds": len(rows),
        "fold_numbers": [int(row["fold"]) for row in rows],
        "selected_candidates": {
            str(row["fold"]): str(row["selected_candidate"])
            for row in rows
        },
    }
    for metric in numeric_metrics:
        values = [float(row[metric]) for row in rows]
        summary[f"{metric}_mean"] = fmean(values)
        summary[f"{metric}_std"] = pstdev(values)
    changes = [float(row["f1_absolute_change"]) for row in rows]
    summary["improved_folds"] = sum(change > 0 for change in changes)
    summary["unchanged_folds"] = sum(change == 0 for change in changes)
    summary["declined_folds"] = sum(change < 0 for change in changes)
    summary["worst_fold_f1_change"] = min(changes)
    summary["pilot_pass_criteria"] = {
        "mean_f1_change_at_least_0_01": fmean(changes) >= 0.01,
        "at_least_two_of_three_folds_improve": (
            len(rows) >= 3 and sum(change > 0 for change in changes) >= 2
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
        "experiment": "lightgbm_class_weight_only",
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_folds": requested_folds,
        "previously_completed_folds": [int(row["fold"]) for row in rows],
        "weight_candidates": [
            {
                "name": candidate.name,
                "class_weight": candidate.class_weight,
                "scale_pos_weight": candidate.scale_pos_weight,
            }
            for candidate in WEIGHT_CANDIDATES
        ],
        "inner_folds": inner_folds,
        "purge_hours": purge_hours,
        "threshold_fixed_at": 0.5,
        "uses_original_features_only": True,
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
        description="固定原特征、树参数和0.5阈值，只调LightGBM类别权重"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_class_weight_pilot"),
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
