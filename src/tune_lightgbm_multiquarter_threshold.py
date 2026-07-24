"""Select a stable LightGBM threshold from multiple historical quarters."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import duckdb
import joblib
import numpy as np
from lightgbm import LGBMClassifier

from train_decision_tree import classification_metrics, load_dataset
from tune_lightgbm_class_weight import WEIGHT_CANDIDATES, candidate_parameters
from tune_lightgbm_nested_rolling import (
    build_nested_time_plan,
    validation_period,
)
from tune_lightgbm_threshold import (
    load_baseline_predictions,
    load_existing_rows,
    load_json,
    merge_fold_row,
    same_classification_metrics,
    write_predictions,
    write_rows,
    write_summary,
)


def make_threshold_grid(
    minimum: float,
    maximum: float,
    step: float,
) -> np.ndarray:
    if not 0.0 < minimum < maximum < 1.0:
        raise ValueError("threshold grid must be inside (0, 1)")
    if step <= 0.0:
        raise ValueError("threshold step must be positive")
    intervals = round((maximum - minimum) / step)
    if not np.isclose(minimum + intervals * step, maximum):
        raise ValueError("threshold range must be divisible by threshold step")
    return np.round(
        np.linspace(minimum, maximum, intervals + 1),
        decimals=12,
    )


def macro_metrics(
    quarter_predictions: list[dict[str, Any]],
    threshold: float,
) -> dict[str, float]:
    metrics = [
        classification_metrics(
            item["labels"], item["probabilities"], threshold
        )
        for item in quarter_predictions
    ]
    f1_values = [float(item["f1"]) for item in metrics]
    return {
        "macro_precision": fmean(float(item["precision"]) for item in metrics),
        "macro_recall": fmean(float(item["recall"]) for item in metrics),
        "macro_f1": fmean(f1_values),
        "quarter_f1_std": pstdev(f1_values),
    }


def select_multiquarter_threshold(
    quarter_predictions: list[dict[str, Any]],
    thresholds: np.ndarray,
) -> tuple[float, dict[str, float], list[dict[str, float]]]:
    """Maximize equal-quarter Macro-F1 and prefer stable, regular thresholds."""
    candidates: list[dict[str, float]] = []
    for threshold in thresholds:
        row = {
            "threshold": float(threshold),
            **macro_metrics(quarter_predictions, float(threshold)),
        }
        candidates.append(row)

    best = max(
        candidates,
        key=lambda row: (
            row["macro_f1"],
            -row["quarter_f1_std"],
            row["macro_precision"],
            row["macro_recall"],
            -abs(row["threshold"] - 0.5),
            row["threshold"],
        ),
    )
    ranked = sorted(
        candidates,
        key=lambda row: (
            -row["macro_f1"],
            row["quarter_f1_std"],
            -row["macro_precision"],
            -row["macro_recall"],
            abs(row["threshold"] - 0.5),
            -row["threshold"],
        ),
    )
    candidate_rows = [
        {"rank": rank, **row}
        for rank, row in enumerate(ranked, start=1)
    ]
    return float(best["threshold"]), best, candidate_rows


def build_historical_predictions(
    train_matrix: np.ndarray,
    train_labels: np.ndarray,
    time_slices: tuple[Any, ...],
    parameters: dict[str, Any],
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    for time_slice in time_slices:
        model = LGBMClassifier(**parameters)
        model.fit(
            train_matrix[: time_slice.train_end],
            train_labels[: time_slice.train_end],
        )
        probabilities = model.predict_proba(
            train_matrix[
                time_slice.validation_start : time_slice.validation_end
            ]
        )[:, 1]
        predictions.append(
            {
                "period": time_slice.period,
                "slice": time_slice,
                "labels": train_labels[
                    time_slice.validation_start : time_slice.validation_end
                ],
                "probabilities": probabilities,
            }
        )
        del model
        gc.collect()
    return predictions


def historical_metric_rows(
    quarter_predictions: list[dict[str, Any]],
    selected_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in quarter_predictions:
        labels = item["labels"]
        probabilities = item["probabilities"]
        fixed = classification_metrics(labels, probabilities, 0.5)
        selected = classification_metrics(
            labels, probabilities, selected_threshold
        )
        rows.append(
            {
                "period": item["period"],
                "rows": int(labels.size),
                "positives": int(labels.sum()),
                "positive_rate": float(labels.mean()),
                "precision_at_0_5": fixed["precision"],
                "recall_at_0_5": fixed["recall"],
                "f1_at_0_5": fixed["f1"],
                "precision_at_selected_threshold": selected["precision"],
                "recall_at_selected_threshold": selected["recall"],
                "f1_at_selected_threshold": selected["f1"],
            }
        )
    return rows


def tune_fold(
    fold_number: int,
    baseline_result_dir: Path,
    output_dir: Path,
    calibration_quarters: int,
    purge_hours: int,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    jobs: int,
) -> dict[str, Any]:
    baseline_fold_dir = baseline_result_dir / f"fold_{fold_number:02d}"
    train_path = baseline_fold_dir / "model_ready" / "train_features.parquet"
    baseline_model_dir = baseline_fold_dir / "lightgbm"
    baseline_model_path = baseline_model_dir / "lightgbm.joblib"
    baseline_metrics_path = baseline_model_dir / "metrics.json"
    baseline_predictions_path = baseline_model_dir / "validation_predictions.csv"
    for path in (
        train_path,
        baseline_model_path,
        baseline_metrics_path,
        baseline_predictions_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing threshold input: {path}")

    baseline_metrics = load_json(baseline_metrics_path)
    baseline_artifact = joblib.load(baseline_model_path)
    feature_columns = list(baseline_artifact["feature_columns"])
    del baseline_artifact
    if len(feature_columns) != int(baseline_metrics["features"]["used_count"]):
        raise RuntimeError("baseline model feature count does not match metrics")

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
        calibration_quarters - 1,
        purge_hours,
    )
    time_slices = (*time_plan.inner_slices, time_plan.calibration_slice)
    baseline_parameters = dict(baseline_metrics["parameters"])
    parameters = candidate_parameters(
        baseline_parameters, WEIGHT_CANDIDATES[0], jobs
    )
    historical_predictions = build_historical_predictions(
        train_matrix,
        train_labels,
        time_slices,
        parameters,
    )
    thresholds = make_threshold_grid(
        threshold_min, threshold_max, threshold_step
    )
    selected_threshold, selected_macro, candidate_rows = (
        select_multiquarter_threshold(historical_predictions, thresholds)
    )
    historical_rows = historical_metric_rows(
        historical_predictions, selected_threshold
    )

    identifiers, validation_labels, validation_probabilities = (
        load_baseline_predictions(baseline_predictions_path)
    )
    reproduced_fixed = classification_metrics(
        validation_labels, validation_probabilities, 0.5
    )
    if not same_classification_metrics(
        reproduced_fixed, baseline_metrics["threshold_0_5"]
    ):
        raise RuntimeError("saved probabilities do not reproduce baseline metrics")
    validation_selected = classification_metrics(
        validation_labels,
        validation_probabilities,
        selected_threshold,
    )

    fold_dir = output_dir / f"fold_{fold_number:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    write_rows(fold_dir / "threshold_grid_metrics.csv", candidate_rows)
    write_rows(fold_dir / "historical_quarter_metrics.csv", historical_rows)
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
    fixed_macro = macro_metrics(historical_predictions, 0.5)
    metrics = {
        "fold": fold_number,
        "validation_period": outer_period,
        "selection": {
            "primary_metric": "historical_quarter_macro_f1",
            "selected_threshold": selected_threshold,
            "calibration_periods": [item["period"] for item in historical_predictions],
            "calibration_quarters": calibration_quarters,
            "purge_hours": purge_hours,
            "threshold_grid": {
                "minimum": threshold_min,
                "maximum": threshold_max,
                "step": threshold_step,
            },
            "tie_break_order": [
                "lower_quarter_f1_std",
                "macro_precision",
                "macro_recall",
                "closer_to_0_5",
                "higher_threshold",
            ],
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
        "calibration_model_parameters": parameters,
        "historical_calibration": {
            "quarter_metrics_path": str(
                (fold_dir / "historical_quarter_metrics.csv").resolve()
            ),
            "macro_at_0_5": fixed_macro,
            "macro_at_selected_threshold": selected_macro,
            "total_rows": sum(int(item["labels"].size) for item in historical_predictions),
            "total_positives": sum(int(item["labels"].sum()) for item in historical_predictions),
        },
        "external_validation": {
            "rows": int(validation_labels.size),
            "positives": int(validation_labels.sum()),
            "positive_rate": float(validation_labels.mean()),
            "threshold_0_5": reproduced_fixed,
            "selected_threshold": validation_selected,
            "probability_metrics_unchanged": baseline_metrics["probability_metrics"],
        },
        "f1_absolute_change": (
            float(validation_selected["f1"])
            - float(reproduced_fixed["f1"])
        ),
        "baseline_model_path": str(baseline_model_path.resolve()),
        "baseline_predictions_path": str(baseline_predictions_path.resolve()),
    }
    metrics_path = fold_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (fold_dir / "threshold_config.json").write_text(
        json.dumps(
            {
                "model_path": str(baseline_model_path.resolve()),
                "threshold": selected_threshold,
                "selected_without_outer_validation_labels": True,
                "calibration_periods": [
                    item["period"] for item in historical_predictions
                ],
                "metrics_path": str(metrics_path.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    row = {
        "fold": fold_number,
        "validation_period": outer_period,
        "calibration_period": "|".join(
            item["period"] for item in historical_predictions
        ),
        "calibration_rows": sum(
            int(item["labels"].size) for item in historical_predictions
        ),
        "calibration_positives": sum(
            int(item["labels"].sum()) for item in historical_predictions
        ),
        "selected_threshold": selected_threshold,
        "calibration_precision_at_0_5": fixed_macro["macro_precision"],
        "calibration_recall_at_0_5": fixed_macro["macro_recall"],
        "calibration_f1_at_0_5": fixed_macro["macro_f1"],
        "calibration_precision_at_selected_threshold": selected_macro[
            "macro_precision"
        ],
        "calibration_recall_at_selected_threshold": selected_macro[
            "macro_recall"
        ],
        "calibration_f1_at_selected_threshold": selected_macro["macro_f1"],
        "baseline_precision_at_0_5": reproduced_fixed["precision"],
        "experiment_precision_at_selected_threshold": validation_selected[
            "precision"
        ],
        "precision_absolute_change": (
            float(validation_selected["precision"])
            - float(reproduced_fixed["precision"])
        ),
        "baseline_recall_at_0_5": reproduced_fixed["recall"],
        "experiment_recall_at_selected_threshold": validation_selected["recall"],
        "recall_absolute_change": (
            float(validation_selected["recall"])
            - float(reproduced_fixed["recall"])
        ),
        "baseline_f1_at_0_5": reproduced_fixed["f1"],
        "experiment_f1_at_selected_threshold": validation_selected["f1"],
        "f1_absolute_change": metrics["f1_absolute_change"],
        "baseline_predicted_positives": reproduced_fixed["predicted_positives"],
        "experiment_predicted_positives": validation_selected[
            "predicted_positives"
        ],
        "metrics_path": str(metrics_path.resolve()),
    }
    print(
        f"Fold {fold_number:02d}: threshold={selected_threshold:.2f}; "
        f"external Precision {float(reproduced_fixed['precision']):.4f} -> "
        f"{float(validation_selected['precision']):.4f}, Recall "
        f"{float(reproduced_fixed['recall']):.4f} -> "
        f"{float(validation_selected['recall']):.4f}, F1 "
        f"{float(reproduced_fixed['f1']):.4f} -> "
        f"{float(validation_selected['f1']):.4f}"
    )
    del historical_predictions, train_matrix
    gc.collect()
    return row


def run_experiment(
    baseline_result_dir: Path,
    output_dir: Path,
    start_fold: int,
    max_folds: int,
    calibration_quarters: int,
    purge_hours: int,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    jobs: int,
) -> list[dict[str, Any]]:
    available = sorted(
        int(path.name.split("_")[1])
        for path in baseline_result_dir.glob("fold_[0-9][0-9]")
        if path.is_dir()
    )
    folds = [fold for fold in available if fold >= start_fold][:max_folds]
    if not folds:
        raise ValueError("no outer folds are available")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(output_dir)
    requested_folds = sorted(
        set(folds).union(int(row["fold"]) for row in rows)
    )
    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "status": "running",
        "experiment": "lightgbm_multiquarter_macro_f1_threshold",
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_folds": requested_folds,
        "previously_completed_folds": [int(row["fold"]) for row in rows],
        "calibration_quarters": calibration_quarters,
        "class_weight_fixed_at": "balanced",
        "purge_hours": purge_hours,
        "threshold_grid": {
            "minimum": threshold_min,
            "maximum": threshold_max,
            "step": threshold_step,
        },
        "threshold_selection_metric": "historical_quarter_macro_f1",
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
                calibration_quarters,
                purge_hours,
                threshold_min,
                threshold_max,
                threshold_step,
                jobs,
            )
            rows = merge_fold_row(rows, row)
            write_rows(output_dir / "fold_metrics.csv", rows)
            write_summary(output_dir, rows)
            manifest["completed_folds"] = [int(item["fold"]) for item in rows]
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
        description="Select a LightGBM threshold from rolling historical quarters"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_threshold_multiquarter"),
    )
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=1)
    parser.add_argument("--calibration-quarters", type=int, default=4)
    parser.add_argument("--purge-hours", type=int, default=48)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--jobs", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_fold < 1 or args.max_folds < 1:
        raise ValueError("start-fold and max-folds must be positive")
    if args.calibration_quarters < 2:
        raise ValueError("calibration-quarters must be at least 2")
    if args.purge_hours < 0:
        raise ValueError("purge-hours cannot be negative")
    make_threshold_grid(
        args.threshold_min,
        args.threshold_max,
        args.threshold_step,
    )
    run_experiment(
        baseline_result_dir=args.baseline_result_dir,
        output_dir=args.output_dir,
        start_fold=args.start_fold,
        max_folds=args.max_folds,
        calibration_quarters=args.calibration_quarters,
        purge_hours=args.purge_hours,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
