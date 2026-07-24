"""Tune a LightGBM threshold on whole-quarter historical holdouts."""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import duckdb
import joblib
import numpy as np
from lightgbm import LGBMClassifier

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
    quarter_codes,
    quarter_label,
    validation_period,
)
from tune_lightgbm_threshold import (
    load_existing_rows,
    load_json,
    merge_fold_row,
    select_f1_threshold,
    write_predictions,
    write_rows,
    write_summary,
)


@dataclass(frozen=True)
class QuarterHoldoutPlan:
    total_quarters: int
    train_ratio_requested: float
    training_periods: tuple[str, ...]
    calibration_periods: tuple[str, ...]
    train_quarters: int
    calibration_quarters: int
    train_end: int
    calibration_start: int
    calibration_end: int
    purge_rows: int
    purge_hours: int
    train_rows: int
    train_positives: int
    calibration_rows: int
    calibration_positives: int
    actual_train_quarter_ratio: float
    calibration_start_time: str
    calibration_end_time: str


def build_quarter_holdout_plan(
    sample_times: np.ndarray,
    labels: np.ndarray,
    train_ratio: float,
    purge_hours: int,
) -> QuarterHoldoutPlan:
    """Hold out the newest whole quarters for threshold calibration."""
    times = np.asarray(sample_times).astype("datetime64[us]", copy=False)
    if times.size != labels.size:
        raise ValueError("sample times and labels have different lengths")
    if np.any(times[1:] < times[:-1]):
        raise ValueError("quarter holdout requires time-sorted training data")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train-ratio must be inside (0, 1)")
    if purge_hours < 0:
        raise ValueError("purge-hours cannot be negative")

    codes = quarter_codes(times)
    available_codes = np.unique(codes)
    total_quarters = int(available_codes.size)
    if total_quarters < 3:
        raise ValueError("at least three historical quarters are required")

    train_quarters = math.floor(total_quarters * train_ratio)
    train_quarters = min(max(train_quarters, 1), total_quarters - 1)
    calibration_codes = available_codes[train_quarters:]
    calibration_start = int(
        np.searchsorted(codes, calibration_codes[0], side="left")
    )
    calibration_end = int(
        np.searchsorted(codes, calibration_codes[-1], side="right")
    )
    cutoff = times[calibration_start] - np.timedelta64(purge_hours, "h")
    train_end = int(np.searchsorted(times, cutoff, side="left"))
    if train_end == 0:
        raise ValueError("no training rows remain before the purge boundary")

    train_labels = labels[:train_end]
    calibration_labels = labels[calibration_start:calibration_end]
    if np.unique(train_labels).size != 2:
        raise ValueError("quarter training split does not contain both classes")
    if np.unique(calibration_labels).size != 2:
        raise ValueError("quarter calibration split does not contain both classes")

    training_codes = available_codes[:train_quarters]
    return QuarterHoldoutPlan(
        total_quarters=total_quarters,
        train_ratio_requested=train_ratio,
        training_periods=tuple(quarter_label(int(code)) for code in training_codes),
        calibration_periods=tuple(
            quarter_label(int(code)) for code in calibration_codes
        ),
        train_quarters=train_quarters,
        calibration_quarters=total_quarters - train_quarters,
        train_end=train_end,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        purge_rows=calibration_start - train_end,
        purge_hours=purge_hours,
        train_rows=int(train_labels.size),
        train_positives=int(train_labels.sum()),
        calibration_rows=int(calibration_labels.size),
        calibration_positives=int(calibration_labels.sum()),
        actual_train_quarter_ratio=train_quarters / total_quarters,
        calibration_start_time=str(times[calibration_start]),
        calibration_end_time=str(times[calibration_end - 1]),
    )


def quarter_metric_rows(
    sample_times: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    selected_threshold: float,
) -> list[dict[str, Any]]:
    times = np.asarray(sample_times).astype("datetime64[us]", copy=False)
    codes = quarter_codes(times)
    rows: list[dict[str, Any]] = []
    for code in np.unique(codes):
        mask = codes == code
        quarter_labels = labels[mask]
        quarter_probabilities = probabilities[mask]
        fixed = classification_metrics(
            quarter_labels, quarter_probabilities, 0.5
        )
        selected = classification_metrics(
            quarter_labels,
            quarter_probabilities,
            selected_threshold,
        )
        rows.append(
            {
                "period": quarter_label(int(code)),
                "rows": int(quarter_labels.size),
                "positives": int(quarter_labels.sum()),
                "positive_rate": float(quarter_labels.mean()),
                "precision_at_0_5": fixed["precision"],
                "recall_at_0_5": fixed["recall"],
                "f1_at_0_5": fixed["f1"],
                "precision_at_selected_threshold": selected["precision"],
                "recall_at_selected_threshold": selected["recall"],
                "f1_at_selected_threshold": selected["f1"],
            }
        )
    return rows


def slice_identifiers(
    identifiers: dict[str, np.ndarray],
    start: int,
    end: int,
) -> dict[str, np.ndarray]:
    return {
        name: values[start:end] for name, values in identifiers.items()
    }


def write_holdout_summary(
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = write_summary(output_dir, rows)
    original_reference = [
        float(row["original_full_history_f1_at_0_5"]) for row in rows
    ]
    holdout_fixed = [float(row["baseline_f1_at_0_5"]) for row in rows]
    summary.update(
        {
            "primary_comparison": (
                "same_quarter_holdout_model_threshold_0_5_vs_"
                "selected_threshold"
            ),
            "baseline_metric_definition": (
                "quarter_holdout_model_at_threshold_0_5"
            ),
            "original_full_history_model_is_reference_only": True,
            "original_full_history_f1_at_0_5_mean": fmean(
                original_reference
            ),
            "holdout_model_f1_at_0_5_minus_original_reference_mean": (
                fmean(holdout_fixed) - fmean(original_reference)
            ),
        }
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def tune_fold(
    fold_number: int,
    baseline_result_dir: Path,
    output_dir: Path,
    train_ratio: float,
    purge_hours: int,
    jobs: int,
) -> dict[str, Any]:
    baseline_fold_dir = baseline_result_dir / f"fold_{fold_number:02d}"
    model_ready_dir = baseline_fold_dir / "model_ready"
    train_path = model_ready_dir / "train_features.parquet"
    test_path = model_ready_dir / "validation_features.parquet"
    baseline_model_dir = baseline_fold_dir / "lightgbm"
    baseline_model_path = baseline_model_dir / "lightgbm.joblib"
    baseline_metrics_path = baseline_model_dir / "metrics.json"
    for path in (
        train_path,
        test_path,
        baseline_model_path,
        baseline_metrics_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing quarter-holdout input: {path}")

    baseline_metrics = load_json(baseline_metrics_path)
    baseline_artifact = joblib.load(baseline_model_path)
    feature_columns = list(baseline_artifact["feature_columns"])
    del baseline_artifact
    if len(feature_columns) != int(baseline_metrics["features"]["used_count"]):
        raise RuntimeError("baseline feature count does not match metrics")

    connection = duckdb.connect()
    try:
        train_matrix, train_labels, train_identifiers = load_dataset(
            connection, train_path, feature_columns
        )
        test_matrix, test_labels, test_identifiers = load_dataset(
            connection, test_path, feature_columns
        )
    finally:
        connection.close()

    plan = build_quarter_holdout_plan(
        train_identifiers["sample_time"],
        train_labels,
        train_ratio,
        purge_hours,
    )
    parameters = candidate_parameters(
        dict(baseline_metrics["parameters"]),
        WEIGHT_CANDIDATES[0],
        jobs,
    )
    model = LGBMClassifier(**parameters)
    model.fit(train_matrix[: plan.train_end], train_labels[: plan.train_end])

    calibration_matrix = train_matrix[
        plan.calibration_start : plan.calibration_end
    ]
    calibration_labels = train_labels[
        plan.calibration_start : plan.calibration_end
    ]
    calibration_probabilities = model.predict_proba(calibration_matrix)[:, 1]
    calibration_fixed = classification_metrics(
        calibration_labels, calibration_probabilities, 0.5
    )
    (
        selected_threshold,
        calibration_selected,
        candidate_rows,
    ) = select_f1_threshold(calibration_labels, calibration_probabilities)

    test_probabilities = model.predict_proba(test_matrix)[:, 1]
    test_fixed = classification_metrics(test_labels, test_probabilities, 0.5)
    test_selected = classification_metrics(
        test_labels,
        test_probabilities,
        selected_threshold,
    )
    test_probability_metrics = probability_metrics(
        test_labels, test_probabilities
    )
    outer_period = validation_period(
        np.asarray(test_identifiers["sample_time"]).astype("datetime64[us]")
    )

    calibration_times = train_identifiers["sample_time"][
        plan.calibration_start : plan.calibration_end
    ]
    per_quarter_rows = quarter_metric_rows(
        calibration_times,
        calibration_labels,
        calibration_probabilities,
        selected_threshold,
    )
    fold_dir = output_dir / f"fold_{fold_number:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    write_rows(fold_dir / "threshold_candidates_top100.csv", candidate_rows)
    write_rows(fold_dir / "calibration_quarter_metrics.csv", per_quarter_rows)
    write_predictions(
        fold_dir / "calibration_predictions.csv",
        slice_identifiers(
            train_identifiers,
            plan.calibration_start,
            plan.calibration_end,
        ),
        calibration_labels,
        calibration_probabilities,
        selected_threshold,
    )
    write_predictions(
        fold_dir / "test_predictions.csv",
        test_identifiers,
        test_labels,
        test_probabilities,
        selected_threshold,
    )

    original_full_history_fixed = baseline_metrics["threshold_0_5"]
    metrics = {
        "fold": fold_number,
        "test_period": outer_period,
        "selection": {
            "primary_metric": "calibration_f1",
            "selected_threshold": selected_threshold,
            "tie_break_order": ["precision", "recall", "higher_threshold"],
            "quarter_holdout_plan": asdict(plan),
            "uses_outer_test_labels_for_selection": False,
        },
        "controlled_variables": {
            "uses_existing_processed_features": True,
            "regenerates_features": False,
            "same_feature_columns_as_original_baseline": True,
            "same_tree_parameters_as_original_baseline": True,
            "same_class_weight_balanced": True,
            "fixed_and_selected_threshold_use_same_holdout_model": True,
        },
        "known_limitations": {
            "preprocessing_profiles_used_full_historical_fold": True,
            "preprocessing_profiles_use_labels": False,
            "holdout_model_uses_fewer_training_quarters_than_original": True,
        },
        "model_parameters": parameters,
        "calibration": {
            "rows": int(calibration_labels.size),
            "positives": int(calibration_labels.sum()),
            "positive_rate": float(calibration_labels.mean()),
            "threshold_0_5": calibration_fixed,
            "selected_threshold": calibration_selected,
            "probability_metrics": probability_metrics(
                calibration_labels, calibration_probabilities
            ),
            "quarter_metrics_path": str(
                (fold_dir / "calibration_quarter_metrics.csv").resolve()
            ),
        },
        "outer_test_same_holdout_model": {
            "rows": int(test_labels.size),
            "positives": int(test_labels.sum()),
            "positive_rate": float(test_labels.mean()),
            "threshold_0_5": test_fixed,
            "selected_threshold": test_selected,
            "probability_metrics": test_probability_metrics,
        },
        "original_full_history_model_reference": {
            "threshold_0_5": original_full_history_fixed,
            "probability_metrics": baseline_metrics["probability_metrics"],
        },
        "f1_absolute_change": (
            float(test_selected["f1"]) - float(test_fixed["f1"])
        ),
        "baseline_model_path": str(baseline_model_path.resolve()),
    }
    metrics_path = fold_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (fold_dir / "threshold_config.json").write_text(
        json.dumps(
            {
                "model_path": str(
                    (fold_dir / "quarter_holdout_lightgbm.joblib").resolve()
                ),
                "threshold": selected_threshold,
                "selected_without_outer_test_labels": True,
                "training_periods": list(plan.training_periods),
                "calibration_periods": list(plan.calibration_periods),
                "test_period": outer_period,
                "metrics_path": str(metrics_path.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "default_threshold": 0.5,
            "selected_threshold": selected_threshold,
            "quarter_holdout_plan": asdict(plan),
            "preprocessing_metadata": str(
                (model_ready_dir / "preprocessing_metadata.json").resolve()
            ),
        },
        fold_dir / "quarter_holdout_lightgbm.joblib",
    )

    row = {
        "fold": fold_number,
        "validation_period": outer_period,
        "calibration_period": "|".join(plan.calibration_periods),
        "total_historical_quarters": plan.total_quarters,
        "train_quarters": plan.train_quarters,
        "calibration_quarters": plan.calibration_quarters,
        "actual_train_quarter_ratio": plan.actual_train_quarter_ratio,
        "train_rows": plan.train_rows,
        "train_positives": plan.train_positives,
        "calibration_rows": plan.calibration_rows,
        "calibration_positives": plan.calibration_positives,
        "selected_threshold": selected_threshold,
        "calibration_precision_at_0_5": calibration_fixed["precision"],
        "calibration_recall_at_0_5": calibration_fixed["recall"],
        "calibration_f1_at_0_5": calibration_fixed["f1"],
        "calibration_precision_at_selected_threshold": calibration_selected[
            "precision"
        ],
        "calibration_recall_at_selected_threshold": calibration_selected[
            "recall"
        ],
        "calibration_f1_at_selected_threshold": calibration_selected["f1"],
        "baseline_precision_at_0_5": test_fixed["precision"],
        "experiment_precision_at_selected_threshold": test_selected["precision"],
        "precision_absolute_change": (
            float(test_selected["precision"]) - float(test_fixed["precision"])
        ),
        "baseline_recall_at_0_5": test_fixed["recall"],
        "experiment_recall_at_selected_threshold": test_selected["recall"],
        "recall_absolute_change": (
            float(test_selected["recall"]) - float(test_fixed["recall"])
        ),
        "baseline_f1_at_0_5": test_fixed["f1"],
        "experiment_f1_at_selected_threshold": test_selected["f1"],
        "f1_absolute_change": metrics["f1_absolute_change"],
        "baseline_predicted_positives": test_fixed["predicted_positives"],
        "experiment_predicted_positives": test_selected["predicted_positives"],
        "original_full_history_f1_at_0_5": original_full_history_fixed["f1"],
        "metrics_path": str(metrics_path.resolve()),
    }
    print(
        f"Fold {fold_number:02d}: quarters "
        f"{plan.train_quarters}/{plan.calibration_quarters}, "
        f"threshold={selected_threshold:.6f}; holdout-model test F1 "
        f"{float(test_fixed['f1']):.4f} -> {float(test_selected['f1']):.4f}; "
        f"original-full-history reference={float(original_full_history_fixed['f1']):.4f}"
    )
    del model, train_matrix, test_matrix
    gc.collect()
    return row


def run_experiment(
    baseline_result_dir: Path,
    output_dir: Path,
    start_fold: int,
    max_folds: int,
    train_ratio: float,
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
        raise ValueError("no outer folds are available")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(output_dir)
    requested_folds = sorted(
        set(folds).union(int(row["fold"]) for row in rows)
    )
    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "status": "running",
        "experiment": "lightgbm_whole_quarter_holdout_threshold",
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_folds": requested_folds,
        "previously_completed_folds": [int(row["fold"]) for row in rows],
        "train_ratio_requested": train_ratio,
        "quarter_rounding": "floor_train_quarters",
        "purge_hours": purge_hours,
        "class_weight_fixed_at": "balanced",
        "threshold_selection_metric": "pooled_calibration_f1",
        "uses_existing_processed_features": True,
        "regenerates_features": False,
        "uses_outer_test_labels_for_selection": False,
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
                train_ratio,
                purge_hours,
                jobs,
            )
            rows = merge_fold_row(rows, row)
            write_rows(output_dir / "fold_metrics.csv", rows)
            write_holdout_summary(output_dir, rows)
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
        description="Tune F1 threshold with a whole-quarter 80/20 holdout"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_threshold_quarter_holdout"),
    )
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=1)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--purge-hours", type=int, default=48)
    parser.add_argument("--jobs", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_fold < 1 or args.max_folds < 1:
        raise ValueError("start-fold and max-folds must be positive")
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("train-ratio must be inside (0, 1)")
    if args.purge_hours < 0:
        raise ValueError("purge-hours cannot be negative")
    run_experiment(
        baseline_result_dir=args.baseline_result_dir,
        output_dir=args.output_dir,
        start_fold=args.start_fold,
        max_folds=args.max_folds,
        train_ratio=args.train_ratio,
        purge_hours=args.purge_hours,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
