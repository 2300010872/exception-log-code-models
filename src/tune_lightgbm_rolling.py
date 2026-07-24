"""在滚动折的训练集内部调优 LightGBM，并在外部季度上评估。"""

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
from lightgbm import LGBMClassifier

from train_decision_tree import (
    best_f1_threshold,
    classification_metrics,
    load_dataset,
    load_metadata,
    probability_metrics,
    remove_zero_variance_features,
    write_feature_importance,
)
from train_lightgbm import normalized_gain_importance


@dataclass(frozen=True)
class Candidate:
    name: str
    positive_weight_factor: float
    num_leaves: int
    max_depth: int
    min_child_samples: int
    subsample: float
    colsample_bytree: float
    reg_alpha: float
    reg_lambda: float


CANDIDATES = (
    Candidate("baseline_balanced", 1.0, 15, 5, 10, 0.8, 0.8, 0.1, 1.0),
    Candidate("baseline_weight_050", 0.5, 15, 5, 10, 0.8, 0.8, 0.1, 1.0),
    Candidate("baseline_weight_025", 0.25, 15, 5, 10, 0.8, 0.8, 0.1, 1.0),
    Candidate("regularized_weight_050", 0.5, 15, 5, 50, 0.85, 0.8, 0.5, 2.0),
    Candidate("shallow_weight_050", 0.5, 7, 3, 50, 0.85, 0.9, 0.5, 2.0),
    Candidate("flexible_weight_025", 0.25, 31, 6, 30, 0.8, 0.75, 0.2, 2.0),
)


def scale_pos_weight(labels: np.ndarray, factor: float) -> float:
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("训练标签必须同时包含正负样本")
    return negatives / positives * factor


def inner_purged_time_split(
    sample_times: np.ndarray,
    labels: np.ndarray,
    validation_fraction: float,
    purge_hours: int,
) -> tuple[int, int]:
    """寻找两侧均含正负样本、带时间隔离区的内部切分。"""
    times = np.asarray(sample_times).astype("datetime64[us]", copy=False)
    if times.size != labels.size:
        raise ValueError("样本时间和标签行数不一致")
    if np.any(times[1:] < times[:-1]):
        raise ValueError("内部时间切分要求训练样本按时间升序排列")

    target_index = int(labels.size * (1.0 - validation_fraction))
    boundary_indices = np.flatnonzero(
        np.r_[True, times[1:] != times[:-1]]
    )
    candidates = sorted(
        (int(index) for index in boundary_indices if 0 < index < labels.size),
        key=lambda index: abs(index - target_index),
    )
    purge_delta = np.timedelta64(purge_hours, "h")
    for validation_start in candidates:
        purge_cutoff = times[validation_start] - purge_delta
        train_end = int(np.searchsorted(times, purge_cutoff, side="left"))
        if train_end == 0:
            continue
        if (
            np.unique(labels[:train_end]).size == 2
            and np.unique(labels[validation_start:]).size == 2
        ):
            return train_end, validation_start
    raise RuntimeError(
        "无法在训练集内部找到带隔离区且两侧均包含正负样本的时间切分"
    )


def candidate_parameters(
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
        "metric": "average_precision",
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


def tune_candidates(
    train_matrix: np.ndarray,
    train_labels: np.ndarray,
    inner_train_end: int,
    inner_validation_start: int,
    n_estimators: int,
    learning_rate: float,
    early_stopping_rounds: int,
    random_state: int,
    jobs: int,
) -> tuple[Candidate, int, float, list[dict[str, Any]]]:
    inner_train_matrix = train_matrix[:inner_train_end]
    inner_train_labels = train_labels[:inner_train_end]
    inner_validation_matrix = train_matrix[inner_validation_start:]
    inner_validation_labels = train_labels[inner_validation_start:]
    results: list[dict[str, Any]] = []

    for candidate in CANDIDATES:
        started = time.perf_counter()
        parameters = candidate_parameters(
            candidate,
            inner_train_labels,
            n_estimators,
            learning_rate,
            random_state,
            jobs,
        )
        model = LGBMClassifier(**parameters)
        model.fit(
            inner_train_matrix,
            inner_train_labels,
            eval_X=inner_validation_matrix,
            eval_y=inner_validation_labels,
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=early_stopping_rounds,
                    first_metric_only=True,
                    verbose=False,
                ),
                lgb.log_evaluation(period=0),
            ],
        )
        probabilities = model.predict_proba(inner_validation_matrix)[:, 1]
        metrics = probability_metrics(
            inner_validation_labels, probabilities
        )
        threshold, threshold_f1 = best_f1_threshold(
            inner_validation_labels, probabilities
        )
        threshold_metrics = classification_metrics(
            inner_validation_labels, probabilities, threshold
        )
        best_iteration = int(model.best_iteration_ or n_estimators)
        results.append(
            {
                **asdict(candidate),
                "scale_pos_weight": parameters["scale_pos_weight"],
                "best_iteration": best_iteration,
                "average_precision": metrics["average_precision"],
                "roc_auc": metrics["roc_auc"],
                "best_f1_threshold": threshold,
                "best_f1": threshold_f1,
                "precision_at_best_f1": threshold_metrics["precision"],
                "recall_at_best_f1": threshold_metrics["recall"],
                "predicted_positives_at_best_f1": threshold_metrics[
                    "predicted_positives"
                ],
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        del model, probabilities
        gc.collect()

    results.sort(
        key=lambda row: (
            -float(row["best_f1"]),
            -float(row["recall_at_best_f1"]),
            -float(row["precision_at_best_f1"]),
            int(row["max_depth"]),
            int(row["num_leaves"]),
            -int(row["min_child_samples"]),
            str(row["name"]),
        )
    )
    selected = results[0]
    selected_candidate = next(
        candidate
        for candidate in CANDIDATES
        if candidate.name == selected["name"]
    )
    return (
        selected_candidate,
        int(selected["best_iteration"]),
        float(selected["best_f1_threshold"]),
        results,
    )


def write_candidate_results(
    output_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    output_path: Path,
    identifiers: dict[str, np.ndarray],
    labels: np.ndarray,
    probabilities: np.ndarray,
    internal_threshold: float,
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
                "prediction_at_internal_threshold",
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
                    int(probability >= internal_threshold),
                ]
            )


def tune_fold(
    fold_number: int,
    baseline_result_dir: Path,
    output_dir: Path,
    inner_validation_fraction: float,
    n_estimators: int,
    learning_rate: float,
    early_stopping_rounds: int,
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
    inner_train_end, inner_validation_start = inner_purged_time_split(
        train_identifiers["sample_time"],
        train_labels,
        inner_validation_fraction,
        purge_hours,
    )
    print(
        f"Fold {fold_number:02d} 内部切分："
        f"训练 {inner_train_end:,} 行/"
        f"{int(train_labels[:inner_train_end].sum()):,} 正，"
        f"purge {inner_validation_start - inner_train_end:,} 行，"
        f"验证 {train_labels.size - inner_validation_start:,} 行/"
        f"{int(train_labels[inner_validation_start:].sum()):,} 正"
    )
    (
        selected_candidate,
        best_iteration,
        internal_threshold,
        candidate_results,
    ) = tune_candidates(
        train_matrix,
        train_labels,
        inner_train_end,
        inner_validation_start,
        n_estimators,
        learning_rate,
        early_stopping_rounds,
        random_state,
        jobs,
    )

    final_parameters = candidate_parameters(
        selected_candidate,
        train_labels,
        best_iteration,
        learning_rate,
        random_state,
        jobs,
    )
    final_model = LGBMClassifier(**final_parameters)
    final_model.fit(train_matrix, train_labels)
    validation_probabilities = final_model.predict_proba(
        validation_matrix
    )[:, 1]
    baseline_metrics = json.loads(
        baseline_metrics_path.read_text(encoding="utf-8")
    )
    output_fold_dir = output_dir / f"fold_{fold_number:02d}"
    output_fold_dir.mkdir(parents=True, exist_ok=True)

    fixed_metrics = classification_metrics(
        validation_labels, validation_probabilities, 0.5
    )
    internal_threshold_metrics = classification_metrics(
        validation_labels,
        validation_probabilities,
        internal_threshold,
    )
    outer_probability_metrics = probability_metrics(
        validation_labels, validation_probabilities
    )
    validation_start = str(validation_identifiers["sample_time"][0])
    validation_year = int(validation_start[:4])
    validation_month = int(validation_start[5:7])
    validation_period = (
        f"{validation_year}-Q{(validation_month - 1) // 3 + 1}"
    )
    metrics = {
        "model": "LGBMClassifier",
        "fold": fold_number,
        "selection": {
            "primary_metric": "f1",
            "early_stopping_metric": "average_precision",
            "uses_outer_validation_labels": False,
            "inner_train_rows": inner_train_end,
            "purge_rows": inner_validation_start - inner_train_end,
            "purge_hours": purge_hours,
            "inner_validation_rows": int(
                train_labels.size - inner_validation_start
            ),
            "inner_time_cutoff": str(
                train_identifiers["sample_time"][inner_validation_start]
            ),
            "selected_candidate": selected_candidate.name,
            "selected_iteration": best_iteration,
            "selected_internal_f1_threshold": internal_threshold,
            "selected_internal_f1": candidate_results[0]["best_f1"],
        },
        "selected_parameters": final_parameters,
        "train": {
            "rows": int(train_labels.size),
            "positives": int(train_labels.sum()),
            "negatives": int(train_labels.size - train_labels.sum()),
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
        "internal_selected_threshold": internal_threshold_metrics,
        "baseline": {
            "average_precision": baseline_metrics[
                "probability_metrics"
            ]["average_precision"],
            "roc_auc": baseline_metrics["probability_metrics"]["roc_auc"],
            "f1_at_0_5": baseline_metrics["threshold_0_5"]["f1"],
        },
        "candidates": candidate_results,
    }
    (output_fold_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_candidate_results(
        output_fold_dir / "candidate_metrics.csv", candidate_results
    )
    feature_importance = write_feature_importance(
        output_fold_dir / "feature_importance.csv",
        kept_columns,
        normalized_gain_importance(final_model),
    )
    metrics["top_features"] = feature_importance[:20]
    (output_fold_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_predictions(
        output_fold_dir / "validation_predictions.csv",
        validation_identifiers,
        validation_labels,
        validation_probabilities,
        internal_threshold,
    )
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": kept_columns,
            "zero_variance_dropped": dropped_columns,
            "selected_candidate": asdict(selected_candidate),
            "selected_iteration": best_iteration,
            "internal_threshold": internal_threshold,
            "preprocessing_metadata": str(metadata_path.resolve()),
        },
        output_fold_dir / "lightgbm_tuned.joblib",
    )

    row = {
        "fold": fold_number,
        "validation_period": validation_period,
        "selected_candidate": selected_candidate.name,
        "selected_iteration": best_iteration,
        "internal_threshold": internal_threshold,
        "validation_rows": int(validation_labels.size),
        "validation_positives": int(validation_labels.sum()),
        "baseline_average_precision": baseline_metrics[
            "probability_metrics"
        ]["average_precision"],
        "tuned_average_precision": outer_probability_metrics[
            "average_precision"
        ],
        "baseline_roc_auc": baseline_metrics["probability_metrics"][
            "roc_auc"
        ],
        "tuned_roc_auc": outer_probability_metrics["roc_auc"],
        "baseline_f1_at_0_5": baseline_metrics["threshold_0_5"]["f1"],
        "tuned_f1_at_0_5": fixed_metrics["f1"],
        "tuned_f1_at_internal_threshold": internal_threshold_metrics["f1"],
        "tuned_precision_at_internal_threshold": (
            internal_threshold_metrics["precision"]
        ),
        "tuned_recall_at_internal_threshold": (
            internal_threshold_metrics["recall"]
        ),
        "metrics_path": str((output_fold_dir / "metrics.json").resolve()),
    }
    print(
        f"Fold {fold_number:02d}: {selected_candidate.name}, "
        f"iteration={best_iteration}, threshold={internal_threshold:.6f}, "
        f"F1 {row['baseline_f1_at_0_5']:.4f} -> "
        f"{row['tuned_f1_at_internal_threshold']:.4f}, "
        f"AP={row['tuned_average_precision']:.4f}"
    )
    del final_model, train_matrix, validation_matrix
    gc.collect()
    return row


def write_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    metric_names = (
        "baseline_average_precision",
        "tuned_average_precision",
        "baseline_roc_auc",
        "tuned_roc_auc",
        "baseline_f1_at_0_5",
        "tuned_f1_at_0_5",
        "tuned_f1_at_internal_threshold",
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


def available_folds(baseline_result_dir: Path) -> list[int]:
    folds: list[int] = []
    for path in baseline_result_dir.glob("fold_[0-9][0-9]"):
        if path.is_dir():
            folds.append(int(path.name.split("_")[1]))
    return sorted(folds)


def run_tuning(
    baseline_result_dir: Path,
    output_dir: Path,
    start_fold: int,
    max_folds: int | None,
    inner_validation_fraction: float,
    n_estimators: int,
    learning_rate: float,
    early_stopping_rounds: int,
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
        raise ValueError("没有可用于调优的滚动折")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for fold in folds:
        rows.append(
            tune_fold(
                fold,
                baseline_result_dir,
                output_dir,
                inner_validation_fraction,
                n_estimators,
                learning_rate,
                early_stopping_rounds,
                purge_hours,
                random_state,
                jobs,
            )
        )
        write_rows(output_dir / "fold_metrics.csv", rows)
        write_summary(output_dir, rows)
    manifest = {
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "folds": folds,
        "inner_validation_fraction": inner_validation_fraction,
        "purge_hours": purge_hours,
        "selection_metric": "f1",
        "early_stopping_metric": "average_precision",
        "candidate_count": len(CANDIDATES),
        "candidates": [asdict(candidate) for candidate in CANDIDATES],
        "uses_outer_validation_labels_for_selection": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用训练集内部时间验证调优滚动折 LightGBM"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_tuning_f1_pilot"),
    )
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=3)
    parser.add_argument("--inner-validation-fraction", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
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
    if not 0.0 < args.inner_validation_fraction < 1.0:
        raise ValueError("inner-validation-fraction 必须位于0和1之间")
    if args.n_estimators < 1:
        raise ValueError("n-estimators 必须大于等于1")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate 必须大于0")
    if args.early_stopping_rounds < 1:
        raise ValueError("early-stopping-rounds 必须大于等于1")
    if args.purge_hours < 0:
        raise ValueError("purge-hours 不能小于0")
    if args.jobs == 0:
        raise ValueError("jobs 不能等于0")
    run_tuning(
        baseline_result_dir=args.baseline_result_dir,
        output_dir=args.output_dir,
        start_fold=args.start_fold,
        max_folds=args.max_folds or None,
        inner_validation_fraction=args.inner_validation_fraction,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        early_stopping_rounds=args.early_stopping_rounds,
        purge_hours=args.purge_hours,
        random_state=args.random_state,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
