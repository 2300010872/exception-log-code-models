"""在季度滚动折上验证派生特征，保持基线训练流程不变。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from preprocess_features import DERIVED_NUMERIC_COLUMNS
from rolling_preprocess import preprocess_fold
from train_lightgbm import train_lightgbm


FEATURE_PROFILES = {
    "temporal_v1": DERIVED_NUMERIC_COLUMNS,
    "compact_v2": (
        "exception_ratio_1h_in_48h",
        "exception_log_rate_change_12h_vs_previous_12h",
        "exception_type_density_48h",
    ),
}


def available_folds(baseline_result_dir: Path) -> list[int]:
    return sorted(
        int(path.name.split("_")[1])
        for path in baseline_result_dir.glob("fold_[0-9][0-9]")
        if path.is_dir()
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_validation_period(
    baseline_result_dir: Path,
    fold_number: int,
) -> str:
    metrics_path = baseline_result_dir / "fold_model_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"找不到基线折指标：{metrics_path}")
    with metrics_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if (
                int(row["fold"]) == fold_number
                and row["model"] == "lightgbm"
            ):
                return str(row["validation_period"])
    raise RuntimeError(f"基线指标中找不到 Fold {fold_number:02d}")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_existing_rows(output_dir: Path) -> list[dict[str, Any]]:
    metrics_path = output_dir / "fold_metrics.csv"
    if not metrics_path.is_file():
        return []
    with metrics_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required = {"fold", "validation_period", "metrics_path"}
    if rows and not required.issubset(rows[0]):
        raise ValueError(f"已有特征试验指标字段不完整：{metrics_path}")
    return rows


def merge_fold_row(
    rows: list[dict[str, Any]],
    fold_row: dict[str, Any],
) -> list[dict[str, Any]]:
    fold_number = int(fold_row["fold"])
    merged = [
        row for row in rows if int(row["fold"]) != fold_number
    ]
    merged.append(fold_row)
    merged.sort(key=lambda row: int(row["fold"]))
    return merged


def run_fold(
    fold_number: int,
    baseline_result_dir: Path,
    output_dir: Path,
    min_category_count: int,
    memory_limit: str,
    threads: int,
    jobs: int,
    derived_features: tuple[str, ...],
) -> dict[str, Any]:
    baseline_fold_dir = baseline_result_dir / f"fold_{fold_number:02d}"
    raw_feature_dir = baseline_fold_dir / "raw_features"
    train_input = raw_feature_dir / "train_features.parquet"
    validation_input = raw_feature_dir / "validation_features.parquet"
    baseline_metrics_path = baseline_fold_dir / "lightgbm" / "metrics.json"
    for path in (train_input, validation_input, baseline_metrics_path):
        if not path.is_file():
            raise FileNotFoundError(f"找不到特征试验输入：{path}")

    fold_dir = output_dir / f"fold_{fold_number:02d}"
    model_ready_dir = fold_dir / "model_ready"
    preprocessing = preprocess_fold(
        train_input=train_input,
        validation_input=validation_input,
        output_dir=model_ready_dir,
        min_category_count=min_category_count,
        memory_limit=memory_limit,
        threads=threads,
        derived_feature_names=derived_features,
    )
    experiment_model_dir = fold_dir / "lightgbm"
    train_lightgbm(
        train_path=Path(preprocessing["train_path"]),
        validation_path=Path(preprocessing["validation_path"]),
        metadata_path=Path(preprocessing["metadata_path"]),
        output_dir=experiment_model_dir,
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        early_stopping_fraction=0.2,
        early_stopping_rounds=50,
        random_state=42,
        jobs=jobs,
    )

    baseline = load_json(baseline_metrics_path)
    experiment = load_json(experiment_model_dir / "metrics.json")
    baseline_fixed = baseline["threshold_0_5"]
    experiment_fixed = experiment["threshold_0_5"]
    baseline_probability = baseline["probability_metrics"]
    experiment_probability = experiment["probability_metrics"]
    experiment_metadata = load_json(
        model_ready_dir / "preprocessing_metadata.json"
    )
    missing_features = sorted(
        set(derived_features)
        - set(experiment_metadata["model_feature_columns"])
    )
    if missing_features:
        raise RuntimeError(
            f"派生特征没有全部写入模型数据：{missing_features}"
        )

    row = {
        "fold": fold_number,
        "validation_period": baseline_validation_period(
            baseline_result_dir, fold_number
        ),
        "derived_feature_count": len(derived_features),
        "baseline_feature_count": baseline["features"]["used_count"],
        "experiment_feature_count": experiment["features"]["used_count"],
        "baseline_best_iteration": baseline["early_stopping"][
            "best_iteration"
        ],
        "experiment_best_iteration": experiment["early_stopping"][
            "best_iteration"
        ],
        "baseline_f1_at_0_5": baseline_fixed["f1"],
        "experiment_f1_at_0_5": experiment_fixed["f1"],
        "f1_absolute_change": (
            experiment_fixed["f1"] - baseline_fixed["f1"]
        ),
        "baseline_precision_at_0_5": baseline_fixed["precision"],
        "experiment_precision_at_0_5": experiment_fixed["precision"],
        "baseline_recall_at_0_5": baseline_fixed["recall"],
        "experiment_recall_at_0_5": experiment_fixed["recall"],
        "baseline_average_precision": baseline_probability[
            "average_precision"
        ],
        "experiment_average_precision": experiment_probability[
            "average_precision"
        ],
        "baseline_roc_auc": baseline_probability["roc_auc"],
        "experiment_roc_auc": experiment_probability["roc_auc"],
        "baseline_diagnostic_f1": baseline[
            "diagnostic_best_validation_threshold"
        ]["f1"],
        "experiment_diagnostic_f1": experiment[
            "diagnostic_best_validation_threshold"
        ]["f1"],
        "metrics_path": str(
            (experiment_model_dir / "metrics.json").resolve()
        ),
    }
    print(
        f"Fold {fold_number:02d} 特征试验：F1 "
        f"{float(row['baseline_f1_at_0_5']):.4f} -> "
        f"{float(row['experiment_f1_at_0_5']):.4f}，"
        f"AP {float(row['baseline_average_precision']):.4f} -> "
        f"{float(row['experiment_average_precision']):.4f}"
    )
    return row


def write_summary(
    output_dir: Path,
    rows: list[dict[str, Any]],
    derived_features: tuple[str, ...],
) -> None:
    metrics = (
        "baseline_f1_at_0_5",
        "experiment_f1_at_0_5",
        "f1_absolute_change",
        "baseline_average_precision",
        "experiment_average_precision",
        "baseline_roc_auc",
        "experiment_roc_auc",
    )
    summary: dict[str, Any] = {
        "folds": len(rows),
        "derived_features": list(derived_features),
    }
    for metric in metrics:
        values = [float(row[metric]) for row in rows]
        summary[f"{metric}_mean"] = fmean(values)
        summary[f"{metric}_std"] = pstdev(values)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_experiment(
    baseline_result_dir: Path,
    output_dir: Path,
    start_fold: int,
    max_folds: int | None,
    min_category_count: int,
    memory_limit: str,
    threads: int,
    jobs: int,
    feature_profile: str,
) -> list[dict[str, Any]]:
    folds = [
        fold
        for fold in available_folds(baseline_result_dir)
        if fold >= start_fold
    ]
    if max_folds is not None:
        folds = folds[:max_folds]
    if not folds:
        raise ValueError("没有可用于特征试验的滚动折")
    derived_features = FEATURE_PROFILES[feature_profile]

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(output_dir)
    requested_folds = sorted(
        {int(row["fold"]) for row in rows}.union(folds)
    )
    manifest: dict[str, Any] = {
        "status": "running",
        "experiment": f"derived_features_{feature_profile}",
        "feature_profile": feature_profile,
        "baseline_result_dir": str(baseline_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_folds": requested_folds,
        "completed_folds": [int(row["fold"]) for row in rows],
        "derived_features": list(derived_features),
        "primary_metric": "f1_at_0_5",
        "controlled_variables": {
            "same_train_validation_rows": True,
            "same_preprocessing_rules": True,
            "same_model_search_configuration": True,
            "same_early_stopping_strategy": True,
            "only_feature_set_changes": True,
        },
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    try:
        for fold in folds:
            fold_row = run_fold(
                fold,
                baseline_result_dir,
                output_dir,
                min_category_count,
                memory_limit,
                threads,
                jobs,
                derived_features,
            )
            rows = merge_fold_row(rows, fold_row)
            write_rows(output_dir / "fold_metrics.csv", rows)
            write_summary(output_dir, rows, derived_features)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="固定训练流程，对比第一批派生特征与原基线"
    )
    parser.add_argument(
        "--baseline-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/feature_optimization_pilot"),
    )
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=1)
    parser.add_argument("--min-category-count", type=int, default=5)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--feature-profile",
        choices=tuple(FEATURE_PROFILES),
        default="temporal_v1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_fold < 1:
        raise ValueError("start-fold 必须大于等于1")
    if args.max_folds < 0:
        raise ValueError("max-folds 不能小于0")
    if args.min_category_count < 1:
        raise ValueError("min-category-count 必须大于等于1")
    if args.threads < 1:
        raise ValueError("threads 必须大于等于1")
    if args.jobs == 0:
        raise ValueError("jobs 不能等于0")
    run_experiment(
        baseline_result_dir=args.baseline_result_dir,
        output_dir=args.output_dir,
        start_fold=args.start_fold,
        max_folds=args.max_folds or None,
        min_category_count=args.min_category_count,
        memory_limit=args.memory_limit,
        threads=args.threads,
        jobs=args.jobs,
        feature_profile=args.feature_profile,
    )


if __name__ == "__main__":
    main()
