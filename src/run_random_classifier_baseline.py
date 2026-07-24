"""在季度滚动折上运行按训练集类别比例抽样的随机分类基线。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def available_folds(result_dir: Path) -> list[int]:
    return sorted(
        int(path.name.split("_")[1])
        for path in result_dir.glob("fold_[0-9][0-9]")
        if path.is_dir()
    )


def load_labels(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"找不到标签数据：{path}")
    connection = duckdb.connect()
    try:
        result = connection.execute(
            f"""
            SELECT nc_down_label
            FROM read_parquet({sql_string(path.resolve())})
            ORDER BY sample_time, nc_ip
            """
        ).fetchnumpy()
    finally:
        connection.close()
    labels = np.asarray(
        np.ma.filled(result["nc_down_label"], 0), dtype=np.int8
    )
    if labels.size == 0 or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(f"{path} 的标签不是非空二分类标签")
    return labels


def load_comparison_metrics(
    result_dir: Path,
) -> dict[int, dict[str, Any]]:
    metrics_path = result_dir / "fold_model_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"找不到现有模型指标：{metrics_path}")
    comparison: dict[int, dict[str, Any]] = {}
    with metrics_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["model"] != "lightgbm":
                continue
            fold = int(row["fold"])
            comparison[fold] = {
                "validation_period": row["validation_period"],
                "lightgbm_precision_at_0_5": float(
                    row["precision_at_0_5"]
                ),
                "lightgbm_recall_at_0_5": float(row["recall_at_0_5"]),
                "lightgbm_f1_at_0_5": float(row["f1_at_0_5"]),
            }
    return comparison


def metrics_from_counts(
    true_negative: int,
    false_positive: int,
    false_negative: int,
    true_positive: int,
) -> dict[str, Any]:
    predicted_positive = true_positive + false_positive
    actual_positive = true_positive + false_negative
    precision = (
        true_positive / predicted_positive if predicted_positive else 0.0
    )
    recall = true_positive / actual_positive if actual_positive else 0.0
    denominator = precision + recall
    f1 = 2.0 * precision * recall / denominator if denominator else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_positives": predicted_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    positive_labels = labels == 1
    positive_predictions = predictions == 1
    true_positive = int(np.count_nonzero(positive_labels & positive_predictions))
    false_positive = int(
        np.count_nonzero(~positive_labels & positive_predictions)
    )
    false_negative = int(
        np.count_nonzero(positive_labels & ~positive_predictions)
    )
    true_negative = int(
        np.count_nonzero(~positive_labels & ~positive_predictions)
    )
    return metrics_from_counts(
        true_negative,
        false_positive,
        false_negative,
        true_positive,
    )


def summarize(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_p025": float(np.quantile(values, 0.025)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p975": float(np.quantile(values, 0.975)),
    }


def simulate_fold(
    fold: int,
    train_labels: np.ndarray,
    validation_labels: np.ndarray,
    repeats: int,
    random_state: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    train_rate = float(train_labels.mean())
    validation_rate = float(validation_labels.mean())
    rng = np.random.default_rng(random_state + fold * 100_003)
    repeat_rows: list[dict[str, Any]] = []
    metric_values = {
        "precision": np.empty(repeats, dtype=np.float64),
        "recall": np.empty(repeats, dtype=np.float64),
        "f1": np.empty(repeats, dtype=np.float64),
    }
    fixed_metrics: dict[str, Any] | None = None

    for repeat in range(repeats):
        predictions = (
            rng.random(validation_labels.size) < train_rate
        ).astype(np.int8)
        metrics = classification_metrics(validation_labels, predictions)
        if repeat == 0:
            fixed_metrics = metrics
        for name in metric_values:
            metric_values[name][repeat] = float(metrics[name])
        repeat_rows.append(
            {
                "fold": fold,
                "repeat": repeat + 1,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "predicted_positives": metrics["predicted_positives"],
                "true_negative": metrics["true_negative"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "true_positive": metrics["true_positive"],
            }
        )

    if fixed_metrics is None:
        raise RuntimeError("随机分类没有产生重复试验结果")
    theoretical_f1 = (
        2.0 * train_rate * validation_rate
        / (train_rate + validation_rate)
        if train_rate + validation_rate
        else 0.0
    )
    fold_summary = {
        "fold": fold,
        "train_rows": int(train_labels.size),
        "train_positives": int(train_labels.sum()),
        "train_positive_rate": train_rate,
        "validation_rows": int(validation_labels.size),
        "validation_positives": int(validation_labels.sum()),
        "validation_positive_rate": validation_rate,
        "random_positive_probability": train_rate,
        "theoretical_precision_approx": validation_rate,
        "theoretical_recall": train_rate,
        "theoretical_f1_approx": theoretical_f1,
        "fixed_run_precision": fixed_metrics["precision"],
        "fixed_run_recall": fixed_metrics["recall"],
        "fixed_run_f1": fixed_metrics["f1"],
        "fixed_run_predicted_positives": fixed_metrics[
            "predicted_positives"
        ],
        "fixed_run_true_negative": fixed_metrics["true_negative"],
        "fixed_run_false_positive": fixed_metrics["false_positive"],
        "fixed_run_false_negative": fixed_metrics["false_negative"],
        "fixed_run_true_positive": fixed_metrics["true_positive"],
        **summarize(metric_values["precision"], "precision"),
        **summarize(metric_values["recall"], "recall"),
        **summarize(metric_values["f1"], "f1"),
    }
    return fold_summary, repeat_rows, metric_values


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"不能写入空结果：{path}")
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    output_path: Path,
    fold_rows: list[dict[str, Any]],
    overall: dict[str, Any],
) -> None:
    lines = [
        "# 随机分类季度滚动基线",
        "",
        "随机分类器不读取任何特征；每个验证样本以该折训练集正样本率为概率随机预测为正类。",
        "",
        "| 折 | 验证季度 | 训练正类率 | 验证正类率 | 随机Precision | 随机Recall | 随机F1 | LightGBM F1 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in fold_rows:
        lines.append(
            f"| {row['fold']} | {row['validation_period']} | "
            f"{row['train_positive_rate']:.4%} | "
            f"{row['validation_positive_rate']:.4%} | "
            f"{row['precision_mean']:.4f} | {row['recall_mean']:.4f} | "
            f"{row['f1_mean']:.4f} | {row['lightgbm_f1_at_0_5']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 十折宏平均",
            "",
            f"- 随机 Precision：{overall['macro_precision_mean']:.6f}",
            f"- 随机 Recall：{overall['macro_recall_mean']:.6f}",
            f"- 随机 F1：{overall['macro_f1_mean']:.6f}",
            f"- LightGBM Precision：{overall['lightgbm_macro_precision']:.6f}",
            f"- LightGBM Recall：{overall['lightgbm_macro_recall']:.6f}",
            f"- LightGBM F1：{overall['lightgbm_macro_f1']:.6f}",
            "",
            "低正样本季度可能在单次随机试验中没有命中正样本，因此正式比较使用重复试验的十折宏平均分布。",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_baseline(
    rolling_result_dir: Path,
    output_dir: Path,
    repeats: int,
    random_state: int,
) -> dict[str, Any]:
    folds = available_folds(rolling_result_dir)
    if not folds:
        raise ValueError(f"没有找到季度滚动折：{rolling_result_dir}")
    comparison = load_comparison_metrics(rolling_result_dir)
    missing_comparison = sorted(set(folds) - set(comparison))
    if missing_comparison:
        raise ValueError(f"缺少 LightGBM 对照指标：{missing_comparison}")

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, Any]] = []
    all_repeat_rows: list[dict[str, Any]] = []
    values_by_fold: dict[str, list[np.ndarray]] = {
        "precision": [],
        "recall": [],
        "f1": [],
    }
    for fold in folds:
        model_ready_dir = (
            rolling_result_dir / f"fold_{fold:02d}" / "model_ready"
        )
        train_labels = load_labels(model_ready_dir / "train_features.parquet")
        validation_labels = load_labels(
            model_ready_dir / "validation_features.parquet"
        )
        fold_summary, repeat_rows, metric_values = simulate_fold(
            fold,
            train_labels,
            validation_labels,
            repeats,
            random_state,
        )
        fold_summary.update(comparison[fold])
        fold_summary["f1_multiple_vs_random"] = (
            float(fold_summary["lightgbm_f1_at_0_5"])
            / float(fold_summary["f1_mean"])
            if float(fold_summary["f1_mean"]) > 0
            else None
        )
        fold_rows.append(fold_summary)
        all_repeat_rows.extend(repeat_rows)
        for metric in values_by_fold:
            values_by_fold[metric].append(metric_values[metric])
        print(
            f"Fold {fold:02d} {fold_summary['validation_period']}："
            f"随机 Precision={fold_summary['precision_mean']:.4f}，"
            f"Recall={fold_summary['recall_mean']:.4f}，"
            f"F1={fold_summary['f1_mean']:.4f}"
        )

    macro_values = {
        metric: np.vstack(values).mean(axis=0)
        for metric, values in values_by_fold.items()
    }
    overall: dict[str, Any] = {
        "strategy": "stratified_by_training_positive_rate",
        "folds": len(folds),
        "repeats": repeats,
        "random_state": random_state,
    }
    for metric, values in macro_values.items():
        overall.update(summarize(values, f"macro_{metric}"))
    for metric in ("precision", "recall", "f1"):
        overall[f"lightgbm_macro_{metric}"] = float(
            np.mean(
                [
                    row[f"lightgbm_{metric}_at_0_5"]
                    for row in fold_rows
                ]
            )
        )
    overall["lightgbm_f1_multiple_vs_random"] = (
        overall["lightgbm_macro_f1"] / overall["macro_f1_mean"]
        if overall["macro_f1_mean"] > 0
        else None
    )

    write_csv(output_dir / "fold_metrics.csv", fold_rows)
    write_csv(output_dir / "simulation_metrics.csv", all_repeat_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "status": "completed",
        "rolling_result_dir": str(rolling_result_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "strategy": "stratified_by_training_positive_rate",
        "uses_features": False,
        "uses_training_labels_for_positive_probability": True,
        "uses_validation_labels_only_for_evaluation": True,
        "folds": folds,
        "repeats": repeats,
        "random_state": random_state,
        "primary_metric": "macro_f1_mean",
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(output_dir / "report.md", fold_rows, overall)
    print(
        f"十折随机宏平均：Precision={overall['macro_precision_mean']:.6f}，"
        f"Recall={overall['macro_recall_mean']:.6f}，"
        f"F1={overall['macro_f1_mean']:.6f}"
    )
    print(f"结果目录：{output_dir.resolve()}")
    return overall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行按训练集类别比例抽样的季度滚动随机分类基线"
    )
    parser.add_argument(
        "--rolling-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/random_classifier_baseline"),
    )
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("repeats 必须大于等于1")
    run_baseline(
        rolling_result_dir=args.rolling_result_dir,
        output_dir=args.output_dir,
        repeats=args.repeats,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
