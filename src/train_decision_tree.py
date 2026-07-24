"""训练并评估一个可解释的决策树二分类基线。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier, export_text


IDENTIFIER_COLUMNS = (
    "sample_id",
    "nc_ip",
    "sample_time",
    "nc_down_label",
)


def sql_string(value: str | Path) -> str:
    """把路径或文本转换为 DuckDB 字符串字面量。"""
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    """把列名转换为 DuckDB 标识符。"""
    return '"' + value.replace('"', '""') + '"'


def load_metadata(metadata_path: Path) -> dict[str, Any]:
    """读取预处理元数据与模型特征列。"""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到预处理元数据：{metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_columns = metadata.get("model_feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("预处理元数据中缺少 model_feature_columns")
    return metadata


def load_dataset(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """从 Parquet 加载模型矩阵、标签与样本标识。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型特征文件：{path}")
    selected_columns = [*IDENTIFIER_COLUMNS, *feature_columns]
    query_columns = ", ".join(
        sql_identifier(column) for column in selected_columns
    )
    result = connection.execute(
        f"""
        SELECT {query_columns}
        FROM read_parquet({sql_string(path.resolve())})
        ORDER BY sample_time, nc_ip
        """
    ).fetchnumpy()
    matrix = np.column_stack(
        [result[column] for column in feature_columns]
    ).astype(np.float32, copy=False)
    labels = result["nc_down_label"].astype(np.int8, copy=False)
    identifiers = {
        column: result[column] for column in IDENTIFIER_COLUMNS[:-1]
    }
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path} 中的模型特征包含 NaN 或无穷值")
    if np.unique(labels).size != 2:
        raise ValueError(f"{path} 没有同时包含正样本和负样本")
    return matrix, labels, identifiers


def remove_zero_variance_features(
    train_matrix: np.ndarray,
    validation_matrix: np.ndarray,
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """仅根据训练集删除恒定特征。"""
    keep_mask = np.ptp(train_matrix, axis=0) > 0
    kept_columns = [
        column for column, keep in zip(feature_columns, keep_mask) if keep
    ]
    dropped_columns = [
        column for column, keep in zip(feature_columns, keep_mask) if not keep
    ]
    if not kept_columns:
        raise RuntimeError("删除零方差列后没有可用于训练的特征")
    return (
        train_matrix[:, keep_mask],
        validation_matrix[:, keep_mask],
        kept_columns,
        dropped_columns,
    )


def best_f1_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    """计算验证集上的最佳 F1 阈值，仅用于诊断。"""
    precision, recall, thresholds = precision_recall_curve(
        labels, probabilities
    )
    if thresholds.size == 0:
        return 0.5, 0.0
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = int(np.argmax(scores))
    return float(thresholds[best_index]), float(scores[best_index])


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """计算指定阈值下的分类指标。"""
    predictions = (probabilities >= threshold).astype(np.int8)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "predicted_positives": int(predictions.sum()),
        "confusion_matrix": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
    }


def probability_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """计算不依赖单一分类阈值的概率指标。"""
    return {
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def write_predictions(
    output_path: Path,
    identifiers: dict[str, np.ndarray],
    labels: np.ndarray,
    probabilities: np.ndarray,
    diagnostic_threshold: float,
) -> None:
    """保存验证集概率与两个阈值下的预测结果。"""
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sample_id",
                "nc_ip",
                "sample_time",
                "nc_down_label",
                "positive_probability",
                "prediction_at_0_5",
                "prediction_at_diagnostic_threshold",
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
                    int(probability >= diagnostic_threshold),
                ]
            )


def write_feature_importance(
    output_path: Path,
    feature_columns: list[str],
    importances: np.ndarray,
) -> list[dict[str, Any]]:
    """保存并返回按重要性降序排列的特征。"""
    ranked = sorted(
        zip(feature_columns, importances),
        key=lambda item: (-float(item[1]), item[0]),
    )
    rows = [
        {
            "rank": index,
            "feature": feature,
            "importance": float(importance),
        }
        for index, (feature, importance) in enumerate(ranked, start=1)
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["rank", "feature", "importance"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def train_decision_tree(
    train_path: Path,
    validation_path: Path,
    metadata_path: Path,
    output_dir: Path,
    max_depth: int,
    min_samples_leaf: int,
    min_samples_split: int,
    random_state: int,
) -> None:
    """训练决策树并保存评估结果、模型、规则和重要性。"""
    metadata = load_metadata(metadata_path)
    feature_columns = list(metadata["model_feature_columns"])
    connection = duckdb.connect()
    try:
        train_matrix, train_labels, _ = load_dataset(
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

    model = DecisionTreeClassifier(
        criterion="gini",
        splitter="best",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
    )
    model.fit(train_matrix, train_labels)
    validation_probabilities = model.predict_proba(validation_matrix)[:, 1]
    diagnostic_threshold, diagnostic_f1 = best_f1_threshold(
        validation_labels, validation_probabilities
    )
    metrics = {
        "model": "DecisionTreeClassifier",
        "versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "parameters": model.get_params(),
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
        "tree": {
            "depth": int(model.get_depth()),
            "leaves": int(model.get_n_leaves()),
        },
        "probability_metrics": probability_metrics(
            validation_labels, validation_probabilities
        ),
        "threshold_0_5": classification_metrics(
            validation_labels, validation_probabilities, 0.5
        ),
        "diagnostic_best_validation_threshold": {
            **classification_metrics(
                validation_labels,
                validation_probabilities,
                diagnostic_threshold,
            ),
            "search_best_f1": diagnostic_f1,
            "warning": (
                "该阈值使用验证集标签选择，只用于诊断，不是无偏评估。"
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_importance = write_feature_importance(
        output_dir / "feature_importance.csv",
        kept_columns,
        model.feature_importances_,
    )
    metrics["top_features"] = feature_importance[:20]
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_predictions(
        output_dir / "validation_predictions.csv",
        validation_identifiers,
        validation_labels,
        validation_probabilities,
        diagnostic_threshold,
    )
    (output_dir / "tree_rules.txt").write_text(
        export_text(
            model,
            feature_names=kept_columns,
            decimals=6,
            show_weights=True,
        ),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": model,
            "feature_columns": kept_columns,
            "zero_variance_dropped": dropped_columns,
            "default_threshold": 0.5,
            "diagnostic_threshold": diagnostic_threshold,
            "preprocessing_metadata": str(metadata_path.resolve()),
        },
        output_dir / "decision_tree.joblib",
    )

    default_metrics = metrics["threshold_0_5"]
    diagnostic_metrics = metrics["diagnostic_best_validation_threshold"]
    print(
        f"训练样本：{train_labels.size:,}，验证样本：{validation_labels.size:,}"
    )
    print(
        f"输入特征：{len(feature_columns):,}，使用特征：{len(kept_columns):,}，"
        f"删除零方差：{len(dropped_columns):,}"
    )
    print(f"树深度：{model.get_depth()}，叶节点：{model.get_n_leaves()}")
    print(
        "阈值 0.5："
        f"Precision={default_metrics['precision']:.4f}，"
        f"Recall={default_metrics['recall']:.4f}，"
        f"F1={default_metrics['f1']:.4f}"
    )
    print(
        "验证集最佳阈值诊断："
        f"threshold={diagnostic_metrics['threshold']:.6f}，"
        f"F1={diagnostic_metrics['f1']:.4f}"
    )
    print(
        "概率指标："
        f"AP={metrics['probability_metrics']['average_precision']:.4f}，"
        f"ROC-AUC={metrics['probability_metrics']['roc_auc']:.4f}"
    )
    print(f"结果目录：{output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="训练一个限制深度的加权决策树基线"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/model_ready_sample/train_features.parquet"),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=Path(
            "data/processed/model_ready_sample/validation_features.parquet"
        ),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "data/processed/model_ready_sample/preprocessing_metadata.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/decision_tree_sample"),
    )
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--min-samples-split", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """程序入口。"""
    args = parse_args()
    if args.max_depth < 1:
        raise ValueError("max-depth 必须大于或等于 1")
    if args.min_samples_leaf < 1:
        raise ValueError("min-samples-leaf 必须大于或等于 1")
    if args.min_samples_split < 2:
        raise ValueError("min-samples-split 必须大于或等于 2")
    train_decision_tree(
        train_path=args.train,
        validation_path=args.validation,
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        min_samples_split=args.min_samples_split,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
