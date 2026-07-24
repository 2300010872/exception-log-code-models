"""训练并评估随机森林二分类模型。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from train_decision_tree import (
    best_f1_threshold,
    classification_metrics,
    load_dataset,
    load_metadata,
    probability_metrics,
    remove_zero_variance_features,
    write_feature_importance,
    write_predictions,
)


def forest_structure(model: RandomForestClassifier) -> dict[str, float | int]:
    """汇总森林中各决策树的深度与叶节点数量。"""
    depths = np.asarray(
        [estimator.get_depth() for estimator in model.estimators_],
        dtype=np.float64,
    )
    leaves = np.asarray(
        [estimator.get_n_leaves() for estimator in model.estimators_],
        dtype=np.float64,
    )
    return {
        "trees": len(model.estimators_),
        "depth_min": int(depths.min()),
        "depth_mean": float(depths.mean()),
        "depth_max": int(depths.max()),
        "leaves_min": int(leaves.min()),
        "leaves_mean": float(leaves.mean()),
        "leaves_max": int(leaves.max()),
    }


def train_random_forest(
    train_path: Path,
    validation_path: Path,
    metadata_path: Path,
    output_dir: Path,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    min_samples_split: int,
    max_features: str,
    random_state: int,
    jobs: int,
) -> None:
    """训练随机森林并保存模型、指标、预测和重要性。"""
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

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="gini",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=True,
        class_weight="balanced_subsample",
        n_jobs=jobs,
        random_state=random_state,
    )
    model.fit(train_matrix, train_labels)
    validation_probabilities = model.predict_proba(validation_matrix)[:, 1]
    diagnostic_threshold, diagnostic_f1 = best_f1_threshold(
        validation_labels, validation_probabilities
    )
    metrics = {
        "model": "RandomForestClassifier",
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
        "forest": forest_structure(model),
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
    joblib.dump(
        {
            "model": model,
            "feature_columns": kept_columns,
            "zero_variance_dropped": dropped_columns,
            "default_threshold": 0.5,
            "diagnostic_threshold": diagnostic_threshold,
            "preprocessing_metadata": str(metadata_path.resolve()),
        },
        output_dir / "random_forest.joblib",
    )

    default_metrics = metrics["threshold_0_5"]
    diagnostic_metrics = metrics["diagnostic_best_validation_threshold"]
    structure = metrics["forest"]
    print(
        f"训练样本：{train_labels.size:,}，验证样本：{validation_labels.size:,}"
    )
    print(
        f"输入特征：{len(feature_columns):,}，使用特征：{len(kept_columns):,}，"
        f"删除零方差：{len(dropped_columns):,}"
    )
    print(
        f"树数量：{structure['trees']}，平均深度：{structure['depth_mean']:.2f}，"
        f"平均叶节点：{structure['leaves_mean']:.2f}"
    )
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
        description="训练一个带类别权重的随机森林模型"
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
        default=Path("artifacts/random_forest_sample"),
    )
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--min-samples-split", type=int, default=10)
    parser.add_argument("--max-features", default="sqrt")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    """程序入口。"""
    args = parse_args()
    if args.n_estimators < 1:
        raise ValueError("n-estimators 必须大于或等于 1")
    if args.max_depth < 1:
        raise ValueError("max-depth 必须大于或等于 1")
    if args.min_samples_leaf < 1:
        raise ValueError("min-samples-leaf 必须大于或等于 1")
    if args.min_samples_split < 2:
        raise ValueError("min-samples-split 必须大于或等于 2")
    train_random_forest(
        train_path=args.train,
        validation_path=args.validation,
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        min_samples_split=args.min_samples_split,
        max_features=args.max_features,
        random_state=args.random_state,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
