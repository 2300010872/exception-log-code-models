"""在相同时间切分上训练并评估 LightGBM 二分类模型。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from lightgbm import LGBMClassifier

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


def inner_time_split_index(
    labels: np.ndarray,
    validation_fraction: float,
) -> int:
    """寻找同时让内部训练集和早停集包含两类样本的时间切分点。"""
    target_index = int(labels.size * (1.0 - validation_fraction))
    candidate_indices = sorted(
        range(1, labels.size),
        key=lambda index: abs(index - target_index),
    )
    for index in candidate_indices:
        if np.unique(labels[:index]).size == 2 and np.unique(labels[index:]).size == 2:
            return index
    raise RuntimeError("无法在训练集内部找到同时包含正负样本的时间切分点")


def model_parameters(
    n_estimators: int,
    learning_rate: float,
    num_leaves: int,
    max_depth: int,
    min_child_samples: int,
    subsample: float,
    colsample_bytree: float,
    reg_alpha: float,
    reg_lambda: float,
    random_state: int,
    jobs: int,
) -> dict[str, object]:
    """生成早停模型和最终模型共用的 LightGBM 参数。"""
    return {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": min_child_samples,
        "subsample": subsample,
        "subsample_freq": 1,
        "colsample_bytree": colsample_bytree,
        "reg_alpha": reg_alpha,
        "reg_lambda": reg_lambda,
        "class_weight": "balanced",
        "importance_type": "gain",
        "random_state": random_state,
        "n_jobs": jobs,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }


def normalized_gain_importance(model: LGBMClassifier) -> np.ndarray:
    """返回总和为 1 的增益重要性。"""
    importances = model.booster_.feature_importance(
        importance_type="gain"
    ).astype(np.float64)
    total = importances.sum()
    return importances / total if total > 0 else importances


def train_lightgbm(
    train_path: Path,
    validation_path: Path,
    metadata_path: Path,
    output_dir: Path,
    n_estimators: int,
    learning_rate: float,
    num_leaves: int,
    max_depth: int,
    min_child_samples: int,
    subsample: float,
    colsample_bytree: float,
    reg_alpha: float,
    reg_lambda: float,
    early_stopping_fraction: float,
    early_stopping_rounds: int,
    random_state: int,
    jobs: int,
) -> None:
    """内部时间早停、全训练集重训并评估 LightGBM。"""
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

    split_index = inner_time_split_index(
        train_labels, early_stopping_fraction
    )
    base_parameters = model_parameters(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        random_state=random_state,
        jobs=jobs,
    )
    early_stopping_model = LGBMClassifier(**base_parameters)
    early_stopping_model.fit(
        train_matrix[:split_index],
        train_labels[:split_index],
        eval_X=train_matrix[split_index:],
        eval_y=train_labels[split_index:],
        eval_metric="binary_logloss",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=early_stopping_rounds,
                verbose=False,
            ),
            lgb.log_evaluation(period=0),
        ],
    )
    best_iteration = int(
        early_stopping_model.best_iteration_ or n_estimators
    )
    final_parameters = {**base_parameters, "n_estimators": best_iteration}
    model = LGBMClassifier(**final_parameters)
    model.fit(train_matrix, train_labels)

    validation_probabilities = model.predict_proba(validation_matrix)[:, 1]
    diagnostic_threshold, diagnostic_f1 = best_f1_threshold(
        validation_labels, validation_probabilities
    )
    early_stop_time = str(train_identifiers["sample_time"][split_index])
    metrics = {
        "model": "LGBMClassifier",
        "versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "parameters": final_parameters,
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
        "early_stopping": {
            "candidate_estimators": n_estimators,
            "stopping_rounds": early_stopping_rounds,
            "inner_train_rows": split_index,
            "inner_validation_rows": int(train_labels.size - split_index),
            "inner_time_cutoff": early_stop_time,
            "best_iteration": best_iteration,
            "final_retrained_on_all_training_rows": True,
        },
        "booster": {
            "trees": int(model.booster_.num_trees()),
            "current_iteration": int(model.booster_.current_iteration()),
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
                "该阈值使用外部验证集标签选择，只用于诊断，不是无偏评估。"
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_importance = write_feature_importance(
        output_dir / "feature_importance.csv",
        kept_columns,
        normalized_gain_importance(model),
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
            "best_iteration": best_iteration,
            "preprocessing_metadata": str(metadata_path.resolve()),
        },
        output_dir / "lightgbm.joblib",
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
    print(
        f"内部早停训练/验证：{split_index:,}/"
        f"{train_labels.size - split_index:,}，最佳迭代：{best_iteration:,}"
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
        description="在同一时间切分上训练 LightGBM 模型"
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
        default=Path("artifacts/lightgbm_sample"),
    )
    parser.add_argument("--n-estimators", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-child-samples", type=int, default=10)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-fraction", type=float, default=0.2)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    """程序入口。"""
    args = parse_args()
    if args.n_estimators < 1:
        raise ValueError("n-estimators 必须大于或等于 1")
    if not 0.0 < args.learning_rate:
        raise ValueError("learning-rate 必须大于 0")
    if args.num_leaves < 2:
        raise ValueError("num-leaves 必须大于或等于 2")
    if args.max_depth < 1:
        raise ValueError("max-depth 必须大于或等于 1")
    if args.min_child_samples < 1:
        raise ValueError("min-child-samples 必须大于或等于 1")
    if not 0.0 < args.subsample <= 1.0:
        raise ValueError("subsample 必须位于 0 和 1 之间")
    if not 0.0 < args.colsample_bytree <= 1.0:
        raise ValueError("colsample-bytree 必须位于 0 和 1 之间")
    if not 0.0 < args.early_stopping_fraction < 1.0:
        raise ValueError("early-stopping-fraction 必须位于 0 和 1 之间")
    if args.early_stopping_rounds < 1:
        raise ValueError("early-stopping-rounds 必须大于或等于 1")
    train_lightgbm(
        train_path=args.train,
        validation_path=args.validation,
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        early_stopping_fraction=args.early_stopping_fraction,
        early_stopping_rounds=args.early_stopping_rounds,
        random_state=args.random_state,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
