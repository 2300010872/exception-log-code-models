"""在季度滚动时间折上独立预处理并训练三个树模型。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import duckdb

from rolling_preprocess import preprocess_fold
from train_decision_tree import train_decision_tree
from train_lightgbm import train_lightgbm
from train_random_forest import train_random_forest


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def resolve_feature_files(feature_source: Path) -> list[Path]:
    """解析单个 Parquet 文件或按季度保存的特征目录。"""
    if feature_source.is_file():
        if feature_source.suffix.lower() != ".parquet":
            raise ValueError(f"全量特征文件必须是 Parquet：{feature_source}")
        return [feature_source.resolve()]
    if feature_source.is_dir():
        feature_files = sorted(
            path.resolve()
            for path in feature_source.glob("quarter_*.parquet")
            if path.is_file()
        )
        if not feature_files:
            raise FileNotFoundError(
                f"季度特征目录中没有 quarter_*.parquet：{feature_source}"
            )
        return feature_files
    raise FileNotFoundError(
        f"找不到全量特征文件或季度特征目录：{feature_source}\n"
        "请先运行 build_quarterly_features.py 生成全量季度特征。"
    )


def parquet_relation(feature_files: list[Path]) -> str:
    """生成只读取已确认季度文件的 DuckDB Parquet 关系。"""
    if len(feature_files) == 1:
        source = sql_string(feature_files[0])
    else:
        source = "[" + ", ".join(
            sql_string(path) for path in feature_files
        ) + "]"
    return f"read_parquet({source})"


def load_split_manifest(split_dir: Path) -> dict[str, Any]:
    manifest_path = split_dir / "rolling_split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到滚动划分元数据：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds = manifest.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("滚动划分元数据中没有有效 folds")
    return manifest


def attach_fold_features(
    connection: duckdb.DuckDBPyConnection,
    feature_relation: str,
    split_path: Path,
    output_path: Path,
) -> int:
    if not split_path.is_file():
        raise FileNotFoundError(f"找不到折划分文件：{split_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_literal = sql_string(split_path.resolve())
    split_count = connection.execute(
        f"SELECT COUNT(*) FROM read_parquet({split_literal})"
    ).fetchone()[0]
    joined_query = f"""
        SELECT features.*
        FROM {feature_relation} AS features
        INNER JOIN read_parquet({split_literal}) AS split
          ON features.nc_ip = split.nc_ip
         AND features.sample_time = split.sample_time
         AND CAST(features.nc_down_label AS BOOLEAN)
             = CAST(split.nc_down_label AS BOOLEAN)
    """
    joined_count = connection.execute(
        f"SELECT COUNT(*) FROM ({joined_query})"
    ).fetchone()[0]
    if joined_count != split_count:
        raise RuntimeError(
            f"特征连接行数不一致：划分 {split_count:,} 行，连接 {joined_count:,} 行，"
            f"文件为 {split_path}"
        )
    connection.execute(
        f"""
        COPY (
            {joined_query}
            ORDER BY features.sample_time, features.nc_ip
        )
        TO {sql_string(output_path.resolve())}
        (FORMAT PARQUET, COMPRESSION ZSTD, OVERWRITE_OR_IGNORE TRUE)
        """
    )
    return int(joined_count)


def model_result_row(
    fold: dict[str, Any],
    model_name: str,
    metrics_path: Path,
) -> dict[str, Any]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    threshold_metrics = metrics["threshold_0_5"]
    probability_metrics = metrics["probability_metrics"]
    confusion = threshold_metrics["confusion_matrix"]
    diagnostic = metrics["diagnostic_best_validation_threshold"]
    return {
        "fold": int(fold["fold"]),
        "validation_period": fold["validation_period"],
        "model": model_name,
        "train_rows": metrics["train"]["rows"],
        "train_positives": metrics["train"]["positives"],
        "validation_rows": metrics["validation"]["rows"],
        "validation_positives": metrics["validation"]["positives"],
        "feature_count": metrics["features"]["used_count"],
        "precision_at_0_5": threshold_metrics["precision"],
        "recall_at_0_5": threshold_metrics["recall"],
        "f1_at_0_5": threshold_metrics["f1"],
        "average_precision": probability_metrics["average_precision"],
        "roc_auc": probability_metrics["roc_auc"],
        "true_negative": confusion["true_negative"],
        "false_positive": confusion["false_positive"],
        "false_negative": confusion["false_negative"],
        "true_positive": confusion["true_positive"],
        "diagnostic_threshold": diagnostic["threshold"],
        "diagnostic_f1": diagnostic["f1"],
        "metrics_path": str(metrics_path.resolve()),
    }


def write_fold_metrics(result_dir: Path, rows: list[dict[str, Any]]) -> None:
    output_path = result_dir / "fold_model_metrics.csv"
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_existing_metrics(result_dir: Path) -> list[dict[str, Any]]:
    """读取已经完成的折指标，供续跑时保留和合并。"""
    metrics_path = result_dir / "fold_model_metrics.csv"
    if not metrics_path.is_file():
        return []
    with metrics_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required_columns = {"fold", "model", "metrics_path"}
    if rows and not required_columns.issubset(rows[0]):
        raise ValueError(f"既有指标文件字段不完整：{metrics_path}")
    return rows


def merge_fold_results(
    rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """替换同一折的旧指标，并保持稳定的折和模型顺序。"""
    fold_number = int(fold_rows[0]["fold"])
    merged = [row for row in rows if int(row["fold"]) != fold_number]
    merged.extend(fold_rows)
    model_order = {
        "decision_tree": 0,
        "random_forest": 1,
        "lightgbm": 2,
    }
    merged.sort(
        key=lambda row: (
            int(row["fold"]),
            model_order.get(str(row["model"]), len(model_order)),
        )
    )
    return merged


def write_model_summary(result_dir: Path, rows: list[dict[str, Any]]) -> None:
    summary_rows: list[dict[str, Any]] = []
    for model_name in ("decision_tree", "random_forest", "lightgbm"):
        model_rows = [row for row in rows if row["model"] == model_name]
        summary: dict[str, Any] = {
            "model": model_name,
            "folds": len(model_rows),
        }
        for metric in (
            "precision_at_0_5",
            "recall_at_0_5",
            "f1_at_0_5",
            "average_precision",
            "roc_auc",
        ):
            values = [float(row[metric]) for row in model_rows]
            summary[f"{metric}_mean"] = fmean(values)
            summary[f"{metric}_std"] = pstdev(values)
            summary[f"{metric}_min"] = min(values)
            summary[f"{metric}_max"] = max(values)
        summary_rows.append(summary)

    output_path = result_dir / "model_summary.csv"
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


def train_fold_models(
    fold: dict[str, Any],
    feature_relation: str,
    result_dir: Path,
    min_category_count: int,
    memory_limit: str,
    threads: int,
    jobs: int,
) -> list[dict[str, Any]]:
    fold_number = int(fold["fold"])
    fold_dir = result_dir / f"fold_{fold_number:02d}"
    raw_feature_dir = fold_dir / "raw_features"
    model_ready_dir = fold_dir / "model_ready"
    raw_train_path = raw_feature_dir / "train_features.parquet"
    raw_validation_path = raw_feature_dir / "validation_features.parquet"

    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = {sql_string(memory_limit)}")
        connection.execute(f"SET threads = {threads}")
        train_rows = attach_fold_features(
            connection,
            feature_relation,
            Path(fold["train_path"]),
            raw_train_path,
        )
        validation_rows = attach_fold_features(
            connection,
            feature_relation,
            Path(fold["validation_path"]),
            raw_validation_path,
        )
    finally:
        connection.close()

    preprocessing = preprocess_fold(
        train_input=raw_train_path,
        validation_input=raw_validation_path,
        output_dir=model_ready_dir,
        min_category_count=min_category_count,
        memory_limit=memory_limit,
        threads=threads,
    )
    train_path = Path(preprocessing["train_path"])
    validation_path = Path(preprocessing["validation_path"])
    metadata_path = Path(preprocessing["metadata_path"])
    print(
        f"Fold {fold_number:02d} 特征完成：训练 {train_rows:,} 行，"
        f"验证 {validation_rows:,} 行，模型特征 {preprocessing['feature_count']:,} 列"
    )

    decision_tree_dir = fold_dir / "decision_tree"
    train_decision_tree(
        train_path=train_path,
        validation_path=validation_path,
        metadata_path=metadata_path,
        output_dir=decision_tree_dir,
        max_depth=5,
        min_samples_leaf=10,
        min_samples_split=20,
        random_state=42,
    )

    random_forest_dir = fold_dir / "random_forest"
    train_random_forest(
        train_path=train_path,
        validation_path=validation_path,
        metadata_path=metadata_path,
        output_dir=random_forest_dir,
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        min_samples_split=10,
        max_features="sqrt",
        random_state=42,
        jobs=jobs,
    )

    lightgbm_dir = fold_dir / "lightgbm"
    train_lightgbm(
        train_path=train_path,
        validation_path=validation_path,
        metadata_path=metadata_path,
        output_dir=lightgbm_dir,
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

    return [
        model_result_row(
            fold,
            "decision_tree",
            decision_tree_dir / "metrics.json",
        ),
        model_result_row(
            fold,
            "random_forest",
            random_forest_dir / "metrics.json",
        ),
        model_result_row(
            fold,
            "lightgbm",
            lightgbm_dir / "metrics.json",
        ),
    ]


def run_rolling_models(
    split_dir: Path,
    full_features_path: Path,
    result_dir: Path,
    min_category_count: int,
    memory_limit: str,
    threads: int,
    jobs: int,
    start_fold: int,
    max_folds: int | None,
) -> list[dict[str, Any]]:
    feature_files = resolve_feature_files(full_features_path)
    feature_relation = parquet_relation(feature_files)
    manifest = load_split_manifest(split_dir)
    folds = sorted(manifest["folds"], key=lambda fold: int(fold["fold"]))
    folds = [fold for fold in folds if int(fold["fold"]) >= start_fold]
    if max_folds is not None:
        folds = folds[:max_folds]
    if not folds:
        raise ValueError("没有需要训练的滚动时间折")

    result_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_metrics(result_dir)
    folds_run: list[int] = []
    for fold in folds:
        print(
            f"开始 Fold {int(fold['fold']):02d}："
            f"验证季度 {fold['validation_period']}"
        )
        fold_rows = train_fold_models(
            fold=fold,
            feature_relation=feature_relation,
            result_dir=result_dir,
            min_category_count=min_category_count,
            memory_limit=memory_limit,
            threads=threads,
            jobs=jobs,
        )
        rows = merge_fold_results(rows, fold_rows)
        folds_run.append(int(fold["fold"]))
        write_fold_metrics(result_dir, rows)
        write_model_summary(result_dir, rows)

    completed_folds = sorted({int(row["fold"]) for row in rows})
    run_metadata = {
        "split_dir": str(split_dir.resolve()),
        "full_features_source": str(full_features_path.resolve()),
        "feature_file_count": len(feature_files),
        "feature_files": [str(path) for path in feature_files],
        "result_dir": str(result_dir.resolve()),
        "folds_completed": len(completed_folds),
        "completed_fold_numbers": completed_folds,
        "folds_run_this_invocation": folds_run,
        "start_fold": start_fold,
        "min_category_count": min_category_count,
        "fixed_classification_threshold": 0.5,
        "models": ["decision_tree", "random_forest", "lightgbm"],
    }
    (result_dir / "run_manifest.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"滚动模型训练完成：{result_dir.resolve()}")
    print(f"逐折指标：{(result_dir / 'fold_model_metrics.csv').resolve()}")
    print(f"模型汇总：{(result_dir / 'model_summary.csv').resolve()}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="为季度滚动折添加特征、独立预处理并训练三个模型"
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/processed/rolling_quarter_splits"),
    )
    parser.add_argument(
        "--full-features",
        type=Path,
        default=Path(
            "data/processed/window_features_48h_quarterly"
        ),
        help="单个全量 Parquet，或包含 quarter_*.parquet 的季度特征目录",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument("--min-category-count", type=int, default=5)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument(
        "--start-fold",
        type=int,
        default=1,
        help="从指定折号开始运行；已有其他折指标会被保留",
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=0,
        help="仅运行前N折；0表示运行全部折",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_category_count < 1:
        raise ValueError("min-category-count 必须大于等于1")
    if args.threads < 1:
        raise ValueError("threads 必须大于等于1")
    if args.start_fold < 1:
        raise ValueError("start-fold 必须大于等于1")
    if args.max_folds < 0:
        raise ValueError("max-folds 不能小于0")
    run_rolling_models(
        split_dir=args.split_dir,
        full_features_path=args.full_features,
        result_dir=args.result_dir,
        min_category_count=args.min_category_count,
        memory_limit=args.memory_limit,
        threads=args.threads,
        jobs=args.jobs,
        start_fold=args.start_fold,
        max_folds=args.max_folds or None,
    )


if __name__ == "__main__":
    main()
