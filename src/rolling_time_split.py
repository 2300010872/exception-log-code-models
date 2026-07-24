"""按季度生成带 48 小时 purge gap 的扩展窗口时间划分。"""

from __future__ import annotations

import argparse
import csv
import json
from calendar import monthrange
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

try:
    import duckdb
except ImportError as exc:
    raise SystemExit(
        "缺少依赖 duckdb，请先执行：pip install duckdb"
    ) from exc


REQUIRED_COLUMNS = {"nc_ip", "sample_time", "nc_down_label"}


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def sql_timestamp(value: datetime) -> str:
    return "TIMESTAMP " + sql_string(value.strftime("%Y-%m-%d %H:%M:%S"))


def parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        raise ValueError(f"暂不支持带时区的时间：{value}")
    return parsed.replace(microsecond=0)


def add_months(value: datetime, months: int) -> datetime:
    month_index = value.year * 12 + value.month - 1 + months
    year, month_index = divmod(month_index, 12)
    month = month_index + 1
    day = min(value.day, monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def quarter_name(value: datetime) -> str:
    return f"{value.year}-Q{(value.month - 1) // 3 + 1}"


def input_relation(path: Path) -> str:
    if path.suffix.lower() == ".parquet":
        return f"read_parquet({sql_string(path.resolve())})"
    if path.suffix.lower() == ".csv":
        return f"read_csv_auto({sql_string(path.resolve())}, header = true)"
    raise ValueError("输入文件必须使用 .csv 或 .parquet 扩展名")


def create_source_view(
    connection: duckdb.DuckDBPyConnection,
    input_path: Path,
) -> None:
    relation = input_relation(input_path)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW input_data AS
        SELECT *
        FROM {relation}
        """
    )
    columns = {
        row[0]
        for row in connection.execute("DESCRIBE input_data").fetchall()
    }
    missing_columns = REQUIRED_COLUMNS - columns
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"输入文件缺少必要字段：{missing}")

    connection.execute(
        """
        CREATE OR REPLACE TEMP VIEW source_data AS
        SELECT *
        FROM (
            SELECT
                input_data.*,
                TRY_CAST(sample_time AS TIMESTAMP) AS __sample_time,
                TRY_CAST(nc_down_label AS BOOLEAN) AS __label
            FROM input_data
        )
        WHERE __sample_time IS NOT NULL
          AND __label IS NOT NULL
        """
    )


def source_stats(
    connection: duckdb.DuckDBPyConnection,
    where_sql: str,
) -> dict[str, Any]:
    row = connection.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS rows,
            COUNT(*) FILTER (WHERE __label)::BIGINT AS positives,
            COUNT(*) FILTER (WHERE NOT __label)::BIGINT AS negatives,
            MIN(__sample_time) AS min_time,
            MAX(__sample_time) AS max_time
        FROM (
            SELECT
                TRY_CAST(sample_time AS TIMESTAMP) AS __sample_time,
                TRY_CAST(nc_down_label AS BOOLEAN) AS __label
            FROM source_data
        )
        WHERE {where_sql}
        """
    ).fetchone()
    return {
        "rows": int(row[0]),
        "positives": int(row[1]),
        "negatives": int(row[2]),
        "min_time": row[3].isoformat(sep=" ") if row[3] else None,
        "max_time": row[4].isoformat(sep=" ") if row[4] else None,
    }


def write_parquet(
    connection: duckdb.DuckDBPyConnection,
    where_sql: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        f"""
        COPY (
            SELECT * EXCLUDE (__sample_time, __label)
            FROM source_data
            WHERE {where_sql}
            ORDER BY __sample_time, nc_ip
        )
        TO {sql_string(output_path.resolve())}
        (FORMAT PARQUET, COMPRESSION ZSTD, OVERWRITE_OR_IGNORE TRUE)
        """
    )


def build_fold(
    connection: duckdb.DuckDBPyConnection,
    output_dir: Path,
    fold_number: int,
    initial_train_start: datetime,
    validation_start: datetime,
    validation_end: datetime,
    purge_hours: int,
) -> dict[str, Any]:
    purge_cutoff = validation_start - timedelta(hours=purge_hours)
    train_where = (
        f"__sample_time >= {sql_timestamp(initial_train_start)} "
        f"AND __sample_time < {sql_timestamp(purge_cutoff)}"
    )
    validation_where = (
        f"__sample_time >= {sql_timestamp(validation_start)} "
        f"AND __sample_time < {sql_timestamp(validation_end)}"
    )
    purge_where = (
        f"__sample_time >= {sql_timestamp(purge_cutoff)} "
        f"AND __sample_time < {sql_timestamp(validation_start)}"
    )

    fold_dir = output_dir / f"fold_{fold_number:02d}"
    train_path = fold_dir / "train.parquet"
    validation_path = fold_dir / "validation.parquet"
    train_stats = source_stats(connection, train_where)
    validation_stats = source_stats(connection, validation_where)
    purge_stats = source_stats(connection, purge_where)

    if train_stats["rows"] == 0:
        raise RuntimeError(f"Fold {fold_number} 的训练集为空")
    if validation_stats["rows"] == 0:
        raise RuntimeError(f"Fold {fold_number} 的验证集为空")
    if validation_stats["positives"] == 0:
        raise RuntimeError(
            f"Fold {fold_number} 的验证集没有正样本，无法进行正常二分类评价"
        )
    if validation_stats["negatives"] == 0:
        raise RuntimeError(
            f"Fold {fold_number} 的验证集没有负样本，无法进行正常二分类评价"
        )

    write_parquet(connection, train_where, train_path)
    write_parquet(connection, validation_where, validation_path)

    return {
        "fold": fold_number,
        "validation_period": quarter_name(validation_start),
        "initial_train_start": initial_train_start.isoformat(sep=" "),
        "purge_hours": purge_hours,
        "purge_cutoff": purge_cutoff.isoformat(sep=" "),
        "validation_start": validation_start.isoformat(sep=" "),
        "validation_end_exclusive": validation_end.isoformat(sep=" "),
        "train": train_stats,
        "purge_gap": purge_stats,
        "validation": validation_stats,
        "train_path": str(train_path.resolve()),
        "validation_path": str(validation_path.resolve()),
    }


def write_summary(output_dir: Path, folds: list[dict[str, Any]]) -> None:
    metadata_path = output_dir / "rolling_split_manifest.json"
    metadata_path.write_text(
        json.dumps(
            {"fold_count": len(folds), "folds": folds},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_path = output_dir / "fold_summary.csv"
    fields = [
        "fold",
        "validation_period",
        "purge_cutoff",
        "train_rows",
        "train_positives",
        "train_negatives",
        "purge_rows",
        "validation_rows",
        "validation_positives",
        "validation_negatives",
        "validation_start",
        "validation_end_exclusive",
    ]
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for fold in folds:
            writer.writerow(
                {
                    "fold": fold["fold"],
                    "validation_period": fold["validation_period"],
                    "purge_cutoff": fold["purge_cutoff"],
                    "train_rows": fold["train"]["rows"],
                    "train_positives": fold["train"]["positives"],
                    "train_negatives": fold["train"]["negatives"],
                    "purge_rows": fold["purge_gap"]["rows"],
                    "validation_rows": fold["validation"]["rows"],
                    "validation_positives": fold["validation"]["positives"],
                    "validation_negatives": fold["validation"]["negatives"],
                    "validation_start": fold["validation_start"],
                    "validation_end_exclusive": fold["validation_end_exclusive"],
                }
            )


def split_rolling_time(
    input_path: Path,
    output_dir: Path,
    initial_train_start: datetime,
    validation_start: datetime,
    validation_end: datetime,
    validation_months: int,
    purge_hours: int,
    memory_limit: str,
    threads: int,
) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入文件：{input_path}")
    if validation_months < 1:
        raise ValueError("validation-months 必须大于等于1")
    if purge_hours < 0:
        raise ValueError("purge-hours 不能小于0")
    if validation_end <= validation_start:
        raise ValueError("validation-end 必须晚于 validation-start")
    if initial_train_start >= validation_start:
        raise ValueError("initial-train-start 必须早于 validation-start")
    if validation_start - timedelta(hours=purge_hours) <= initial_train_start:
        raise ValueError("初始训练时间必须早于第一折的 purge cutoff")

    total_months = (
        (validation_end.year - validation_start.year) * 12
        + validation_end.month
        - validation_start.month
    )
    if total_months % validation_months != 0:
        raise ValueError(
            "validation-start 到 validation-end 的月数必须能被 validation-months 整除"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = {sql_string(memory_limit)}")
        connection.execute(f"SET threads = {threads}")
        create_source_view(connection, input_path.resolve())
        folds: list[dict[str, Any]] = []
        fold_count = total_months // validation_months
        for fold_index in range(fold_count):
            current_start = add_months(
                validation_start,
                fold_index * validation_months,
            )
            current_end = add_months(current_start, validation_months)
            fold = build_fold(
                connection=connection,
                output_dir=output_dir,
                fold_number=fold_index + 1,
                initial_train_start=initial_train_start,
                validation_start=current_start,
                validation_end=current_end,
                purge_hours=purge_hours,
            )
            folds.append(fold)
            print(
                f"Fold {fold['fold']:02d} {fold['validation_period']}: "
                f"训练 {fold['train']['rows']:,} 行 "
                f"({fold['train']['positives']:,} 正 / "
                f"{fold['train']['negatives']:,} 负)，"
                f"验证 {fold['validation']['rows']:,} 行 "
                f"({fold['validation']['positives']:,} 正 / "
                f"{fold['validation']['negatives']:,} 负)，"
                f"purge {fold['purge_gap']['rows']:,} 行"
            )
        write_summary(output_dir, folds)
        print(f"滚动划分完成，共 {len(folds)} 折")
        print(f"划分目录：{output_dir.resolve()}")
        print(f"折级汇总：{(output_dir / 'fold_summary.csv').resolve()}")
        print(f"划分元数据：{(output_dir / 'rolling_split_manifest.json').resolve()}")
        return folds
    finally:
        connection.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按季度生成扩展窗口训练集和验证集"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/round1_train_nc_sample_label.csv"),
        help="包含 sample_time 和 nc_down_label 的 CSV 或 Parquet 文件",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/rolling_quarter_splits"),
    )
    parser.add_argument(
        "--initial-train-start",
        default="2016-01-01 00:00:00",
        help="初始训练数据起点，默认跳过不完整的2015-Q4",
    )
    parser.add_argument(
        "--validation-start",
        default="2018-01-01 00:00:00",
        help="第一折验证起点，默认从2018-Q1开始",
    )
    parser.add_argument(
        "--validation-end",
        default="2020-07-01 00:00:00",
        help="验证区间结束时间（不包含），默认生成到2020-Q2的10折",
    )
    parser.add_argument("--validation-months", type=int, default=3)
    parser.add_argument("--purge-hours", type=int, default=48)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("threads 必须大于等于1")
    split_rolling_time(
        input_path=args.input,
        output_dir=args.output_dir,
        initial_train_start=parse_datetime(args.initial_train_start),
        validation_start=parse_datetime(args.validation_start),
        validation_end=parse_datetime(args.validation_end),
        validation_months=args.validation_months,
        purge_hours=args.purge_hours,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
