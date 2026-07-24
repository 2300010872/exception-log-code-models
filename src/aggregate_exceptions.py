"""将重复异常日志聚合为带 event_count 的紧凑 Parquet。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def aggregate_exceptions(
    input_path: Path,
    output_path: Path,
    memory_limit: str,
    threads: int,
    max_rows: int | None,
) -> dict[str, object]:
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到异常日志：{input_path}")
    if threads < 1:
        raise ValueError("threads 必须大于等于1")
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows 必须大于等于1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_directory = output_path.parent / "duckdb_exception_temp"
    temp_directory.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = {sql_string(memory_limit)}")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(
            f"SET temp_directory = {sql_string(temp_directory.resolve())}"
        )
        input_literal = sql_string(input_path.resolve())
        output_literal = sql_string(output_path.resolve())
        cleaned_query = f"""
            SELECT
                nc_ip,
                exception_name,
                TRY_CAST(exception_time AS TIMESTAMP) AS exception_time
            FROM read_csv(
                {input_literal},
                header = true,
                columns = {{
                    'nc_ip': 'VARCHAR',
                    'exception_name': 'VARCHAR',
                    'exception_time': 'VARCHAR',
                    'content': 'VARCHAR'
                }}
            )
            WHERE nc_ip IS NOT NULL
              AND exception_name IS NOT NULL
              AND TRY_CAST(exception_time AS TIMESTAMP) IS NOT NULL
        """
        if max_rows is not None:
            cleaned_query = (
                f"SELECT * FROM ({cleaned_query}) "
                f"LIMIT {max_rows}"
            )

        connection.execute(
            f"""
            COPY (
                SELECT
                    nc_ip,
                    exception_name,
                    exception_time,
                    COUNT(*)::BIGINT AS event_count
                FROM ({cleaned_query}) AS cleaned
                GROUP BY nc_ip, exception_name, exception_time
            )
            TO {output_literal}
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                OVERWRITE_OR_IGNORE TRUE
            )
            """
        )

        stats_row = connection.execute(
            f"""
            SELECT
                COUNT(*)::BIGINT AS aggregated_rows,
                SUM(event_count)::BIGINT AS valid_source_rows,
                COUNT(DISTINCT nc_ip)::BIGINT AS servers,
                COUNT(DISTINCT exception_name)::BIGINT AS exception_types,
                MIN(exception_time) AS min_time,
                MAX(exception_time) AS max_time,
                MAX(event_count)::BIGINT AS max_duplicate_count
            FROM read_parquet({output_literal})
            """
        ).fetchone()
        aggregated_rows = int(stats_row[0])
        valid_source_rows = int(stats_row[1])
        metadata = {
            "input": str(input_path.resolve()),
            "input_bytes": input_path.stat().st_size,
            "output": str(output_path.resolve()),
            "output_bytes": output_path.stat().st_size,
            "max_rows": max_rows,
            "valid_source_rows": valid_source_rows,
            "aggregated_rows": aggregated_rows,
            "duplicate_rows_compressed": valid_source_rows - aggregated_rows,
            "row_reduction_ratio": (
                1.0 - aggregated_rows / valid_source_rows
                if valid_source_rows
                else 0.0
            ),
            "servers": int(stats_row[2]),
            "exception_types": int(stats_row[3]),
            "min_time": stats_row[4].isoformat(sep=" "),
            "max_time": stats_row[5].isoformat(sep=" "),
            "max_duplicate_count": int(stats_row[6]),
            "columns": [
                "nc_ip",
                "exception_name",
                "exception_time",
                "event_count",
            ],
        }
        metadata_path = output_path.with_suffix(".metadata.json")
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"聚合后异常组合：{aggregated_rows:,}")
        print(f"对应有效原始行：{valid_source_rows:,}")
        print(f"重复行压缩比例：{metadata['row_reduction_ratio']:.2%}")
        print(f"异常聚合缓存：{output_path.resolve()}")
        print(f"质量报告：{metadata_path.resolve()}")
        return metadata
    finally:
        connection.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="聚合重复异常日志")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/round1_train_nc_exceptions.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/nc_exceptions_aggregated.parquet"),
    )
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="只读取前N条有效记录用于试跑；0表示处理全部数据",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate_exceptions(
        input_path=args.input,
        output_path=args.output,
        memory_limit=args.memory_limit,
        threads=args.threads,
        max_rows=args.max_rows or None,
    )


if __name__ == "__main__":
    main()
