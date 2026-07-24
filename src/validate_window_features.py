"""校验窗口特征的行数、取值范围和聚合一致性。"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


WINDOW_SUFFIXES = ("1h", "6h", "12h", "24h", "48h")


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def specific_type_columns(columns: list[str], suffix: str) -> list[str]:
    """找出某个窗口内每种具体异常的计数列。"""
    excluded = {
        f"exception_count_{suffix}",
        f"exception_type_count_{suffix}",
    }
    return [
        column
        for column in columns
        if column.startswith("exception_")
        and column.endswith(f"_count_{suffix}")
        and column not in excluded
    ]


def count_violations(
    connection: duckdb.DuckDBPyConnection,
    condition: str,
) -> int:
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM features WHERE {condition}"
        ).fetchone()[0]
    )


def validate_features(input_path: Path, expected_rows: int | None) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到窗口特征文件：{input_path}")
    if input_path.stat().st_size == 0:
        raise RuntimeError(f"窗口特征文件为空：{input_path}")

    connection = duckdb.connect()
    try:
        connection.execute(
            f"""
            CREATE TEMP VIEW features AS
            SELECT * FROM read_parquet({sql_string(input_path.resolve())})
            """
        )
        columns = [
            str(row[0])
            for row in connection.execute(
                "DESCRIBE SELECT * FROM features"
            ).fetchall()
        ]
        row = connection.execute(
            """
            SELECT
                COUNT(*)::BIGINT,
                COUNT(*) FILTER (WHERE nc_down_label)::BIGINT,
                COUNT(DISTINCT sample_id)::BIGINT
            FROM features
            """
        ).fetchone()
        rows, positives, distinct_sample_ids = map(int, row)
        if expected_rows is not None and rows != expected_rows:
            raise RuntimeError(
                f"行数不一致：实际 {rows:,}，预期 {expected_rows:,}"
            )
        if rows != distinct_sample_ids:
            raise RuntimeError(
                f"sample_id 不唯一：{rows:,} 行，"
                f"仅 {distinct_sample_ids:,} 个不同 sample_id"
            )

        expected_specific_count: int | None = None
        for suffix in WINDOW_SUFFIXES:
            type_columns = specific_type_columns(columns, suffix)
            if expected_specific_count is None:
                expected_specific_count = len(type_columns)
            elif len(type_columns) != expected_specific_count:
                raise RuntimeError(
                    f"{suffix} 的具体异常列数为 {len(type_columns)}，"
                    f"与其他窗口的 {expected_specific_count} 不一致"
                )
            if not type_columns:
                continue

            type_sum = " + ".join(
                f"COALESCE({sql_identifier(column)}, 0)"
                for column in type_columns
            )
            total_column = sql_identifier(f"exception_count_{suffix}")
            sum_mismatches = count_violations(
                connection,
                f"({type_sum}) <> {total_column}",
            )
            if sum_mismatches:
                raise RuntimeError(
                    f"{suffix} 有 {sum_mismatches:,} 行的具体类型计数之和"
                    "不等于异常总数"
                )

            nonzero_type_count = " + ".join(
                f"CASE WHEN COALESCE({sql_identifier(column)}, 0) > 0 "
                "THEN 1 ELSE 0 END"
                for column in type_columns
            )
            type_count_column = sql_identifier(
                f"exception_type_count_{suffix}"
            )
            type_mismatches = count_violations(
                connection,
                f"({nonzero_type_count}) <> {type_count_column}",
            )
            if type_mismatches:
                raise RuntimeError(
                    f"{suffix} 有 {type_mismatches:,} 行的非零具体类型数"
                    "不等于异常类型总数"
                )

        for prefix in ("exception_count", "exception_type_count"):
            monotonic_condition = " OR ".join(
                f"{sql_identifier(f'{prefix}_{left}')} > "
                f"{sql_identifier(f'{prefix}_{right}')}"
                for left, right in zip(
                    WINDOW_SUFFIXES,
                    WINDOW_SUFFIXES[1:],
                )
            )
            violations = count_violations(connection, monotonic_condition)
            if violations:
                raise RuntimeError(
                    f"{prefix} 有 {violations:,} 行不满足窗口单调递增"
                )

        ratio_violations = count_violations(
            connection,
            " OR ".join(
                f"{sql_identifier(f'exception_ratio_{suffix}_in_48h')} "
                "NOT BETWEEN 0.0 AND 1.0"
                for suffix in ("6h", "12h", "24h")
            ),
        )
        if ratio_violations:
            raise RuntimeError(
                f"有 {ratio_violations:,} 行的异常趋势比例不在 [0, 1]"
            )

        print(f"校验通过：{input_path.resolve()}")
        print(
            f"样本：{rows:,}，正样本：{positives:,}，"
            f"总列数：{len(columns):,}"
        )
        print(
            f"具体异常类型：{expected_specific_count or 0:,}，"
            f"类型专属窗口列：{(expected_specific_count or 0) * 5:,}"
        )
        print("计数求和、类型数量、窗口单调性和比例范围均正确")
    finally:
        connection.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验时间窗口特征文件")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=0,
        help="预期行数；0 表示不限定",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.expected_rows < 0:
        raise ValueError("expected-rows 不能小于 0")
    validate_features(
        input_path=args.input,
        expected_rows=args.expected_rows or None,
    )


if __name__ == "__main__":
    main()
