"""将原始窗口与静态特征转换为可供树模型使用的数值特征。"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import duckdb


LOW_CARDINALITY_COLUMNS = (
    "cpu_generation_full",
    "manufacturer",
    "cluster_usage",
    "mem_manufacturer",
    "os_release",
)

FREQUENCY_COLUMNS = (
    "physical_model",
    "mem_pn",
    "bios_version",
    "bmc_version",
    "cluster_alias",
)

COUNT_COLUMNS = (
    "exception_count_1h",
    "exception_count_6h",
    "exception_count_12h",
    "exception_count_24h",
    "exception_count_48h",
    "exception_type_count_1h",
    "exception_type_count_6h",
    "exception_type_count_12h",
    "exception_type_count_24h",
    "exception_type_count_48h",
)

RATIO_COLUMNS = (
    "exception_ratio_6h_in_48h",
    "exception_ratio_12h_in_48h",
    "exception_ratio_24h_in_48h",
)

DERIVED_NUMERIC_COLUMNS = (
    "exception_ratio_1h_in_48h",
    "exception_log_rate_change_1h_vs_previous_5h",
    "exception_log_rate_change_6h_vs_previous_6h",
    "exception_log_rate_change_12h_vs_previous_12h",
    "exception_log_rate_change_24h_vs_previous_24h",
    "exception_type_density_1h",
    "exception_type_density_6h",
    "exception_type_density_12h",
    "exception_type_density_24h",
    "exception_type_density_48h",
)

SPECIFIC_COUNT_SUFFIXES = tuple(
    f"_count_{suffix}" for suffix in ("1h", "6h", "12h", "24h", "48h")
)

MISSING_CATEGORY = "__MISSING__"
RARE_CATEGORY = "__RARE__"
UNKNOWN_CATEGORY = "__UNKNOWN__"
MAX_HISTORY_SECONDS = 48 * 60 * 60


@dataclass(frozen=True)
class CategoryProfile:
    """训练集中的类别频率与分组信息。"""

    counts: dict[str, int]
    frequent_values: tuple[str, ...]
    rare_values: tuple[str, ...]


def sql_string(value: str | Path) -> str:
    """把路径或文本转换为 DuckDB 字符串字面量。"""
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    """把列名转换为 DuckDB 标识符。"""
    return '"' + value.replace('"', '""') + '"'


def specific_exception_count_columns(
    connection: duckdb.DuckDBPyConnection,
    source_table: str,
) -> tuple[str, ...]:
    """发现宽表中每种具体异常对应的窗口计数列。"""
    columns = [
        str(row[0])
        for row in connection.execute(
            f"DESCRIBE SELECT * FROM {source_table}"
        ).fetchall()
    ]
    excluded = set(COUNT_COLUMNS)
    return tuple(
        column
        for column in columns
        if column not in excluded
        and column.startswith("exception_")
        and column.endswith(SPECIFIC_COUNT_SUFFIXES)
    )


def normalized_category_sql(column: str) -> str:
    """将空字符串与空值统一为缺失类别。"""
    identifier = sql_identifier(column)
    return (
        f"COALESCE(NULLIF(TRIM(CAST({identifier} AS VARCHAR)), ''), "
        f"{sql_string(MISSING_CATEGORY)})"
    )


def in_list_sql(values: tuple[str, ...]) -> str:
    """生成安全的 SQL IN 列表。"""
    return ", ".join(sql_string(value) for value in values)


def category_profile(
    connection: duckdb.DuckDBPyConnection,
    column: str,
    min_category_count: int,
) -> CategoryProfile:
    """仅根据训练集统计类别频率。"""
    normalized = normalized_category_sql(column)
    rows = connection.execute(
        f"""
        SELECT {normalized} AS category, COUNT(*)::BIGINT AS frequency
        FROM train_raw
        GROUP BY category
        ORDER BY category
        """
    ).fetchall()
    counts = {str(category): int(frequency) for category, frequency in rows}
    frequent_values = tuple(
        sorted(
            category
            for category, frequency in counts.items()
            if category == MISSING_CATEGORY or frequency >= min_category_count
        )
    )
    rare_values = tuple(
        sorted(
            category
            for category, frequency in counts.items()
            if category != MISSING_CATEGORY and frequency < min_category_count
        )
    )
    return CategoryProfile(
        counts=counts,
        frequent_values=frequent_values,
        rare_values=rare_values,
    )


def mapped_category_sql(column: str, profile: CategoryProfile) -> str:
    """把训练已知类别映射为常见、稀有、缺失或未知类别。"""
    normalized = normalized_category_sql(column)
    known_values = tuple(sorted(profile.counts))
    frequent_non_missing = tuple(
        value
        for value in profile.frequent_values
        if value != MISSING_CATEGORY
    )
    clauses = [
        f"WHEN {normalized} = {sql_string(MISSING_CATEGORY)} "
        f"THEN {sql_string(MISSING_CATEGORY)}"
    ]
    if frequent_non_missing:
        clauses.append(
            f"WHEN {normalized} IN ({in_list_sql(frequent_non_missing)}) "
            f"THEN {normalized}"
        )
    if profile.rare_values:
        clauses.append(
            f"WHEN {normalized} IN ({in_list_sql(profile.rare_values)}) "
            f"THEN {sql_string(RARE_CATEGORY)}"
        )
    if known_values:
        clauses.append(
            f"WHEN {normalized} IN ({in_list_sql(known_values)}) "
            f"THEN {sql_string(RARE_CATEGORY)}"
        )
    return (
        "CASE\n                "
        + "\n                ".join(clauses)
        + f"\n                ELSE {sql_string(UNKNOWN_CATEGORY)}\n            END"
    )


def mapped_column_name(column: str) -> str:
    """返回类别分组后的临时列名。"""
    return f"__mapped_{column}"


def materialize_mapped_categories(
    connection: duckdb.DuckDBPyConnection,
    source_table: str,
    output_table: str,
    profiles: dict[str, CategoryProfile],
) -> None:
    """只计算一次类别分组，避免 One-Hot 重复展开映射表达式。"""
    mapped_expressions = [
        f"{mapped_category_sql(column, profile)} AS "
        f"{sql_identifier(mapped_column_name(column))}"
        for column, profile in profiles.items()
    ]
    connection.execute(
        f"""
        CREATE TEMP TABLE {output_table} AS
        SELECT
            *,
            {', '.join(mapped_expressions)}
        FROM {source_table}
        """
    )


def one_hot_expressions(
    column: str,
    profile: CategoryProfile,
) -> tuple[list[str], dict[str, str]]:
    """生成低基数类别的 One-Hot SQL 与列含义。"""
    mapped = sql_identifier(mapped_column_name(column))
    categories = (
        MISSING_CATEGORY,
        RARE_CATEGORY,
        UNKNOWN_CATEGORY,
        *tuple(
            value
            for value in profile.frequent_values
            if value != MISSING_CATEGORY
        ),
    )
    expressions: list[str] = []
    metadata: dict[str, str] = {}
    for index, category in enumerate(dict.fromkeys(categories)):
        feature_name = f"onehot_{column}_{index:03d}"
        expressions.append(
            f"CASE WHEN ({mapped}) = {sql_string(category)} "
            f"THEN 1.0 ELSE 0.0 END::FLOAT AS {sql_identifier(feature_name)}"
        )
        metadata[feature_name] = category
    return expressions, metadata


def frequency_expressions(
    column: str,
    profile: CategoryProfile,
    train_rows: int,
) -> tuple[list[str], dict[str, float]]:
    """生成中高基数类别的训练集频率编码。"""
    mapped = sql_identifier(mapped_column_name(column))
    grouped_counts: dict[str, int] = {
        MISSING_CATEGORY: profile.counts.get(MISSING_CATEGORY, 0),
        RARE_CATEGORY: sum(
            profile.counts[value] for value in profile.rare_values
        ),
    }
    for value in profile.frequent_values:
        if value != MISSING_CATEGORY:
            grouped_counts[value] = profile.counts[value]

    frequencies = {
        category: count / train_rows
        for category, count in grouped_counts.items()
    }
    frequency_cases = [
        f"WHEN {sql_string(category)} THEN {frequency:.17g}"
        for category, frequency in frequencies.items()
    ]
    expressions = [
        f"""CASE ({mapped})
                {' '.join(frequency_cases)}
                ELSE 0.0
            END::FLOAT AS {sql_identifier(f'{column}_frequency')}""",
        f"CASE WHEN ({mapped}) = {sql_string(MISSING_CATEGORY)} "
        f"THEN 1.0 ELSE 0.0 END::FLOAT AS "
        f"{sql_identifier(f'{column}_is_missing')}",
        f"CASE WHEN ({mapped}) = {sql_string(UNKNOWN_CATEGORY)} "
        f"THEN 1.0 ELSE 0.0 END::FLOAT AS "
        f"{sql_identifier(f'{column}_is_unknown')}",
    ]
    return expressions, frequencies


def numeric_expressions(
    specific_count_columns: tuple[str, ...] = (),
    derived_feature_names: tuple[str, ...] = (),
) -> list[str]:
    """生成窗口、比例、缺失与长尾数值特征。"""
    expressions = [
        "CAST(has_server_info AS FLOAT) AS has_server_info",
        "CAST(COALESCE(info_missing_count, 0) AS FLOAT) AS info_missing_count",
    ]
    for column in COUNT_COLUMNS:
        identifier = sql_identifier(column)
        expressions.extend(
            [
                f"CAST(COALESCE({identifier}, 0) AS FLOAT) AS {identifier}",
                f"CAST(LN(1 + GREATEST(COALESCE({identifier}, 0), 0)) AS FLOAT) "
                f"AS {sql_identifier(f'log1p_{column}')}",
            ]
        )
    for column in specific_count_columns:
        identifier = sql_identifier(column)
        expressions.append(
            f"CAST(COALESCE({identifier}, 0) AS FLOAT) AS {identifier}"
        )
    for column in RATIO_COLUMNS:
        identifier = sql_identifier(column)
        expressions.append(
            f"CAST(COALESCE({identifier}, 0.0) AS FLOAT) AS {identifier}"
        )
    expressions.extend(
        derived_numeric_expressions(derived_feature_names)
    )
    gap_identifier = sql_identifier("seconds_since_last_exception")
    filled_gap = f"COALESCE({gap_identifier}, {MAX_HISTORY_SECONDS + 1})"
    expressions.extend(
        [
            f"CAST({filled_gap} AS FLOAT) AS {gap_identifier}",
            f"CASE WHEN {gap_identifier} IS NULL THEN 1.0 ELSE 0.0 END::FLOAT "
            f"AS seconds_since_last_exception_is_missing",
            f"CAST(LN(1 + GREATEST({filled_gap}, 0)) AS FLOAT) "
            f"AS log1p_seconds_since_last_exception",
        ]
    )
    return expressions


def nonnegative_count_sql(column: str) -> str:
    """生成非负且无空值的累计计数表达式。"""
    return f"GREATEST(COALESCE({sql_identifier(column)}, 0), 0)"


def derived_numeric_expressions(
    feature_names: tuple[str, ...] = DERIVED_NUMERIC_COLUMNS,
) -> list[str]:
    """从累计窗口计数构造近期趋势和异常多样性特征。"""
    count_1h = nonnegative_count_sql("exception_count_1h")
    count_6h = nonnegative_count_sql("exception_count_6h")
    count_12h = nonnegative_count_sql("exception_count_12h")
    count_24h = nonnegative_count_sql("exception_count_24h")
    count_48h = nonnegative_count_sql("exception_count_48h")
    expression_map = {
        "exception_ratio_1h_in_48h": (
            f"CAST(COALESCE({count_1h}::DOUBLE / "
            f"NULLIF({count_48h}, 0), 0.0) AS FLOAT) AS "
            "exception_ratio_1h_in_48h"
        )
    }

    rate_changes = (
        (
            "exception_log_rate_change_1h_vs_previous_5h",
            f"{count_1h}::DOUBLE",
            f"GREATEST({count_6h} - {count_1h}, 0)::DOUBLE / 5.0",
        ),
        (
            "exception_log_rate_change_6h_vs_previous_6h",
            f"{count_6h}::DOUBLE / 6.0",
            f"GREATEST({count_12h} - {count_6h}, 0)::DOUBLE / 6.0",
        ),
        (
            "exception_log_rate_change_12h_vs_previous_12h",
            f"{count_12h}::DOUBLE / 12.0",
            f"GREATEST({count_24h} - {count_12h}, 0)::DOUBLE / 12.0",
        ),
        (
            "exception_log_rate_change_24h_vs_previous_24h",
            f"{count_24h}::DOUBLE / 24.0",
            f"GREATEST({count_48h} - {count_24h}, 0)::DOUBLE / 24.0",
        ),
    )
    for name, recent_rate, previous_rate in rate_changes:
        expression_map[name] = (
            f"CAST(LN(1.0 + ({recent_rate})) - "
            f"LN(1.0 + ({previous_rate})) AS FLOAT) AS "
            f"{sql_identifier(name)}"
        )

    for suffix in ("1h", "6h", "12h", "24h", "48h"):
        event_count = nonnegative_count_sql(f"exception_count_{suffix}")
        type_count = nonnegative_count_sql(
            f"exception_type_count_{suffix}"
        )
        name = f"exception_type_density_{suffix}"
        expression_map[name] = (
            f"CAST(COALESCE({type_count}::DOUBLE / "
            f"NULLIF({event_count}, 0), 0.0) AS FLOAT) AS "
            f"{sql_identifier(name)}"
        )
    unknown_features = sorted(set(feature_names) - set(expression_map))
    if unknown_features:
        raise ValueError(f"未知派生特征：{unknown_features}")
    return [expression_map[name] for name in feature_names]


def build_select_sql(
    source_table: str,
    low_profiles: dict[str, CategoryProfile],
    frequency_profiles: dict[str, CategoryProfile],
    train_rows: int,
    specific_count_columns: tuple[str, ...] = (),
    derived_feature_names: tuple[str, ...] = (),
) -> tuple[str, dict[str, dict[str, object]]]:
    """为训练集和验证集生成完全一致的数值特征查询。"""
    expressions = [
        "sample_id",
        "nc_ip",
        "sample_time",
        "CAST(nc_down_label AS INTEGER) AS nc_down_label",
        *numeric_expressions(
            specific_count_columns,
            derived_feature_names,
        ),
    ]
    metadata: dict[str, dict[str, object]] = {
        "one_hot": {},
        "frequency": {},
    }
    for column, profile in low_profiles.items():
        column_expressions, column_metadata = one_hot_expressions(
            column, profile
        )
        expressions.extend(column_expressions)
        metadata["one_hot"][column] = column_metadata
    for column, profile in frequency_profiles.items():
        column_expressions, frequencies = frequency_expressions(
            column, profile, train_rows
        )
        expressions.extend(column_expressions)
        metadata["frequency"][column] = frequencies
    return (
        "SELECT\n            "
        + ",\n            ".join(expressions)
        + f"\n        FROM {source_table}\n        ORDER BY sample_time, nc_ip",
        metadata,
    )


def split_data(
    connection: duckdb.DuckDBPyConnection,
    input_path: Path,
    validation_fraction: float,
) -> str:
    """按时间切分训练集与验证集，并返回切分时间。"""
    connection.execute(
        f"""
        CREATE TEMP VIEW raw_features AS
        SELECT * FROM read_parquet({sql_string(input_path)})
        """
    )
    cutoff = connection.execute(
        "SELECT QUANTILE_DISC(sample_time, ?) FROM raw_features",
        [1.0 - validation_fraction],
    ).fetchone()[0]
    if cutoff is None:
        raise RuntimeError("输入特征文件为空，无法进行时间切分")
    connection.execute(
        f"""
        CREATE TEMP TABLE train_raw AS
        SELECT * FROM raw_features
        WHERE sample_time < {sql_string(str(cutoff))}::TIMESTAMP
        """
    )
    connection.execute(
        f"""
        CREATE TEMP TABLE validation_raw AS
        SELECT * FROM raw_features
        WHERE sample_time >= {sql_string(str(cutoff))}::TIMESTAMP
        """
    )
    return str(cutoff)


def class_counts(
    connection: duckdb.DuckDBPyConnection,
    table: str,
) -> dict[str, int]:
    """统计数据集的正负样本数量。"""
    row = connection.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (WHERE nc_down_label)::BIGINT,
            COUNT(*) FILTER (WHERE NOT nc_down_label)::BIGINT
        FROM {table}
        """
    ).fetchone()
    return {"rows": row[0], "positives": row[1], "negatives": row[2]}


def validate_split(counts: dict[str, int], split_name: str) -> None:
    """确认每个时间分区同时包含正类和负类。"""
    if counts["rows"] == 0:
        raise RuntimeError(f"{split_name}为空")
    if counts["positives"] == 0 or counts["negatives"] == 0:
        raise RuntimeError(f"{split_name}没有同时包含正样本和负样本")


def write_parquet(
    connection: duckdb.DuckDBPyConnection,
    query: str,
    output_path: Path,
) -> None:
    """写入压缩 Parquet 特征文件。"""
    connection.execute(
        f"""
        COPY ({query})
        TO {sql_string(output_path)}
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


def preprocess_features(
    input_path: Path,
    output_dir: Path,
    validation_fraction: float,
    min_category_count: int,
    memory_limit: str,
    threads: int,
) -> None:
    """拟合训练集预处理规则并生成数值化训练集和验证集。"""
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入特征文件：{input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_output = output_dir / "train_features.parquet"
    validation_output = output_dir / "validation_features.parquet"
    metadata_output = output_dir / "preprocessing_metadata.json"

    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = {sql_string(memory_limit)}")
        connection.execute(f"SET threads = {threads}")
        cutoff = split_data(
            connection,
            input_path.resolve(),
            validation_fraction,
        )
        train_counts = class_counts(connection, "train_raw")
        validation_counts = class_counts(connection, "validation_raw")
        validate_split(train_counts, "训练集")
        validate_split(validation_counts, "验证集")

        low_profiles = {
            column: category_profile(
                connection, column, min_category_count
            )
            for column in LOW_CARDINALITY_COLUMNS
        }
        frequency_profiles = {
            column: category_profile(
                connection, column, min_category_count
            )
            for column in FREQUENCY_COLUMNS
        }
        all_profiles = {**low_profiles, **frequency_profiles}
        specific_count_columns = specific_exception_count_columns(
            connection,
            "train_raw",
        )
        materialize_mapped_categories(
            connection,
            "train_raw",
            "train_mapped",
            all_profiles,
        )
        materialize_mapped_categories(
            connection,
            "validation_raw",
            "validation_mapped",
            all_profiles,
        )
        train_query, encoding_metadata = build_select_sql(
            "train_mapped",
            low_profiles,
            frequency_profiles,
            train_counts["rows"],
            specific_count_columns,
        )
        validation_query, _ = build_select_sql(
            "validation_mapped",
            low_profiles,
            frequency_profiles,
            train_counts["rows"],
            specific_count_columns,
        )
        write_parquet(connection, train_query, train_output.resolve())
        write_parquet(
            connection,
            validation_query,
            validation_output.resolve(),
        )

        feature_columns = [
            row[0]
            for row in connection.execute(
                f"""
                DESCRIBE SELECT *
                FROM read_parquet({sql_string(train_output.resolve())})
                """
            ).fetchall()
        ]
        metadata = {
            "input": str(input_path.resolve()),
            "time_cutoff": cutoff,
            "validation_fraction": validation_fraction,
            "min_category_count": min_category_count,
            "train": train_counts,
            "validation": validation_counts,
            "feature_groups": {
                "low_cardinality_one_hot": list(LOW_CARDINALITY_COLUMNS),
                "frequency_encoded": list(FREQUENCY_COLUMNS),
                "count_with_log1p": list(COUNT_COLUMNS),
                "specific_exception_counts": list(
                    specific_count_columns
                ),
                "ratios": list(RATIO_COLUMNS),
                "derived_temporal": [],
            },
            "encodings": encoding_metadata,
            "output_columns": feature_columns,
            "model_feature_columns": [
                column
                for column in feature_columns
                if column
                not in {"sample_id", "nc_ip", "sample_time", "nc_down_label"}
            ],
        }
        metadata_output.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"时间切分点：{cutoff}")
        print(
            f"训练集：{train_counts['rows']:,} 行，"
            f"正样本 {train_counts['positives']:,}，"
            f"负样本 {train_counts['negatives']:,}"
        )
        print(
            f"验证集：{validation_counts['rows']:,} 行，"
            f"正样本 {validation_counts['positives']:,}，"
            f"负样本 {validation_counts['negatives']:,}"
        )
        print(f"模型特征数：{len(metadata['model_feature_columns']):,}")
        print(f"训练特征：{train_output.resolve()}")
        print(f"验证特征：{validation_output.resolve()}")
        print(f"预处理元数据：{metadata_output.resolve()}")
    finally:
        connection.close()


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="按时间切分并生成可供树模型使用的数值特征"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/processed/window_features_48h_balanced_with_info.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/model_ready_sample"),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-category-count", type=int, default=5)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """程序入口。"""
    args = parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation-fraction 必须位于 0 和 1 之间")
    if args.min_category_count < 1:
        raise ValueError("min-category-count 必须大于或等于 1")
    if args.threads < 1:
        raise ValueError("threads 必须大于或等于 1")
    if not math.isfinite(args.validation_fraction):
        raise ValueError("validation-fraction 必须是有限数值")

    preprocess_features(
        input_path=args.input,
        output_dir=args.output_dir,
        validation_fraction=args.validation_fraction,
        min_category_count=args.min_category_count,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
