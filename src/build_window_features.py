"""根据采样时间之前的异常日志构造多时间窗口特征。"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

try:
    import duckdb
except ImportError as exc:
    raise SystemExit(
        "缺少依赖 duckdb，请先执行：pip install duckdb"
    ) from exc


WINDOWS = {
    "1h": "1 hour",
    "6h": "6 hours",
    "12h": "12 hours",
    "24h": "24 hours",
    "48h": "48 hours",
}

WINDOW_MINUTES = (60, 6 * 60, 12 * 60, 24 * 60, 48 * 60)

INFO_COLUMNS = (
    "physical_model",
    "cpu_generation_full",
    "manufacturer",
    "cluster_alias",
    "cluster_usage",
    "mem_pn",
    "mem_manufacturer",
    "bios_version",
    "os_release",
    "bmc_version",
)


def sql_string(value: str | Path) -> str:
    """把路径或文本转换为安全的 DuckDB 字符串字面量。"""
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    """把列名转换为安全的 DuckDB 标识符。"""
    return '"' + value.replace('"', '""') + '"'


def exception_scan_sql(exception_path: Path) -> str:
    """生成异常日志 CSV 的读取 SQL。"""
    return f"""
        SELECT
            nc_ip,
            exception_name,
            TRY_CAST(exception_time AS TIMESTAMP) AS exception_time
        FROM read_csv(
            {sql_string(exception_path)},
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


def label_scan_sql(label_path: Path) -> str:
    """生成标签 CSV 的读取 SQL。"""
    return f"""
        SELECT
            nc_ip,
            TRY_CAST(sample_time AS TIMESTAMP) AS sample_time,
            nc_down_label
        FROM read_csv(
            {sql_string(label_path)},
            header = true,
            columns = {{
                'nc_ip': 'VARCHAR',
                'sample_time': 'VARCHAR',
                'nc_down_label': 'BOOLEAN'
            }}
        )
        WHERE nc_ip IS NOT NULL
          AND TRY_CAST(sample_time AS TIMESTAMP) IS NOT NULL
          AND nc_down_label IS NOT NULL
    """


def sample_time_condition(
    sample_start: datetime | None,
    sample_end: datetime | None,
) -> str:
    """生成样本时间的左闭右开过滤条件。"""
    conditions: list[str] = []
    if sample_start is not None:
        conditions.append(
            f"sample_time >= {sql_string(sample_start.isoformat(sep=' '))}"
            "::TIMESTAMP"
        )
    if sample_end is not None:
        conditions.append(
            f"sample_time < {sql_string(sample_end.isoformat(sep=' '))}"
            "::TIMESTAMP"
        )
    return " AND ".join(conditions) if conditions else "TRUE"


def info_scan_sql(info_path: Path) -> str:
    """生成服务器静态信息 CSV 的读取 SQL。"""
    columns = ",\n            ".join(INFO_COLUMNS)
    column_types = ",\n                ".join(
        ["'nc_ip': 'VARCHAR'"]
        + [f"'{column}': 'VARCHAR'" for column in INFO_COLUMNS]
    )
    return f"""
        SELECT
            nc_ip,
            {columns}
        FROM read_csv(
            {sql_string(info_path)},
            header = true,
            columns = {{
                {column_types}
            }}
        )
        WHERE nc_ip IS NOT NULL
    """


def per_type_aggregate_expressions() -> str:
    """先按样本和异常类型生成各时间窗口计数。"""
    expressions: list[str] = []
    for suffix, interval in WINDOWS.items():
        expressions.append(
            f"""COALESCE(SUM(e.event_count) FILTER (
                WHERE e.exception_time >= s.sample_time - INTERVAL '{interval}'
            ), 0)::BIGINT AS exception_count_{suffix}"""
        )
    return ",\n                ".join(expressions)


def exception_type_feature_map(
    exception_types: list[str],
) -> dict[str, str]:
    """生成“原始异常名 -> 安全特征前缀”的稳定映射。"""
    mapping: dict[str, str] = {}
    used_prefixes: set[str] = set()
    for index, exception_name in enumerate(sorted(exception_types), start=1):
        base = re.sub(r"[^0-9A-Za-z_]+", "_", exception_name).strip("_").lower()
        if not base:
            base = f"exception_type_{index:03d}"
        if base[0].isdigit():
            base = f"exception_type_{base}"

        prefix = base
        duplicate_index = 2
        while prefix in used_prefixes:
            prefix = f"{base}_{duplicate_index}"
            duplicate_index += 1
        mapping[exception_name] = prefix
        used_prefixes.add(prefix)
    return mapping


def combined_aggregate_expressions(
    type_feature_map: dict[str, str],
) -> str:
    """由“样本-异常类型”计数汇总总量、类型数和类型专属计数。"""
    expressions: list[str] = []
    for suffix in WINDOWS:
        count_column = sql_identifier(f"exception_count_{suffix}")
        expressions.extend(
            [
                f"COALESCE(SUM({count_column}), 0)::BIGINT "
                f"AS {count_column}",
                f"COUNT(*) FILTER (WHERE exception_name IS NOT NULL "
                f"AND {count_column} > 0)::BIGINT "
                f"AS {sql_identifier(f'exception_type_count_{suffix}')}",
            ]
        )

    for exception_name, prefix in type_feature_map.items():
        for suffix in WINDOWS:
            source_column = sql_identifier(f"exception_count_{suffix}")
            feature_column = sql_identifier(f"{prefix}_count_{suffix}")
            expressions.append(
                f"COALESCE(MAX({source_column}) FILTER ("
                f"WHERE exception_name = {sql_string(exception_name)}"
                f"), 0)::BIGINT AS {feature_column}"
            )
    expressions.append("MAX(last_exception_time) AS last_exception_time")
    return ",\n                ".join(expressions)


def type_feature_select_columns(
    type_feature_map: dict[str, str],
) -> list[str]:
    """返回最终宽表中的类型专属计数列。"""
    return [
        f"a.{sql_identifier(f'{prefix}_count_{suffix}')}"
        for prefix in type_feature_map.values()
        for suffix in WINDOWS
    ]


def feature_query(type_feature_map: dict[str, str]) -> str:
    """生成无未来信息的时间窗口特征查询。"""
    info_columns = ",\n            ".join(
        f"i.{column}" for column in INFO_COLUMNS
    )
    missing_count = " +\n                ".join(
        f"CASE WHEN i.{column} IS NULL THEN 1 ELSE 0 END"
        for column in INFO_COLUMNS
    )
    type_columns = type_feature_select_columns(type_feature_map)
    type_column_sql = ""
    if type_columns:
        type_column_sql = ",\n            " + ",\n            ".join(type_columns)
    return f"""
        WITH sample_exception_types AS (
            SELECT
                s.sample_id,
                e.exception_name,
                {per_type_aggregate_expressions()},
                MAX(e.last_event_time) AS last_exception_time
            FROM samples AS s
            LEFT JOIN exceptions AS e
              ON e.nc_ip = s.nc_ip
             AND e.exception_time >= s.sample_time - INTERVAL '48 hours'
             AND e.exception_time < s.sample_time
            GROUP BY s.sample_id, s.sample_time, e.exception_name
        ),
        aggregated AS (
            SELECT
                sample_id,
                {combined_aggregate_expressions(type_feature_map)}
            FROM sample_exception_types
            GROUP BY sample_id
        )
        SELECT
            s.sample_id,
            s.nc_ip,
            s.sample_time,
            s.nc_down_label,
            i.nc_ip IS NOT NULL AS has_server_info,
            ({missing_count})::INTEGER AS info_missing_count,
            {info_columns},
            a.exception_count_1h,
            a.exception_count_6h,
            a.exception_count_12h,
            a.exception_count_24h,
            a.exception_count_48h,
            a.exception_type_count_1h,
            a.exception_type_count_6h,
            a.exception_type_count_12h,
            a.exception_type_count_24h,
            a.exception_type_count_48h{type_column_sql},
            DATE_DIFF('second', a.last_exception_time, s.sample_time)
                AS seconds_since_last_exception,
            COALESCE(
                a.exception_count_6h::DOUBLE
                / NULLIF(a.exception_count_48h, 0),
                0.0
            ) AS exception_ratio_6h_in_48h,
            COALESCE(
                a.exception_count_12h::DOUBLE
                / NULLIF(a.exception_count_48h, 0),
                0.0
            ) AS exception_ratio_12h_in_48h,
            COALESCE(
                a.exception_count_24h::DOUBLE
                / NULLIF(a.exception_count_48h, 0),
                0.0
            ) AS exception_ratio_24h_in_48h
        FROM samples AS s
        JOIN aggregated AS a USING (sample_id)
        LEFT JOIN server_info AS i USING (nc_ip)
    """


def create_source_tables(
    connection: duckdb.DuckDBPyConnection,
    label_path: Path,
    exception_path: Path,
    info_path: Path,
    exception_cache_path: Path | None,
    positive_samples: int,
    negative_samples: int,
    all_samples: bool,
    sample_start: datetime | None,
    sample_end: datetime | None,
    exception_bucket_minutes: int,
) -> None:
    """创建本次计算使用的异常日志和样本临时表。"""
    labels_sql = label_scan_sql(label_path)
    time_condition = sample_time_condition(sample_start, sample_end)
    if all_samples:
        sample_query = f"""
            WITH labels AS (
                {labels_sql}
            ),
            numbered_labels AS (
                SELECT
                    ROW_NUMBER() OVER (
                        ORDER BY sample_time, nc_ip
                    )::BIGINT AS sample_id,
                    nc_ip,
                    sample_time,
                    nc_down_label
                FROM labels
            )
            SELECT
                sample_id,
                nc_ip,
                sample_time,
                nc_down_label
            FROM numbered_labels
            WHERE {time_condition}
        """
    else:
        sample_query = f"""
            WITH all_labels AS (
                {labels_sql}
            ),
            labels AS (
                SELECT *
                FROM all_labels
                WHERE {time_condition}
            ),
            positive_per_server AS (
                SELECT
                    nc_ip,
                    sample_time,
                    nc_down_label,
                    ROW_NUMBER() OVER (
                        PARTITION BY nc_ip
                        ORDER BY HASH(sample_time)
                    ) AS server_sample_rank
                FROM labels
                WHERE nc_down_label
            ),
            positive_ranked AS (
                SELECT
                    nc_ip,
                    sample_time,
                    nc_down_label,
                    ROW_NUMBER() OVER (
                        ORDER BY HASH(nc_ip, sample_time)
                    ) AS class_sample_rank
                FROM positive_per_server
                WHERE server_sample_rank = 1
            ),
            selected_positive AS (
                SELECT nc_ip, sample_time, nc_down_label
                FROM positive_ranked
                WHERE class_sample_rank <= {positive_samples}
            ),
            negative_per_server AS (
                SELECT
                    labels.nc_ip,
                    labels.sample_time,
                    labels.nc_down_label,
                    ROW_NUMBER() OVER (
                        PARTITION BY labels.nc_ip
                        ORDER BY HASH(labels.sample_time)
                    ) AS server_sample_rank
                FROM labels
                WHERE NOT labels.nc_down_label
                  AND labels.nc_ip NOT IN (
                      SELECT nc_ip FROM selected_positive
                  )
            ),
            negative_ranked AS (
                SELECT
                    nc_ip,
                    sample_time,
                    nc_down_label,
                    ROW_NUMBER() OVER (
                        ORDER BY HASH(nc_ip, sample_time)
                    ) AS class_sample_rank
                FROM negative_per_server
                WHERE server_sample_rank = 1
            ),
            selected_samples AS (
                SELECT nc_ip, sample_time, nc_down_label
                FROM selected_positive
                UNION ALL
                SELECT nc_ip, sample_time, nc_down_label
                FROM negative_ranked
                WHERE class_sample_rank <= {negative_samples}
            )
            SELECT
                ROW_NUMBER() OVER (
                    ORDER BY sample_time, nc_ip
                )::BIGINT AS sample_id,
                nc_ip,
                sample_time,
                nc_down_label
            FROM selected_samples
        """
    connection.execute(f"CREATE TEMP TABLE samples AS {sample_query}")

    if exception_bucket_minutes > 0:
        off_grid_count = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM samples
            WHERE EPOCH_MS(sample_time)
                % {exception_bucket_minutes * 60 * 1000} <> 0
            """
        ).fetchone()[0]
        if off_grid_count:
            raise RuntimeError(
                f"有 {off_grid_count:,} 个样本没有对齐到 "
                f"{exception_bucket_minutes} 分钟，不能进行无损时间桶聚合"
            )

    connection.execute(
        """
        CREATE TEMP TABLE sample_bounds AS
        SELECT
            nc_ip,
            MIN(sample_time) - INTERVAL '48 hours' AS history_start,
            MAX(sample_time) AS history_end
        FROM samples
        GROUP BY nc_ip
        """
    )
    connection.execute(
        f"""
        CREATE TEMP TABLE server_info AS
        SELECT source.*
        FROM ({info_scan_sql(info_path)}) AS source
        INNER JOIN (
            SELECT DISTINCT nc_ip
            FROM samples
        ) AS selected USING (nc_ip)
        """
    )
    if exception_cache_path is not None:
        exception_source = f"""
            SELECT
                nc_ip,
                exception_name,
                exception_time,
                event_count
            FROM read_parquet({sql_string(exception_cache_path)})
        """
    else:
        exception_source = f"""
            SELECT
                nc_ip,
                exception_name,
                exception_time,
                COUNT(*)::BIGINT AS event_count
            FROM ({exception_scan_sql(exception_path)})
            GROUP BY nc_ip, exception_name, exception_time
        """
    if exception_bucket_minutes > 0:
        connection.execute(
            f"""
            CREATE TEMP TABLE exceptions AS
            SELECT
                source.nc_ip,
                source.exception_name,
                TIME_BUCKET(
                    INTERVAL '{exception_bucket_minutes} minutes',
                    source.exception_time
                ) AS exception_time,
                SUM(source.event_count)::BIGINT AS event_count,
                MAX(source.exception_time) AS last_event_time
            FROM ({exception_source}) AS source
            INNER JOIN sample_bounds AS bounds
              ON source.nc_ip = bounds.nc_ip
             AND source.exception_time >= bounds.history_start
             AND source.exception_time < bounds.history_end
            GROUP BY
                source.nc_ip,
                source.exception_name,
                TIME_BUCKET(
                    INTERVAL '{exception_bucket_minutes} minutes',
                    source.exception_time
                )
            """
        )
    else:
        connection.execute(
            f"""
            CREATE TEMP TABLE exceptions AS
            SELECT
                source.*,
                source.exception_time AS last_event_time
            FROM ({exception_source}) AS source
            INNER JOIN sample_bounds AS bounds
              ON source.nc_ip = bounds.nc_ip
             AND source.exception_time >= bounds.history_start
             AND source.exception_time < bounds.history_end
            """
        )


def load_exception_types(
    connection: duckdb.DuckDBPyConnection,
    exception_cache_path: Path | None,
) -> list[str]:
    """读取需要展开为数值列的全部异常类型。"""
    if exception_cache_path is not None:
        source = (
            f"read_parquet({sql_string(exception_cache_path.resolve())})"
        )
    else:
        source = "exceptions"
    return [
        str(row[0])
        for row in connection.execute(
            f"""
            SELECT DISTINCT exception_name
            FROM {source}
            WHERE exception_name IS NOT NULL
            ORDER BY exception_name
            """
        ).fetchall()
    ]


def write_features(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    type_feature_map: dict[str, str],
) -> None:
    """根据输出文件扩展名写入 Parquet 或 CSV。"""
    output_literal = sql_string(output_path)
    if output_path.suffix.lower() == ".parquet":
        copy_options = "FORMAT PARQUET, COMPRESSION ZSTD"
    elif output_path.suffix.lower() == ".csv":
        copy_options = "FORMAT CSV, HEADER TRUE"
    else:
        raise ValueError("输出文件必须使用 .parquet 或 .csv 扩展名")

    connection.execute(
        f"COPY ({feature_query(type_feature_map)}) "
        f"TO {output_literal} ({copy_options})"
    )


def write_feature_metadata(
    output_path: Path,
    type_feature_map: dict[str, str],
    exception_bucket_minutes: int,
) -> Path:
    """保存具体异常类型与生成列之间的对应关系。"""
    metadata_path = output_path.with_suffix(".metadata.json")
    type_features = []
    for exception_name, prefix in type_feature_map.items():
        type_features.append(
            {
                "exception_name": exception_name,
                "feature_prefix": prefix,
                "columns": {
                    suffix: f"{prefix}_count_{suffix}"
                    for suffix in WINDOWS
                },
            }
        )
    metadata = {
        "output": str(output_path.resolve()),
        "history_windows": list(WINDOWS),
        "exception_bucket_minutes": exception_bucket_minutes,
        "specific_exception_type_count": len(type_feature_map),
        "specific_exception_feature_count": (
            len(type_feature_map) * len(WINDOWS)
        ),
        "specific_exception_features": type_features,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata_path


def build_window_features(
    data_dir: Path,
    output_path: Path,
    positive_samples: int,
    negative_samples: int,
    all_samples: bool,
    exception_cache_path: Path | None,
    include_exception_type_features: bool,
    memory_limit: str,
    threads: int,
    sample_start: datetime | None = None,
    sample_end: datetime | None = None,
    exception_bucket_minutes: int = 0,
) -> dict[str, object]:
    """构造并保存时间窗口特征。"""
    label_path = data_dir / "round1_train_nc_sample_label.csv"
    exception_path = data_dir / "round1_train_nc_exceptions.csv"
    info_path = data_dir / "round1_train_nc_info.csv"

    for source_path in (label_path, exception_path, info_path):
        if not source_path.is_file():
            raise FileNotFoundError(f"找不到数据文件：{source_path}")

    if exception_cache_path is not None and not exception_cache_path.is_file():
        raise FileNotFoundError(f"找不到聚合异常缓存：{exception_cache_path}")
    if (
        sample_start is not None
        and sample_end is not None
        and sample_start >= sample_end
    ):
        raise ValueError("sample_start 必须早于 sample_end")
    if exception_bucket_minutes < 0:
        raise ValueError("exception_bucket_minutes 不能小于0")
    if exception_bucket_minutes > 0 and any(
        minutes % exception_bucket_minutes != 0
        for minutes in WINDOW_MINUTES
    ):
        raise ValueError(
            "所有时间窗口必须是 exception_bucket_minutes 的整数倍"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_directory = output_path.parent / "duckdb_temp"
    temp_directory.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = {sql_string(memory_limit)}")
        connection.execute(f"SET threads = {threads}")
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(
            f"SET temp_directory = {sql_string(temp_directory.resolve())}"
        )

        print("1/3 正在读取本次使用的异常日志和标签样本……")
        create_source_tables(
            connection=connection,
            label_path=label_path.resolve(),
            exception_path=exception_path.resolve(),
            info_path=info_path.resolve(),
            exception_cache_path=(
                exception_cache_path.resolve()
                if exception_cache_path is not None
                else None
            ),
            positive_samples=positive_samples,
            negative_samples=negative_samples,
            all_samples=all_samples,
            sample_start=sample_start,
            sample_end=sample_end,
            exception_bucket_minutes=exception_bucket_minutes,
        )

        exception_count = connection.execute(
            "SELECT COUNT(*) FROM exceptions"
        ).fetchone()[0]
        sample_count = connection.execute(
            "SELECT COUNT(*) FROM samples"
        ).fetchone()[0]
        if sample_count == 0:
            raise RuntimeError("当前异常日志范围内没有找到对应的标签样本")

        if include_exception_type_features:
            exception_types = load_exception_types(
                connection,
                exception_cache_path,
            )
            type_feature_map = exception_type_feature_map(exception_types)
        else:
            type_feature_map = {}

        print(
            f"2/3 开始聚合：{exception_count:,} 条异常，"
            f"{sample_count:,} 个样本，{len(type_feature_map):,} 种具体异常……"
        )
        write_features(
            connection,
            output_path.resolve(),
            type_feature_map,
        )
        metadata_path = write_feature_metadata(
            output_path,
            type_feature_map,
            exception_bucket_minutes,
        )

        positive_count = connection.execute(
            "SELECT COUNT(*) FROM samples WHERE nc_down_label"
        ).fetchone()[0]
        info_match_count = connection.execute(
            "SELECT COUNT(*) FROM server_info"
        ).fetchone()[0]
        print(f"3/3 特征文件已生成：{output_path.resolve()}")
        print(
            f"样本数：{sample_count:,}，正样本数：{positive_count:,}，"
            f"正样本比例：{positive_count / sample_count:.4%}"
        )
        print(f"匹配到静态信息的服务器：{info_match_count:,}/{sample_count:,}")
        print(
            f"具体异常类型特征：{len(type_feature_map) * len(WINDOWS):,} 列，"
            f"映射文件：{metadata_path.resolve()}"
        )
        return {
            "output_path": str(output_path.resolve()),
            "metadata_path": str(metadata_path.resolve()),
            "sample_count": int(sample_count),
            "positive_count": int(positive_count),
            "exception_rows": int(exception_count),
            "specific_exception_type_count": len(type_feature_map),
            "specific_exception_feature_count": (
                len(type_feature_map) * len(WINDOWS)
            ),
            "exception_bucket_minutes": exception_bucket_minutes,
        }
    finally:
        connection.close()


def parse_datetime(value: str) -> datetime:
    """解析命令行中的 ISO 日期或时间。"""
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"无法解析时间 {value!r}，请使用 YYYY-MM-DD 或 ISO 时间"
        ) from exc


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="根据 sample_time 之前的异常日志生成时间窗口特征"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/window_features_48h_balanced_with_info.parquet"
        ),
    )
    parser.add_argument(
        "--positive-samples",
        type=int,
        default=100,
        help="抽取的正样本服务器数量，每台服务器最多一个样本",
    )
    parser.add_argument(
        "--negative-samples",
        type=int,
        default=400,
        help="抽取的负样本服务器数量，每台服务器最多一个样本",
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="使用标签文件中的全部样本，不进行平衡抽样",
    )
    parser.add_argument(
        "--exception-cache",
        type=Path,
        default=None,
        help="可选的异常日志聚合 Parquet，包含 event_count 字段",
    )
    parser.add_argument(
        "--disable-exception-type-features",
        action="store_true",
        help="不生成每一种具体异常在各时间窗口内的计数列",
    )
    parser.add_argument(
        "--sample-start",
        type=parse_datetime,
        default=None,
        help="样本开始时间（包含），例如 2019-01-01",
    )
    parser.add_argument(
        "--sample-end",
        type=parse_datetime,
        default=None,
        help="样本结束时间（不包含），例如 2019-04-01",
    )
    parser.add_argument(
        "--exception-bucket-minutes",
        type=int,
        default=0,
        help="按指定分钟聚合异常；0 表示保留原始时间粒度",
    )
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    """程序入口。"""
    args = parse_args()
    if args.positive_samples < 1 or args.negative_samples < 1:
        raise ValueError("positive-samples 和 negative-samples 必须大于 0")
    if args.threads < 1:
        raise ValueError("threads 必须大于或等于 1")

    build_window_features(
        data_dir=args.data_dir,
        output_path=args.output,
        positive_samples=args.positive_samples,
        negative_samples=args.negative_samples,
        all_samples=args.all_samples,
        exception_cache_path=args.exception_cache,
        include_exception_type_features=(
            not args.disable_exception_type_features
        ),
        memory_limit=args.memory_limit,
        threads=args.threads,
        sample_start=args.sample_start,
        sample_end=args.sample_end,
        exception_bucket_minutes=args.exception_bucket_minutes,
    )


if __name__ == "__main__":
    main()
