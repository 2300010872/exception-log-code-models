"""为一个滚动时间折独立拟合并应用特征预处理规则。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

from preprocess_features import (
    FREQUENCY_COLUMNS,
    LOW_CARDINALITY_COLUMNS,
    build_select_sql,
    category_profile,
    class_counts,
    materialize_mapped_categories,
    specific_exception_count_columns,
    sql_string,
    validate_split,
    write_parquet,
)


def preprocess_fold(
    train_input: Path,
    validation_input: Path,
    output_dir: Path,
    min_category_count: int = 5,
    memory_limit: str = "4GB",
    threads: int = 4,
    derived_feature_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    if not train_input.is_file():
        raise FileNotFoundError(f"找不到折训练特征：{train_input}")
    if not validation_input.is_file():
        raise FileNotFoundError(f"找不到折验证特征：{validation_input}")
    if min_category_count < 1:
        raise ValueError("min_category_count 必须大于等于1")
    if threads < 1:
        raise ValueError("threads 必须大于等于1")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_output = output_dir / "train_features.parquet"
    validation_output = output_dir / "validation_features.parquet"
    metadata_output = output_dir / "preprocessing_metadata.json"

    connection = duckdb.connect()
    try:
        connection.execute(f"SET memory_limit = {sql_string(memory_limit)}")
        connection.execute(f"SET threads = {threads}")
        connection.execute(
            f"""
            CREATE TEMP VIEW train_raw AS
            SELECT * FROM read_parquet({sql_string(train_input.resolve())})
            """
        )
        connection.execute(
            f"""
            CREATE TEMP VIEW validation_raw AS
            SELECT * FROM read_parquet({sql_string(validation_input.resolve())})
            """
        )

        train_counts = class_counts(connection, "train_raw")
        validation_counts = class_counts(connection, "validation_raw")
        validate_split(train_counts, "训练集")
        validate_split(validation_counts, "验证集")

        low_profiles = {
            column: category_profile(
                connection,
                column,
                min_category_count,
            )
            for column in LOW_CARDINALITY_COLUMNS
        }
        frequency_profiles = {
            column: category_profile(
                connection,
                column,
                min_category_count,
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
            derived_feature_names,
        )
        validation_query, _ = build_select_sql(
            "validation_mapped",
            low_profiles,
            frequency_profiles,
            train_counts["rows"],
            specific_count_columns,
            derived_feature_names,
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
        identifier_columns = {
            "sample_id",
            "nc_ip",
            "sample_time",
            "nc_down_label",
        }
        metadata = {
            "train_input": str(train_input.resolve()),
            "validation_input": str(validation_input.resolve()),
            "min_category_count": min_category_count,
            "train": train_counts,
            "validation": validation_counts,
            "feature_columns": feature_columns,
            "model_feature_columns": [
                column
                for column in feature_columns
                if column not in identifier_columns
            ],
            "feature_groups": {
                "low_cardinality_one_hot": list(LOW_CARDINALITY_COLUMNS),
                "frequency_encoded": list(FREQUENCY_COLUMNS),
                "specific_exception_counts": list(
                    specific_count_columns
                ),
                "derived_temporal": list(derived_feature_names),
            },
            "encodings": encoding_metadata,
        }
        metadata_output.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "train_path": str(train_output.resolve()),
            "validation_path": str(validation_output.resolve()),
            "metadata_path": str(metadata_output.resolve()),
            "train": train_counts,
            "validation": validation_counts,
            "feature_count": len(metadata["model_feature_columns"]),
        }
    finally:
        connection.close()
