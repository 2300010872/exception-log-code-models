"""按季度生成、校验并登记全量时间窗口特征。"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb

from build_window_features import (
    WINDOWS,
    build_window_features,
    label_scan_sql,
    sql_string,
)
from validate_window_features import validate_features


@dataclass(frozen=True)
class QuarterProfile:
    key: str
    start: datetime
    end: datetime
    rows: int
    positives: int
    negatives: int
    min_sample_time: datetime
    max_sample_time: datetime


def to_datetime(value: datetime | date) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.combine(value, datetime.min.time())


def add_quarter(value: datetime) -> datetime:
    month_index = value.year * 12 + value.month - 1 + 3
    return datetime(month_index // 12, month_index % 12 + 1, 1)


def quarter_key(value: datetime) -> str:
    quarter = (value.month - 1) // 3 + 1
    return f"{value.year}-Q{quarter}"


def parse_quarter(value: str) -> datetime:
    match = re.fullmatch(r"(\d{4})-Q([1-4])", value.strip().upper())
    if match is None:
        raise argparse.ArgumentTypeError(
            f"季度 {value!r} 格式错误，应使用 YYYY-Q1 到 YYYY-Q4"
        )
    year = int(match.group(1))
    quarter = int(match.group(2))
    return datetime(year, (quarter - 1) * 3 + 1, 1)


def load_quarter_profiles(data_dir: Path) -> list[QuarterProfile]:
    label_path = data_dir / "round1_train_nc_sample_label.csv"
    if not label_path.is_file():
        raise FileNotFoundError(f"找不到标签文件：{label_path}")

    connection = duckdb.connect()
    try:
        rows = connection.execute(
            f"""
            WITH labels AS (
                {label_scan_sql(label_path.resolve())}
            )
            SELECT
                DATE_TRUNC('quarter', sample_time) AS quarter_start,
                COUNT(*)::BIGINT AS rows,
                COUNT(*) FILTER (WHERE nc_down_label)::BIGINT AS positives,
                MIN(sample_time) AS min_sample_time,
                MAX(sample_time) AS max_sample_time
            FROM labels
            GROUP BY quarter_start
            ORDER BY quarter_start
            """
        ).fetchall()
    finally:
        connection.close()

    profiles: list[QuarterProfile] = []
    for raw_start, row_count, positive_count, min_time, max_time in rows:
        start = to_datetime(raw_start)
        count = int(row_count)
        positives = int(positive_count)
        profiles.append(
            QuarterProfile(
                key=quarter_key(start),
                start=start,
                end=add_quarter(start),
                rows=count,
                positives=positives,
                negatives=count - positives,
                min_sample_time=to_datetime(min_time),
                max_sample_time=to_datetime(max_time),
            )
        )
    if not profiles:
        raise RuntimeError("标签文件中没有可用的季度样本")
    return profiles


def select_profiles(
    profiles: list[QuarterProfile],
    start_quarter: datetime | None,
    end_quarter: datetime | None,
    max_quarters: int | None,
) -> list[QuarterProfile]:
    selected = [
        profile
        for profile in profiles
        if (start_quarter is None or profile.start >= start_quarter)
        and (end_quarter is None or profile.start <= end_quarter)
    ]
    if max_quarters is not None:
        selected = selected[:max_quarters]
    if not selected:
        raise ValueError("指定范围内没有需要生成的季度")
    return selected


def json_ready(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat(sep=" ")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.in_progress")
    temporary_path.write_text(
        json.dumps(json_ready(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def write_summary(path: Path, entries: list[dict[str, Any]]) -> None:
    if not entries:
        return
    fields = (
        "quarter",
        "status",
        "start",
        "end_exclusive",
        "rows",
        "positives",
        "negatives",
        "exception_rows",
        "specific_exception_features",
        "file_bytes",
        "elapsed_seconds",
        "output_path",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: entry.get(field) for field in fields}
            for entry in entries
        )


def move_generated_metadata(
    temporary_output: Path,
    final_output: Path,
) -> Path:
    temporary_metadata = temporary_output.with_suffix(".metadata.json")
    final_metadata = final_output.with_suffix(".metadata.json")
    metadata = json.loads(temporary_metadata.read_text(encoding="utf-8"))
    metadata["output"] = str(final_output.resolve())
    final_metadata.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_metadata.unlink()
    return final_metadata


def remove_if_present(path: Path) -> None:
    if path.exists():
        path.unlink()


def existing_quarter_entry(
    profile: QuarterProfile,
    output_path: Path,
    exception_bucket_minutes: int,
    include_exception_type_features: bool,
) -> dict[str, Any]:
    validate_features(output_path, expected_rows=profile.rows)
    metadata_path = output_path.with_suffix(".metadata.json")
    if not metadata_path.is_file():
        raise RuntimeError(f"缺少季度特征映射文件：{metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("exception_bucket_minutes", 0) != exception_bucket_minutes:
        raise RuntimeError("季度文件的异常时间桶配置与当前任务不一致")
    expected_type_features = 285 if include_exception_type_features else 0
    if metadata.get("specific_exception_feature_count") != expected_type_features:
        raise RuntimeError("季度文件的具体异常类型特征配置与当前任务不一致")
    return {
        "quarter": profile.key,
        "status": "reused",
        "start": profile.start,
        "end_exclusive": profile.end,
        "rows": profile.rows,
        "positives": profile.positives,
        "negatives": profile.negatives,
        "exception_rows": None,
        "specific_exception_features": metadata.get(
            "specific_exception_feature_count"
        ),
        "file_bytes": output_path.stat().st_size,
        "elapsed_seconds": 0.0,
        "output_path": str(output_path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
    }


def generate_quarter(
    profile: QuarterProfile,
    data_dir: Path,
    exception_cache: Path,
    output_dir: Path,
    memory_limit: str,
    threads: int,
    include_exception_type_features: bool,
    exception_bucket_minutes: int,
) -> dict[str, Any]:
    file_stem = f"quarter_{profile.key.replace('-', '_')}"
    final_output = output_dir / f"{file_stem}.parquet"
    temporary_output = output_dir / f".{file_stem}.in_progress.parquet"
    temporary_metadata = temporary_output.with_suffix(".metadata.json")
    remove_if_present(temporary_output)
    remove_if_present(temporary_metadata)

    started = time.perf_counter()
    try:
        result = build_window_features(
            data_dir=data_dir,
            output_path=temporary_output,
            positive_samples=1,
            negative_samples=1,
            all_samples=True,
            exception_cache_path=exception_cache,
            include_exception_type_features=(
                include_exception_type_features
            ),
            memory_limit=memory_limit,
            threads=threads,
            sample_start=profile.start,
            sample_end=profile.end,
            exception_bucket_minutes=exception_bucket_minutes,
        )
        validate_features(temporary_output, expected_rows=profile.rows)
        if int(result["positive_count"]) != profile.positives:
            raise RuntimeError(
                f"{profile.key} 正样本数不一致："
                f"特征 {result['positive_count']}，标签 {profile.positives}"
            )

        final_metadata = move_generated_metadata(
            temporary_output,
            final_output,
        )
        remove_if_present(final_output)
        temporary_output.replace(final_output)
        return {
            "quarter": profile.key,
            "status": "completed",
            "start": profile.start,
            "end_exclusive": profile.end,
            "rows": profile.rows,
            "positives": profile.positives,
            "negatives": profile.negatives,
            "exception_rows": result["exception_rows"],
            "specific_exception_features": result[
                "specific_exception_feature_count"
            ],
            "file_bytes": final_output.stat().st_size,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "output_path": str(final_output.resolve()),
            "metadata_path": str(final_metadata.resolve()),
        }
    finally:
        remove_if_present(temporary_output)
        remove_if_present(temporary_metadata)


def dataset_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    paths = [Path(entry["output_path"]).resolve() for entry in entries]
    path_list = ", ".join(sql_string(path) for path in paths)
    connection = duckdb.connect()
    try:
        row = connection.execute(
            f"""
            SELECT
                COUNT(*)::BIGINT,
                COUNT(*) FILTER (WHERE nc_down_label)::BIGINT,
                COUNT(DISTINCT sample_id)::BIGINT,
                MIN(sample_time),
                MAX(sample_time)
            FROM read_parquet([{path_list}])
            """
        ).fetchone()
    finally:
        connection.close()
    return {
        "files": len(paths),
        "rows": int(row[0]),
        "positives": int(row[1]),
        "distinct_sample_ids": int(row[2]),
        "min_sample_time": row[3],
        "max_sample_time": row[4],
        "bytes": sum(path.stat().st_size for path in paths),
    }


def build_quarterly_features(
    data_dir: Path,
    exception_cache: Path,
    output_dir: Path,
    memory_limit: str,
    threads: int,
    start_quarter: datetime | None,
    end_quarter: datetime | None,
    max_quarters: int | None,
    overwrite: bool,
    include_exception_type_features: bool,
    exception_bucket_minutes: int,
) -> dict[str, Any]:
    if not exception_cache.is_file():
        raise FileNotFoundError(f"找不到聚合异常缓存：{exception_cache}")
    if start_quarter and end_quarter and start_quarter > end_quarter:
        raise ValueError("start-quarter 不能晚于 end-quarter")

    profiles = select_profiles(
        load_quarter_profiles(data_dir),
        start_quarter,
        end_quarter,
        max_quarters,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "quarterly_features_manifest.json"
    summary_path = output_dir / "quarter_summary.csv"
    manifest: dict[str, Any] = {
        "data_dir": str(data_dir.resolve()),
        "exception_cache": str(exception_cache.resolve()),
        "output_dir": str(output_dir.resolve()),
        "features_glob": str(
            output_dir.resolve() / "quarter_*.parquet"
        ),
        "history_windows": list(WINDOWS),
        "include_exception_type_features": (
            include_exception_type_features
        ),
        "exception_bucket_minutes": exception_bucket_minutes,
        "memory_limit": memory_limit,
        "threads": threads,
        "quarters": [],
    }
    entries: list[dict[str, Any]] = []
    expected_rows = sum(profile.rows for profile in profiles)
    print(
        f"季度范围：{profiles[0].key} 至 {profiles[-1].key}，"
        f"共 {len(profiles)} 个季度、{expected_rows:,} 个样本",
        flush=True,
    )

    for index, profile in enumerate(profiles, start=1):
        file_stem = f"quarter_{profile.key.replace('-', '_')}"
        output_path = output_dir / f"{file_stem}.parquet"
        metadata_path = output_path.with_suffix(".metadata.json")
        print(
            f"\n[{index}/{len(profiles)}] {profile.key}："
            f"{profile.rows:,} 行，正样本 {profile.positives:,}",
            flush=True,
        )
        try:
            entry = None
            if output_path.is_file() and not overwrite:
                try:
                    entry = existing_quarter_entry(
                        profile,
                        output_path,
                        exception_bucket_minutes,
                        include_exception_type_features,
                    )
                    print(
                        f"{profile.key} 已存在且校验通过，跳过计算",
                        flush=True,
                    )
                except Exception as existing_error:
                    print(
                        f"{profile.key} 旧文件不能复用，将重新生成："
                        f"{existing_error}",
                        flush=True,
                    )
                    remove_if_present(output_path)
                    remove_if_present(metadata_path)
            if entry is None:
                if overwrite:
                    remove_if_present(output_path)
                    remove_if_present(metadata_path)
                entry = generate_quarter(
                    profile=profile,
                    data_dir=data_dir,
                    exception_cache=exception_cache,
                    output_dir=output_dir,
                    memory_limit=memory_limit,
                    threads=threads,
                    include_exception_type_features=(
                        include_exception_type_features
                    ),
                    exception_bucket_minutes=exception_bucket_minutes,
                )
                print(
                    f"{profile.key} 完成：{entry['elapsed_seconds']:.1f} 秒，"
                    f"{entry['file_bytes'] / 1024 / 1024:.2f} MB",
                    flush=True,
                )
        except Exception as exc:
            failed_entry = {
                "quarter": profile.key,
                "status": "failed",
                "start": profile.start,
                "end_exclusive": profile.end,
                "rows": profile.rows,
                "positives": profile.positives,
                "negatives": profile.negatives,
                "error": f"{type(exc).__name__}: {exc}",
            }
            entries.append(failed_entry)
            manifest["quarters"] = entries
            write_json_atomic(manifest_path, manifest)
            write_summary(summary_path, entries)
            raise

        entries.append(entry)
        manifest["quarters"] = entries
        write_json_atomic(manifest_path, manifest)
        write_summary(summary_path, entries)

    combined = dataset_summary(entries)
    if combined["rows"] != expected_rows:
        raise RuntimeError(
            f"季度合计行数不一致：实际 {combined['rows']:,}，"
            f"预期 {expected_rows:,}"
        )
    if combined["distinct_sample_ids"] != combined["rows"]:
        raise RuntimeError(
            "季度数据合并后 sample_id 不唯一："
            f"{combined['rows']:,} 行，"
            f"{combined['distinct_sample_ids']:,} 个不同 sample_id"
        )
    manifest["dataset_summary"] = combined
    manifest["status"] = "complete"
    write_json_atomic(manifest_path, manifest)
    print(
        f"\n季度全量特征完成：{combined['rows']:,} 行，"
        f"正样本 {combined['positives']:,}，{combined['files']} 个文件",
        flush=True,
    )
    print(f"输出目录：{output_dir.resolve()}", flush=True)
    print(f"季度汇总：{summary_path.resolve()}", flush=True)
    print(f"生成清单：{manifest_path.resolve()}", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按季度生成和校验全量时间窗口特征"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--exception-cache",
        type=Path,
        default=Path("data/processed/nc_exceptions_aggregated.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/window_features_48h_quarterly"),
    )
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--exception-bucket-minutes",
        type=int,
        default=5,
        help="异常日志时间桶大小；当前数据的样本时间与5分钟桶精确对齐",
    )
    parser.add_argument("--start-quarter", type=parse_quarter, default=None)
    parser.add_argument("--end-quarter", type=parse_quarter, default=None)
    parser.add_argument(
        "--max-quarters",
        type=int,
        default=0,
        help="最多处理前 N 个季度；0 表示处理全部",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--disable-exception-type-features",
        action="store_true",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("threads 必须大于或等于1")
    if args.max_quarters < 0:
        raise ValueError("max-quarters 不能小于0")
    build_quarterly_features(
        data_dir=args.data_dir,
        exception_cache=args.exception_cache,
        output_dir=args.output_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
        start_quarter=args.start_quarter,
        end_quarter=args.end_quarter,
        max_quarters=args.max_quarters or None,
        overwrite=args.overwrite,
        include_exception_type_features=(
            not args.disable_exception_type_features
        ),
        exception_bucket_minutes=args.exception_bucket_minutes,
    )


if __name__ == "__main__":
    main()
