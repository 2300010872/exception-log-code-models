"""流式描述 ECSMPF 数据集，支持直接读取 ZIP 中的大型 CSV。

默认完整扫描标签、宕机和设备信息表，并只扫描前 2,000,000 条异常日志。
使用 ``--exception-max-rows 0`` 可完整扫描约 16.7 GB 的异常日志。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import TextIOWrapper
from pathlib import Path
from statistics import median
from typing import Any, Iterator, TextIO
from zipfile import ZipFile, ZipInfo


EXPECTED_FILES = (
    "round1_train_nc_exceptions.csv",
    "round1_train_nc_sample_label.csv",
    "round1_train_nc_down.csv",
    "round1_train_nc_info.csv",
)

HORIZONS_SECONDS = {
    "5m": 5 * 60,
    "1h": 60 * 60,
    "6h": 6 * 60 * 60,
    "12h": 12 * 60 * 60,
    "24h": 24 * 60 * 60,
    "48h": 48 * 60 * 60,
    "72h": 72 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
    "14d": 14 * 24 * 60 * 60,
    "30d": 30 * 24 * 60 * 60,
}

DEFAULT_ROLLING_VALIDATION_PERIODS = (
    ("2018-Q1", datetime(2018, 1, 1), datetime(2018, 4, 1)),
    ("2018-Q2", datetime(2018, 4, 1), datetime(2018, 7, 1)),
    ("2018-Q3", datetime(2018, 7, 1), datetime(2018, 10, 1)),
    ("2018-Q4", datetime(2018, 10, 1), datetime(2019, 1, 1)),
    ("2019-Q1", datetime(2019, 1, 1), datetime(2019, 4, 1)),
    ("2019-Q2", datetime(2019, 4, 1), datetime(2019, 7, 1)),
    ("2019-Q3", datetime(2019, 7, 1), datetime(2019, 10, 1)),
    ("2019-Q4", datetime(2019, 10, 1), datetime(2020, 1, 1)),
    ("2020-Q1", datetime(2020, 1, 1), datetime(2020, 4, 1)),
    ("2020-Q2", datetime(2020, 4, 1), datetime(2020, 7, 1)),
)
DEFAULT_ROLLING_TRAIN_START = datetime(2016, 1, 1)
DEFAULT_PURGE_SECONDS = 48 * 60 * 60

TRUE_VALUES = {"1", "true", "t", "yes", "y"}
FALSE_VALUES = {"0", "false", "f", "no", "n"}


@dataclass
class ProfileResult:
    profile: dict[str, Any]
    server_ids: set[str]


class DatasetSource:
    """按文件名访问目录或 ZIP 中的 CSV。"""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.archive: ZipFile | None = None
        self.members: dict[str, ZipInfo | Path] = {}

    def __enter__(self) -> DatasetSource:
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self.archive = ZipFile(self.path)
            for info in self.archive.infolist():
                if not info.is_dir():
                    self.members[Path(info.filename).name] = info
        elif self.path.is_dir():
            for basename in EXPECTED_FILES:
                candidate = self.path / basename
                if candidate.is_file():
                    self.members[basename] = candidate
        else:
            raise FileNotFoundError(f"数据源不是目录或 ZIP：{self.path}")

        missing = sorted(set(EXPECTED_FILES) - set(self.members))
        if missing:
            raise FileNotFoundError(
                "数据源缺少文件：" + ", ".join(missing)
            )
        return self

    def __exit__(self, *_: object) -> None:
        if self.archive is not None:
            self.archive.close()

    @contextmanager
    def open_text(self, basename: str) -> Iterator[TextIO]:
        member = self.members[basename]
        if isinstance(member, ZipInfo):
            assert self.archive is not None
            with self.archive.open(member) as raw:
                with TextIOWrapper(
                    raw,
                    encoding="utf-8-sig",
                    errors="replace",
                    newline="",
                ) as text:
                    yield text
        else:
            with member.open(
                "r",
                encoding="utf-8-sig",
                errors="replace",
                newline="",
            ) as text:
                yield text

    @contextmanager
    def open_binary(self, basename: str) -> Iterator[Any]:
        member = self.members[basename]
        if isinstance(member, ZipInfo):
            assert self.archive is not None
            with self.archive.open(member) as raw:
                yield raw
        else:
            with member.open("rb") as raw:
                yield raw

    def file_metadata(self, basename: str) -> dict[str, Any]:
        member = self.members[basename]
        if isinstance(member, ZipInfo):
            return {
                "member": member.filename,
                "uncompressed_bytes": member.file_size,
                "compressed_bytes": member.compress_size,
            }
        return {
            "path": str(member.resolve()),
            "uncompressed_bytes": member.stat().st_size,
            "compressed_bytes": None,
        }


def discover_source(data_dir: Path) -> Path:
    if all((data_dir / name).is_file() for name in EXPECTED_FILES):
        return data_dir
    archives = sorted(data_dir.glob("*.zip"))
    if len(archives) == 1:
        return archives[0]
    if not archives:
        raise FileNotFoundError(
            f"{data_dir} 中既没有完整 CSV，也没有 ZIP 数据包"
        )
    raise RuntimeError(
        f"{data_dir} 中有多个 ZIP，请使用 --source 指定："
        + ", ".join(str(path) for path in archives)
    )


def parse_datetime(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def parse_boolean(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    return None


def quarter_key(value: datetime) -> str:
    return f"{value.year}-Q{(value.month - 1) // 3 + 1}"


def quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)

    def value_at(fraction: float) -> float:
        index = round((len(ordered) - 1) * fraction)
        return float(ordered[index])

    return {
        "min": float(ordered[0]),
        "p25": value_at(0.25),
        "median": float(median(ordered)),
        "p75": value_at(0.75),
        "p95": value_at(0.95),
        "max": float(ordered[-1]),
    }


def top_values(counter: Counter[str], limit: int = 20) -> list[dict[str, Any]]:
    return [
        {"value": value, "count": count}
        for value, count in counter.most_common(limit)
    ]


def empty_counts(header: list[str]) -> Counter[str]:
    return Counter({column: 0 for column in header})


def update_empty_counts(
    counts: Counter[str],
    header: list[str],
    row: list[str],
) -> None:
    for index, column in enumerate(header):
        if index >= len(row) or not row[index].strip():
            counts[column] += 1


def profile_down(
    source: DatasetSource,
) -> tuple[ProfileResult, dict[str, list[datetime]]]:
    basename = "round1_train_nc_down.csv"
    rows = 0
    malformed_rows = 0
    invalid_times = 0
    invalid_active = 0
    server_ids: set[str] = set()
    key_seen: set[tuple[str, datetime]] = set()
    duplicate_keys = 0
    active_counts: Counter[str] = Counter()
    down_by_server: dict[str, list[datetime]] = defaultdict(list)
    minimum: datetime | None = None
    maximum: datetime | None = None

    with source.open_text(basename) as text:
        reader = csv.reader(text)
        header = next(reader)
        missing_counts = empty_counts(header)
        positions = {column: index for index, column in enumerate(header)}
        for row in reader:
            if len(row) != len(header):
                malformed_rows += 1
                continue
            rows += 1
            update_empty_counts(missing_counts, header, row)
            server = row[positions["nc_ip"]].strip()
            down_time = parse_datetime(row[positions["down_start_time"]].strip())
            active_raw = row[positions["is_active"]].strip()
            active = parse_boolean(active_raw)
            if active is None:
                invalid_active += 1
            else:
                active_counts[str(active)] += 1
            if down_time is None:
                invalid_times += 1
                continue
            key = (server, down_time)
            if key in key_seen:
                duplicate_keys += 1
            else:
                key_seen.add(key)
            server_ids.add(server)
            down_by_server[server].append(down_time)
            minimum = down_time if minimum is None else min(minimum, down_time)
            maximum = down_time if maximum is None else max(maximum, down_time)

    for times in down_by_server.values():
        times.sort()
    profile = {
        **source.file_metadata(basename),
        "columns": header,
        "rows": rows,
        "scan_complete": True,
        "malformed_rows": malformed_rows,
        "missing_counts": dict(missing_counts),
        "distinct_servers": len(server_ids),
        "duplicate_server_time_keys": duplicate_keys,
        "invalid_timestamps": invalid_times,
        "invalid_is_active": invalid_active,
        "is_active_counts": dict(active_counts),
        "min_down_start_time": minimum.isoformat(sep=" ") if minimum else None,
        "max_down_start_time": maximum.isoformat(sep=" ") if maximum else None,
    }
    return ProfileResult(profile, server_ids), down_by_server


def profile_info(source: DatasetSource) -> ProfileResult:
    basename = "round1_train_nc_info.csv"
    rows = 0
    malformed_rows = 0
    server_ids: set[str] = set()
    duplicate_servers = 0
    category_counts: dict[str, Counter[str]] = {}

    with source.open_text(basename) as text:
        reader = csv.reader(text)
        header = next(reader)
        missing_counts = empty_counts(header)
        category_counts = {
            column: Counter() for column in header if column != "nc_ip"
        }
        positions = {column: index for index, column in enumerate(header)}
        for row in reader:
            if len(row) != len(header):
                malformed_rows += 1
                continue
            rows += 1
            update_empty_counts(missing_counts, header, row)
            server = row[positions["nc_ip"]].strip()
            if server in server_ids:
                duplicate_servers += 1
            else:
                server_ids.add(server)
            for column, counter in category_counts.items():
                value = row[positions[column]].strip() or "__MISSING__"
                counter[value] += 1

    profile = {
        **source.file_metadata(basename),
        "columns": header,
        "rows": rows,
        "scan_complete": True,
        "malformed_rows": malformed_rows,
        "missing_counts": dict(missing_counts),
        "distinct_servers": len(server_ids),
        "duplicate_server_rows": duplicate_servers,
        "categorical_columns": {
            column: {
                "distinct_values": len(counter),
                "top_values": top_values(counter, 10),
            }
            for column, counter in category_counts.items()
        },
    }
    return ProfileResult(profile, server_ids)


def classification_from_counts(
    true_negative: int,
    false_positive: int,
    false_negative: int,
    true_positive: int,
) -> dict[str, Any]:
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator
        else 0.0
    )
    recall = (
        true_positive / recall_denominator if recall_denominator else 0.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    total = true_negative + false_positive + false_negative + true_positive
    return {
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "accuracy": (true_negative + true_positive) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def profile_labels(
    source: DatasetSource,
    down_by_server: dict[str, list[datetime]],
) -> ProfileResult:
    basename = "round1_train_nc_sample_label.csv"
    rows = 0
    malformed_rows = 0
    invalid_times = 0
    invalid_labels = 0
    server_ids: set[str] = set()
    seen_keys: set[tuple[str, datetime]] = set()
    duplicate_keys = 0
    label_counts: Counter[str] = Counter()
    quarter_counts: dict[str, Counter[str]] = defaultdict(Counter)
    minimum: datetime | None = None
    maximum: datetime | None = None
    horizon_confusions = {
        name: Counter({"tn": 0, "fp": 0, "fn": 0, "tp": 0})
        for name in HORIZONS_SECONDS
    }
    rounded_48h_confusion = Counter({"tn": 0, "fp": 0, "fn": 0, "tp": 0})
    positive_next_down_seconds: list[float] = []
    positive_previous_down_seconds: list[float] = []
    future_down_missing = Counter({"positive": 0, "negative": 0})
    rolling_counts = [
        {
            "fold": index,
            "validation_period": period,
            "validation_start": validation_start,
            "validation_end": validation_end,
            "purge_start": validation_start
            - timedelta(seconds=DEFAULT_PURGE_SECONDS),
            "train": Counter({"positive": 0, "negative": 0}),
            "purge": Counter({"positive": 0, "negative": 0}),
            "validation": Counter({"positive": 0, "negative": 0}),
        }
        for index, (period, validation_start, validation_end) in enumerate(
            DEFAULT_ROLLING_VALIDATION_PERIODS,
            start=1,
        )
    ]

    with source.open_text(basename) as text:
        reader = csv.reader(text)
        header = next(reader)
        missing_counts = empty_counts(header)
        positions = {column: index for index, column in enumerate(header)}
        for row in reader:
            if len(row) != len(header):
                malformed_rows += 1
                continue
            rows += 1
            update_empty_counts(missing_counts, header, row)
            server = row[positions["nc_ip"]].strip()
            sample_time = parse_datetime(row[positions["sample_time"]].strip())
            label = parse_boolean(row[positions["nc_down_label"]].strip())
            if sample_time is None:
                invalid_times += 1
                continue
            if label is None:
                invalid_labels += 1
                continue

            key = (server, sample_time)
            if key in seen_keys:
                duplicate_keys += 1
            else:
                seen_keys.add(key)
            server_ids.add(server)
            label_name = "positive" if label else "negative"
            label_counts[label_name] += 1
            quarter_counts[quarter_key(sample_time)][label_name] += 1
            minimum = sample_time if minimum is None else min(minimum, sample_time)
            maximum = sample_time if maximum is None else max(maximum, sample_time)

            server_downs = down_by_server.get(server, [])
            index = bisect_left(server_downs, sample_time)
            delta_seconds: float | None = None
            previous_delta_seconds: float | None = None
            if index < len(server_downs):
                delta_seconds = (
                    server_downs[index] - sample_time
                ).total_seconds()
                if label:
                    positive_next_down_seconds.append(delta_seconds)
            else:
                future_down_missing[label_name] += 1
            if index > 0:
                previous_delta_seconds = (
                    sample_time - server_downs[index - 1]
                ).total_seconds()
                if label and delta_seconds is None:
                    positive_previous_down_seconds.append(
                        previous_delta_seconds
                    )

            for horizon, seconds in HORIZONS_SECONDS.items():
                within_horizon = (
                    delta_seconds is not None
                    and 0.0 <= delta_seconds <= seconds
                )
                if label and within_horizon:
                    horizon_confusions[horizon]["tp"] += 1
                elif label and not within_horizon:
                    horizon_confusions[horizon]["fn"] += 1
                elif not label and within_horizon:
                    horizon_confusions[horizon]["fp"] += 1
                else:
                    horizon_confusions[horizon]["tn"] += 1

            within_rounded_48h = (
                (
                    delta_seconds is not None
                    and 0.0 <= delta_seconds <= HORIZONS_SECONDS["48h"]
                )
                or (
                    previous_delta_seconds is not None
                    and 0.0 <= previous_delta_seconds <= 5 * 60
                )
            )
            if label and within_rounded_48h:
                rounded_48h_confusion["tp"] += 1
            elif label:
                rounded_48h_confusion["fn"] += 1
            elif within_rounded_48h:
                rounded_48h_confusion["fp"] += 1
            else:
                rounded_48h_confusion["tn"] += 1

            for fold in rolling_counts:
                counter: Counter[str] | None = None
                if (
                    DEFAULT_ROLLING_TRAIN_START
                    <= sample_time
                    < fold["purge_start"]
                ):
                    counter = fold["train"]
                elif (
                    fold["purge_start"]
                    <= sample_time
                    < fold["validation_start"]
                ):
                    counter = fold["purge"]
                elif (
                    fold["validation_start"]
                    <= sample_time
                    < fold["validation_end"]
                ):
                    counter = fold["validation"]
                if counter is not None:
                    counter[label_name] += 1

    valid_rows = label_counts["positive"] + label_counts["negative"]
    horizon_metrics = {
        horizon: classification_from_counts(
            confusion["tn"],
            confusion["fp"],
            confusion["fn"],
            confusion["tp"],
        )
        for horizon, confusion in horizon_confusions.items()
    }
    horizon_metrics["48h+5m_post_down_grace"] = classification_from_counts(
        rounded_48h_confusion["tn"],
        rounded_48h_confusion["fp"],
        rounded_48h_confusion["fn"],
        rounded_48h_confusion["tp"],
    )
    best_horizon = max(
        horizon_metrics,
        key=lambda name: (
            horizon_metrics[name]["f1"],
            horizon_metrics[name]["accuracy"],
        ),
    )
    profile = {
        **source.file_metadata(basename),
        "columns": header,
        "rows": rows,
        "valid_rows": valid_rows,
        "scan_complete": True,
        "malformed_rows": malformed_rows,
        "missing_counts": dict(missing_counts),
        "distinct_servers": len(server_ids),
        "duplicate_server_time_keys": duplicate_keys,
        "invalid_timestamps": invalid_times,
        "invalid_labels": invalid_labels,
        "label_counts": dict(label_counts),
        "positive_rate": (
            label_counts["positive"] / valid_rows if valid_rows else None
        ),
        "min_sample_time": minimum.isoformat(sep=" ") if minimum else None,
        "max_sample_time": maximum.isoformat(sep=" ") if maximum else None,
        "quarter_counts": {
            quarter: {
                "rows": counts["positive"] + counts["negative"],
                "positive": counts["positive"],
                "negative": counts["negative"],
                "positive_rate": (
                    counts["positive"]
                    / (counts["positive"] + counts["negative"])
                ),
            }
            for quarter, counts in sorted(quarter_counts.items())
        },
        "future_down_missing_by_label": dict(future_down_missing),
        "positive_time_to_next_down_seconds": quantiles(
            positive_next_down_seconds
        ),
        "positive_without_future_down_previous_delta_seconds": quantiles(
            positive_previous_down_seconds
        ),
        "label_horizon_comparison": horizon_metrics,
        "best_matching_horizon_by_f1": best_horizon,
        "default_rolling_split": [
            {
                "fold": fold["fold"],
                "validation_period": fold["validation_period"],
                "validation_start": fold["validation_start"].isoformat(
                    sep=" "
                ),
                "validation_end_exclusive": fold["validation_end"].isoformat(
                    sep=" "
                ),
                "purge_hours": DEFAULT_PURGE_SECONDS // 3600,
                "train": {
                    "rows": (
                        fold["train"]["positive"]
                        + fold["train"]["negative"]
                    ),
                    "positive": fold["train"]["positive"],
                    "negative": fold["train"]["negative"],
                },
                "purge": {
                    "rows": (
                        fold["purge"]["positive"]
                        + fold["purge"]["negative"]
                    ),
                    "positive": fold["purge"]["positive"],
                    "negative": fold["purge"]["negative"],
                },
                "validation": {
                    "rows": (
                        fold["validation"]["positive"]
                        + fold["validation"]["negative"]
                    ),
                    "positive": fold["validation"]["positive"],
                    "negative": fold["validation"]["negative"],
                    "positive_rate": (
                        fold["validation"]["positive"]
                        / (
                            fold["validation"]["positive"]
                            + fold["validation"]["negative"]
                        )
                    ),
                },
            }
            for fold in rolling_counts
        ],
    }
    return ProfileResult(profile, server_ids)


def looks_like_timestamp(value: str) -> bool:
    return (
        len(value) >= 19
        and value[4:5] == "-"
        and value[7:8] == "-"
        and value[10:11] in {" ", "T"}
        and value[13:14] == ":"
        and value[16:17] == ":"
        and value[:4].isdigit()
    )


def profile_exceptions(
    source: DatasetSource,
    max_rows: int,
    progress_every: int,
) -> ProfileResult:
    basename = "round1_train_nc_exceptions.csv"
    rows = 0
    malformed_rows = 0
    invalid_timestamps = 0
    server_ids: set[str] = set()
    exception_counts: Counter[str] = Counter()
    server_counts: Counter[str] = Counter()
    year_counts: Counter[str] = Counter()
    adjacent_duplicate_keys = 0
    previous_key: tuple[str, str, str] | None = None
    minimum: str | None = None
    maximum: str | None = None
    started = time.perf_counter()

    with source.open_text(basename) as text:
        reader = csv.reader(text)
        header = next(reader)
        missing_counts = empty_counts(header)
        positions = {column: index for index, column in enumerate(header)}
        for row in reader:
            if max_rows and rows >= max_rows:
                break
            if len(row) != len(header):
                malformed_rows += 1
                continue
            rows += 1
            update_empty_counts(missing_counts, header, row)
            server = row[positions["nc_ip"]].strip()
            exception_name = row[positions["exception_name"]].strip()
            exception_time = row[positions["exception_time"]].strip()
            server_ids.add(server)
            server_counts[server] += 1
            exception_counts[exception_name or "__MISSING__"] += 1

            key = (server, exception_name, exception_time)
            if key == previous_key:
                adjacent_duplicate_keys += 1
            previous_key = key

            if looks_like_timestamp(exception_time):
                minimum = (
                    exception_time
                    if minimum is None
                    else min(minimum, exception_time)
                )
                maximum = (
                    exception_time
                    if maximum is None
                    else max(maximum, exception_time)
                )
                year_counts[exception_time[:4]] += 1
            else:
                invalid_timestamps += 1

            if progress_every and rows % progress_every == 0:
                elapsed = time.perf_counter() - started
                rate = rows / elapsed if elapsed else 0.0
                print(
                    f"异常日志已扫描 {rows:,} 行，{rate:,.0f} 行/秒",
                    file=sys.stderr,
                    flush=True,
                )

    elapsed = time.perf_counter() - started
    complete = max_rows == 0
    profile = {
        **source.file_metadata(basename),
        "columns": header,
        "rows_scanned": rows,
        "scan_complete": complete,
        "row_limit": max_rows or None,
        "elapsed_seconds": round(elapsed, 3),
        "rows_per_second": rows / elapsed if elapsed else None,
        "malformed_rows": malformed_rows,
        "missing_counts": dict(missing_counts),
        "invalid_timestamps": invalid_timestamps,
        "distinct_servers_in_scan": len(server_ids),
        "distinct_exception_types_in_scan": len(exception_counts),
        "min_exception_time_in_scan": minimum,
        "max_exception_time_in_scan": maximum,
        "adjacent_duplicate_key_rows": adjacent_duplicate_keys,
        "adjacent_duplicate_key_rate": (
            adjacent_duplicate_keys / rows if rows else None
        ),
        "year_counts_in_scan": dict(sorted(year_counts.items())),
        "top_exception_types_in_scan": top_values(exception_counts),
        "top_servers_by_event_rows_in_scan": top_values(server_counts),
        "sampling_warning": (
            None
            if complete
            else "CSV 可能按服务器和时间排序；前 N 行不是随机样本，"
            "时间范围和类别比例只能用于快速检查。"
        ),
    }
    return ProfileResult(profile, server_ids)


def count_csv_data_rows(
    source: DatasetSource,
    basename: str,
    progress_bytes: int = 2 * 1024**3,
) -> int:
    """按二进制块统计 CSV 数据行，不解析约 16.7 GB 的字段。"""
    newline_count = 0
    bytes_read = 0
    next_progress = progress_bytes
    final_byte = b""
    started = time.perf_counter()
    with source.open_binary(basename) as raw:
        while True:
            chunk = raw.read(16 * 1024 * 1024)
            if not chunk:
                break
            bytes_read += len(chunk)
            newline_count += chunk.count(b"\n")
            final_byte = chunk[-1:]
            if progress_bytes and bytes_read >= next_progress:
                print(
                    f"异常日志行数扫描 {bytes_read / 1024**3:.1f} GiB",
                    file=sys.stderr,
                    flush=True,
                )
                next_progress += progress_bytes
    physical_lines = newline_count + (1 if final_byte and final_byte != b"\n" else 0)
    data_rows = max(physical_lines - 1, 0)
    elapsed = time.perf_counter() - started
    print(
        f"异常日志精确行数 {data_rows:,}，耗时 {elapsed:.1f} 秒",
        file=sys.stderr,
        flush=True,
    )
    return data_rows


def coverage(child: set[str], parent: set[str]) -> dict[str, Any]:
    missing = child - parent
    return {
        "child_distinct_servers": len(child),
        "matched_servers": len(child) - len(missing),
        "missing_servers": len(missing),
        "coverage_rate": (
            (len(child) - len(missing)) / len(child) if child else None
        ),
        "missing_server_examples": sorted(missing)[:20],
    }


def build_markdown(document: dict[str, Any]) -> str:
    tables = document["tables"]
    labels = tables["sample_label"]
    exceptions = tables["exceptions"]
    info = tables["info"]
    down = tables["down"]
    exception_rows = exceptions.get("total_rows_exact")
    exception_row_text = (
        f"{exception_rows:,}"
        if exception_rows is not None
        else f"{exceptions['rows_scanned']:,}"
    )
    if not exceptions["scan_complete"]:
        exception_row_text += (
            f"（字段画像扫描 {exceptions['rows_scanned']:,} 行）"
        )
    lines = [
        "# ECSMPF 数据集描述",
        "",
        f"- 数据源：`{document['source']}`",
        f"- 生成时间：{document['generated_at']}",
        f"- 异常日志扫描完整：{exceptions['scan_complete']}",
        "",
        "## 数据表",
        "",
        "| 表 | 行数 | 服务器数 | 时间范围 |",
        "| --- | ---: | ---: | --- |",
        (
            f"| sample_label | {labels['rows']:,} | "
            f"{labels['distinct_servers']:,} | "
            f"{labels['min_sample_time']} ～ {labels['max_sample_time']} |"
        ),
        (
            f"| down | {down['rows']:,} | {down['distinct_servers']:,} | "
            f"{down['min_down_start_time']} ～ {down['max_down_start_time']} |"
        ),
        (
            f"| info | {info['rows']:,} | {info['distinct_servers']:,} | - |"
        ),
        (
            f"| exceptions | {exception_row_text} | "
            f"{exceptions['distinct_servers_in_scan']:,} | "
            f"{exceptions['min_exception_time_in_scan']} ～ "
            f"{exceptions['max_exception_time_in_scan']} |"
        ),
        "",
        "## 标签",
        "",
        (
            f"- 正样本：{labels['label_counts'].get('positive', 0):,}，"
            f"负样本：{labels['label_counts'].get('negative', 0):,}。"
        ),
        f"- 正样本率：{labels['positive_rate']:.6%}。",
        (
            "- 与宕机事件最吻合的候选预测窗口："
            f"`{labels['best_matching_horizon_by_f1']}`。"
        ),
        "",
        "### 标签与未来宕机窗口对照",
        "",
        "| 窗口 | Precision | Recall | F1 | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for horizon, metrics in labels["label_horizon_comparison"].items():
        lines.append(
            f"| {horizon} | {metrics['precision']:.6f} | "
            f"{metrics['recall']:.6f} | {metrics['f1']:.6f} | "
            f"{metrics['accuracy']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## 默认季度滚动划分",
            "",
            "| Fold | 验证季度 | 训练行数 | 训练正样本 | Purge行数 | "
            "验证行数 | 验证正样本 | 验证正样本率 |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fold in labels["default_rolling_split"]:
        lines.append(
            f"| {fold['fold']} | {fold['validation_period']} | "
            f"{fold['train']['rows']:,} | {fold['train']['positive']:,} | "
            f"{fold['purge']['rows']:,} | "
            f"{fold['validation']['rows']:,} | "
            f"{fold['validation']['positive']:,} | "
            f"{fold['validation']['positive_rate']:.6%} |"
        )

    lines.extend(
        [
            "",
            "## 连接完整性",
            "",
            (
                "- 标签服务器匹配设备信息："
                f"{document['integrity']['label_to_info']['coverage_rate']:.6%}。"
            ),
            (
                "- 宕机服务器匹配设备信息："
                f"{document['integrity']['down_to_info']['coverage_rate']:.6%}。"
            ),
        ]
    )
    exception_to_info = document["integrity"].get("exception_to_info")
    if exception_to_info is not None:
        lines.append(
            "- 异常日志服务器匹配设备信息："
            f"{exception_to_info['coverage_rate']:.6%}。"
        )
    else:
        lines.append("- 异常日志未全量扫描，暂不报告完整服务器连接覆盖率。")

    lines.extend(["", "## 异常日志高频类型", ""])
    for row in exceptions["top_exception_types_in_scan"][:10]:
        lines.append(f"- `{row['value']}`：{row['count']:,}")
    if exceptions["sampling_warning"]:
        lines.extend(["", f"> {exceptions['sampling_warning']}"])
    lines.append("")
    return "\n".join(lines)


def describe_dataset(
    source_path: Path,
    exception_max_rows: int,
    progress_every: int,
    count_exception_rows: bool,
) -> dict[str, Any]:
    with DatasetSource(source_path) as source:
        down_result, down_by_server = profile_down(source)
        info_result = profile_info(source)
        label_result = profile_labels(source, down_by_server)
        exception_result = profile_exceptions(
            source,
            max_rows=exception_max_rows,
            progress_every=progress_every,
        )
        if exception_result.profile["scan_complete"]:
            exception_result.profile["total_rows_exact"] = (
                exception_result.profile["rows_scanned"]
            )
        elif count_exception_rows:
            exception_result.profile["total_rows_exact"] = count_csv_data_rows(
                source,
                "round1_train_nc_exceptions.csv",
            )
        else:
            exception_result.profile["total_rows_exact"] = None

        integrity: dict[str, Any] = {
            "label_to_info": coverage(
                label_result.server_ids, info_result.server_ids
            ),
            "down_to_info": coverage(
                down_result.server_ids, info_result.server_ids
            ),
            "down_to_label": coverage(
                down_result.server_ids, label_result.server_ids
            ),
        }
        if exception_result.profile["scan_complete"]:
            integrity["exception_to_info"] = coverage(
                exception_result.server_ids, info_result.server_ids
            )
            integrity["label_to_exception"] = coverage(
                label_result.server_ids, exception_result.server_ids
            )
        else:
            integrity["exception_to_info"] = None
            integrity["label_to_exception"] = None

        return {
            "schema_version": 1,
            "generated_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "source": str(source.path),
            "source_type": "zip" if source.archive is not None else "directory",
            "tables": {
                "exceptions": exception_result.profile,
                "sample_label": label_result.profile,
                "down": down_result.profile,
                "info": info_result.profile,
            },
            "integrity": integrity,
            "notes": [
                "标签预测窗口是通过 sample_time 之后最近一次 down_start_time "
                "与候选窗口比较推断，不替代官方赛题定义。",
                "异常日志的 adjacent_duplicate_key_rows 只统计相邻的 "
                "(nc_ip, exception_name, exception_time) 重复。",
            ],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="流式描述 ECSMPF 大型 CSV 或 ZIP 数据集"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="包含四个 CSV 的目录或 ZIP；默认自动发现 data/ 下的数据",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="自动发现数据源的目录",
    )
    parser.add_argument(
        "--exception-max-rows",
        type=int,
        default=2_000_000,
        help="异常日志最多扫描行数；0 表示完整扫描",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1_000_000,
        help="异常日志每扫描多少行输出一次进度；0 表示关闭",
    )
    parser.add_argument(
        "--count-exception-rows",
        action="store_true",
        help="快速完整解压一次异常 CSV，仅统计精确总行数",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dataset_description.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("data/dataset_description.md"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.exception_max_rows < 0:
        raise ValueError("exception-max-rows 不能小于0")
    if args.progress_every < 0:
        raise ValueError("progress-every 不能小于0")
    source_path = (
        args.source
        if args.source is not None
        else discover_source(args.data_dir)
    )
    document = describe_dataset(
        source_path=source_path,
        exception_max_rows=args.exception_max_rows,
        progress_every=args.progress_every,
        count_exception_rows=args.count_exception_rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.markdown_output.write_text(
        build_markdown(document),
        encoding="utf-8",
    )
    print(f"JSON 描述：{args.output.resolve()}")
    print(f"Markdown 描述：{args.markdown_output.resolve()}")


if __name__ == "__main__":
    main()
