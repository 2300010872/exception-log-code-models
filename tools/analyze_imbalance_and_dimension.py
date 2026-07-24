"""Analyze easy negatives and dimensionality reduction on time-window features.

The analysis deliberately separates three chronological roles:

* fit: model/decomposition fitting, ending with a 48-hour purge gap;
* calibration: rule thresholds and representation selection;
* evaluation: untouched future quarters.

Raw competition data and generated Parquet files stay under ``data/``.  The
small, reviewable tables, plots, and Markdown report are written to
``analysis/imbalance_dimension`` by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    "/private/tmp/exception_log_code_models_matplotlib",
)

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


WINDOW_SUFFIXES = ("1h", "6h", "12h", "24h", "48h")
AGGREGATE_COUNT_COLUMNS = tuple(
    [f"exception_count_{suffix}" for suffix in WINDOW_SUFFIXES]
    + [f"exception_type_count_{suffix}" for suffix in WINDOW_SUFFIXES]
)
RATIO_COLUMNS = (
    "exception_ratio_6h_in_48h",
    "exception_ratio_12h_in_48h",
    "exception_ratio_24h_in_48h",
)
STATIC_COLUMNS = (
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
ID_COLUMNS = ("nc_ip", "sample_time", "nc_down_label")
DEFAULT_COMPONENTS = (8, 16, 32, 64, 128)
MAX_HISTORY_SECONDS = 48 * 60 * 60


@dataclass(frozen=True)
class Partition:
    name: str
    where_sql: str


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def quarter_label(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values)
    return timestamps.dt.year.astype(str) + "-Q" + timestamps.dt.quarter.astype(str)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return [json_ready(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def discover_feature_columns(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[list[str], list[str]]:
    columns = [
        str(row[0])
        for row in connection.execute("DESCRIBE all_features").fetchall()
    ]
    specific = [
        column
        for column in columns
        if column.startswith("exception_")
        and column.endswith(tuple(f"_count_{suffix}" for suffix in WINDOW_SUFFIXES))
        and column not in AGGREGATE_COUNT_COLUMNS
    ]
    numeric = (
        list(AGGREGATE_COUNT_COLUMNS)
        + sorted(specific)
        + ["seconds_since_last_exception"]
        + list(RATIO_COLUMNS)
    )
    missing = sorted(set(numeric) - set(columns))
    if missing:
        raise RuntimeError(f"特征文件缺少分析字段：{missing}")
    return numeric, sorted(specific)


def relation_sql(
    parquet_glob: str,
) -> str:
    return (
        f"read_parquet({sql_string(parquet_glob)}, "
        "union_by_name = true)"
    )


def partition_stats(
    connection: duckdb.DuckDBPyConnection,
    partition: Partition,
) -> dict[str, Any]:
    row = connection.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (WHERE nc_down_label)::BIGINT,
            COUNT(DISTINCT nc_ip)::BIGINT,
            MIN(sample_time),
            MAX(sample_time)
        FROM all_features
        WHERE {partition.where_sql}
        """
    ).fetchone()
    rows = int(row[0])
    positives = int(row[1])
    return {
        "name": partition.name,
        "rows": rows,
        "positives": positives,
        "negatives": rows - positives,
        "positive_rate": positives / rows if rows else None,
        "servers": int(row[2]),
        "min_time": row[3].isoformat(sep=" ") if row[3] else None,
        "max_time": row[4].isoformat(sep=" ") if row[4] else None,
    }


def fetch_partition(
    connection: duckdb.DuckDBPyConnection,
    partition: Partition,
    numeric_columns: list[str],
    negative_limit: int | None,
) -> pd.DataFrame:
    selected = list(ID_COLUMNS) + list(STATIC_COLUMNS) + numeric_columns
    select_sql = ", ".join(sql_identifier(column) for column in selected)
    base = (
        f"SELECT {select_sql} FROM all_features "
        f"WHERE {partition.where_sql}"
    )
    if negative_limit is not None:
        query = f"""
        WITH source AS ({base}),
        positives AS (
            SELECT * FROM source WHERE nc_down_label
        ),
        negatives AS (
            SELECT *
            FROM source
            WHERE NOT nc_down_label
            ORDER BY HASH(nc_ip, sample_time)
            LIMIT {int(negative_limit)}
        )
        SELECT * FROM positives
        UNION ALL
        SELECT * FROM negatives
        ORDER BY sample_time, nc_ip
        """
    else:
        query = base + " ORDER BY sample_time, nc_ip"
    frame = connection.execute(query).fetchdf()
    frame["sample_time"] = pd.to_datetime(frame["sample_time"])
    frame["nc_down_label"] = frame["nc_down_label"].astype(bool)
    frame["quarter"] = quarter_label(frame["sample_time"])
    return frame


def raw_numeric_matrix(
    frame: pd.DataFrame,
    numeric_columns: list[str],
) -> np.ndarray:
    return frame[numeric_columns].to_numpy(dtype=np.float32, copy=True)


def transform_numeric_matrix(
    raw: np.ndarray,
    numeric_columns: list[str],
) -> np.ndarray:
    transformed = raw.astype(np.float32, copy=True)
    for index, column in enumerate(numeric_columns):
        values = transformed[:, index]
        if column == "seconds_since_last_exception":
            values[~np.isfinite(values)] = MAX_HISTORY_SECONDS
            np.maximum(values, 0.0, out=values)
            np.log1p(values, out=values)
        elif column in RATIO_COLUMNS:
            values[~np.isfinite(values)] = 0.0
        else:
            values[~np.isfinite(values)] = 0.0
            np.maximum(values, 0.0, out=values)
            np.log1p(values, out=values)
    return transformed


def feature_display_name(column: str) -> str:
    return column.replace("_count_", " @ ").replace("exception_", "")


def analyze_feature_separation(
    raw: np.ndarray,
    transformed: np.ndarray,
    labels: np.ndarray,
    columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    positives = labels.astype(bool)
    negatives = ~positives
    for index, column in enumerate(columns):
        raw_positive = raw[positives, index]
        raw_negative = raw[negatives, index]
        value_positive = transformed[positives, index]
        value_negative = transformed[negatives, index]
        ks = float(
            ks_2samp(
                value_positive,
                value_negative,
                alternative="two-sided",
                method="auto",
            ).statistic
        )
        positive_mean = float(np.mean(value_positive))
        negative_mean = float(np.mean(value_negative))
        pooled_std = math.sqrt(
            (float(np.var(value_positive)) + float(np.var(value_negative))) / 2
        )
        smd = (
            (positive_mean - negative_mean) / pooled_std
            if pooled_std > 0
            else 0.0
        )
        rows.append(
            {
                "feature": column,
                "display_name": feature_display_name(column),
                "ks_statistic": ks,
                "standardized_mean_difference": smd,
                "positive_median": float(np.nanmedian(raw_positive)),
                "negative_median": float(np.nanmedian(raw_negative)),
                "positive_p90": float(np.nanquantile(raw_positive, 0.9)),
                "negative_p90": float(np.nanquantile(raw_negative, 0.9)),
                "positive_presence_rate": float(
                    np.mean(np.nan_to_num(raw_positive, nan=0.0) > 0)
                ),
                "negative_presence_rate": float(
                    np.mean(np.nan_to_num(raw_negative, nan=0.0) > 0)
                ),
                "direction": (
                    "positive_higher" if positive_mean >= negative_mean
                    else "negative_higher"
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["ks_statistic", "feature"],
        ascending=[False, True],
        ignore_index=True,
    )


def analyze_quarterly_separation(
    raw: np.ndarray,
    transformed: np.ndarray,
    frame: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    quarters = frame["quarter"].to_numpy()
    labels = frame["nc_down_label"].to_numpy(dtype=bool)
    for period in sorted(np.unique(quarters)):
        mask = quarters == period
        if np.unique(labels[mask]).size < 2:
            continue
        quarter_rows = analyze_feature_separation(
            raw[mask],
            transformed[mask],
            labels[mask],
            columns,
        )
        quarter_rows.insert(0, "quarter", period)
        rows.append(quarter_rows)
    detail = pd.concat(rows, ignore_index=True)

    summaries: list[dict[str, Any]] = []
    for feature, group in detail.groupby("feature", sort=False):
        positive_higher_share = float(
            np.mean(group["direction"].eq("positive_higher"))
        )
        summaries.append(
            {
                "feature": feature,
                "evaluation_median_ks": float(group["ks_statistic"].median()),
                "evaluation_min_ks": float(group["ks_statistic"].min()),
                "evaluation_max_ks": float(group["ks_statistic"].max()),
                "evaluation_direction_consistency": max(
                    positive_higher_share,
                    1.0 - positive_higher_share,
                ),
                "evaluation_consistent_direction": (
                    "positive_higher"
                    if positive_higher_share >= 0.5
                    else "negative_higher"
                ),
                "evaluation_quarters": int(len(group)),
            }
        )
    summary = pd.DataFrame(summaries)
    summary["stable_separation_score"] = (
        summary["evaluation_median_ks"]
        * summary["evaluation_direction_consistency"]
    )
    return detail, summary


def exact_duplicate_feature_groups(
    raw_matrices: list[np.ndarray],
    columns: list[str],
) -> pd.DataFrame:
    fingerprints: dict[str, list[str]] = {}
    for index, column in enumerate(columns):
        digest = hashlib.sha256()
        for matrix in raw_matrices:
            values = np.ascontiguousarray(matrix[:, index])
            digest.update(values.view(np.uint8))
        fingerprints.setdefault(digest.hexdigest(), []).append(column)
    rows: list[dict[str, Any]] = []
    group_number = 0
    for group in sorted(
        (members for members in fingerprints.values() if len(members) > 1),
        key=lambda members: (-len(members), members),
    ):
        group_number += 1
        for column in group:
            rows.append(
                {
                    "duplicate_group": group_number,
                    "group_size": len(group),
                    "feature": column,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["duplicate_group", "group_size", "feature"],
    )


def segment_profile(
    frame: pd.DataFrame,
    filtered_mask: np.ndarray,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    labels = frame["nc_down_label"].to_numpy(dtype=bool)
    segments = {
        "filtered_easy_negative": filtered_mask & ~labels,
        "retained_negative": ~filtered_mask & ~labels,
        "positive": labels,
    }
    rows: list[dict[str, Any]] = []
    for segment, mask in segments.items():
        for column in columns:
            values = frame.loc[mask, column].to_numpy(dtype=float)
            rows.append(
                {
                    "segment": segment,
                    "rows": int(np.sum(mask)),
                    "feature": column,
                    "median": float(np.nanmedian(values)),
                    "p10": float(np.nanquantile(values, 0.1)),
                    "p90": float(np.nanquantile(values, 0.9)),
                    "mean": float(np.nanmean(values)),
                }
            )
    return pd.DataFrame(rows)


def largest_safe_low_threshold(
    positive_values: np.ndarray,
    max_positive_removal_rate: float,
) -> float | None:
    finite = positive_values[np.isfinite(positive_values)]
    if finite.size == 0:
        return None
    allowed = int(math.floor(finite.size * max_positive_removal_rate))
    unique, counts = np.unique(finite, return_counts=True)
    cumulative = np.cumsum(counts)
    safe = unique[cumulative <= allowed]
    if safe.size == 0:
        minimum = float(unique[0])
        if minimum.is_integer():
            return minimum - 1.0
        return float(np.nextafter(minimum, -np.inf))
    return float(safe[-1])


def score_threshold_for_recall(
    scores: np.ndarray,
    labels: np.ndarray,
    target_recall: float,
) -> float:
    positive_scores = np.sort(scores[labels.astype(bool)])
    if positive_scores.size == 0:
        raise ValueError("校准集中没有正样本")
    allowed = int(math.floor((1.0 - target_recall) * positive_scores.size))
    if allowed <= 0:
        return float(np.nextafter(positive_scores[0], -np.inf))
    boundary = positive_scores[min(allowed, positive_scores.size - 1)]
    return float(np.nextafter(boundary, -np.inf))


def evaluate_filter_mask(
    name: str,
    kind: str,
    filtered_mask: np.ndarray,
    frame: pd.DataFrame,
    event_keys: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    labels = frame["nc_down_label"].to_numpy(dtype=bool)
    negatives = ~labels
    quarters = frame["quarter"].to_numpy()
    rows: list[dict[str, Any]] = []
    for period in sorted(np.unique(quarters)):
        in_period = quarters == period
        positive_count = int(np.sum(labels & in_period))
        negative_count = int(np.sum(negatives & in_period))
        positive_removed = int(np.sum(filtered_mask & labels & in_period))
        negative_removed = int(np.sum(filtered_mask & negatives & in_period))
        rows.append(
            {
                "filter": name,
                "kind": kind,
                "quarter": period,
                "positives": positive_count,
                "negatives": negative_count,
                "positive_retention": (
                    1.0 - positive_removed / positive_count
                    if positive_count else None
                ),
                "negative_rejection": (
                    negative_removed / negative_count if negative_count else None
                ),
            }
        )

    positive_count = int(np.sum(labels))
    negative_count = int(np.sum(negatives))
    retained_positive = labels & ~filtered_mask
    all_events = {str(value) for value in event_keys[labels] if value}
    retained_events = {
        str(value) for value in event_keys[retained_positive] if value
    }
    valid_quarter_rows = [
        row for row in rows if row["positive_retention"] is not None
    ]
    summary = {
        "filter": name,
        "kind": kind,
        "positive_retention": (
            float(np.sum(retained_positive) / positive_count)
            if positive_count else None
        ),
        "negative_rejection": (
            float(np.sum(filtered_mask & negatives) / negative_count)
            if negative_count else None
        ),
        "worst_quarter_positive_retention": min(
            row["positive_retention"] for row in valid_quarter_rows
        ),
        "event_coverage": (
            len(retained_events) / len(all_events) if all_events else None
        ),
        "positive_rows": positive_count,
        "negative_rows": negative_count,
        "events": len(all_events),
    }
    return summary, rows


def map_positive_rows_to_down_events(
    frame: pd.DataFrame,
    down_path: Path,
) -> np.ndarray:
    down = pd.read_csv(down_path)
    time_column = (
        "down_start_time"
        if "down_start_time" in down.columns
        else "down_time"
    )
    if time_column not in down.columns:
        raise ValueError("宕机事件文件缺少 down_start_time/down_time 字段")
    if "is_active" in down.columns:
        active = down["is_active"].astype(str).str.lower().eq("true")
        down = down.loc[active].copy()
    down[time_column] = pd.to_datetime(down[time_column])
    server_downs = {
        str(server): np.sort(
            group[time_column].to_numpy(dtype="datetime64[ns]")
        )
        for server, group in down.groupby("nc_ip")
    }
    keys = np.full(len(frame), "", dtype=object)
    labels = frame["nc_down_label"].to_numpy(dtype=bool)
    positive_indices = np.flatnonzero(labels)
    grace = np.timedelta64(5, "m")
    horizon = np.timedelta64(48, "h") + grace
    for index in positive_indices:
        server = str(frame.iloc[index]["nc_ip"])
        sample_time = np.datetime64(frame.iloc[index]["sample_time"])
        candidates = server_downs.get(server)
        if candidates is None:
            continue
        position = int(np.searchsorted(candidates, sample_time - grace, side="left"))
        if position < candidates.size:
            event_time = candidates[position]
            if event_time - sample_time <= horizon:
                keys[index] = f"{server}|{event_time}"
    return keys


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def fit_logistic(
    train_x: np.ndarray | sparse.spmatrix,
    train_y: np.ndarray,
) -> LogisticRegression:
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )
    model.fit(train_x, train_y)
    return model


def evaluate_representation(
    name: str,
    family: str,
    dimensions: int,
    train_x: np.ndarray | sparse.spmatrix,
    train_y: np.ndarray,
    calibration_x: np.ndarray | sparse.spmatrix,
    calibration_y: np.ndarray,
    evaluation_x: np.ndarray | sparse.spmatrix,
    evaluation_frame: pd.DataFrame,
    target_recall: float,
) -> tuple[dict[str, Any], np.ndarray, float]:
    model = fit_logistic(train_x, train_y)
    calibration_scores = model.predict_proba(calibration_x)[:, 1]
    evaluation_scores = model.predict_proba(evaluation_x)[:, 1]
    threshold = score_threshold_for_recall(
        calibration_scores,
        calibration_y,
        target_recall,
    )
    evaluation_y = evaluation_frame["nc_down_label"].to_numpy(dtype=bool)
    row: dict[str, Any] = {
        "representation": name,
        "family": family,
        "dimensions": dimensions,
        "threshold": threshold,
        **{
            f"calibration_{key}": value
            for key, value in classification_metrics(
                calibration_y,
                calibration_scores,
            ).items()
        },
        **{
            f"evaluation_{key}": value
            for key, value in classification_metrics(
                evaluation_y,
                evaluation_scores,
            ).items()
        },
        "evaluation_positive_retention": float(
            np.mean(evaluation_scores[evaluation_y] >= threshold)
        ),
        "evaluation_negative_rejection": float(
            np.mean(evaluation_scores[~evaluation_y] < threshold)
        ),
    }
    for period in sorted(evaluation_frame["quarter"].unique()):
        mask = evaluation_frame["quarter"].to_numpy() == period
        labels = evaluation_y[mask]
        if np.unique(labels).size < 2:
            continue
        row[f"{period}_average_precision"] = float(
            average_precision_score(labels, evaluation_scores[mask])
        )
        row[f"{period}_roc_auc"] = float(
            roc_auc_score(labels, evaluation_scores[mask])
        )
        row[f"{period}_positive_rate"] = float(np.mean(labels))
        row[f"{period}_ap_lift"] = (
            row[f"{period}_average_precision"]
            / row[f"{period}_positive_rate"]
        )
        row[f"{period}_positive_retention"] = float(
            np.mean(evaluation_scores[mask][labels] >= threshold)
        )
        row[f"{period}_negative_rejection"] = float(
            np.mean(evaluation_scores[mask][~labels] < threshold)
        )
    row["worst_quarter_positive_retention"] = min(
        value
        for key, value in row.items()
        if key.endswith("_positive_retention") and key.startswith("20")
    )
    row["median_quarter_average_precision"] = float(
        np.median(
            [
                value
                for key, value in row.items()
                if key.endswith("_average_precision") and key.startswith("20")
            ]
        )
    )
    row["median_quarter_roc_auc"] = float(
        np.median(
            [
                value
                for key, value in row.items()
                if key.endswith("_roc_auc") and key.startswith("20")
            ]
        )
    )
    row["median_quarter_ap_lift"] = float(
        np.median(
            [
                value
                for key, value in row.items()
                if key.endswith("_ap_lift") and key.startswith("20")
            ]
        )
    )
    return row, evaluation_scores, threshold


def make_distribution_plot(
    frame: pd.DataFrame,
    output_path: Path,
) -> None:
    features = (
        "exception_count_1h",
        "exception_count_48h",
        "exception_type_count_1h",
        "exception_type_count_48h",
    )
    labels = frame["nc_down_label"].to_numpy(dtype=bool)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, feature in zip(axes.flat, features):
        for label, color, name in (
            (False, "#5B8FF9", "negative"),
            (True, "#E8684A", "positive"),
        ):
            values = np.log1p(
                frame.loc[labels == label, feature].to_numpy(dtype=float)
            )
            values = np.sort(values)
            probabilities = np.arange(1, len(values) + 1) / len(values)
            axis.plot(values, probabilities, color=color, label=name, lw=1.8)
        axis.set_title(feature)
        axis.set_xlabel("log1p(value)")
        axis.set_ylabel("ECDF")
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("Class-conditional feature distributions (fit sample)")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_separation_plot(
    separation: pd.DataFrame,
    output_path: Path,
) -> None:
    top = separation.sort_values(
        "stable_separation_score",
        ascending=False,
    ).head(20).iloc[::-1]
    colors = [
        "#E8684A" if direction == "positive_higher" else "#5B8FF9"
        for direction in top["evaluation_consistent_direction"]
    ]
    fig, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    axis.barh(
        top["display_name"],
        top["evaluation_median_ks"],
        color=colors,
    )
    axis.set_xlabel("Median within-quarter KS statistic")
    axis.set_title("Most stable future-quarter distribution gaps")
    axis.grid(axis="x", alpha=0.2)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_filter_plot(
    filter_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    safe = filter_summary[
        (filter_summary["worst_quarter_positive_retention"] >= 0.99)
        & (filter_summary["event_coverage"] >= 1.0)
        & (filter_summary["negative_rejection"] >= 0.005)
    ].nlargest(4, "negative_rejection")
    unsafe_models = filter_summary[
        filter_summary["filter"].isin(
            ["full_299d low-score", "svd_32d low-score"]
        )
    ]
    simple = filter_summary[
        filter_summary["kind"].isin(["simple_rule", "distribution_tail"])
    ].sort_values("negative_rejection", ascending=False).head(5)
    plotted = pd.concat([safe, unsafe_models, simple]).drop_duplicates(
        subset=["filter"]
    )
    fig, axis = plt.subplots(figsize=(11, 7), constrained_layout=True)
    for kind, group in plotted.groupby("kind"):
        axis.scatter(
            group["negative_rejection"],
            group["worst_quarter_positive_retention"],
            s=65,
            label=kind,
        )
        for label_index, (_, row) in enumerate(group.iterrows()):
            short_label = (
                str(row["filter"])
                .replace("no exception_name_15 in 12h", "no type15 (12h)")
                .replace("exception_name_47 count_1h <= 1", "type47 1h <= 1")
                .replace("exception_type_count_48h", "types48h")
                .replace("exception_count_48h", "count48h")
            )
            vertical_offset = 5
            if row["worst_quarter_positive_retention"] >= 0.98:
                vertical_offset = 6 + 10 * label_index
            axis.annotate(
                short_label,
                (row["negative_rejection"], row["worst_quarter_positive_retention"]),
                xytext=(5, vertical_offset),
                textcoords="offset points",
                fontsize=7.5,
            )
    axis.axhline(0.99, color="#999999", ls="--", lw=1)
    axis.set_xlabel("Future-quarter negative rejection")
    axis.set_ylabel("Worst-quarter positive retention")
    axis.set_xlim(left=0)
    axis.set_ylim(0, 1.08)
    axis.grid(alpha=0.2)
    axis.legend()
    axis.set_title(
        "Negative filtering trade-off on untouched future quarters",
        pad=16,
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_dimension_plot(
    dimension_results: pd.DataFrame,
    pca_variance: np.ndarray,
    svd_variance: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot(
        np.arange(1, len(pca_variance) + 1),
        np.cumsum(pca_variance),
        label="PCA",
    )
    axes[0].plot(
        np.arange(1, len(svd_variance) + 1),
        np.cumsum(svd_variance),
        label="Truncated SVD",
    )
    axes[0].set_xlabel("Components")
    axes[0].set_ylabel("Cumulative explained variance ratio")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    reduced = dimension_results[
        dimension_results["family"].isin(["PCA", "SVD"])
    ]
    for family, group in reduced.groupby("family"):
        group = group.sort_values("dimensions")
        axes[1].plot(
            group["dimensions"],
            group["median_quarter_average_precision"],
            marker="o",
            label=family,
        )
    baseline = dimension_results[
        dimension_results["family"] == "full"
    ]["median_quarter_average_precision"].iloc[0]
    axes[1].axhline(
        baseline,
        color="#333333",
        ls="--",
        label="full feature baseline",
    )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("Dimensions")
    axes[1].set_ylabel("Median future-quarter average precision")
    axes[1].grid(alpha=0.2)
    axes[1].legend()
    axes[1].set_title("Separability after reduction")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_projection_plot(
    pca_evaluation: np.ndarray,
    evaluation_frame: pd.DataFrame,
    output_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    labels = evaluation_frame["nc_down_label"].to_numpy(dtype=bool)
    positive_indices = np.flatnonzero(labels)
    negative_indices = np.flatnonzero(~labels)
    if negative_indices.size > 10_000:
        negative_indices = rng.choice(
            negative_indices,
            size=10_000,
            replace=False,
        )
    fig, axis = plt.subplots(figsize=(9, 7), constrained_layout=True)
    axis.scatter(
        pca_evaluation[negative_indices, 0],
        pca_evaluation[negative_indices, 1],
        s=5,
        alpha=0.15,
        color="#5B8FF9",
        label="negative (sampled)",
    )
    axis.scatter(
        pca_evaluation[positive_indices, 0],
        pca_evaluation[positive_indices, 1],
        s=8,
        alpha=0.35,
        color="#E8684A",
        label="positive",
    )
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.set_title("First two PCA components on future quarters")
    axis.legend(markerscale=2)
    axis.grid(alpha=0.2)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def report_markdown(
    partition_rows: list[dict[str, Any]],
    separation: pd.DataFrame,
    duplicate_groups: pd.DataFrame,
    easy_negative_profile: pd.DataFrame,
    filter_summary: pd.DataFrame,
    dimension_results: pd.DataFrame,
    pca_variance: np.ndarray,
    svd_variance: np.ndarray,
    numeric_feature_count: int,
    specific_feature_count: int,
    target_recall: float,
) -> str:
    top = separation.sort_values(
        "stable_separation_score",
        ascending=False,
    ).head(10)
    safe_filters = filter_summary[
        (filter_summary["worst_quarter_positive_retention"] >= 0.99)
        & (filter_summary["event_coverage"] >= 1.0)
    ].sort_values("negative_rejection", ascending=False)
    full = dimension_results[dimension_results["family"] == "full"].iloc[0]
    reduced = dimension_results[
        dimension_results["family"].isin(["PCA", "SVD"])
    ].copy()
    reduced["median_ap_ratio_to_full"] = (
        reduced["median_quarter_average_precision"]
        / full["median_quarter_average_precision"]
    )
    best_reduced = reduced.sort_values(
        ["median_ap_ratio_to_full", "dimensions"],
        ascending=[False, True],
    ).iloc[0]
    duplicate_group_count = (
        int(duplicate_groups["duplicate_group"].nunique())
        if len(duplicate_groups) else 0
    )
    redundant_count = (
        int(
            duplicate_groups.groupby("duplicate_group")["group_size"]
            .first()
            .sub(1)
            .sum()
        )
        if len(duplicate_groups) else 0
    )

    lines = [
        "# 正负样本分布、负样本过滤与降维分析",
        "",
        "## 结论摘要",
        "",
    ]
    if len(safe_filters):
        best_filter = safe_filters.iloc[0]
        lines.extend(
            [
                f"- 在“每个未来季度正样本保留率至少 99%”这一保守约束下，"
                f"表现最好的候选是 `{best_filter['filter']}`：整体可过滤"
                f" {best_filter['negative_rejection']:.2%} 的负样本，最差季度"
                f"正样本保留率 {best_filter['worst_quarter_positive_retention']:.2%}，"
                f"观察到的 {int(best_filter['events'])} 个故障事件覆盖率"
                f" {best_filter['event_coverage']:.2%}。这仍是研究候选，不能直接"
                "作为线上硬过滤器。",
            ]
        )
    else:
        lines.append(
            "- 没有候选过滤器能同时达到每个未来季度 99% 正样本保留率；"
            "不建议在模型前硬过滤。"
        )
    lines.extend(
        [
            f"- 原始动态数值特征共 {numeric_feature_count} 维，其中异常类型"
            f"窗口计数占 {specific_feature_count} 维。完整特征逻辑回归在未来"
            f"季度的 pooled AP 为 {full['evaluation_average_precision']:.4f}、"
            f"季度 AP 中位数为 {full['median_quarter_average_precision']:.4f}；"
            f"最佳降维候选 `{best_reduced['representation']}` 为"
            f" {int(best_reduced['dimensions'])} 维，季度 AP 中位数"
            f" {best_reduced['median_quarter_average_precision']:.4f}"
            f"（完整特征的 {best_reduced['median_ap_ratio_to_full']:.1%}）。",
            f"- 在分析范围内发现 {duplicate_group_count} 组精确重复列，共"
            f" {redundant_count} 个可疑冗余维度；先去精确重复/近常量列，再试"
            " 16–32 维 PCA/SVD，比盲目保留 299 维更合理。",
            "- PCA/SVD 的“解释方差”不等于故障可分性；是否可用应以未来季度"
            "的 AP、正样本保留率和负样本剔除率为准。",
            "",
            "## 数据与切分",
            "",
            "所有特征只使用 `sample_time` 之前 48 小时的异常日志。拟合、校准、"
            "评估严格按时间分离，拟合集与校准集之间保留 48 小时 purge gap。"
            "评估集从 2019Q2 到 2020Q4，未用于规则阈值、模型、PCA 或 SVD 拟合。",
            "",
            "|用途|样本|正样本|负样本|正样本率|时间|",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in partition_rows:
        lines.append(
            f"|{row['name']}|{row['rows']:,}|{row['positives']:,}|"
            f"{row['negatives']:,}|{row['positive_rate']:.3%}|"
            f"{row['min_time']} 至 {row['max_time']}|"
        )

    lines.extend(
        [
            "",
            "拟合阶段保留全部正样本，并以固定哈希抽取至多 100,000 条负样本；"
            "校准集和未来评估集均使用全量样本。这样控制内存，同时避免人为"
            "平衡成 1:1 后扭曲真实先验。",
            "",
            "## 特征分布差异",
            "",
            "为避免季度正样本率变化造成辛普森悖论，下表先在每个未来季度"
            "内部计算正负分布 KS，再按季度中位数与方向一致性排序。计数型"
            "特征先做 `log1p`，降低重复日志极值的支配作用。",
            "",
            "|特征|拟合期 KS|未来季度 KS 中位数|最小 KS|方向一致率|稳定方向|",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in top.iterrows():
        lines.append(
            f"|`{row['feature']}`|{row['ks_statistic']:.3f}|"
            f"{row['evaluation_median_ks']:.3f}|"
            f"{row['evaluation_min_ks']:.3f}|"
            f"{row['evaluation_direction_consistency']:.1%}|"
            f"{row['evaluation_consistent_direction']}|"
        )

    lines.extend(
        [
            "",
            "一个重要反例是：拟合期 `exception_name_15_count_12h` 的全局 KS"
            " 很高，但未来直接过滤“该特征为 0”的样本，会同时过滤大量正样本。"
            "全局分布差不能直接转换成硬规则，必须检查季度内方向稳定性。",
            "",
            "此外，每条标签样本在前 1 小时和前 48 小时内都至少有一条异常，"
            "所以“完全无日志”的负样本群不存在。可过滤对象主要是低风险分布"
            "尾部，而不是零活动服务器。",
            "",
            f"精确重复检查覆盖拟合抽样、全量校准集和全量未来集，发现"
            f" {duplicate_group_count} 组、{redundant_count} 个冗余列。明细见"
            " `duplicate_feature_groups.csv`。",
            "",
            "![正负样本分布](figures/class_distributions.png)",
            "",
            "![特征分布距离](figures/feature_separation.png)",
            "",
            "## 候选负样本过滤器",
            "",
            f"所有带阈值的规则都只在校准集上选阈值，目标校准正样本召回"
            f" {target_recall:.1%}；下表为未来季度结果。硬规则与两阶段模型"
            "均只建议用于训练负样本下采样，除非线上另行完成更严格验证。",
            "`distribution_tail` 是刻意加入的“强全局分布差”反例，并不满足"
            "安全约束。",
            "",
            "|过滤器|类型|负样本过滤率|正样本保留率|最差季度保留率|事件覆盖率|",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in filter_summary.sort_values(
        "negative_rejection",
        ascending=False,
    ).iterrows():
        lines.append(
            f"|`{row['filter']}`|{row['kind']}|"
            f"{row['negative_rejection']:.2%}|{row['positive_retention']:.2%}|"
            f"{row['worst_quarter_positive_retention']:.2%}|"
            f"{row['event_coverage']:.2%}|"
        )

    profile_features = (
        "exception_count_1h",
        "exception_count_48h",
        "exception_type_count_1h",
        "exception_type_count_48h",
        "exception_ratio_12h_in_48h",
    )
    profile_wide = easy_negative_profile.pivot(
        index="feature",
        columns="segment",
        values="median",
    )
    lines.extend(
        [
            "",
            f"最佳安全候选 `{best_filter['filter'] if len(safe_filters) else 'N/A'}`"
            " 对应样本的中位数画像如下。它不是“无日志/低日志量”样本，而更像"
            "一类高频但规律的背景异常：48 小时总量与正样本接近，异常类型更"
            "分散，最近 12 小时占比更低。能否过滤取决于这些特征的联合结构，"
            "不能简化为单个计数阈值。",
            "",
            "|特征|被过滤负样本中位数|保留负样本中位数|正样本中位数|",
            "|---|---:|---:|---:|",
        ]
    )
    for feature in profile_features:
        if feature not in profile_wide.index:
            continue
        lines.append(
            f"|`{feature}`|"
            f"{profile_wide.loc[feature, 'filtered_easy_negative']:.3f}|"
            f"{profile_wide.loc[feature, 'retained_negative']:.3f}|"
            f"{profile_wide.loc[feature, 'positive']:.3f}|"
        )
    lines.extend(
        [
            "",
            "![过滤权衡](figures/filter_tradeoff.png)",
            "",
            "## PCA 与 Truncated SVD",
            "",
            "PCA 使用 `log1p + StandardScaler` 后的稠密矩阵；Truncated SVD"
            " 使用不中心化的稀疏 `log1p` 计数矩阵。为了只衡量表示能力，所有"
            "表示均使用同样的带类别权重逻辑回归和同一时间切分。",
            "",
            "|表示|维数|校准 AP|未来 pooled AP|季度 AP 中位数|季度 ROC-AUC"
            " 中位数|正样本保留率|负样本过滤率|最差季度保留率|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in dimension_results.sort_values(
        ["family", "dimensions"],
    ).iterrows():
        lines.append(
            f"|`{row['representation']}`|{int(row['dimensions'])}|"
            f"{row['calibration_average_precision']:.4f}|"
            f"{row['evaluation_average_precision']:.4f}|"
            f"{row['median_quarter_average_precision']:.4f}|"
            f"{row['median_quarter_roc_auc']:.4f}|"
            f"{row['evaluation_positive_retention']:.2%}|"
            f"{row['evaluation_negative_rejection']:.2%}|"
            f"{row['worst_quarter_positive_retention']:.2%}|"
        )

    pca_95 = int(np.searchsorted(np.cumsum(pca_variance), 0.95) + 1)
    svd_95 = int(np.searchsorted(np.cumsum(svd_variance), 0.95) + 1)
    lines.extend(
        [
            "",
            f"在已计算的最多 {len(pca_variance)} 个分量内，PCA 达到 95%"
            f"累计解释方差需要约 {pca_95} 个分量，SVD 需要约 {svd_95} 个。"
            "这个数只描述输入重构，最终建议仍以表中的未来 AP 为准。",
            "",
            "![降维结果](figures/dimension_reduction.png)",
            "",
            "![PCA投影](figures/pca_projection.png)",
            "",
            "## 建议",
            "",
            "1. 不要先删除验证集或测试集中的负样本；验证集必须保留真实类别"
            "比例，才能正确估计 precision、AP 与告警量。",
            "2. 训练阶段优先采用两阶段策略：保留全部正样本与边界附近的 hard"
            " negatives，只对低风险负样本做可复现下采样，并用采样权重或真实"
            "先验做概率校准。",
            "3. 若降维候选的未来 AP 接近完整特征，可先选较小维数做工程试验；"
            "树模型通常更适合用按异常类型聚合、监督式特征选择或正则化，而"
            "不是直接依赖 PCA 分量。",
            "4. 当前标签是密集的 5 分钟样本，同一故障事件对应许多高度相关的"
            "正样本。上线前还应按故障事件评估提前量、事件召回和日均误报数。",
            "",
            "完整明细见 `feature_separation.csv`、`filter_summary.csv`、"
            "`feature_separation_by_quarter.csv`、`filter_by_quarter.csv`、"
            "`best_filter_segment_profile.csv`、`duplicate_feature_groups.csv`"
            " 和 `dimension_results.csv`。",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分析类别不均衡、负样本过滤和 PCA/SVD 降维"
    )
    parser.add_argument(
        "--features-glob",
        default="data/processed/window_features_48h_quarterly/quarter_*.parquet",
    )
    parser.add_argument(
        "--down-path",
        type=Path,
        default=Path("data/round1_train_nc_down.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/imbalance_dimension"),
    )
    parser.add_argument("--negative-fit-sample", type=int, default=100_000)
    parser.add_argument("--target-recall", type=float, default=0.995)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.9 <= args.target_recall < 1.0:
        raise ValueError("target-recall 应位于 [0.9, 1.0)")
    if args.negative_fit_sample < 1:
        raise ValueError("negative-fit-sample 必须大于 0")
    if not args.down_path.is_file():
        raise FileNotFoundError(f"找不到宕机事件文件：{args.down_path}")

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str((args.output_dir / ".matplotlib").resolve()),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = args.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    partitions = [
        Partition(
            "fit",
            "sample_time < TIMESTAMP '2018-12-30 00:00:00'",
        ),
        Partition(
            "calibration",
            "sample_time >= TIMESTAMP '2019-01-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2019-03-30 00:00:00'",
        ),
        Partition(
            "evaluation",
            "sample_time >= TIMESTAMP '2019-04-01 00:00:00' "
            "AND sample_time < TIMESTAMP '2021-01-01 00:00:00'",
        ),
    ]

    connection = duckdb.connect()
    connection.execute(f"SET threads = {int(args.threads)}")
    connection.execute("SET preserve_insertion_order = false")
    connection.execute(
        f"""
        CREATE TEMP VIEW all_features AS
        SELECT *
        FROM {relation_sql(args.features_glob)}
        """
    )
    numeric_columns, specific_columns = discover_feature_columns(connection)
    partition_rows = [
        partition_stats(connection, partition) for partition in partitions
    ]
    print("1/6 读取拟合、校准和未来评估分区……", flush=True)
    fit = fetch_partition(
        connection,
        partitions[0],
        numeric_columns,
        negative_limit=args.negative_fit_sample,
    )
    calibration = fetch_partition(
        connection,
        partitions[1],
        numeric_columns,
        negative_limit=None,
    )
    evaluation = fetch_partition(
        connection,
        partitions[2],
        numeric_columns,
        negative_limit=None,
    )
    connection.close()

    fit_y = fit["nc_down_label"].to_numpy(dtype=bool)
    calibration_y = calibration["nc_down_label"].to_numpy(dtype=bool)
    evaluation_y = evaluation["nc_down_label"].to_numpy(dtype=bool)
    fit_raw = raw_numeric_matrix(fit, numeric_columns)
    calibration_raw = raw_numeric_matrix(calibration, numeric_columns)
    evaluation_raw = raw_numeric_matrix(evaluation, numeric_columns)
    fit_x = transform_numeric_matrix(fit_raw, numeric_columns)
    calibration_x = transform_numeric_matrix(calibration_raw, numeric_columns)
    evaluation_x = transform_numeric_matrix(evaluation_raw, numeric_columns)

    print("2/6 计算正负样本特征分布距离……", flush=True)
    separation = analyze_feature_separation(
        fit_raw,
        fit_x,
        fit_y,
        numeric_columns,
    )
    separation_by_quarter, quarterly_separation_summary = (
        analyze_quarterly_separation(
            evaluation_raw,
            evaluation_x,
            evaluation,
            numeric_columns,
        )
    )
    separation = separation.merge(
        quarterly_separation_summary,
        on="feature",
        how="left",
        validate="one_to_one",
    ).sort_values(
        ["stable_separation_score", "ks_statistic", "feature"],
        ascending=[False, False, True],
        ignore_index=True,
    )
    separation.to_csv(
        args.output_dir / "feature_separation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    separation_by_quarter.to_csv(
        args.output_dir / "feature_separation_by_quarter.csv",
        index=False,
        encoding="utf-8-sig",
    )
    duplicate_groups = exact_duplicate_feature_groups(
        [fit_raw, calibration_raw, evaluation_raw],
        numeric_columns,
    )
    duplicate_groups.to_csv(
        args.output_dir / "duplicate_feature_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("3/6 拟合完整特征、PCA 与 SVD 表示……", flush=True)
    max_components = min(
        max(DEFAULT_COMPONENTS),
        fit_x.shape[1] - 1,
        fit_x.shape[0] - 1,
    )
    component_grid = tuple(
        value for value in DEFAULT_COMPONENTS if value <= max_components
    )
    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(fit_x).astype(np.float32)
    calibration_scaled = scaler.transform(calibration_x).astype(np.float32)
    evaluation_scaled = scaler.transform(evaluation_x).astype(np.float32)

    pca = PCA(
        n_components=max_components,
        svd_solver="randomized",
        random_state=42,
    )
    fit_pca = pca.fit_transform(fit_scaled).astype(np.float32)
    calibration_pca = pca.transform(calibration_scaled).astype(np.float32)
    evaluation_pca = pca.transform(evaluation_scaled).astype(np.float32)

    fit_sparse = sparse.csr_matrix(fit_x)
    calibration_sparse = sparse.csr_matrix(calibration_x)
    evaluation_sparse = sparse.csr_matrix(evaluation_x)
    sparse_scaler = StandardScaler(with_mean=False)
    fit_sparse = sparse_scaler.fit_transform(fit_sparse)
    calibration_sparse = sparse_scaler.transform(calibration_sparse)
    evaluation_sparse = sparse_scaler.transform(evaluation_sparse)
    svd = TruncatedSVD(
        n_components=max_components,
        n_iter=7,
        random_state=42,
    )
    fit_svd = svd.fit_transform(fit_sparse).astype(np.float32)
    calibration_svd = svd.transform(calibration_sparse).astype(np.float32)
    evaluation_svd = svd.transform(evaluation_sparse).astype(np.float32)

    dimension_rows: list[dict[str, Any]] = []
    evaluation_scores: dict[str, np.ndarray] = {}
    evaluation_thresholds: dict[str, float] = {}

    full_row, scores, threshold = evaluate_representation(
        "full_299d",
        "full",
        len(numeric_columns),
        fit_scaled,
        fit_y,
        calibration_scaled,
        calibration_y,
        evaluation_scaled,
        evaluation,
        args.target_recall,
    )
    dimension_rows.append(full_row)
    evaluation_scores["full_299d"] = scores
    evaluation_thresholds["full_299d"] = threshold

    aggregate_indices = [
        numeric_columns.index(column)
        for column in list(AGGREGATE_COUNT_COLUMNS)
        + ["seconds_since_last_exception"]
        + list(RATIO_COLUMNS)
    ]
    aggregate_row, scores, threshold = evaluate_representation(
        "aggregate_14d",
        "aggregate",
        len(aggregate_indices),
        fit_scaled[:, aggregate_indices],
        fit_y,
        calibration_scaled[:, aggregate_indices],
        calibration_y,
        evaluation_scaled[:, aggregate_indices],
        evaluation,
        args.target_recall,
    )
    dimension_rows.append(aggregate_row)
    evaluation_scores["aggregate_14d"] = scores
    evaluation_thresholds["aggregate_14d"] = threshold

    for components in component_grid:
        pca_name = f"pca_{components}d"
        row, scores, threshold = evaluate_representation(
            pca_name,
            "PCA",
            components,
            fit_pca[:, :components],
            fit_y,
            calibration_pca[:, :components],
            calibration_y,
            evaluation_pca[:, :components],
            evaluation,
            args.target_recall,
        )
        dimension_rows.append(row)
        evaluation_scores[pca_name] = scores
        evaluation_thresholds[pca_name] = threshold

        svd_name = f"svd_{components}d"
        row, scores, threshold = evaluate_representation(
            svd_name,
            "SVD",
            components,
            fit_svd[:, :components],
            fit_y,
            calibration_svd[:, :components],
            calibration_y,
            evaluation_svd[:, :components],
            evaluation,
            args.target_recall,
        )
        dimension_rows.append(row)
        evaluation_scores[svd_name] = scores
        evaluation_thresholds[svd_name] = threshold

    dimension_results = pd.DataFrame(dimension_rows)
    dimension_results.to_csv(
        args.output_dir / "dimension_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("4/6 评估硬规则与两阶段低风险过滤……", flush=True)
    event_keys = map_positive_rows_to_down_events(evaluation, args.down_path)
    calibration_lookup = {
        column: calibration_raw[:, numeric_columns.index(column)]
        for column in numeric_columns
    }
    evaluation_lookup = {
        column: evaluation_raw[:, numeric_columns.index(column)]
        for column in numeric_columns
    }
    candidate_masks: list[tuple[str, str, np.ndarray]] = []
    for column in (
        "exception_count_1h",
        "exception_count_6h",
        "exception_count_24h",
        "exception_count_48h",
        "exception_type_count_1h",
        "exception_type_count_6h",
        "exception_type_count_24h",
        "exception_type_count_48h",
    ):
        threshold = largest_safe_low_threshold(
            calibration_lookup[column][calibration_y],
            1.0 - args.target_recall,
        )
        if threshold is None:
            continue
        candidate_masks.append(
            (
                f"{column} <= {threshold:g}",
                "simple_rule",
                evaluation_lookup[column] <= threshold,
            )
        )

    candidate_masks.extend(
        [
            (
                "no exception_name_15 in 12h",
                "distribution_tail",
                evaluation_lookup["exception_name_15_count_12h"] == 0,
            ),
            (
                "exception_name_47 count_1h <= 1",
                "distribution_tail",
                evaluation_lookup["exception_name_47_count_1h"] <= 1,
            ),
            (
                "exception_count_48h <= 7",
                "distribution_tail",
                evaluation_lookup["exception_count_48h"] <= 7,
            ),
            (
                "exception_type_count_48h == 1",
                "distribution_tail",
                evaluation_lookup["exception_type_count_48h"] == 1,
            ),
        ]
    )

    for name in ("aggregate_14d", "full_299d") + tuple(
        f"pca_{value}d" for value in component_grid
    ) + tuple(f"svd_{value}d" for value in component_grid):
        candidate_masks.append(
            (
                f"{name} low-score",
                "two_stage_model",
                evaluation_scores[name] < evaluation_thresholds[name],
            )
        )

    filter_summaries: list[dict[str, Any]] = []
    filter_quarters: list[dict[str, Any]] = []
    for name, kind, mask in candidate_masks:
        summary, rows = evaluate_filter_mask(
            name,
            kind,
            np.asarray(mask, dtype=bool),
            evaluation,
            event_keys,
        )
        filter_summaries.append(summary)
        filter_quarters.extend(rows)
    filter_summary = pd.DataFrame(filter_summaries)
    filter_by_quarter = pd.DataFrame(filter_quarters)
    safe_filter_rows = filter_summary[
        (filter_summary["worst_quarter_positive_retention"] >= 0.99)
        & (filter_summary["event_coverage"] >= 1.0)
    ].sort_values("negative_rejection", ascending=False)
    if len(safe_filter_rows):
        profile_filter_name = str(safe_filter_rows.iloc[0]["filter"])
    else:
        profile_filter_name = str(
            filter_summary.sort_values(
                "positive_retention",
                ascending=False,
            ).iloc[0]["filter"]
        )
    mask_by_name = {
        name: np.asarray(mask, dtype=bool)
        for name, _, mask in candidate_masks
    }
    easy_negative_profile = segment_profile(
        evaluation,
        mask_by_name[profile_filter_name],
        (
            "exception_count_1h",
            "exception_count_6h",
            "exception_count_24h",
            "exception_count_48h",
            "exception_type_count_1h",
            "exception_type_count_6h",
            "exception_type_count_24h",
            "exception_type_count_48h",
            "exception_ratio_12h_in_48h",
            "exception_ratio_24h_in_48h",
        ),
    )
    easy_negative_profile.insert(0, "filter", profile_filter_name)
    filter_summary.to_csv(
        args.output_dir / "filter_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    filter_by_quarter.to_csv(
        args.output_dir / "filter_by_quarter.csv",
        index=False,
        encoding="utf-8-sig",
    )
    easy_negative_profile.to_csv(
        args.output_dir / "best_filter_segment_profile.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("5/6 绘制分析图……", flush=True)
    make_distribution_plot(fit, figure_dir / "class_distributions.png")
    make_separation_plot(separation, figure_dir / "feature_separation.png")
    make_filter_plot(filter_summary, figure_dir / "filter_tradeoff.png")
    make_dimension_plot(
        dimension_results,
        pca.explained_variance_ratio_,
        svd.explained_variance_ratio_,
        figure_dir / "dimension_reduction.png",
    )
    make_projection_plot(
        evaluation_pca,
        evaluation,
        figure_dir / "pca_projection.png",
    )

    print("6/6 写入报告与机器可读摘要……", flush=True)
    report = report_markdown(
        partition_rows,
        separation,
        duplicate_groups,
        easy_negative_profile,
        filter_summary,
        dimension_results,
        pca.explained_variance_ratio_,
        svd.explained_variance_ratio_,
        len(numeric_columns),
        len(specific_columns),
        args.target_recall,
    )
    (args.output_dir / "report.md").write_text(report, encoding="utf-8")
    summary = {
        "partitions": partition_rows,
        "numeric_feature_count": len(numeric_columns),
        "specific_exception_feature_count": len(specific_columns),
        "fit_negative_sample": int(np.sum(~fit_y)),
        "fit_positive_rows": int(np.sum(fit_y)),
        "target_calibration_recall": args.target_recall,
        "top_feature_separation": separation.head(20).to_dict("records"),
        "duplicate_feature_groups": duplicate_groups.to_dict("records"),
        "best_filter_segment_profile": easy_negative_profile.to_dict("records"),
        "filter_summary": filter_summaries,
        "dimension_results": dimension_rows,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        "svd_explained_variance_ratio": svd.explained_variance_ratio_,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(json_ready(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"分析报告：{(args.output_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
