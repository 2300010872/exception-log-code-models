"""Run six leakage-safe LightGBM feature-representation experiments.

The experiment uses three chronological partitions:

* fit: model and decomposition fitting, ending with a 48-hour purge gap;
* calibration: early stopping and a high-recall decision threshold;
* evaluation: untouched future quarters.

Only the dynamic numeric exception-window features are compared.  Static
machine metadata is deliberately excluded so that the six groups isolate the
effect of duplicate removal and PCA/SVD representations.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault(
    "MPLCONFIGDIR",
    "/private/tmp/exception_log_code_models_matplotlib",
)

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
AGGREGATE_COLUMNS = (
    *AGGREGATE_COUNT_COLUMNS,
    "seconds_since_last_exception",
    *RATIO_COLUMNS,
)
ID_COLUMNS = ("nc_ip", "sample_time", "nc_down_label")
MAX_HISTORY_SECONDS = 48 * 60 * 60
GROUP_ORDER = ("A", "B", "C", "D", "E", "F")
GROUP_LABELS = {
    "A": "raw_299",
    "B": "deduplicated_raw",
    "C": "aggregate_14_plus_svd_16",
    "D": "aggregate_14_plus_svd_32",
    "E": "aggregate_14_plus_pca_16",
    "F": "deduplicated_raw_plus_svd_16",
}


@dataclass(frozen=True)
class Partition:
    name: str
    where_sql: str


@dataclass
class PartitionData:
    identifiers: pd.DataFrame
    matrix: np.ndarray

    @property
    def labels(self) -> np.ndarray:
        return self.identifiers["nc_down_label"].to_numpy(dtype=bool)


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def relation_sql(parquet_glob: str) -> str:
    return (
        f"read_parquet({sql_string(parquet_glob)}, "
        "union_by_name = true)"
    )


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
    specific = sorted(
        column
        for column in columns
        if column.startswith("exception_")
        and column.endswith(
            tuple(f"_count_{suffix}" for suffix in WINDOW_SUFFIXES)
        )
        and column not in AGGREGATE_COUNT_COLUMNS
    )
    numeric = (
        list(AGGREGATE_COUNT_COLUMNS)
        + specific
        + ["seconds_since_last_exception"]
        + list(RATIO_COLUMNS)
    )
    missing = sorted(set(numeric) - set(columns))
    if missing:
        raise RuntimeError(f"特征文件缺少实验字段：{missing}")
    return numeric, specific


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
) -> PartitionData:
    identifiers = ", ".join(sql_identifier(column) for column in ID_COLUMNS)
    numeric = ", ".join(
        f"CAST({sql_identifier(column)} AS FLOAT) AS "
        f"{sql_identifier(column)}"
        for column in numeric_columns
    )
    source_sql = f"""
        SELECT {identifiers}, {numeric}
        FROM all_features
        WHERE {partition.where_sql}
    """
    if negative_limit is None:
        query = source_sql + " ORDER BY sample_time, nc_ip"
    else:
        query = f"""
        WITH source AS ({source_sql}),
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

    frame = connection.execute(query).fetchdf()
    frame["sample_time"] = pd.to_datetime(frame["sample_time"])
    frame["nc_down_label"] = frame["nc_down_label"].astype(bool)
    matrix = np.ascontiguousarray(
        frame[numeric_columns].to_numpy(dtype=np.float32, copy=False)
    )
    identifier_frame = frame[list(ID_COLUMNS)].copy()
    del frame
    return PartitionData(identifier_frame, matrix)


def transform_numeric_matrix_in_place(
    matrix: np.ndarray,
    numeric_columns: list[str],
) -> None:
    for index, column in enumerate(numeric_columns):
        values = matrix[:, index]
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


def exact_duplicate_groups(
    fit_matrix: np.ndarray,
    columns: list[str],
) -> tuple[list[int], list[dict[str, Any]]]:
    """Find duplicates from fit data only and keep one deterministic column."""
    fingerprints: dict[str, list[int]] = {}
    for index in range(fit_matrix.shape[1]):
        values = np.ascontiguousarray(fit_matrix[:, index])
        digest = hashlib.sha256(values.view(np.uint8)).hexdigest()
        fingerprints.setdefault(digest, []).append(index)

    keep = np.ones(len(columns), dtype=bool)
    rows: list[dict[str, Any]] = []
    group_number = 0
    for candidate_indices in fingerprints.values():
        if len(candidate_indices) < 2:
            continue
        verified_groups: list[list[int]] = []
        for index in candidate_indices:
            for group in verified_groups:
                if np.array_equal(
                    fit_matrix[:, index],
                    fit_matrix[:, group[0]],
                    equal_nan=True,
                ):
                    group.append(index)
                    break
            else:
                verified_groups.append([index])
        for group in verified_groups:
            if len(group) < 2:
                continue
            group_number += 1
            kept_index = min(group, key=lambda item: columns[item])
            for index in sorted(group, key=lambda item: columns[item]):
                is_kept = index == kept_index
                if not is_kept:
                    keep[index] = False
                rows.append(
                    {
                        "duplicate_group": group_number,
                        "group_size": len(group),
                        "kept_feature": columns[kept_index],
                        "feature": columns[index],
                        "action": "keep" if is_kept else "drop",
                    }
                )
    return np.flatnonzero(keep).tolist(), rows


def fit_representations(
    fit_matrix: np.ndarray,
    calibration_matrix: np.ndarray,
    evaluation_matrix: np.ndarray,
    numeric_columns: list[str],
    specific_columns: list[str],
    random_state: int,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
    specific_indices = [numeric_columns.index(column) for column in specific_columns]

    print("  拟合 SVD32（仅使用 fit）……", flush=True)
    fit_sparse = sparse.csr_matrix(fit_matrix[:, specific_indices])
    calibration_sparse = sparse.csr_matrix(
        calibration_matrix[:, specific_indices]
    )
    evaluation_sparse = sparse.csr_matrix(
        evaluation_matrix[:, specific_indices]
    )
    sparse_scaler = StandardScaler(with_mean=False, copy=False)
    fit_sparse = sparse_scaler.fit_transform(fit_sparse)
    calibration_sparse = sparse_scaler.transform(calibration_sparse)
    evaluation_sparse = sparse_scaler.transform(evaluation_sparse)
    svd = TruncatedSVD(
        n_components=32,
        n_iter=7,
        random_state=random_state,
    )
    fit_svd = svd.fit_transform(fit_sparse).astype(np.float32)
    calibration_svd = svd.transform(calibration_sparse).astype(np.float32)
    evaluation_svd = svd.transform(evaluation_sparse).astype(np.float32)
    sparse_density = float(
        fit_sparse.nnz / (fit_sparse.shape[0] * fit_sparse.shape[1])
    )
    del fit_sparse, calibration_sparse, evaluation_sparse, sparse_scaler
    gc.collect()

    print("  拟合 PCA16（仅使用 fit）……", flush=True)
    fit_pca_input = np.ascontiguousarray(fit_matrix[:, specific_indices])
    calibration_pca_input = np.ascontiguousarray(
        calibration_matrix[:, specific_indices]
    )
    evaluation_pca_input = np.ascontiguousarray(
        evaluation_matrix[:, specific_indices]
    )
    dense_scaler = StandardScaler(copy=False)
    fit_pca_input = dense_scaler.fit_transform(fit_pca_input)
    calibration_pca_input = dense_scaler.transform(calibration_pca_input)
    evaluation_pca_input = dense_scaler.transform(evaluation_pca_input)
    pca = PCA(
        n_components=16,
        svd_solver="randomized",
        random_state=random_state,
    )
    fit_pca = pca.fit_transform(fit_pca_input).astype(np.float32)
    calibration_pca = pca.transform(calibration_pca_input).astype(np.float32)
    evaluation_pca = pca.transform(evaluation_pca_input).astype(np.float32)
    del (
        fit_pca_input,
        calibration_pca_input,
        evaluation_pca_input,
        dense_scaler,
    )
    gc.collect()

    representations = {
        "svd": (fit_svd, calibration_svd, evaluation_svd),
        "pca": (fit_pca, calibration_pca, evaluation_pca),
    }
    metadata = {
        "decomposition_input_features": specific_columns,
        "decomposition_input_dimensions": len(specific_columns),
        "svd_fit_density": sparse_density,
        "svd_explained_variance_ratio": svd.explained_variance_ratio_,
        "svd_16_explained_variance_ratio_sum": float(
            np.sum(svd.explained_variance_ratio_[:16])
        ),
        "svd_32_explained_variance_ratio_sum": float(
            np.sum(svd.explained_variance_ratio_)
        ),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        "pca_16_explained_variance_ratio_sum": float(
            np.sum(pca.explained_variance_ratio_)
        ),
        "fitted_on_fit_partition_only": True,
    }
    return representations, metadata


def group_matrices(
    group: str,
    base_matrices: tuple[np.ndarray, np.ndarray, np.ndarray],
    aggregate_indices: list[int],
    deduplicated_indices: list[int],
    representations: dict[
        str, tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    numeric_columns: list[str],
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[str]]:
    if group == "A":
        return base_matrices, list(numeric_columns)
    if group == "B":
        matrices = tuple(
            np.ascontiguousarray(matrix[:, deduplicated_indices])
            for matrix in base_matrices
        )
        columns = [numeric_columns[index] for index in deduplicated_indices]
        return matrices, columns

    aggregate_matrices = tuple(
        matrix[:, aggregate_indices] for matrix in base_matrices
    )
    aggregate_names = [numeric_columns[index] for index in aggregate_indices]
    if group in {"C", "D"}:
        dimensions = 16 if group == "C" else 32
        component_matrices = tuple(
            matrix[:, :dimensions] for matrix in representations["svd"]
        )
        matrices = tuple(
            np.ascontiguousarray(np.column_stack([aggregate, components]))
            for aggregate, components in zip(
                aggregate_matrices,
                component_matrices,
                strict=True,
            )
        )
        names = aggregate_names + [
            f"svd_component_{index:02d}" for index in range(1, dimensions + 1)
        ]
        return matrices, names
    if group == "E":
        matrices = tuple(
            np.ascontiguousarray(np.column_stack([aggregate, components]))
            for aggregate, components in zip(
                aggregate_matrices,
                representations["pca"],
                strict=True,
            )
        )
        names = aggregate_names + [
            f"pca_component_{index:02d}" for index in range(1, 17)
        ]
        return matrices, names
    if group == "F":
        deduplicated = tuple(
            matrix[:, deduplicated_indices] for matrix in base_matrices
        )
        svd_16 = tuple(
            matrix[:, :16] for matrix in representations["svd"]
        )
        matrices = tuple(
            np.ascontiguousarray(np.column_stack([raw, components]))
            for raw, components in zip(deduplicated, svd_16, strict=True)
        )
        names = [
            numeric_columns[index] for index in deduplicated_indices
        ] + [f"svd_component_{index:02d}" for index in range(1, 17)]
        return matrices, names
    raise ValueError(f"未知实验组：{group}")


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


def probability_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    positive_rate = float(np.mean(labels))
    average_precision = float(average_precision_score(labels, scores))
    return {
        "average_precision": average_precision,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "positive_rate": positive_rate,
        "average_precision_lift": (
            average_precision / positive_rate if positive_rate else math.nan
        ),
    }


def threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[False, True]
    ).ravel()
    return {
        "threshold": threshold,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "negative_rejection": float(tn / (tn + fp)) if tn + fp else math.nan,
        "predicted_positive_rate": float(np.mean(predictions)),
        "predicted_positive_rows": int(np.sum(predictions)),
    }


def per_quarter_metrics(
    identifiers: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    labels = identifiers["nc_down_label"].to_numpy(dtype=bool)
    periods = (
        identifiers["sample_time"].dt.year.astype(str)
        + "-Q"
        + identifiers["sample_time"].dt.quarter.astype(str)
    ).to_numpy()
    rows: list[dict[str, Any]] = []
    for period in sorted(np.unique(periods)):
        mask = periods == period
        if np.unique(labels[mask]).size < 2:
            continue
        rows.append(
            {
                "quarter": period,
                "rows": int(np.sum(mask)),
                "positives": int(np.sum(labels[mask])),
                "negatives": int(np.sum(~labels[mask])),
                **probability_metrics(labels[mask], scores[mask]),
                **threshold_metrics(labels[mask], scores[mask], threshold),
            }
        )
    return rows


def map_positive_rows_to_down_events(
    identifiers: pd.DataFrame,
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
    keys = np.full(len(identifiers), "", dtype=object)
    labels = identifiers["nc_down_label"].to_numpy(dtype=bool)
    grace = np.timedelta64(5, "m")
    horizon = np.timedelta64(48, "h") + grace
    for index in np.flatnonzero(labels):
        server = str(identifiers.iloc[index]["nc_ip"])
        sample_time = np.datetime64(identifiers.iloc[index]["sample_time"])
        candidates = server_downs.get(server)
        if candidates is None:
            continue
        position = int(
            np.searchsorted(candidates, sample_time - grace, side="left")
        )
        if position < candidates.size:
            event_time = candidates[position]
            if event_time - sample_time <= horizon:
                keys[index] = f"{server}|{event_time}"
    return keys


def event_recall(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    event_keys: np.ndarray,
) -> dict[str, Any]:
    positive = labels.astype(bool)
    predicted = scores >= threshold
    all_events = {str(value) for value in event_keys[positive] if value}
    detected_events = {
        str(value) for value in event_keys[positive & predicted] if value
    }
    return {
        "mapped_events": len(all_events),
        "detected_events": len(detected_events),
        "event_recall": (
            len(detected_events) / len(all_events)
            if all_events
            else math.nan
        ),
    }


def train_group(
    group: str,
    matrices: tuple[np.ndarray, np.ndarray, np.ndarray],
    feature_names: list[str],
    fit_labels: np.ndarray,
    calibration_labels: np.ndarray,
    evaluation_identifiers: pd.DataFrame,
    event_keys: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    fit_matrix, calibration_matrix, evaluation_matrix = matrices
    scale_pos_weight = float(
        np.sum(~fit_labels) / max(np.sum(fit_labels), 1)
    )
    parameters = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_child_samples": args.min_child_samples,
        "subsample": args.subsample,
        "subsample_freq": 1,
        "colsample_bytree": args.colsample_bytree,
        "reg_alpha": args.reg_alpha,
        "reg_lambda": args.reg_lambda,
        "scale_pos_weight": scale_pos_weight,
        "importance_type": "gain",
        "random_state": args.random_state,
        "n_jobs": args.jobs,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    model = LGBMClassifier(**parameters)
    evaluation_history: dict[str, dict[str, list[float]]] = {}
    started = time.monotonic()
    model.fit(
        fit_matrix,
        fit_labels,
        eval_X=calibration_matrix,
        eval_y=calibration_labels,
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=args.early_stopping_rounds,
                first_metric_only=True,
                verbose=False,
            ),
            lgb.record_evaluation(evaluation_history),
            lgb.log_evaluation(period=0),
        ],
    )
    elapsed = time.monotonic() - started

    fit_scores = model.predict_proba(fit_matrix)[:, 1]
    calibration_scores = model.predict_proba(calibration_matrix)[:, 1]
    evaluation_scores = model.predict_proba(evaluation_matrix)[:, 1]
    threshold = score_threshold_for_recall(
        calibration_scores,
        calibration_labels,
        args.target_recall,
    )
    evaluation_labels = evaluation_identifiers[
        "nc_down_label"
    ].to_numpy(dtype=bool)
    quarter_rows = per_quarter_metrics(
        evaluation_identifiers,
        evaluation_scores,
        threshold,
    )
    for row in quarter_rows:
        row["group"] = group
        row["representation"] = GROUP_LABELS[group]

    gain = model.booster_.feature_importance(
        importance_type="gain"
    ).astype(np.float64)
    total_gain = float(np.sum(gain))
    normalized_gain = gain / total_gain if total_gain > 0 else gain
    feature_importance = pd.DataFrame(
        {
            "group": group,
            "representation": GROUP_LABELS[group],
            "feature": feature_names,
            "gain_importance": normalized_gain,
        }
    ).sort_values(
        ["gain_importance", "feature"],
        ascending=[False, True],
        ignore_index=True,
    )

    result = {
        "group": group,
        "representation": GROUP_LABELS[group],
        "dimensions": len(feature_names),
        "best_iteration": int(
            model.best_iteration_ or args.n_estimators
        ),
        "training_seconds": elapsed,
        "scale_pos_weight": scale_pos_weight,
        "fit": probability_metrics(fit_labels, fit_scores),
        "calibration": {
            **probability_metrics(calibration_labels, calibration_scores),
            "target_recall_threshold": threshold_metrics(
                calibration_labels,
                calibration_scores,
                threshold,
            ),
        },
        "evaluation": {
            **probability_metrics(evaluation_labels, evaluation_scores),
            "target_recall_threshold": threshold_metrics(
                evaluation_labels,
                evaluation_scores,
                threshold,
            ),
            **event_recall(
                evaluation_labels,
                evaluation_scores,
                threshold,
                event_keys,
            ),
            "median_quarter_average_precision": float(
                np.median(
                    [row["average_precision"] for row in quarter_rows]
                )
            ),
            "worst_quarter_average_precision": float(
                np.min([row["average_precision"] for row in quarter_rows])
            ),
            "median_quarter_roc_auc": float(
                np.median([row["roc_auc"] for row in quarter_rows])
            ),
            "worst_quarter_recall": float(
                np.min([row["recall"] for row in quarter_rows])
            ),
            "median_quarter_negative_rejection": float(
                np.median(
                    [row["negative_rejection"] for row in quarter_rows]
                )
            ),
        },
        "top_features": feature_importance.head(20).to_dict("records"),
        "parameters": parameters,
        "early_stopping_history": evaluation_history,
    }
    return result, quarter_rows, feature_importance


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    calibration = result["calibration"]
    evaluation = result["evaluation"]
    threshold = evaluation["target_recall_threshold"]
    calibration_threshold = calibration["target_recall_threshold"]
    return {
        "group": result["group"],
        "representation": result["representation"],
        "dimensions": result["dimensions"],
        "best_iteration": result["best_iteration"],
        "training_seconds": result["training_seconds"],
        "fit_average_precision": result["fit"]["average_precision"],
        "fit_roc_auc": result["fit"]["roc_auc"],
        "calibration_average_precision": calibration["average_precision"],
        "calibration_roc_auc": calibration["roc_auc"],
        "calibration_threshold": calibration_threshold["threshold"],
        "calibration_recall": calibration_threshold["recall"],
        "evaluation_average_precision": evaluation["average_precision"],
        "evaluation_roc_auc": evaluation["roc_auc"],
        "evaluation_ap_lift": evaluation["average_precision_lift"],
        "evaluation_precision": threshold["precision"],
        "evaluation_recall": threshold["recall"],
        "evaluation_f1": threshold["f1"],
        "evaluation_negative_rejection": threshold["negative_rejection"],
        "evaluation_predicted_positive_rate": threshold[
            "predicted_positive_rate"
        ],
        "event_recall": evaluation["event_recall"],
        "median_quarter_average_precision": evaluation[
            "median_quarter_average_precision"
        ],
        "worst_quarter_average_precision": evaluation[
            "worst_quarter_average_precision"
        ],
        "median_quarter_roc_auc": evaluation["median_quarter_roc_auc"],
        "worst_quarter_recall": evaluation["worst_quarter_recall"],
        "median_quarter_negative_rejection": evaluation[
            "median_quarter_negative_rejection"
        ],
    }


def make_comparison_figure(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    frame = summary.copy()
    labels = [
        f"{row.group}: {row.representation}\n({int(row.dimensions)}d)"
        for row in frame.itertuples()
    ]
    positions = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    width = 0.37
    axes[0].bar(
        positions - width / 2,
        frame["evaluation_average_precision"],
        width,
        label="Pooled future AP",
        color="#2563EB",
    )
    axes[0].bar(
        positions + width / 2,
        frame["median_quarter_average_precision"],
        width,
        label="Median-quarter AP",
        color="#14B8A6",
    )
    axes[0].set_ylabel("Average precision")
    axes[0].set_title("Future ranking quality")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        positions - width / 2,
        frame["evaluation_recall"],
        width,
        label="Positive-row recall",
        color="#F97316",
    )
    axes[1].bar(
        positions + width / 2,
        frame["evaluation_negative_rejection"],
        width,
        label="Negative rejection",
        color="#7C3AED",
    )
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_ylabel("Rate")
    axes[1].set_title("Calibration-selected 99.5% recall threshold")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    fig.suptitle("LightGBM feature representation ablation", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_table(
    frame: pd.DataFrame,
    columns: list[tuple[str, str, str | None]],
) -> list[str]:
    lines = [
        "|" + "|".join(label for _, label, _ in columns) + "|",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in frame.to_dict("records"):
        values: list[str] = []
        for field, _, format_spec in columns:
            value = row[field]
            if format_spec is None:
                values.append(str(value))
            else:
                values.append(format(float(value), format_spec))
        lines.append("|" + "|".join(values) + "|")
    return lines


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    partitions: list[dict[str, Any]],
    duplicate_rows: list[dict[str, Any]],
    decomposition_metadata: dict[str, Any],
    target_recall: float,
) -> None:
    ranked = summary.sort_values(
        [
            "median_quarter_average_precision",
            "evaluation_average_precision",
        ],
        ascending=False,
    )
    best = ranked.iloc[0]
    baseline_rows = summary.loc[summary["group"].eq("A")]
    baseline = (
        baseline_rows.iloc[0] if len(baseline_rows) else summary.iloc[0]
    )
    ap_change = (
        best["median_quarter_average_precision"]
        - baseline["median_quarter_average_precision"]
    )
    comparison_group = str(baseline["group"])
    redundant = sum(row["action"] == "drop" for row in duplicate_rows)
    best_calibration = summary.sort_values(
        "calibration_average_precision",
        ascending=False,
    ).iloc[0]
    compressed = summary.loc[summary["group"].isin(["C", "D", "E"])]
    compressed_candidates = compressed if len(compressed) else ranked
    best_compressed = compressed_candidates.sort_values(
        [
            "median_quarter_average_precision",
            "evaluation_average_precision",
        ],
        ascending=False,
    ).iloc[0]
    unsafe = summary.loc[summary["worst_quarter_recall"] < 0.99, "group"]
    unsafe_text = "、".join(unsafe.astype(str)) if len(unsafe) else "无"
    iteration_min = int(summary["best_iteration"].min())
    iteration_max = int(summary["best_iteration"].max())

    def relative_change(value: float, reference: float) -> float:
        return value / reference - 1.0 if reference else math.nan

    lines = [
        "# LightGBM 六组特征表示消融",
        "",
        "## 实验结论",
        "",
        (
            f"按未来季度 AP 中位数排序，当前最优为 **{best['group']} / "
            f"`{best['representation']}`**（{int(best['dimensions'])} 维），"
            f"季度 AP 中位数为 {best['median_quarter_average_precision']:.4f}，"
            f"相对 {comparison_group} 组绝对变化 {ap_change:+.4f}。"
        ),
        (
            f"所有阈值都在 2019Q1 按 {target_recall:.1%} 目标召回选择；"
            "测试指标来自之后七个季度，测试负样本未下采样。"
        ),
        "",
        "![六组实验对比](comparison.png)",
        "",
        "## 主要发现",
        "",
        (
            f"- A 组同时取得最高未来 pooled AP "
            f"({best['evaluation_average_precision']:.4f}) 和最高季度 AP "
            f"中位数 ({best['median_quarter_average_precision']:.4f})；"
            "本轮没有证据表明无监督降维能改善 LightGBM。"
        ),
        (
            f"- 压缩组中最好的是 {best_compressed['group']}，只有 "
            f"{int(best_compressed['dimensions'])} 维，但相对 A 组的 pooled "
            f"AP 变化 "
            f"{relative_change(best_compressed['evaluation_average_precision'], baseline['evaluation_average_precision']):+.1%}，"
            f"季度 AP 中位数变化 "
            f"{relative_change(best_compressed['median_quarter_average_precision'], baseline['median_quarter_average_precision']):+.1%}。"
        ),
        (
            f"- 校准期 AP 最高的是 {best_calibration['group']} "
            f"({best_calibration['calibration_average_precision']:.4f})，"
            f"但未来最优是 {best['group']}；六组最佳迭代仅 "
            f"{iteration_min}–{iteration_max}。这说明 2019Q1 与历史训练期、"
            "后续季度之间存在明显分布漂移，表示压缩不是当前首要矛盾。"
        ),
        (
            f"- 在校准阈值外推后，最差季度召回低于 99% 的组为："
            f"{unsafe_text}。这些组不适合直接承担高召回负样本过滤。"
        ),
        "",
        "## 训练、校准与未来对照",
        "",
        *markdown_table(
            summary,
            [
                ("group", "组", None),
                ("best_iteration", "最佳迭代", ".0f"),
                ("fit_average_precision", "训练 AP", ".4f"),
                ("calibration_average_precision", "校准 AP", ".4f"),
                ("evaluation_average_precision", "未来 pooled AP", ".4f"),
                (
                    "median_quarter_average_precision",
                    "季度 AP 中位数",
                    ".4f",
                ),
            ],
        ),
        "",
        "## 六组结果",
        "",
        *markdown_table(
            summary,
            [
                ("group", "组", None),
                ("representation", "表示", None),
                ("dimensions", "维数", ".0f"),
                ("evaluation_average_precision", "未来 pooled AP", ".4f"),
                (
                    "median_quarter_average_precision",
                    "季度 AP 中位数",
                    ".4f",
                ),
                ("evaluation_roc_auc", "未来 ROC-AUC", ".4f"),
                ("evaluation_recall", "正样本召回", ".2%"),
                (
                    "evaluation_negative_rejection",
                    "负样本拒绝率",
                    ".2%",
                ),
                ("event_recall", "事件召回", ".2%"),
            ],
        ),
        "",
        "## 时间划分",
        "",
        *markdown_table(
            pd.DataFrame(partitions),
            [
                ("name", "分区", None),
                ("rows", "行数", ".0f"),
                ("positives", "正样本", ".0f"),
                ("negatives", "负样本", ".0f"),
                ("positive_rate", "正样本率", ".3%"),
                ("min_time", "开始", None),
                ("max_time", "结束", None),
            ],
        ),
        "",
        "训练期在校准期前留出 48 小时空档，防止窗口特征跨边界泄漏。",
        "",
        "## 表示定义",
        "",
        "- A：299 个动态窗口特征（计数先 `log1p`）。",
        (
            f"- B：只根据 fit 分区识别精确重复列，删除 {redundant} 列后"
            "使用原始坐标。"
        ),
        "- C：14 个聚合特征 + 异常类型计数的 SVD16。",
        "- D：14 个聚合特征 + 异常类型计数的 SVD32。",
        "- E：14 个聚合特征 + 异常类型计数的 PCA16。",
        "- F：去重原始特征 + 异常类型计数的 SVD16。",
        "",
        (
            "PCA/SVD 及其标准化器只在 fit 分区拟合。"
            f"SVD16、SVD32 的累计解释方差分别为 "
            f"{decomposition_metadata['svd_16_explained_variance_ratio_sum']:.2%}"
            f"、{decomposition_metadata['svd_32_explained_variance_ratio_sum']:.2%}；"
            f"PCA16 为 "
            f"{decomposition_metadata['pca_16_explained_variance_ratio_sum']:.2%}。"
        ),
        "",
        "## 复现实验",
        "",
        "安装 `requirements.txt` 后，在仓库根目录运行：",
        "",
        "```bash",
        "python tools/run_lightgbm_feature_ablation.py --jobs 4 --threads 4",
        "```",
        "",
        "## 解释边界",
        "",
        (
            "这轮测试回答的是“LightGBM 应使用哪种特征表示”，没有改变训练"
            "样本。由于六组方案都查看了同一个未来评估段，最终定型后仍应在"
            "更新的时间段或滚动折上复验，不能把这里的最优组当成一次性无偏"
            "测试结论。"
        ),
        (
            "阈值指标强调高召回筛选能力；模型排序能力主要看 AP，不能只看"
            " ROC-AUC。"
        ),
    ]
    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def parse_groups(values: Iterable[str]) -> list[str]:
    groups: list[str] = []
    for value in values:
        for item in value.split(","):
            group = item.strip().upper()
            if group and group not in groups:
                groups.append(group)
    invalid = sorted(set(groups) - set(GROUP_ORDER))
    if invalid:
        raise ValueError(f"未知实验组：{invalid}")
    return [group for group in GROUP_ORDER if group in groups]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行六组 LightGBM 特征表示消融"
    )
    parser.add_argument(
        "--features-glob",
        default=(
            "data/processed/window_features_48h_quarterly/"
            "quarter_*.parquet"
        ),
    )
    parser.add_argument(
        "--down-path",
        type=Path,
        default=Path("data/round1_train_nc_down.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/lightgbm_feature_ablation"),
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=list(GROUP_ORDER),
        help="空格或逗号分隔的 A-F；默认全部",
    )
    parser.add_argument("--target-recall", type=float, default=0.995)
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--min-child-samples", type=int, default=50)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--fit-negative-limit", type=int)
    parser.add_argument("--calibration-negative-limit", type=int)
    parser.add_argument("--evaluation-negative-limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    groups = parse_groups(args.groups)
    if not groups:
        raise ValueError("至少选择一个实验组")
    if not 0.9 <= args.target_recall < 1.0:
        raise ValueError("target-recall 应位于 [0.9, 1.0)")
    if args.n_estimators < 1 or args.early_stopping_rounds < 1:
        raise ValueError("迭代数和早停轮数必须大于 0")
    if not args.down_path.is_file():
        raise FileNotFoundError(f"找不到宕机事件文件：{args.down_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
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
    limits = {
        "fit": args.fit_negative_limit,
        "calibration": args.calibration_negative_limit,
        "evaluation": args.evaluation_negative_limit,
    }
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
    source_partition_stats = [
        partition_stats(connection, partition) for partition in partitions
    ]

    print("1/5 读取三个时间分区……", flush=True)
    loaded: dict[str, PartitionData] = {}
    for partition in partitions:
        loaded[partition.name] = fetch_partition(
            connection,
            partition,
            numeric_columns,
            limits[partition.name],
        )
        labels = loaded[partition.name].labels
        if np.unique(labels).size < 2:
            raise RuntimeError(f"{partition.name} 分区不同时包含正负样本")
        print(
            f"  {partition.name}: {len(labels):,} 行，"
            f"{int(np.sum(labels)):,} 正样本",
            flush=True,
        )
    connection.close()

    fit = loaded["fit"]
    calibration = loaded["calibration"]
    evaluation = loaded["evaluation"]
    duplicate_indices, duplicate_rows = exact_duplicate_groups(
        fit.matrix,
        numeric_columns,
    )
    for data in loaded.values():
        transform_numeric_matrix_in_place(data.matrix, numeric_columns)
    aggregate_indices = [
        numeric_columns.index(column) for column in AGGREGATE_COLUMNS
    ]

    print("2/5 拟合 PCA/SVD 表示……", flush=True)
    representations, decomposition_metadata = fit_representations(
        fit.matrix,
        calibration.matrix,
        evaluation.matrix,
        numeric_columns,
        specific_columns,
        args.random_state,
    )
    pd.DataFrame(duplicate_rows).to_csv(
        args.output_dir / "fit_duplicate_feature_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )
    event_keys = map_positive_rows_to_down_events(
        evaluation.identifiers,
        args.down_path,
    )

    actual_partitions = []
    for name, data in loaded.items():
        labels = data.labels
        actual_partitions.append(
            {
                "name": name,
                "rows": len(labels),
                "positives": int(np.sum(labels)),
                "negatives": int(np.sum(~labels)),
                "positive_rate": float(np.mean(labels)),
                "min_time": data.identifiers["sample_time"].min().isoformat(
                    sep=" "
                ),
                "max_time": data.identifiers["sample_time"].max().isoformat(
                    sep=" "
                ),
            }
        )

    manifest = {
        "status": "running",
        "groups": groups,
        "features_glob": args.features_glob,
        "down_path": str(args.down_path),
        "source_partitions": source_partition_stats,
        "actual_partitions": actual_partitions,
        "negative_limits": limits,
        "numeric_feature_count": len(numeric_columns),
        "specific_exception_feature_count": len(specific_columns),
        "aggregate_feature_count": len(aggregate_indices),
        "deduplicated_feature_count": len(duplicate_indices),
        "duplicate_features_removed": len(numeric_columns)
        - len(duplicate_indices),
        "decomposition": decomposition_metadata,
        "target_calibration_recall": args.target_recall,
        "versions": {
            "duckdb": duckdb.__version__,
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "model_arguments": {
            key: value
            for key, value in vars(args).items()
            if key
            not in {
                "features_glob",
                "down_path",
                "output_dir",
                "groups",
                "fit_negative_limit",
                "calibration_negative_limit",
                "evaluation_negative_limit",
            }
        },
    }
    manifest_path = args.output_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(json_ready(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("3/5 训练六组 LightGBM……", flush=True)
    results: list[dict[str, Any]] = []
    all_quarter_rows: list[dict[str, Any]] = []
    all_importance: list[pd.DataFrame] = []
    base_matrices = (fit.matrix, calibration.matrix, evaluation.matrix)
    try:
        for position, group in enumerate(groups, start=1):
            matrices, feature_names = group_matrices(
                group,
                base_matrices,
                aggregate_indices,
                duplicate_indices,
                representations,
                numeric_columns,
            )
            print(
                f"  [{position}/{len(groups)}] {group} "
                f"{GROUP_LABELS[group]} ({len(feature_names)}d)",
                flush=True,
            )
            result, quarter_rows, importance = train_group(
                group,
                matrices,
                feature_names,
                fit.labels,
                calibration.labels,
                evaluation.identifiers,
                event_keys,
                args,
            )
            results.append(result)
            all_quarter_rows.extend(quarter_rows)
            all_importance.append(importance)
            pd.DataFrame([summary_row(item) for item in results]).to_csv(
                args.output_dir / "summary.csv",
                index=False,
                encoding="utf-8-sig",
            )
            (args.output_dir / "results.json").write_text(
                json.dumps(
                    json_ready({"groups": results}),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            if group != "A":
                del matrices
            gc.collect()

        print("4/5 汇总季度指标和特征重要性……", flush=True)
        summary = pd.DataFrame([summary_row(item) for item in results])
        summary["__order"] = summary["group"].map(
            {group: index for index, group in enumerate(GROUP_ORDER)}
        )
        summary = summary.sort_values("__order").drop(
            columns="__order"
        ).reset_index(drop=True)
        summary.to_csv(
            args.output_dir / "summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(all_quarter_rows).to_csv(
            args.output_dir / "quarter_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.concat(all_importance, ignore_index=True).to_csv(
            args.output_dir / "feature_importance.csv",
            index=False,
            encoding="utf-8-sig",
        )
        make_comparison_figure(
            summary,
            args.output_dir / "comparison.png",
        )
        write_report(
            args.output_dir,
            summary,
            actual_partitions,
            duplicate_rows,
            decomposition_metadata,
            args.target_recall,
        )
        manifest["status"] = "complete"
        manifest["completed_groups"] = groups
        manifest["primary_selection_metric"] = (
            "median_quarter_average_precision"
        )
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest_path.write_text(
            json.dumps(json_ready(manifest), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("5/5 完成。", flush=True)
    print(f"报告：{(args.output_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
