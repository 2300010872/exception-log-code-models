"""Create a reproducible t-SNE view from a stratified sample.

The complete dataset is too large for a useful point-by-point t-SNE plot.
This script keeps every positive row and samples negatives proportionally
within each calendar quarter.  It writes the sampled coordinates, metadata,
and three complementary views:

* color by class label;
* color by calendar quarter;
* color by 48-hour exception activity.

t-SNE is fitted after the same log transforms used by the imbalance analysis,
followed by standardization and a 50-dimensional PCA projection.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from analyze_imbalance_and_dimension import (
        discover_feature_columns,
        raw_numeric_matrix,
        relation_sql,
        sql_identifier,
        transform_numeric_matrix,
    )
except ModuleNotFoundError:
    from tools.analyze_imbalance_and_dimension import (
        discover_feature_columns,
        raw_numeric_matrix,
        relation_sql,
        sql_identifier,
        transform_numeric_matrix,
    )


LABEL_COLORS = {
    False: "#4C78A8",
    True: "#E66C44",
}


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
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


def quarter_key(value: pd.Timestamp) -> str:
    return f"{value.year}-Q{value.quarter}"


def largest_remainder_allocation(
    counts: pd.DataFrame,
    total_sample: int,
) -> dict[pd.Timestamp, int]:
    total_available = int(counts["negatives"].sum())
    requested = min(total_sample, total_available)
    exact = counts["negatives"] / total_available * requested
    allocation = np.floor(exact.to_numpy()).astype(int)
    allocation = np.minimum(
        allocation,
        counts["negatives"].to_numpy(dtype=int),
    )
    remainder = requested - int(allocation.sum())
    fractional = exact - np.floor(exact)
    order = np.argsort(-fractional.to_numpy())
    for index in order:
        if remainder <= 0:
            break
        if allocation[index] < counts["negatives"].iloc[index]:
            allocation[index] += 1
            remainder -= 1
    return {
        pd.Timestamp(period): int(value)
        for period, value in zip(counts["quarter_start"], allocation)
    }


def fetch_stratified_sample(
    connection: duckdb.DuckDBPyConnection,
    numeric_columns: list[str],
    negative_sample: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    quarter_counts = connection.execute(
        """
        SELECT
            DATE_TRUNC('quarter', sample_time) AS quarter_start,
            COUNT(*)::BIGINT AS rows,
            COUNT(*) FILTER (WHERE nc_down_label)::BIGINT AS positives,
            COUNT(*) FILTER (WHERE NOT nc_down_label)::BIGINT AS negatives
        FROM all_features
        GROUP BY quarter_start
        ORDER BY quarter_start
        """
    ).fetchdf()
    allocation = largest_remainder_allocation(
        quarter_counts,
        negative_sample,
    )
    values_sql = ",\n".join(
        f"(TIMESTAMP '{period.strftime('%Y-%m-%d %H:%M:%S')}', {count})"
        for period, count in allocation.items()
    )
    selected_columns = [
        "nc_ip",
        "sample_time",
        "nc_down_label",
        *numeric_columns,
    ]
    select_sql = ", ".join(
        f"source.{sql_identifier(column)}"
        for column in selected_columns
    )
    query = f"""
    WITH allocations(quarter_start, sample_rows) AS (
        VALUES
        {values_sql}
    ),
    source AS (
        SELECT
            *,
            DATE_TRUNC('quarter', sample_time) AS __quarter_start
        FROM all_features
    ),
    positive_rows AS (
        SELECT
            {select_sql},
            1.0::DOUBLE AS sampling_weight
        FROM source
        WHERE nc_down_label
    ),
    ranked_negatives AS (
        SELECT
            source.*,
            ROW_NUMBER() OVER (
                PARTITION BY __quarter_start
                ORDER BY HASH(nc_ip, sample_time)
            ) AS __sample_rank
        FROM source
        WHERE NOT nc_down_label
    ),
    negative_rows AS (
        SELECT
            {select_sql},
            counts.negatives::DOUBLE
                / NULLIF(allocations.sample_rows, 0) AS sampling_weight
        FROM ranked_negatives AS source
        JOIN allocations
          ON source.__quarter_start = allocations.quarter_start
        JOIN (
            SELECT
                DATE_TRUNC('quarter', sample_time) AS quarter_start,
                COUNT(*) FILTER (WHERE NOT nc_down_label)::BIGINT AS negatives
            FROM all_features
            GROUP BY quarter_start
        ) AS counts
          ON source.__quarter_start = counts.quarter_start
        WHERE source.__sample_rank <= allocations.sample_rows
    )
    SELECT * FROM positive_rows
    UNION ALL
    SELECT * FROM negative_rows
    ORDER BY sample_time, nc_ip
    """
    frame = connection.execute(query).fetchdf()
    frame["sample_time"] = pd.to_datetime(frame["sample_time"])
    frame["nc_down_label"] = frame["nc_down_label"].astype(bool)
    frame["quarter"] = frame["sample_time"].map(quarter_key)
    quarter_counts["sampled_negatives"] = quarter_counts[
        "quarter_start"
    ].map(lambda value: allocation[pd.Timestamp(value)])
    return frame, quarter_counts


def make_label_view(
    coordinates: pd.DataFrame,
    output_path: Path,
) -> None:
    labels = coordinates["nc_down_label"].to_numpy(dtype=bool)
    fig, axis = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(bottom=0.14)
    for label, name, size, alpha, zorder in (
        (False, "negative (stratified sample)", 7, 0.20, 1),
        (True, "positive (all rows)", 10, 0.58, 2),
    ):
        mask = labels == label
        axis.scatter(
            coordinates.loc[mask, "tsne_1"],
            coordinates.loc[mask, "tsne_2"],
            s=size,
            alpha=alpha,
            color=LABEL_COLORS[label],
            edgecolors="none",
            label=f"{name}, n={int(mask.sum()):,}",
            rasterized=True,
            zorder=zorder,
        )
    axis.set_title("t-SNE projection by class label")
    axis.set_xlabel("t-SNE 1")
    axis.set_ylabel("t-SNE 2")
    axis.grid(alpha=0.12)
    axis.legend(loc="best", frameon=True)
    fig.text(
        0.5,
        0.025,
        "All positives + quarter-stratified negatives; plotted class share "
        "does not equal the dataset prevalence.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def quarter_ticks(
    coordinates: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    quarter_table = (
        coordinates[["quarter", "quarter_index"]]
        .drop_duplicates()
        .sort_values("quarter_index")
    )
    tick_indices = np.unique(
        np.linspace(
            0,
            len(quarter_table) - 1,
            min(6, len(quarter_table)),
        ).round().astype(int)
    )
    selected = quarter_table.iloc[tick_indices]
    return (
        selected["quarter_index"].to_numpy(),
        selected["quarter"].tolist(),
    )


def make_quarter_view(
    coordinates: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(bottom=0.14)
    scatter = axis.scatter(
        coordinates["tsne_1"],
        coordinates["tsne_2"],
        c=coordinates["quarter_index"],
        cmap="viridis",
        s=7,
        alpha=0.42,
        edgecolors="none",
        rasterized=True,
    )
    colorbar = fig.colorbar(scatter, ax=axis, pad=0.02)
    ticks, labels = quarter_ticks(coordinates)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(labels)
    colorbar.set_label("Calendar quarter")
    axis.set_title("t-SNE projection by calendar quarter")
    axis.set_xlabel("t-SNE 1")
    axis.set_ylabel("t-SNE 2")
    axis.grid(alpha=0.12)
    fig.text(
        0.5,
        0.025,
        "Quarter color reveals whether local structure is dominated by "
        "temporal drift rather than class label.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_activity_view(
    coordinates: pd.DataFrame,
    output_path: Path,
) -> None:
    activity = np.log1p(
        coordinates["exception_count_48h"].to_numpy(dtype=float)
    )
    low, high = np.quantile(activity, [0.01, 0.99])
    fig, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    scatter = axis.scatter(
        coordinates["tsne_1"],
        coordinates["tsne_2"],
        c=activity,
        cmap="magma",
        vmin=low,
        vmax=high,
        s=7,
        alpha=0.42,
        edgecolors="none",
        rasterized=True,
    )
    colorbar = fig.colorbar(scatter, ax=axis, pad=0.02)
    colorbar.set_label("log1p(exception_count_48h), clipped at 1st/99th pct")
    axis.set_title("t-SNE projection by 48-hour exception activity")
    axis.set_xlabel("t-SNE 1")
    axis.set_ylabel("t-SNE 2")
    axis.grid(alpha=0.12)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_overview(
    coordinates: pd.DataFrame,
    output_path: Path,
) -> None:
    labels = coordinates["nc_down_label"].to_numpy(dtype=bool)
    activity = np.log1p(
        coordinates["exception_count_48h"].to_numpy(dtype=float)
    )
    activity_low, activity_high = np.quantile(activity, [0.01, 0.99])
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(20, 6.5),
        constrained_layout=True,
    )
    for label, size, alpha, zorder in (
        (False, 5, 0.16, 1),
        (True, 8, 0.55, 2),
    ):
        mask = labels == label
        axes[0].scatter(
            coordinates.loc[mask, "tsne_1"],
            coordinates.loc[mask, "tsne_2"],
            s=size,
            alpha=alpha,
            color=LABEL_COLORS[label],
            edgecolors="none",
            label=(
                f"{'positive' if label else 'negative'}, "
                f"n={int(mask.sum()):,}"
            ),
            rasterized=True,
            zorder=zorder,
        )
    axes[0].set_title("Class label")
    axes[0].legend(loc="best", fontsize=8)

    quarter_scatter = axes[1].scatter(
        coordinates["tsne_1"],
        coordinates["tsne_2"],
        c=coordinates["quarter_index"],
        cmap="viridis",
        s=5,
        alpha=0.38,
        edgecolors="none",
        rasterized=True,
    )
    quarter_colorbar = fig.colorbar(
        quarter_scatter,
        ax=axes[1],
        pad=0.01,
        shrink=0.85,
    )
    ticks, tick_labels = quarter_ticks(coordinates)
    quarter_colorbar.set_ticks(ticks)
    quarter_colorbar.set_ticklabels(tick_labels)
    axes[1].set_title("Calendar quarter")

    activity_scatter = axes[2].scatter(
        coordinates["tsne_1"],
        coordinates["tsne_2"],
        c=activity,
        cmap="magma",
        vmin=activity_low,
        vmax=activity_high,
        s=5,
        alpha=0.38,
        edgecolors="none",
        rasterized=True,
    )
    activity_colorbar = fig.colorbar(
        activity_scatter,
        ax=axes[2],
        pad=0.01,
        shrink=0.85,
    )
    activity_colorbar.set_label("log1p(count_48h)")
    axes[2].set_title("48-hour exception activity")

    for axis in axes:
        axis.set_xlabel("t-SNE 1")
        axis.set_ylabel("t-SNE 2")
        axis.grid(alpha=0.10)
    fig.suptitle(
        "t-SNE of exception-window features",
        fontsize=17,
    )
    fig.text(
        0.5,
        0.005,
        "All positives and quarter-stratified negatives; "
        "PCA(50) → t-SNE. Global distances and cluster sizes are not metric.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def neighborhood_diagnostics(
    coordinates: pd.DataFrame,
    neighbors: int = 30,
    jobs: int = 4,
) -> dict[str, float | int]:
    values = coordinates[["tsne_1", "tsne_2"]].to_numpy(dtype=np.float32)
    indices = NearestNeighbors(
        n_neighbors=neighbors + 1,
        n_jobs=jobs,
    ).fit(values).kneighbors(return_distance=False)[:, 1:]
    labels = coordinates["nc_down_label"].to_numpy(dtype=bool)
    quarters = coordinates["quarter"].astype(str).to_numpy()
    servers = coordinates["nc_ip"].astype(str).to_numpy()
    neighbor_labels = labels[indices]
    positive_neighbor_fraction = neighbor_labels.mean(axis=1)
    same_label = (neighbor_labels == labels[:, None]).mean(axis=1)
    same_quarter = (quarters[indices] == quarters[:, None]).mean(axis=1)
    same_server = (servers[indices] == servers[:, None]).mean(axis=1)
    positive_rate = float(labels.mean())
    quarter_shares = coordinates["quarter"].value_counts(
        normalize=True
    ).to_numpy()
    server_shares = coordinates["nc_ip"].value_counts(
        normalize=True
    ).to_numpy()
    return {
        "neighbors": neighbors,
        "sample_positive_rate": positive_rate,
        "mean_same_label_neighbor_rate": float(same_label.mean()),
        "random_same_label_baseline": float(
            positive_rate**2 + (1.0 - positive_rate) ** 2
        ),
        "mean_positive_neighbor_fraction_for_positive_rows": float(
            positive_neighbor_fraction[labels].mean()
        ),
        "median_positive_neighbor_fraction_for_positive_rows": float(
            np.median(positive_neighbor_fraction[labels])
        ),
        "positive_rows_with_majority_positive_neighbors": float(
            np.mean(positive_neighbor_fraction[labels] >= 0.5)
        ),
        "positive_rows_with_zero_positive_neighbors": float(
            np.mean(positive_neighbor_fraction[labels] == 0)
        ),
        "mean_same_quarter_neighbor_rate": float(same_quarter.mean()),
        "random_same_quarter_baseline": float(
            np.sum(quarter_shares**2)
        ),
        "mean_same_server_neighbor_rate": float(same_server.mean()),
        "random_same_server_baseline": float(np.sum(server_shares**2)),
    }


def write_notes(
    output_path: Path,
    metadata: dict[str, Any],
) -> None:
    lines = [
        "# t-SNE 分层抽样可视化",
        "",
        "## 方法",
        "",
        f"- 全量数据：{metadata['dataset_rows']:,} 条，其中正样本"
        f" {metadata['dataset_positives']:,} 条"
        f"（{metadata['dataset_positive_rate']:.3%}）。",
        f"- 可视化样本：保留全部 {metadata['sample_positives']:,} 条正样本，"
        f"按季度等比例抽取 {metadata['sample_negatives']:,} 条负样本，共"
        f" {metadata['sample_rows']:,} 条。",
        f"- 输入为 {metadata['input_dimensions']} 维动态窗口特征，依次做"
        f" `log1p`、标准化、PCA({metadata['pca_dimensions']})，再用"
        f" t-SNE（perplexity={metadata['tsne']['perplexity']}，"
        f"random_state={metadata['tsne']['random_state']}）投影到二维。",
        "",
        "## 阅读方式",
        "",
        "- `tsne_by_label.png`：观察正负样本局部邻域是否重叠。",
        "- `tsne_by_quarter.png`：检查聚类是否主要由时间漂移驱动。",
        "- `tsne_by_activity.png`：检查簇是否只是异常总量梯度。",
        "- `tsne_overview.png`：三种着色并排比较。",
        "",
        "## 局部邻域诊断",
        "",
        f"- 对每个点取最近 {metadata['neighborhood_diagnostics']['neighbors']}"
        f" 个邻居，正样本邻域中的平均正样本比例为"
        f" {metadata['neighborhood_diagnostics']['mean_positive_neighbor_fraction_for_positive_rows']:.1%}"
        f"，而绘图样本正样本基线为"
        f" {metadata['neighborhood_diagnostics']['sample_positive_rate']:.1%}。"
        "说明二维图中存在明显的局部类别聚集。",
        f"- 但平均 {metadata['neighborhood_diagnostics']['mean_same_quarter_neighbor_rate']:.1%}"
        f" 的邻居来自同一季度（随机基线"
        f" {metadata['neighborhood_diagnostics']['random_same_quarter_baseline']:.1%}），"
        f"平均 {metadata['neighborhood_diagnostics']['mean_same_server_neighbor_rate']:.1%}"
        f" 来自同一服务器（随机基线"
        f" {metadata['neighborhood_diagnostics']['random_same_server_baseline']:.1%}）。"
        "因此相当一部分簇同时反映时间漂移和服务器身份。",
        "",
        "## 限制",
        "",
        "1. 图中正样本被有意过采样，点数比例不代表真实 0.87% 左右的正样本率。",
        "2. t-SNE 主要保留局部邻域；簇间距离、簇面积和方向没有直接业务含义。",
        "3. 同一故障事件对应许多相邻的 5 分钟正样本，因此紧密正样本簇不等于"
        "存在同样数量的独立故障模式。",
        f"4. 5,000 点子样本上的 trustworthiness@15 为"
        f" {metadata['trustworthiness_at_15']:.4f}，只用于检查局部邻域保真度。",
        "",
        "坐标与抽样权重见 `tsne_coordinates.csv`；完整参数见 `metadata.json`。",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对全量标签做季度分层抽样并生成 t-SNE 可视化"
    )
    parser.add_argument(
        "--features-glob",
        default=(
            "data/processed/window_features_48h_quarterly/"
            "quarter_*.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/imbalance_dimension/tsne"),
    )
    parser.add_argument("--negative-sample", type=int, default=25_000)
    parser.add_argument("--pca-dimensions", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=50.0)
    parser.add_argument("--max-iter", type=int, default=1_000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.negative_sample < 1:
        raise ValueError("negative-sample 必须大于 0")
    if args.pca_dimensions < 2:
        raise ValueError("pca-dimensions 必须至少为 2")
    if args.perplexity <= 0:
        raise ValueError("perplexity 必须大于 0")
    args.output_dir.mkdir(parents=True, exist_ok=True)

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
    numeric_columns, _ = discover_feature_columns(connection)
    dataset_row = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (WHERE nc_down_label)::BIGINT
        FROM all_features
        """
    ).fetchone()
    print("1/5 按季度分层抽取负样本并保留全部正样本……", flush=True)
    frame, quarter_counts = fetch_stratified_sample(
        connection,
        numeric_columns,
        args.negative_sample,
    )
    connection.close()

    print("2/5 执行 log1p、标准化和 PCA 预降维……", flush=True)
    raw = raw_numeric_matrix(frame, numeric_columns)
    transformed = transform_numeric_matrix(raw, numeric_columns)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(transformed).astype(np.float32)
    pca_dimensions = min(
        args.pca_dimensions,
        scaled.shape[1] - 1,
        scaled.shape[0] - 1,
    )
    pca = PCA(
        n_components=pca_dimensions,
        svd_solver="randomized",
        random_state=args.random_state,
    )
    pca_values = pca.fit_transform(scaled).astype(np.float32)

    print(
        f"3/5 对 {len(frame):,} 个样本运行 t-SNE……",
        flush=True,
    )
    tsne = TSNE(
        n_components=2,
        perplexity=args.perplexity,
        early_exaggeration=12.0,
        learning_rate="auto",
        max_iter=args.max_iter,
        init="pca",
        method="barnes_hut",
        angle=0.5,
        random_state=args.random_state,
        n_jobs=args.threads,
        verbose=1,
    )
    embedding = tsne.fit_transform(pca_values)

    quarter_order = {
        value: index
        for index, value in enumerate(
            sorted(frame["quarter"].unique())
        )
    }
    coordinates = frame[
        [
            "nc_ip",
            "sample_time",
            "nc_down_label",
            "quarter",
            "sampling_weight",
            "exception_count_48h",
            "exception_type_count_48h",
        ]
    ].copy()
    coordinates["quarter_index"] = coordinates["quarter"].map(quarter_order)
    coordinates["tsne_1"] = embedding[:, 0]
    coordinates["tsne_2"] = embedding[:, 1]
    coordinates["pca_1"] = pca_values[:, 0]
    coordinates["pca_2"] = pca_values[:, 1]

    rng = np.random.default_rng(args.random_state)
    trust_sample_size = min(5_000, len(frame))
    trust_indices = rng.choice(
        len(frame),
        size=trust_sample_size,
        replace=False,
    )
    local_trustworthiness = float(
        trustworthiness(
            pca_values[trust_indices],
            embedding[trust_indices],
            n_neighbors=15,
            metric="euclidean",
        )
    )
    local_neighborhood = neighborhood_diagnostics(
        coordinates,
        neighbors=30,
        jobs=args.threads,
    )

    print("4/5 导出坐标并绘制三种着色视图……", flush=True)
    coordinates.to_csv(
        args.output_dir / "tsne_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    quarter_counts.to_csv(
        args.output_dir / "sampling_by_quarter.csv",
        index=False,
        encoding="utf-8-sig",
    )
    make_label_view(coordinates, args.output_dir / "tsne_by_label.png")
    make_quarter_view(coordinates, args.output_dir / "tsne_by_quarter.png")
    make_activity_view(
        coordinates,
        args.output_dir / "tsne_by_activity.png",
    )
    make_overview(coordinates, args.output_dir / "tsne_overview.png")

    positives = int(coordinates["nc_down_label"].sum())
    metadata = {
        "features_glob": args.features_glob,
        "dataset_rows": int(dataset_row[0]),
        "dataset_positives": int(dataset_row[1]),
        "dataset_negatives": int(dataset_row[0] - dataset_row[1]),
        "dataset_positive_rate": float(dataset_row[1] / dataset_row[0]),
        "sample_rows": int(len(coordinates)),
        "sample_positives": positives,
        "sample_negatives": int(len(coordinates) - positives),
        "sample_positive_rate": float(positives / len(coordinates)),
        "negative_sampling": "proportional within calendar quarter",
        "input_dimensions": len(numeric_columns),
        "pca_dimensions": pca_dimensions,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        "pca_cumulative_explained_variance": float(
            pca.explained_variance_ratio_.sum()
        ),
        "tsne": {
            "perplexity": args.perplexity,
            "early_exaggeration": 12.0,
            "learning_rate": "auto",
            "max_iter": args.max_iter,
            "method": "barnes_hut",
            "angle": 0.5,
            "random_state": args.random_state,
            "kl_divergence": float(tsne.kl_divergence_),
        },
        "trustworthiness_sample_rows": trust_sample_size,
        "trustworthiness_neighbors": 15,
        "trustworthiness_at_15": local_trustworthiness,
        "neighborhood_diagnostics": local_neighborhood,
        "quarter_sampling": quarter_counts.to_dict("records"),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(json_ready(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_notes(args.output_dir / "README.md", metadata)
    print("5/5 t-SNE 可视化完成", flush=True)
    print(f"总览：{(args.output_dir / 'tsne_overview.png').resolve()}")
    print(f"说明：{(args.output_dir / 'README.md').resolve()}")


if __name__ == "__main__":
    main()
