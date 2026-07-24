"""审计异常共现组合的重复性、季度稳定性与可解释统计。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np


REQUIRED_FIELDS = {
    "rank",
    "window",
    "exception_a",
    "exception_b",
    "column_a",
    "column_b",
    "sample_support",
    "positive_support",
    "pair_positive_rate",
    "global_positive_rate",
    "lift_vs_global",
    "synergy_vs_best_single",
    "rule_recall",
    "rule_f1",
    "eligible_quarters",
    "quarter_stability",
}


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def load_candidates(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到候选组合文件：{path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"候选组合文件为空：{path}")
    missing = REQUIRED_FIELDS - set(rows[0])
    if missing:
        raise ValueError(f"候选组合文件缺少字段：{sorted(missing)}")

    candidates: list[dict[str, Any]] = []
    for row in rows:
        rank = int(row["rank"])
        candidate = dict(row)
        candidate.update(
            {
                "candidate_id": f"C{rank:02d}",
                "rank": rank,
                "sample_support": int(row["sample_support"]),
                "positive_support": int(row["positive_support"]),
                "pair_positive_rate": float(row["pair_positive_rate"]),
                "global_positive_rate": float(row["global_positive_rate"]),
                "lift_vs_global": float(row["lift_vs_global"]),
                "synergy_vs_best_single": float(
                    row["synergy_vs_best_single"]
                ),
                "rule_recall": float(row["rule_recall"]),
                "rule_f1": float(row["rule_f1"]),
                "eligible_quarters": int(row["eligible_quarters"]),
                "quarter_stability": float(row["quarter_stability"]),
            }
        )
        candidates.append(candidate)
    return sorted(candidates, key=lambda item: int(item["rank"]))


def load_training_arrays(
    train_path: Path,
    candidates: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    if not train_path.is_file():
        raise FileNotFoundError(f"找不到训练特征：{train_path}")
    source_columns = sorted(
        {
            str(candidate[column_name])
            for candidate in candidates
            for column_name in ("column_a", "column_b")
        }
    )
    selected_columns = [
        "sample_time",
        "nc_down_label",
        *(sql_identifier(column) for column in source_columns),
    ]
    connection = duckdb.connect()
    try:
        result = connection.execute(
            f"""
            SELECT {', '.join(selected_columns)}
            FROM read_parquet({sql_string(train_path.resolve())})
            ORDER BY sample_time, nc_ip
            """
        ).fetchnumpy()
    finally:
        connection.close()

    sample_times = np.asarray(result["sample_time"]).astype(
        "datetime64[us]", copy=False
    )
    labels = np.asarray(
        np.ma.filled(result["nc_down_label"], 0), dtype=np.int8
    )
    values = {
        column: np.asarray(np.ma.filled(result[column], 0))
        for column in source_columns
    }
    return sample_times, labels, values


def build_presence(
    candidates: list[dict[str, Any]],
    values: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        str(candidate["candidate_id"]): (
            values[str(candidate["column_a"])] > 0
        )
        & (values[str(candidate["column_b"])] > 0)
        for candidate in candidates
    }


def jaccard(left: np.ndarray, right: np.ndarray) -> tuple[float, int, int]:
    intersection = int(np.count_nonzero(left & right))
    union = int(np.count_nonzero(left | right))
    similarity = intersection / union if union else 1.0
    return similarity, intersection, union


def pairwise_similarities(
    candidates: list[dict[str, Any]],
    presence: dict[str, np.ndarray],
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], float]]:
    rows: list[dict[str, Any]] = []
    similarities: dict[tuple[str, str], float] = {}
    for left_index, left in enumerate(candidates):
        left_id = str(left["candidate_id"])
        for right in candidates[left_index + 1 :]:
            right_id = str(right["candidate_id"])
            similarity, intersection, union = jaccard(
                presence[left_id], presence[right_id]
            )
            exact = bool(np.array_equal(presence[left_id], presence[right_id]))
            similarities[(left_id, right_id)] = similarity
            similarities[(right_id, left_id)] = similarity
            rows.append(
                {
                    "left_id": left_id,
                    "left_combination": combination_label(left),
                    "right_id": right_id,
                    "right_combination": combination_label(right),
                    "intersection_support": intersection,
                    "union_support": union,
                    "jaccard_similarity": similarity,
                    "exact_duplicate": exact,
                    "near_duplicate": similarity >= threshold,
                }
            )
    return rows, similarities


def window_hours(window: str) -> int:
    if not window.endswith("h"):
        return 10**9
    return int(window[:-1])


def priority_key(candidate: dict[str, Any]) -> tuple[float, ...]:
    """优先保留规则质量高、稳定且支持充分的简单组合。"""
    return (
        float(candidate["rule_f1"]),
        float(candidate["quarter_stability"]),
        float(candidate["eligible_quarters"]),
        float(candidate["positive_support"]),
        float(candidate["sample_support"]),
        -float(window_hours(str(candidate["window"]))),
        -float(candidate["rank"]),
    )


def deduplicate(
    candidates: list[dict[str, Any]],
    presence: dict[str, np.ndarray],
    similarities: dict[tuple[str, str], float],
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    retained: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=priority_key, reverse=True):
        candidate_id = str(candidate["candidate_id"])
        duplicate_matches = [
            (
                similarities[(candidate_id, str(keeper["candidate_id"]))],
                keeper,
            )
            for keeper in retained
            if similarities[(candidate_id, str(keeper["candidate_id"]))]
            >= threshold
        ]
        if not duplicate_matches:
            candidate["status"] = "retained"
            candidate["duplicate_of"] = ""
            candidate["duplicate_jaccard"] = ""
            candidate["dedup_reason"] = "保留：未发现高度相似的高优先级组合"
            retained.append(candidate)
            continue

        similarity, keeper = max(
            duplicate_matches,
            key=lambda item: (item[0], priority_key(item[1])),
        )
        keeper_id = str(keeper["candidate_id"])
        exact = np.array_equal(presence[candidate_id], presence[keeper_id])
        duplicate_kind = "命中列完全相同" if exact else "命中列高度相似"
        candidate["status"] = "removed"
        candidate["duplicate_of"] = keeper_id
        candidate["duplicate_jaccard"] = similarity
        candidate["dedup_reason"] = (
            f"剔除：与{keeper_id}{duplicate_kind}（Jaccard={similarity:.4f}），"
            "按规则F1、稳定季度数和支持度排序后保留后者"
        )
        removed.append(candidate)

    retained.sort(key=lambda item: int(item["rank"]))
    removed.sort(key=lambda item: int(item["rank"]))
    return retained, removed


def quarter_labels(sample_times: np.ndarray) -> np.ndarray:
    months = sample_times.astype("datetime64[M]").astype(np.int64)
    years = 1970 + months // 12
    quarters = (months % 12) // 3 + 1
    return np.asarray(
        [f"{year}-Q{quarter}" for year, quarter in zip(years, quarters)]
    )


def quarterly_statistics(
    candidates: list[dict[str, Any]],
    presence: dict[str, np.ndarray],
    labels: np.ndarray,
    sample_times: np.ndarray,
    minimum_quarter_support: int,
) -> list[dict[str, Any]]:
    quarter_values = quarter_labels(sample_times)
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        for quarter in sorted(np.unique(quarter_values)):
            quarter_mask = quarter_values == quarter
            pair_mask = presence[candidate_id] & quarter_mask
            quarter_rows = int(np.count_nonzero(quarter_mask))
            quarter_positives = int(labels[quarter_mask].sum())
            support = int(np.count_nonzero(pair_mask))
            positives = int(labels[pair_mask].sum())
            base_rate = quarter_positives / quarter_rows if quarter_rows else 0.0
            pair_rate = positives / support if support else 0.0
            lift = pair_rate / base_rate if base_rate else 0.0
            recall = positives / quarter_positives if quarter_positives else 0.0
            eligible = (
                support >= minimum_quarter_support
                and quarter_positives > 0
                and quarter_rows > 0
            )
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "status": candidate["status"],
                    "quarter": quarter,
                    "quarter_rows": quarter_rows,
                    "quarter_positives": quarter_positives,
                    "quarter_base_rate": base_rate,
                    "combination_support": support,
                    "combination_prevalence": (
                        support / quarter_rows if quarter_rows else 0.0
                    ),
                    "combination_positives": positives,
                    "combination_positive_rate": pair_rate,
                    "lift_vs_quarter_base": lift,
                    "recall_in_quarter": recall,
                    "eligible_quarter": eligible,
                    "positive_lift_quarter": eligible and pair_rate > base_rate,
                }
            )
    return rows


def combination_label(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['window']}内 {candidate['exception_a']} + "
        f"{candidate['exception_b']}"
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def output_candidate_row(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate["candidate_id"],
        "original_rank": candidate["rank"],
        "status": candidate["status"],
        "duplicate_of": candidate["duplicate_of"],
        "duplicate_jaccard": candidate["duplicate_jaccard"],
        "window": candidate["window"],
        "exception_a": candidate["exception_a"],
        "exception_b": candidate["exception_b"],
        "column_a": candidate["column_a"],
        "column_b": candidate["column_b"],
        "sample_support": candidate["sample_support"],
        "positive_support": candidate["positive_support"],
        "pair_positive_rate": candidate["pair_positive_rate"],
        "global_positive_rate": candidate["global_positive_rate"],
        "lift_vs_global": candidate["lift_vs_global"],
        "synergy_vs_best_single": candidate["synergy_vs_best_single"],
        "rule_recall": candidate["rule_recall"],
        "rule_f1": candidate["rule_f1"],
        "eligible_quarters": candidate["eligible_quarters"],
        "quarter_stability": candidate["quarter_stability"],
        "interpretation": (
            f"过去{candidate['window']}内，{candidate['exception_a']}与"
            f"{candidate['exception_b']}均至少出现1次"
        ),
        "dedup_reason": candidate["dedup_reason"],
    }


def markdown_report(
    candidates: list[dict[str, Any]],
    retained: list[dict[str, Any]],
    removed: list[dict[str, Any]],
    threshold: float,
    training_rows: int,
    training_positives: int,
) -> str:
    base_rate = training_positives / training_rows
    lines = [
        "# 异常类型组合审计报告",
        "",
        "## 审计范围",
        "",
        f"- 训练样本：{training_rows:,}",
        f"- 正样本：{training_positives:,}",
        f"- 基础故障率：{base_rate:.4%}",
        f"- 原候选组合：{len(candidates)} 个",
        f"- Jaccard 去重阈值：{threshold:.2f}",
        f"- 最终保留：{len(retained)} 个",
        f"- 剔除：{len(removed)} 个",
        "",
        "## 最终保留组合",
        "",
        "| ID | 组合规则 | 支持样本 | 故障样本 | 组合故障率 | 相对基础风险 | 规则召回率 | 规则F1 | 稳定季度 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in retained:
        lines.append(
            f"| {item['candidate_id']} | {combination_label(item)} | "
            f"{item['sample_support']:,} | {item['positive_support']:,} | "
            f"{item['pair_positive_rate']:.2%} | "
            f"{item['lift_vs_global']:.2f}x | {item['rule_recall']:.2%} | "
            f"{item['rule_f1']:.4f} | {item['eligible_quarters']} |"
        )
    lines.extend(
        [
            "",
            "## 去重结果",
            "",
        ]
    )
    if not removed:
        lines.append("未发现需要剔除的高度相似组合。")
    else:
        lines.extend(
            [
                "| 剔除ID | 指向保留ID | Jaccard | 原因 |",
                "| --- | --- | ---: | --- |",
            ]
        )
        for item in removed:
            lines.append(
                f"| {item['candidate_id']} | {item['duplicate_of']} | "
                f"{float(item['duplicate_jaccard']):.4f} | "
                f"{item['dedup_reason']} |"
            )
    lines.extend(
        [
            "",
            "## 特征含义",
            "",
            "后续每个保留组合生成两列：",
            "",
            "- `both_present`：窗口内两个异常是否都至少出现 1 次，表示组合规则是否触发。",
            "- `joint_log_count`：`log1p(min(count_a, count_b))`，表示两个异常共同出现的强度，并限制单侧大量日志对结果的主导。",
            "",
            "匿名异常名称不包含实际故障语义，因此当前解释限定为共现窗口、支持度、故障率、风险提升、召回率和跨季度稳定性。",
            "",
        ]
    )
    return "\n".join(lines)


def audit_combinations(
    train_path: Path,
    selected_path: Path,
    output_dir: Path,
    jaccard_threshold: float,
    minimum_quarter_support: int,
) -> dict[str, Any]:
    candidates = load_candidates(selected_path)
    sample_times, labels, values = load_training_arrays(
        train_path, candidates
    )
    presence = build_presence(candidates, values)
    pairwise_rows, similarities = pairwise_similarities(
        candidates, presence, jaccard_threshold
    )
    retained, removed = deduplicate(
        candidates, presence, similarities, jaccard_threshold
    )
    audited_candidates = sorted(
        [*retained, *removed], key=lambda item: int(item["rank"])
    )
    quarterly_rows = quarterly_statistics(
        audited_candidates,
        presence,
        labels,
        sample_times,
        minimum_quarter_support,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "audited_combinations.csv",
        [output_candidate_row(item) for item in audited_candidates],
    )
    write_csv(
        output_dir / "retained_combinations.csv",
        [output_candidate_row(item) for item in retained],
    )
    write_csv(output_dir / "pairwise_jaccard.csv", pairwise_rows)
    write_csv(output_dir / "quarterly_support.csv", quarterly_rows)

    manifest = {
        "train_path": str(train_path.resolve()),
        "selected_combinations_path": str(selected_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "uses_training_labels_only": True,
        "training_rows": int(labels.size),
        "training_positives": int(labels.sum()),
        "training_positive_rate": float(labels.mean()),
        "jaccard_threshold": jaccard_threshold,
        "minimum_quarter_support": minimum_quarter_support,
        "candidate_count": len(candidates),
        "retained_count": len(retained),
        "removed_count": len(removed),
        "retained_ids": [str(item["candidate_id"]) for item in retained],
        "removed": [
            {
                "candidate_id": str(item["candidate_id"]),
                "duplicate_of": str(item["duplicate_of"]),
                "jaccard": float(item["duplicate_jaccard"]),
                "reason": str(item["dedup_reason"]),
            }
            for item in removed
        ],
    }
    (output_dir / "audit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "combination_report.md").write_text(
        markdown_report(
            candidates,
            retained,
            removed,
            jaccard_threshold,
            int(labels.size),
            int(labels.sum()),
        ),
        encoding="utf-8",
    )
    print(
        f"组合审计完成：原始{len(candidates)}个，"
        f"保留{len(retained)}个，剔除{len(removed)}个"
    )
    for item in removed:
        print(
            f"  {item['candidate_id']} -> {item['duplicate_of']}，"
            f"Jaccard={float(item['duplicate_jaccard']):.4f}"
        )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="审计异常组合的重复性和季度稳定性"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path(
            "result/rolling_quarter_models/fold_01/"
            "model_ready/train_features.parquet"
        ),
    )
    parser.add_argument(
        "--selected-combinations",
        type=Path,
        default=Path(
            "result/exception_combination_pilot/fold_01/"
            "discovery/selected_combinations.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "result/exception_combination_pilot/fold_01/deduplication"
        ),
    )
    parser.add_argument("--jaccard-threshold", type=float, default=0.98)
    parser.add_argument("--minimum-quarter-support", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.jaccard_threshold <= 1.0:
        raise ValueError("jaccard-threshold 必须位于(0, 1]区间")
    if args.minimum_quarter_support < 1:
        raise ValueError("minimum-quarter-support 必须大于等于1")
    audit_combinations(
        train_path=args.train,
        selected_path=args.selected_combinations,
        output_dir=args.output_dir,
        jaccard_threshold=args.jaccard_threshold,
        minimum_quarter_support=args.minimum_quarter_support,
    )


if __name__ == "__main__":
    main()
