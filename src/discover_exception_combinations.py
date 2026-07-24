"""从训练集发现稳定且可解释的异常类型共现组合。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np


@dataclass(frozen=True)
class Combination:
    window: str
    exception_a: str
    exception_b: str
    column_a: str
    column_b: str
    sample_support: int
    positive_support: int
    pair_positive_rate: float
    smoothed_pair_positive_rate: float
    global_positive_rate: float
    lift_vs_global: float
    exception_a_positive_rate: float
    exception_b_positive_rate: float
    synergy_vs_best_single: float
    rule_precision: float
    rule_recall: float
    rule_f1: float
    eligible_quarters: int
    positive_lift_quarters: int
    quarter_stability: float
    interpretation: str


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def load_type_mapping(metadata_path: Path) -> dict[str, str]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到异常类型元数据：{metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features = metadata.get("specific_exception_features")
    if not isinstance(features, list) or not features:
        raise ValueError("异常类型元数据中没有 specific_exception_features")
    mapping: dict[str, str] = {}
    for feature in features:
        prefix = str(feature["feature_prefix"])
        mapping[prefix] = str(feature["exception_name"])
    return mapping


def quarter_codes(sample_times: np.ndarray) -> np.ndarray:
    months = sample_times.astype("datetime64[M]").astype(np.int64)
    return months // 3


def smoothed_rate(
    positives: int | float,
    support: int | float,
    prior_rate: float,
    prior_strength: float,
) -> float:
    return float(
        (positives + prior_strength * prior_rate)
        / (support + prior_strength)
    )


def rule_f1(precision: float, recall: float) -> float:
    denominator = precision + recall
    return 2.0 * precision * recall / denominator if denominator else 0.0


def load_window_matrix(
    connection: duckdb.DuckDBPyConnection,
    train_path: Path,
    mapping: dict[str, str],
    window: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    prefixes = sorted(mapping)
    columns = [f"{prefix}_count_{window}" for prefix in prefixes]
    selected = [
        "sample_time",
        "nc_down_label",
        *(sql_identifier(column) for column in columns),
    ]
    result = connection.execute(
        f"""
        SELECT {', '.join(selected)}
        FROM read_parquet({sql_string(train_path.resolve())})
        ORDER BY sample_time, nc_ip
        """
    ).fetchnumpy()
    labels = result["nc_down_label"].astype(np.int8, copy=False)
    times = result["sample_time"].astype("datetime64[us]", copy=False)
    presence = np.column_stack(
        [np.asarray(result[column]) > 0 for column in columns]
    )
    return presence, labels, times, prefixes


def quarter_stability(
    pair_presence: np.ndarray,
    labels: np.ndarray,
    quarters: np.ndarray,
    minimum_quarter_support: int,
) -> tuple[int, int, float]:
    eligible = 0
    positive_lift = 0
    for quarter in np.unique(quarters):
        quarter_mask = quarters == quarter
        quarter_rows = int(quarter_mask.sum())
        quarter_positives = int(labels[quarter_mask].sum())
        pair_mask = pair_presence & quarter_mask
        support = int(pair_mask.sum())
        if (
            support < minimum_quarter_support
            or quarter_positives == 0
            or quarter_rows == 0
        ):
            continue
        eligible += 1
        pair_positives = int(labels[pair_mask].sum())
        if pair_positives / support > quarter_positives / quarter_rows:
            positive_lift += 1
    stability = positive_lift / eligible if eligible else 0.0
    return eligible, positive_lift, stability


def discover_window_combinations(
    presence: np.ndarray,
    labels: np.ndarray,
    sample_times: np.ndarray,
    prefixes: list[str],
    mapping: dict[str, str],
    window: str,
    minimum_support: int,
    minimum_positive_support: int,
    minimum_lift: float,
    minimum_synergy: float,
    minimum_stability: float,
    minimum_stable_quarters: int,
    minimum_quarter_support: int,
    prior_strength: float,
) -> list[Combination]:
    rows, type_count = presence.shape
    total_positives = int(labels.sum())
    global_rate = total_positives / rows
    numeric_presence = presence.astype(np.float32, copy=False)
    support_matrix = numeric_presence.T @ numeric_presence
    positive_presence = numeric_presence[labels == 1]
    positive_support_matrix = positive_presence.T @ positive_presence
    quarters = quarter_codes(sample_times)
    combinations: list[Combination] = []

    individual_support = np.diag(support_matrix)
    individual_positives = np.diag(positive_support_matrix)
    individual_rates = [
        smoothed_rate(
            individual_positives[index],
            individual_support[index],
            global_rate,
            prior_strength,
        )
        for index in range(type_count)
    ]

    for left in range(type_count):
        for right in range(left + 1, type_count):
            support = int(round(float(support_matrix[left, right])))
            positives = int(
                round(float(positive_support_matrix[left, right]))
            )
            if (
                support < minimum_support
                or positives < minimum_positive_support
            ):
                continue
            pair_rate = positives / support
            pair_smoothed = smoothed_rate(
                positives,
                support,
                global_rate,
                prior_strength,
            )
            lift = pair_smoothed / global_rate
            best_single_rate = max(
                individual_rates[left], individual_rates[right]
            )
            synergy = pair_smoothed / best_single_rate
            if lift < minimum_lift or synergy < minimum_synergy:
                continue

            pair_presence = presence[:, left] & presence[:, right]
            eligible, positive_lift, stability = quarter_stability(
                pair_presence,
                labels,
                quarters,
                minimum_quarter_support,
            )
            if (
                eligible < minimum_stable_quarters
                or stability < minimum_stability
            ):
                continue

            precision = pair_rate
            recall = positives / total_positives
            prefix_a = prefixes[left]
            prefix_b = prefixes[right]
            name_a = mapping[prefix_a]
            name_b = mapping[prefix_b]
            combinations.append(
                Combination(
                    window=window,
                    exception_a=name_a,
                    exception_b=name_b,
                    column_a=f"{prefix_a}_count_{window}",
                    column_b=f"{prefix_b}_count_{window}",
                    sample_support=support,
                    positive_support=positives,
                    pair_positive_rate=pair_rate,
                    smoothed_pair_positive_rate=pair_smoothed,
                    global_positive_rate=global_rate,
                    lift_vs_global=lift,
                    exception_a_positive_rate=individual_rates[left],
                    exception_b_positive_rate=individual_rates[right],
                    synergy_vs_best_single=synergy,
                    rule_precision=precision,
                    rule_recall=recall,
                    rule_f1=rule_f1(precision, recall),
                    eligible_quarters=eligible,
                    positive_lift_quarters=positive_lift,
                    quarter_stability=stability,
                    interpretation=(
                        f"过去{window}内，{name_a}与{name_b}均至少出现1次"
                    ),
                )
            )
    return combinations


def ranking_key(combination: Combination) -> tuple[float, ...]:
    return (
        combination.quarter_stability,
        combination.rule_f1,
        math.log1p(combination.lift_vs_global),
        combination.synergy_vs_best_single,
        combination.positive_support,
    )


def select_combinations(
    candidates: list[Combination],
    maximum_combinations: int,
    maximum_per_exception: int,
) -> list[Combination]:
    selected: list[Combination] = []
    exception_counts: dict[str, int] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for candidate in sorted(candidates, key=ranking_key, reverse=True):
        pair = tuple(sorted((candidate.exception_a, candidate.exception_b)))
        if pair in seen_pairs:
            continue
        if (
            exception_counts.get(candidate.exception_a, 0)
            >= maximum_per_exception
            or exception_counts.get(candidate.exception_b, 0)
            >= maximum_per_exception
        ):
            continue
        selected.append(candidate)
        seen_pairs.add(pair)
        exception_counts[candidate.exception_a] = (
            exception_counts.get(candidate.exception_a, 0) + 1
        )
        exception_counts[candidate.exception_b] = (
            exception_counts.get(candidate.exception_b, 0) + 1
        )
        if len(selected) == maximum_combinations:
            break
    return selected


def combination_row(
    rank: int,
    combination: Combination,
    selected: bool,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "selected": selected,
        **asdict(combination),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def discover_combinations(
    train_path: Path,
    type_metadata_path: Path,
    output_dir: Path,
    windows: tuple[str, ...],
    minimum_support: int,
    minimum_positive_support: int,
    minimum_lift: float,
    minimum_synergy: float,
    minimum_stability: float,
    minimum_stable_quarters: int,
    minimum_quarter_support: int,
    maximum_combinations: int,
    maximum_per_exception: int,
    prior_strength: float,
) -> list[Combination]:
    if not train_path.is_file():
        raise FileNotFoundError(f"找不到组合发现训练集：{train_path}")
    mapping = load_type_mapping(type_metadata_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    all_candidates: list[Combination] = []
    try:
        for window in windows:
            presence, labels, times, prefixes = load_window_matrix(
                connection,
                train_path,
                mapping,
                window,
            )
            window_candidates = discover_window_combinations(
                presence,
                labels,
                times,
                prefixes,
                mapping,
                window,
                minimum_support,
                minimum_positive_support,
                minimum_lift,
                minimum_synergy,
                minimum_stability,
                minimum_stable_quarters,
                minimum_quarter_support,
                prior_strength,
            )
            all_candidates.extend(window_candidates)
            print(
                f"{window}窗口：{presence.shape[1]}种异常，"
                f"筛选后{len(window_candidates)}个候选组合"
            )
    finally:
        connection.close()

    ranked_candidates = sorted(
        all_candidates, key=ranking_key, reverse=True
    )
    selected = select_combinations(
        ranked_candidates,
        maximum_combinations,
        maximum_per_exception,
    )
    selected_keys = {
        (item.window, item.exception_a, item.exception_b)
        for item in selected
    }
    candidate_rows = [
        combination_row(
            rank,
            combination,
            (
                combination.window,
                combination.exception_a,
                combination.exception_b,
            )
            in selected_keys,
        )
        for rank, combination in enumerate(ranked_candidates, start=1)
    ]
    selected_rows = [
        combination_row(rank, combination, True)
        for rank, combination in enumerate(selected, start=1)
    ]
    write_rows(output_dir / "all_candidate_combinations.csv", candidate_rows)
    write_rows(output_dir / "selected_combinations.csv", selected_rows)
    manifest = {
        "train_path": str(train_path.resolve()),
        "type_metadata_path": str(type_metadata_path.resolve()),
        "windows": list(windows),
        "exception_type_count": len(mapping),
        "candidate_count": len(ranked_candidates),
        "selected_count": len(selected),
        "selection_parameters": {
            "minimum_support": minimum_support,
            "minimum_positive_support": minimum_positive_support,
            "minimum_lift": minimum_lift,
            "minimum_synergy": minimum_synergy,
            "minimum_stability": minimum_stability,
            "minimum_stable_quarters": minimum_stable_quarters,
            "minimum_quarter_support": minimum_quarter_support,
            "maximum_combinations": maximum_combinations,
            "maximum_per_exception": maximum_per_exception,
            "prior_strength": prior_strength,
        },
        "uses_training_labels_only": True,
        "selected_combinations": [asdict(item) for item in selected],
    }
    (output_dir / "combination_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"组合发现完成：候选{len(ranked_candidates)}个，"
        f"最终选择{len(selected)}个"
    )
    return selected


def parse_windows(value: str) -> tuple[str, ...]:
    supported = {"1h", "6h", "12h", "24h", "48h"}
    windows = tuple(dict.fromkeys(item.strip() for item in value.split(",")))
    if not windows or any(window not in supported for window in windows):
        raise argparse.ArgumentTypeError(
            "windows 必须是1h、6h、12h、24h、48h的逗号分隔组合"
        )
    return windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从训练集发现可解释的异常类型共现组合"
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
        "--type-metadata",
        type=Path,
        default=Path(
            "data/processed/window_features_48h_quarterly/"
            "quarter_2017_Q4.metadata.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/exception_combination_pilot/fold_01/discovery"),
    )
    parser.add_argument(
        "--windows", type=parse_windows, default=parse_windows("1h,6h,24h")
    )
    parser.add_argument("--minimum-support", type=int, default=100)
    parser.add_argument("--minimum-positive-support", type=int, default=5)
    parser.add_argument("--minimum-lift", type=float, default=1.25)
    parser.add_argument("--minimum-synergy", type=float, default=1.02)
    parser.add_argument("--minimum-stability", type=float, default=0.6)
    parser.add_argument("--minimum-stable-quarters", type=int, default=2)
    parser.add_argument("--minimum-quarter-support", type=int, default=20)
    parser.add_argument("--maximum-combinations", type=int, default=12)
    parser.add_argument("--maximum-per-exception", type=int, default=4)
    parser.add_argument("--prior-strength", type=float, default=100.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive_integer_values = {
        "minimum-support": args.minimum_support,
        "minimum-positive-support": args.minimum_positive_support,
        "minimum-stable-quarters": args.minimum_stable_quarters,
        "minimum-quarter-support": args.minimum_quarter_support,
        "maximum-combinations": args.maximum_combinations,
        "maximum-per-exception": args.maximum_per_exception,
    }
    for name, value in positive_integer_values.items():
        if value < 1:
            raise ValueError(f"{name} 必须大于等于1")
    if args.minimum_lift <= 0 or args.minimum_synergy <= 0:
        raise ValueError("minimum-lift和minimum-synergy必须大于0")
    if not 0.0 <= args.minimum_stability <= 1.0:
        raise ValueError("minimum-stability必须位于0和1之间")
    if args.prior_strength <= 0:
        raise ValueError("prior-strength必须大于0")
    discover_combinations(
        train_path=args.train,
        type_metadata_path=args.type_metadata,
        output_dir=args.output_dir,
        windows=args.windows,
        minimum_support=args.minimum_support,
        minimum_positive_support=args.minimum_positive_support,
        minimum_lift=args.minimum_lift,
        minimum_synergy=args.minimum_synergy,
        minimum_stability=args.minimum_stability,
        minimum_stable_quarters=args.minimum_stable_quarters,
        minimum_quarter_support=args.minimum_quarter_support,
        maximum_combinations=args.maximum_combinations,
        maximum_per_exception=args.maximum_per_exception,
        prior_strength=args.prior_strength,
    )


if __name__ == "__main__":
    main()
