"""Refit one saved LightGBM baseline and diagnose loss by boosting iteration."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from lightgbm import LGBMClassifier

from train_decision_tree import (
    classification_metrics,
    load_dataset,
    probability_metrics,
)


def fold_name(fold: int) -> str:
    """Return the directory name used by rolling-quarter results."""
    if fold < 1:
        raise ValueError("fold must be at least 1")
    return f"fold_{fold:02d}"


def load_original_baseline(
    baseline_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the saved model bundle and metrics that define the baseline."""
    artifact_path = baseline_dir / "lightgbm.joblib"
    metrics_path = baseline_dir / "metrics.json"
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Missing baseline artifact: {artifact_path}")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing baseline metrics: {metrics_path}")

    artifact = joblib.load(artifact_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    required_artifact_keys = {"model", "feature_columns", "best_iteration"}
    missing = required_artifact_keys.difference(artifact)
    if missing:
        raise ValueError(
            "Baseline artifact is missing keys: " + ", ".join(sorted(missing))
        )
    if "parameters" not in metrics or "threshold_0_5" not in metrics:
        raise ValueError("Baseline metrics do not contain parameters/threshold_0_5")
    return artifact, metrics


def same_classification_metrics(
    actual: dict[str, Any], expected: dict[str, Any]
) -> bool:
    """Check whether a deterministic refit reproduces the saved baseline."""
    scalar_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "predicted_positives",
    )
    for name in scalar_names:
        if not np.isclose(
            float(actual[name]),
            float(expected[name]),
            rtol=0.0,
            atol=1e-12,
        ):
            return False
    return actual["confusion_matrix"] == expected["confusion_matrix"]


def write_loss_csv(
    output_path: Path,
    train_loss: list[float],
    outer_test_loss: list[float],
) -> None:
    """Save the exact metric value from every boosting iteration."""
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "iteration",
                "train_binary_logloss",
                "outer_test_binary_logloss",
            ]
        )
        for iteration, (train_value, test_value) in enumerate(
            zip(train_loss, outer_test_loss), start=1
        ):
            writer.writerow(
                [iteration, f"{train_value:.12g}", f"{test_value:.12g}"]
            )


def _tick_values(minimum: float, maximum: float, count: int) -> list[float]:
    if count < 2 or np.isclose(minimum, maximum):
        return [minimum]
    return [
        minimum + (maximum - minimum) * index / (count - 1)
        for index in range(count)
    ]


def write_loss_svg(
    output_path: Path,
    train_loss: list[float],
    outer_test_loss: list[float],
) -> None:
    """Draw an SVG loss curve without adding a plotting dependency."""
    width, height = 1000, 620
    left, right, top, bottom = 92, 44, 72, 92
    plot_width = width - left - right
    plot_height = height - top - bottom
    iterations = len(train_loss)
    all_values = np.asarray([*train_loss, *outer_test_loss], dtype=np.float64)
    value_min = float(all_values.min())
    value_max = float(all_values.max())
    padding = max((value_max - value_min) * 0.08, 1e-6)
    y_min = max(0.0, value_min - padding)
    y_max = value_max + padding

    def x_position(iteration: int) -> float:
        if iterations == 1:
            return left + plot_width / 2
        return left + (iteration - 1) * plot_width / (iterations - 1)

    def y_position(value: float) -> float:
        if np.isclose(y_min, y_max):
            return top + plot_height / 2
        return top + (y_max - value) * plot_height / (y_max - y_min)

    def points(values: list[float]) -> str:
        return " ".join(
            f"{x_position(index):.2f},{y_position(value):.2f}"
            for index, value in enumerate(values, start=1)
        )

    best_test_index = int(np.argmin(outer_test_loss))
    best_test_iteration = best_test_index + 1
    best_x = x_position(best_test_iteration)
    best_y = y_position(outer_test_loss[best_test_index])
    final_x = x_position(iterations)

    svg: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>',
        "text { font-family: Arial, sans-serif; fill: #202124; letter-spacing: 0; }",
        ".tick { font-size: 12px; fill: #5f6368; }",
        ".label { font-size: 14px; font-weight: 600; }",
        ".legend { font-size: 13px; }",
        "</style>",
        (
            f'<text x="{left}" y="34" font-size="22" font-weight="700">'
            "LightGBM loss by boosting iteration</text>"
        ),
        (
            f'<text x="{left}" y="56" font-size="13" fill="#5f6368">'
            "Outer test is diagnostic only; it was not used for fitting or selection."
            "</text>"
        ),
    ]

    for value in _tick_values(y_min, y_max, 6):
        y = y_position(value)
        svg.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" '
            'y2="{:.2f}" stroke="#e2e5e9" stroke-width="1"/>'.format(y)
        )
        svg.append(
            f'<text class="tick" x="{left-12}" y="{y+4:.2f}" '
            f'text-anchor="end">{escape(f"{value:.4f}")}</text>'
        )

    x_tick_count = min(7, iterations)
    x_ticks = sorted(
        {
            int(round(value))
            for value in _tick_values(1.0, float(iterations), x_tick_count)
        }
    )
    for iteration in x_ticks:
        x = x_position(iteration)
        svg.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
            f'y2="{top+plot_height}" stroke="#f0f1f3" stroke-width="1"/>'
        )
        svg.append(
            f'<text class="tick" x="{x:.2f}" y="{top+plot_height+25}" '
            f'text-anchor="middle">{iteration}</text>'
        )

    svg.extend(
        [
            (
                f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" '
                f'y2="{top+plot_height}" stroke="#5f6368" stroke-width="1.5"/>'
            ),
            (
                f'<line x1="{left}" y1="{top}" x2="{left}" '
                f'y2="{top+plot_height}" stroke="#5f6368" stroke-width="1.5"/>'
            ),
            (
                f'<text class="label" x="{left+plot_width/2:.2f}" y="{height-28}" '
                'text-anchor="middle">Boosting iteration (epoch equivalent)</text>'
            ),
            (
                f'<text class="label" x="25" y="{top+plot_height/2:.2f}" '
                f'text-anchor="middle" transform="rotate(-90 25 '
                f'{top+plot_height/2:.2f})">Binary logloss (unweighted evaluation)</text>'
            ),
            (
                f'<polyline points="{points(train_loss)}" fill="none" '
                'stroke="#146356" stroke-width="2.5" stroke-linejoin="round"/>'
            ),
            (
                f'<polyline points="{points(outer_test_loss)}" fill="none" '
                'stroke="#c2413b" stroke-width="2.5" stroke-linejoin="round"/>'
            ),
            (
                f'<line x1="{final_x:.2f}" y1="{top}" x2="{final_x:.2f}" '
                f'y2="{top+plot_height}" stroke="#6b7280" stroke-width="1.5" '
                'stroke-dasharray="5 5"/>'
            ),
            (
                f'<circle cx="{best_x:.2f}" cy="{best_y:.2f}" r="5" '
                'fill="#ffffff" stroke="#c2413b" stroke-width="2.5"/>'
            ),
            (
                f'<text class="tick" x="{max(left+5, best_x-8):.2f}" '
                f'y="{max(top+16, best_y-12):.2f}" text-anchor="end">'
                f"Outer-test minimum: {best_test_iteration} (diagnostic only)</text>"
            ),
            (
                f'<line x1="{width-315}" y1="34" x2="{width-279}" y2="34" '
                'stroke="#146356" stroke-width="3"/>'
            ),
            (
                f'<text class="legend" x="{width-270}" y="39">Train loss</text>'
            ),
            (
                f'<line x1="{width-170}" y1="34" x2="{width-134}" y2="34" '
                'stroke="#c2413b" stroke-width="3"/>'
            ),
            (
                f'<text class="legend" x="{width-125}" y="39">Outer test loss</text>'
            ),
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(svg), encoding="utf-8")


def refit_and_diagnose(
    fold: int,
    rolling_result_dir: Path,
    output_root: Path,
    jobs: int,
) -> dict[str, Any]:
    """Refit the selected fold and persist loss/metric diagnostics."""
    name = fold_name(fold)
    fold_dir = rolling_result_dir / name
    baseline_dir = fold_dir / "lightgbm"
    model_ready_dir = fold_dir / "model_ready"
    train_path = model_ready_dir / "train_features.parquet"
    outer_test_path = model_ready_dir / "validation_features.parquet"
    artifact, original_metrics = load_original_baseline(baseline_dir)

    feature_columns = [str(value) for value in artifact["feature_columns"]]
    original_feature_count = int(original_metrics["features"]["used_count"])
    if len(feature_columns) != original_feature_count:
        raise ValueError(
            "Artifact feature count does not match baseline metrics: "
            f"{len(feature_columns)} != {original_feature_count}"
        )

    connection = duckdb.connect()
    try:
        train_matrix, train_labels, train_identifiers = load_dataset(
            connection, train_path, feature_columns
        )
        outer_test_matrix, outer_test_labels, outer_test_identifiers = (
            load_dataset(connection, outer_test_path, feature_columns)
        )
    finally:
        connection.close()

    parameters = dict(original_metrics["parameters"])
    parameters["n_jobs"] = jobs
    expected_iterations = int(artifact["best_iteration"])
    if int(parameters["n_estimators"]) != expected_iterations:
        raise ValueError(
            "Baseline n_estimators does not match artifact best_iteration: "
            f"{parameters['n_estimators']} != {expected_iterations}"
        )

    model = LGBMClassifier(**parameters)
    # Register the training rows as a separate evaluation dataset. The views
    # share memory but avoid reusing LightGBM's class-weighted training Dataset,
    # so both displayed curves use the same unweighted logloss definition.
    train_evaluation_matrix = train_matrix.view()
    train_evaluation_labels = train_labels.view()
    model.fit(
        train_matrix,
        train_labels,
        eval_X=(train_evaluation_matrix, outer_test_matrix),
        eval_y=(train_evaluation_labels, outer_test_labels),
        eval_names=["train", "outer_test"],
        eval_metric="binary_logloss",
        callbacks=[lgb.log_evaluation(period=0)],
    )

    evaluations = model.evals_result_
    train_loss = [float(value) for value in evaluations["train"]["binary_logloss"]]
    outer_test_loss = [
        float(value)
        for value in evaluations["outer_test"]["binary_logloss"]
    ]
    if len(train_loss) != expected_iterations or len(outer_test_loss) != expected_iterations:
        raise RuntimeError(
            "Unexpected number of loss values: "
            f"train={len(train_loss)}, outer_test={len(outer_test_loss)}, "
            f"expected={expected_iterations}"
        )

    train_probabilities = model.predict_proba(train_matrix)[:, 1]
    outer_test_probabilities = model.predict_proba(outer_test_matrix)[:, 1]
    train_threshold_metrics = classification_metrics(
        train_labels, train_probabilities, 0.5
    )
    outer_test_threshold_metrics = classification_metrics(
        outer_test_labels, outer_test_probabilities, 0.5
    )
    reproduced = same_classification_metrics(
        outer_test_threshold_metrics,
        original_metrics["threshold_0_5"],
    )

    best_test_index = int(np.argmin(outer_test_loss))
    best_test_iteration = best_test_index + 1
    test_increase_from_minimum = float(
        outer_test_loss[-1] - outer_test_loss[best_test_index]
    )
    output_dir = output_root / name
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_csv_path = output_dir / "loss_by_iteration.csv"
    loss_svg_path = output_dir / "loss_curve.svg"
    metrics_path = output_dir / "metrics.json"
    model_path = output_dir / "lightgbm_refit.joblib"

    write_loss_csv(loss_csv_path, train_loss, outer_test_loss)
    write_loss_svg(loss_svg_path, train_loss, outer_test_loss)

    metrics: dict[str, Any] = {
        "model": "LGBMClassifier",
        "fold": fold,
        "purpose": "training-fit and generalization diagnostic",
        "diagnostic_only": True,
        "classification_threshold": 0.5,
        "uses_outer_test_for_training": False,
        "uses_outer_test_for_early_stopping": False,
        "uses_outer_test_for_threshold_selection": False,
        "loss_curve_outer_test_is_diagnostic_only": True,
        "loss_definition": (
            "Unweighted LightGBM binary_logloss recorded on both evaluation "
            "datasets at each boosting iteration; model fitting itself still "
            "uses class_weight='balanced'"
        ),
        "training_objective_class_weight": "balanced",
        "loss_curve_evaluation_class_weight": None,
        "versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "sources": {
            "baseline_model": str((baseline_dir / "lightgbm.joblib").resolve()),
            "baseline_metrics": str((baseline_dir / "metrics.json").resolve()),
            "train_features": str(train_path.resolve()),
            "outer_test_features": str(outer_test_path.resolve()),
        },
        "parameters": parameters,
        "features": {
            "used_count": len(feature_columns),
            "feature_columns": feature_columns,
            "reuses_original_baseline_feature_columns": True,
        },
        "train": {
            "rows": int(train_labels.size),
            "positives": int(train_labels.sum()),
            "negatives": int(train_labels.size - train_labels.sum()),
            "start_time": str(train_identifiers["sample_time"][0]),
            "end_time": str(train_identifiers["sample_time"][-1]),
            "probability_metrics": probability_metrics(
                train_labels, train_probabilities
            ),
            "threshold_0_5": train_threshold_metrics,
        },
        "outer_test": {
            "rows": int(outer_test_labels.size),
            "positives": int(outer_test_labels.sum()),
            "negatives": int(outer_test_labels.size - outer_test_labels.sum()),
            "start_time": str(outer_test_identifiers["sample_time"][0]),
            "end_time": str(outer_test_identifiers["sample_time"][-1]),
            "probability_metrics": probability_metrics(
                outer_test_labels, outer_test_probabilities
            ),
            "threshold_0_5": outer_test_threshold_metrics,
        },
        "loss_curve": {
            "x_axis": "boosting_iteration",
            "epoch_note": (
                "LightGBM has boosting iterations rather than neural-network "
                "epochs; one iteration adds one boosting tree here"
            ),
            "iterations": len(train_loss),
            "train": {
                "first": train_loss[0],
                "last": train_loss[-1],
                "minimum": min(train_loss),
                "minimum_iteration": int(np.argmin(train_loss)) + 1,
            },
            "outer_test": {
                "first": outer_test_loss[0],
                "last": outer_test_loss[-1],
                "minimum": outer_test_loss[best_test_index],
                "minimum_iteration": best_test_iteration,
                "last_minus_minimum": test_increase_from_minimum,
                "minimum_is_diagnostic_only": True,
            },
        },
        "baseline_reproduction": {
            "matches_saved_threshold_0_5_metrics": reproduced,
            "saved_outer_test_threshold_0_5": original_metrics["threshold_0_5"],
        },
        "outputs": {
            "loss_csv": str(loss_csv_path.resolve()),
            "loss_svg": str(loss_svg_path.resolve()),
            "refit_model": str(model_path.resolve()),
        },
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "default_threshold": 0.5,
            "diagnostic_only": True,
            "source_baseline": str(baseline_dir.resolve()),
        },
        model_path,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Refit a saved rolling-fold LightGBM baseline and draw its "
            "train/outer-test loss curve"
        )
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument(
        "--rolling-result-dir",
        type=Path,
        default=Path("result/rolling_quarter_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/lightgbm_train_fit_diagnostic"),
    )
    parser.add_argument("--jobs", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = refit_and_diagnose(
        fold=args.fold,
        rolling_result_dir=args.rolling_result_dir,
        output_root=args.output_dir,
        jobs=args.jobs,
    )

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "diagnostic_only": True,
        "folds_completed": [args.fold],
        "rolling_result_dir": str(args.rolling_result_dir.resolve()),
        "result_dir": str(args.output_dir.resolve()),
        "uses_existing_processed_features": True,
        "classification_threshold": 0.5,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    train_metrics = metrics["train"]["threshold_0_5"]
    test_metrics = metrics["outer_test"]["threshold_0_5"]
    loss = metrics["loss_curve"]
    print(
        "Train @ 0.5: "
        f"Precision={train_metrics['precision']:.6f}, "
        f"Recall={train_metrics['recall']:.6f}, "
        f"F1={train_metrics['f1']:.6f}"
    )
    print(
        "Outer test @ 0.5: "
        f"Precision={test_metrics['precision']:.6f}, "
        f"Recall={test_metrics['recall']:.6f}, "
        f"F1={test_metrics['f1']:.6f}"
    )
    print(
        "Train loss: "
        f"{loss['train']['first']:.6f} -> {loss['train']['last']:.6f}"
    )
    print(
        "Outer-test loss: "
        f"{loss['outer_test']['first']:.6f} -> "
        f"{loss['outer_test']['last']:.6f}; "
        f"minimum={loss['outer_test']['minimum']:.6f} at iteration "
        f"{loss['outer_test']['minimum_iteration']} (diagnostic only)"
    )
    print(
        "Reproduces saved baseline @ 0.5: "
        f"{metrics['baseline_reproduction']['matches_saved_threshold_0_5_metrics']}"
    )
    print(f"Results: {(args.output_dir / fold_name(args.fold)).resolve()}")


if __name__ == "__main__":
    main()
