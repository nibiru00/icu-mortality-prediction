from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


METHODS = ("none", "platt", "beta", "isotonic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reuse an existing multimethod calibration run and reselect the final method "
            "by Event2 improvement plus AUPRC guard, without refitting calibrators."
        )
    )
    parser.add_argument("--source-dir", type=Path, default=Path("artifacts/final_multicalibration_n500"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/final_multicalibration_event2_selection_n500"),
    )
    parser.add_argument("--auprc-drop-tolerance", type=float, default=0.001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for model_dir in sorted(path for path in args.source_dir.iterdir() if path.is_dir()):
        output_model_dir = args.output_dir / model_dir.name
        if output_model_dir.exists():
            shutil.rmtree(output_model_dir)
        shutil.copytree(model_dir, output_model_dir)

        candidate_metrics = pd.read_csv(output_model_dir / "candidate_metrics.csv")
        bootstrap_summary = pd.read_csv(output_model_dir / "bootstrap_summary.csv")
        selection_table, selected_method = select_by_event2(
            candidate_metrics=candidate_metrics,
            bootstrap_summary=bootstrap_summary,
            auprc_drop_tolerance=args.auprc_drop_tolerance,
        )
        selection_table.to_csv(output_model_dir / "selection_table_event2.csv", index=False)

        candidate_metrics["selected_method_event2"] = selected_method
        candidate_metrics["is_selected_event2"] = candidate_metrics["calibration_method"] == selected_method
        candidate_metrics.to_csv(output_model_dir / "candidate_metrics_event2_selection.csv", index=False)

        update_selected_prediction_tables(output_model_dir, selected_method)
        copy_selected_calibrator(output_model_dir, selected_method)
        selected_json = update_selected_json(output_model_dir, selected_method, args.auprc_drop_tolerance)

        selected_test = candidate_metrics[
            (candidate_metrics["stage"] == "test") & (candidate_metrics["calibration_method"] == selected_method)
        ].iloc[0]
        summaries.append(
            {
                **selected_json,
                "test_auroc": float(selected_test["auroc"]),
                "test_auprc": float(selected_test["auprc"]),
                "test_brier": float(selected_test["brier"]),
                "test_log_loss": float(selected_test["log_loss"]),
                "test_ece": float(selected_test["ece"]),
                "test_event1": float(selected_test["event1"]),
                "test_event2": float(selected_test["event2"]),
            }
        )

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(args.output_dir / "summary.csv", index=False)
    write_summary(args.output_dir, summary_df)
    print(summary_df[["model_id", "selected_method", "test_auprc", "test_brier", "test_ece", "test_event2"]].to_string(index=False))
    print(f"Saved Event2-based reselection to {args.output_dir}")


def select_by_event2(
    candidate_metrics: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    auprc_drop_tolerance: float,
) -> tuple[pd.DataFrame, str]:
    dev = candidate_metrics[candidate_metrics["stage"] == "development"].set_index("calibration_method")
    none_auprc = float(dev.loc["none", "auprc"])
    rows = []
    eligible = []
    for method in METHODS:
        if method == "none":
            continue
        event2_row = bootstrap_summary[
            (bootstrap_summary["calibration_method"] == method)
            & (bootstrap_summary["metric_delta"] == "delta_event2_none_minus_method")
        ].iloc[0]
        delta_auprc = float(dev.loc[method, "auprc"] - none_auprc)
        passes_event2 = float(event2_row["ci_low"]) > 0.0
        passes_auprc = delta_auprc >= -auprc_drop_tolerance
        is_eligible = passes_event2 and passes_auprc
        row = {
            "calibration_method": method,
            "delta_event2_mean": float(event2_row["mean"]),
            "delta_event2_ci_low": float(event2_row["ci_low"]),
            "delta_event2_ci_high": float(event2_row["ci_high"]),
            "delta_auprc": delta_auprc,
            "passes_event2_ci": passes_event2,
            "passes_auprc_guard": passes_auprc,
            "eligible": is_eligible,
        }
        rows.append(row)
        if is_eligible:
            eligible.append(row)
    if not eligible:
        return pd.DataFrame(rows), "none"
    selected = max(eligible, key=lambda row: row["delta_event2_mean"])["calibration_method"]
    return pd.DataFrame(rows), str(selected)


def update_selected_prediction_tables(model_dir: Path, selected_method: str) -> None:
    for stage, source_name, target_name in [
        ("development", "development_predictions_all_methods.csv", "development_predictions_event2_selected.csv"),
        ("test", "test_predictions_all_methods.csv", "test_predictions_event2_selected.csv"),
    ]:
        df = pd.read_csv(model_dir / source_name)
        df["selected_probability_event2"] = df[f"probability_{selected_method}"]
        df["selected_method_event2"] = selected_method
        df.to_csv(model_dir / target_name, index=False)


def copy_selected_calibrator(model_dir: Path, selected_method: str) -> None:
    shutil.copy2(model_dir / f"calibrator_{selected_method}.joblib", model_dir / "selected_calibrator_event2.joblib")


def update_selected_json(model_dir: Path, selected_method: str, auprc_drop_tolerance: float) -> dict[str, Any]:
    source = json.loads((model_dir / "selected_calibration.json").read_text(encoding="utf-8"))
    selected = {
        **source,
        "selected_method": selected_method,
        "selection_rule": (
            "Select a calibration method if 95% grouped bootstrap CI for Event2(none)-Event2(method) "
            "is fully > 0 and AUPRC(method)-AUPRC(none) >= -0.001. "
            "If several methods pass, choose the one with the largest mean Event2 improvement. "
            "If no method passes, choose none."
        ),
        "selection_primary_metric": "event2",
        "auprc_drop_tolerance": auprc_drop_tolerance,
        "note": (
            "This is a post-selection step over already computed cross-fitted calibration predictions "
            "and bootstrap summaries. No model or calibrator was refit."
        ),
    }
    (model_dir / "selected_calibration_event2.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return selected


def write_summary(output_dir: Path, summary_df: pd.DataFrame) -> None:
    cols = [
        "model_id",
        "selected_method",
        "test_auroc",
        "test_auprc",
        "test_brier",
        "test_log_loss",
        "test_ece",
        "test_event1",
        "test_event2",
    ]
    lines = [
        "# Event2-based calibration selection",
        "",
        "Primary criterion: grouped bootstrap improvement in Event2.",
        "",
        "Guardrail: `AUPRC(method) - AUPRC(none) >= -0.001`.",
        "",
        "No calibrator was retrained; this folder reuses the existing cross-fitted predictions and bootstrap summaries from the multimethod calibration run.",
        "",
        summary_df[cols].to_markdown(index=False),
        "",
    ]
    (output_dir / "calibration_summary_event2.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
