from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.evaluation.calibration import calibration_curve_table, expected_calibration_error  # noqa: E402
from icu_mortality.evaluation.metrics import (  # noqa: E402
    compute_binary_classification_metrics,
    find_best_threshold_min_se_ppv,
    physionet2012_event2_score,
)


EPS = 1e-6
METHODS = ("none", "platt", "beta", "isotonic")
SIMPLICITY = {"none": 0, "platt": 1, "beta": 2, "isotonic": 3}


@dataclass(slots=True)
class CalibrationRun:
    model_id: str
    oof_path: Path
    test_path: Path


@dataclass(slots=True)
class IdentityCalibrator:
    epsilon: float = EPS

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return clip_probabilities(probability, self.epsilon)


@dataclass(slots=True)
class PlattCalibrator:
    model: LogisticRegression
    input_transform: str = "logit"
    epsilon: float = EPS

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return clip_probabilities(
            self.model.predict_proba(prepare_platt_input(probability, self.input_transform, self.epsilon))[:, 1],
            self.epsilon,
        )


@dataclass(slots=True)
class BetaCalibrator:
    model: LogisticRegression
    epsilon: float = EPS

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return clip_probabilities(self.model.predict_proba(prepare_beta_input(probability, self.epsilon))[:, 1], self.epsilon)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Final group-aware calibration experiment for none, Platt, beta, and isotonic calibration."
    )
    parser.add_argument("--predictions-root", type=Path, default=Path("artifacts/final_calibration_inputs_all_models"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/final_multicalibration_n500"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--platt-input", choices=("logit", "probability"), default="logit")
    parser.add_argument("--auprc-drop-tolerance", type=float, default=0.001)
    parser.add_argument("--simpler-brier-delta", type=float, default=0.0005)
    parser.add_argument("--target-column", default="In-hospital_death")
    parser.add_argument("--record-id-column", default="RecordID")
    parser.add_argument("--oof-score-column", default="oof_probability")
    parser.add_argument("--test-score-column", default="probability")
    parser.add_argument("--epsilon", type=float, default=EPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(args.predictions_root, args.models)
    summaries = []
    for idx, run in enumerate(runs, start=1):
        print(f"[{idx}/{len(runs)}] Calibrating {run.model_id}")
        summaries.append(run_one(run, args))
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(args.output_dir / "summary.csv", index=False)
    write_summary_markdown(args.output_dir, summary_df)
    print(summary_df[["model_id", "selected_method", "test_auroc", "test_auprc", "test_brier", "test_event2", "test_ece"]].to_string(index=False))
    print(f"Saved calibration artifacts to {args.output_dir}")


def discover_runs(predictions_root: Path, selected_models: list[str] | None) -> list[CalibrationRun]:
    oof_dir = predictions_root / "oof"
    test_dir = predictions_root / "test_predictions"
    runs: list[CalibrationRun] = []
    for oof_path in sorted(oof_dir.glob("*_oof_predictions.csv")):
        model_id = oof_path.name.removesuffix("_oof_predictions.csv")
        if selected_models is not None and model_id not in selected_models:
            continue
        test_path = test_dir / f"{model_id}_test_predictions.csv"
        if test_path.exists():
            runs.append(CalibrationRun(model_id=model_id, oof_path=oof_path, test_path=test_path))
    if not runs:
        raise FileNotFoundError(f"No OOF/test prediction pairs found in {predictions_root}")
    return runs


def run_one(run: CalibrationRun, args: argparse.Namespace) -> dict[str, Any]:
    model_dir = args.output_dir / run.model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    oof_df = ensure_metadata(pd.read_csv(run.oof_path), is_test=False)
    test_df = ensure_metadata(pd.read_csv(run.test_path), is_test=True)
    y_dev = oof_df[args.target_column].to_numpy(dtype=int)
    y_test = test_df[args.target_column].to_numpy(dtype=int)
    raw_dev = clip_probabilities(oof_df[args.oof_score_column].to_numpy(dtype=float), args.epsilon)
    raw_test = clip_probabilities(test_df[args.test_score_column].to_numpy(dtype=float), args.epsilon)
    dev_record_ids = oof_df[args.record_id_column].to_numpy(dtype=int)
    test_record_ids = test_df[args.record_id_column].to_numpy(dtype=int)

    dev_probabilities: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    final_calibrators: dict[str, Any] = {}
    threshold_by_method: dict[str, dict[str, float]] = {}

    for method in args.methods:
        if method == "none":
            dev_probabilities[method] = raw_dev
            test_probabilities[method] = raw_test
            final_calibrators[method] = IdentityCalibrator(epsilon=args.epsilon)
        else:
            dev_probabilities[method] = cross_fitted_calibrated_predictions(
                df=oof_df,
                scores=raw_dev,
                y=y_dev,
                method=method,
                n_splits=args.n_splits,
                random_state=args.random_state,
                platt_input=args.platt_input,
                epsilon=args.epsilon,
            )
            final_calibrators[method] = fit_calibrator(
                method=method,
                scores=raw_dev,
                y=y_dev,
                platt_input=args.platt_input,
                epsilon=args.epsilon,
            )
            test_probabilities[method] = apply_calibrator(final_calibrators[method], raw_test, args.epsilon)
        threshold_by_method[method] = find_best_threshold_min_se_ppv(y_dev, dev_probabilities[method])
        joblib.dump(final_calibrators[method], model_dir / f"calibrator_{method}.joblib")

    candidate_metrics = build_candidate_metrics(
        model_id=run.model_id,
        methods=args.methods,
        y_dev=y_dev,
        y_test=y_test,
        dev_record_ids=dev_record_ids,
        test_record_ids=test_record_ids,
        dev_probabilities=dev_probabilities,
        test_probabilities=test_probabilities,
        threshold_by_method=threshold_by_method,
    )
    bootstrap_samples, bootstrap_summary = paired_group_bootstrap_all_methods(
        df=oof_df,
        y=y_dev,
        record_ids=dev_record_ids,
        probabilities_by_method=dev_probabilities,
        methods=[method for method in args.methods if method != "none"],
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
        confidence_level=args.confidence_level,
    )
    selected_method, selection_rows = select_method(
        methods=args.methods,
        candidate_metrics=candidate_metrics,
        bootstrap_summary=bootstrap_summary,
        auprc_drop_tolerance=args.auprc_drop_tolerance,
        simpler_brier_delta=args.simpler_brier_delta,
    )
    joblib.dump(final_calibrators[selected_method], model_dir / "selected_calibrator.joblib")

    candidate_metrics["selected_method"] = selected_method
    candidate_metrics["is_selected"] = candidate_metrics["calibration_method"] == selected_method
    candidate_metrics.to_csv(model_dir / "candidate_metrics.csv", index=False)
    bootstrap_samples.to_csv(model_dir / "bootstrap_samples.csv", index=False)
    bootstrap_summary.to_csv(model_dir / "bootstrap_summary.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(model_dir / "selection_table.csv", index=False)

    save_prediction_tables(model_dir, oof_df, test_df, args.methods, dev_probabilities, test_probabilities, selected_method)
    save_calibration_curves(model_dir, run.model_id, "development", y_dev, dev_probabilities)
    save_calibration_curves(model_dir, run.model_id, "test", y_test, test_probabilities)

    selected_info = {
        "model_id": run.model_id,
        "selected_method": selected_method,
        "methods": list(args.methods),
        "selection_rule": (
            "Select a non-none method if 95% grouped bootstrap CI for Brier(none)-Brier(method) is fully > 0, "
            "AUPRC(method)-AUPRC(none) >= -0.001, then choose best mean Brier improvement with simpler-method "
            "preference if within 0.0005. If no method passes, select none."
        ),
        "confidence_level": args.confidence_level,
        "n_bootstrap": args.n_bootstrap,
        "n_splits": args.n_splits,
        "platt_input": args.platt_input,
        "auprc_drop_tolerance": args.auprc_drop_tolerance,
        "simpler_brier_delta": args.simpler_brier_delta,
        "threshold_selected_on_development": threshold_by_method[selected_method],
        "oof_path": str(run.oof_path),
        "test_path": str(run.test_path),
        "note": "Calibration method and threshold are selected only on development OOF predictions; test is used only for final evaluation.",
    }
    (model_dir / "selected_calibration.json").write_text(json.dumps(selected_info, ensure_ascii=False, indent=2), encoding="utf-8")

    selected_test = candidate_metrics[
        (candidate_metrics["stage"] == "test") & (candidate_metrics["calibration_method"] == selected_method)
    ].iloc[0].to_dict()
    return {
        **selected_info,
        **{
            f"test_{key}": value
            for key, value in selected_test.items()
            if isinstance(value, (int, float, str, bool, np.integer, np.floating, np.bool_))
        },
    }


def ensure_metadata(df: pd.DataFrame, is_test: bool) -> pd.DataFrame:
    df = df.copy()
    if "Source" not in df.columns:
        df["Source"] = "unknown"
    if "subject_id" not in df.columns:
        df["subject_id"] = df["RecordID"].astype(str)
    if "GlobalRecordID" not in df.columns:
        df["GlobalRecordID"] = df["Source"].astype(str) + "_" + df["RecordID"].astype(str)
    if "Split" not in df.columns:
        df["Split"] = "test" if is_test else "development"
    if "ICUType" not in df.columns:
        df["ICUType"] = "missing"
    return df


def clip_probabilities(probability: np.ndarray, epsilon: float = EPS) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=float), epsilon, 1.0 - epsilon)


def probability_to_logit(probability: np.ndarray, epsilon: float = EPS) -> np.ndarray:
    p = clip_probabilities(probability, epsilon)
    return np.log(p / (1.0 - p))


def prepare_platt_input(probability: np.ndarray, mode: str, epsilon: float) -> np.ndarray:
    if mode == "logit":
        values = probability_to_logit(probability, epsilon)
    elif mode == "probability":
        values = clip_probabilities(probability, epsilon)
    else:
        raise ValueError(mode)
    return values.reshape(-1, 1)


def prepare_beta_input(probability: np.ndarray, epsilon: float) -> np.ndarray:
    p = clip_probabilities(probability, epsilon)
    return np.column_stack([np.log(p), np.log1p(-p)])


def fit_calibrator(method: str, scores: np.ndarray, y: np.ndarray, platt_input: str, epsilon: float) -> Any:
    scores = clip_probabilities(scores, epsilon)
    y = np.asarray(y, dtype=int)
    if method == "none":
        return IdentityCalibrator(epsilon=epsilon)
    if method == "platt":
        model = LogisticRegression(solver="lbfgs", max_iter=1000)
        model.fit(prepare_platt_input(scores, platt_input, epsilon), y)
        return PlattCalibrator(model=model, input_transform=platt_input, epsilon=epsilon)
    if method == "beta":
        model = LogisticRegression(solver="lbfgs", max_iter=1000)
        model.fit(prepare_beta_input(scores, epsilon), y)
        return BetaCalibrator(model=model, epsilon=epsilon)
    if method == "isotonic":
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        model.fit(scores, y)
        return model
    raise ValueError(method)


def apply_calibrator(calibrator: Any, scores: np.ndarray, epsilon: float) -> np.ndarray:
    if isinstance(calibrator, IsotonicRegression):
        return clip_probabilities(calibrator.predict(clip_probabilities(scores, epsilon)), epsilon)
    if hasattr(calibrator, "predict"):
        return clip_probabilities(calibrator.predict(scores), epsilon)
    raise TypeError(type(calibrator))


def cross_fitted_calibrated_predictions(
    df: pd.DataFrame,
    scores: np.ndarray,
    y: np.ndarray,
    method: str,
    n_splits: int,
    random_state: int,
    platt_input: str,
    epsilon: float,
) -> np.ndarray:
    labels = stratification_labels(df, n_splits)
    groups = group_labels(df)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    calibrated = np.zeros(len(df), dtype=float)
    for train_idx, valid_idx in splitter.split(np.zeros(len(df)), labels, groups=groups):
        calibrator = fit_calibrator(method, scores[train_idx], y[train_idx], platt_input, epsilon)
        calibrated[valid_idx] = apply_calibrator(calibrator, scores[valid_idx], epsilon)
    return clip_probabilities(calibrated, epsilon)


def group_labels(df: pd.DataFrame) -> np.ndarray:
    return (df["Source"].astype(str) + "_" + df["subject_id"].astype(str)).to_numpy()


def stratification_labels(df: pd.DataFrame, n_splits: int) -> np.ndarray:
    y = df["In-hospital_death"].astype(int).astype(str)
    source = df["Source"].astype(str)
    icu = df["ICUType"].fillna("missing").astype(str)
    candidates = [y + "__" + source + "__" + icu, y + "__" + source, y]
    for labels in candidates:
        counts = labels.value_counts()
        if not counts.empty and int(counts.min()) >= n_splits:
            return labels.to_numpy()
    return y.to_numpy()


def build_candidate_metrics(
    model_id: str,
    methods: list[str],
    y_dev: np.ndarray,
    y_test: np.ndarray,
    dev_record_ids: np.ndarray,
    test_record_ids: np.ndarray,
    dev_probabilities: dict[str, np.ndarray],
    test_probabilities: dict[str, np.ndarray],
    threshold_by_method: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows = []
    for stage, y, record_ids, probabilities_by_method in [
        ("development", y_dev, dev_record_ids, dev_probabilities),
        ("test", y_test, test_record_ids, test_probabilities),
    ]:
        for method in methods:
            threshold = threshold_by_method[method]["threshold"]
            metrics = metrics_for_probabilities(y, probabilities_by_method[method], record_ids, threshold)
            rows.append(
                {
                    "model_id": model_id,
                    "stage": stage,
                    "calibration_method": method,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def metrics_for_probabilities(y: np.ndarray, probability: np.ndarray, record_ids: np.ndarray, threshold: float) -> dict[str, float]:
    probability = clip_probabilities(probability)
    metrics = compute_binary_classification_metrics(y, probability, threshold=threshold, record_ids=record_ids)
    curve = calibration_curve_table(y, probability, n_bins=10)
    return {
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "positive_rate": metrics["positive_rate"],
        "random_auprc": metrics["random_auprc"],
        "auprc_lift": metrics["auprc_lift"],
        "brier": metrics["brier_score"],
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "ece": expected_calibration_error(curve),
        "event1": metrics["event1_score"],
        "event2": metrics["event2_score"],
        "event2_h_sum": metrics["event2_h_sum"],
        "event2_risk_range": metrics["event2_risk_range"],
        "threshold": float(threshold),
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "n_samples": int(len(y)),
        "n_positive": int(np.sum(y)),
    }


def paired_group_bootstrap_all_methods(
    df: pd.DataFrame,
    y: np.ndarray,
    record_ids: np.ndarray,
    probabilities_by_method: dict[str, np.ndarray],
    methods: list[str],
    n_bootstrap: int,
    random_state: int,
    confidence_level: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    groups = group_labels(df)
    unique_groups = np.unique(groups)
    group_to_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rows = []
    none_probability = probabilities_by_method["none"]
    for bootstrap_idx in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_indices = np.concatenate([group_to_indices[group] for group in sampled_groups])
        y_b = y[sampled_indices]
        if len(np.unique(y_b)) < 2:
            continue
        record_b = record_ids[sampled_indices]
        none_b = none_probability[sampled_indices]
        none_event2 = physionet2012_event2_score(y_b, none_b, record_ids=record_b)["event2_score"]
        none_ece = expected_calibration_error(calibration_curve_table(y_b, none_b, n_bins=10))
        for method in methods:
            method_b = probabilities_by_method[method][sampled_indices]
            method_event2 = physionet2012_event2_score(y_b, method_b, record_ids=record_b)["event2_score"]
            method_ece = expected_calibration_error(calibration_curve_table(y_b, method_b, n_bins=10))
            rows.append(
                {
                    "bootstrap_idx": int(bootstrap_idx),
                    "calibration_method": method,
                    "delta_brier_none_minus_method": float(brier_score_loss(y_b, none_b) - brier_score_loss(y_b, method_b)),
                    "delta_log_loss_none_minus_method": float(log_loss(y_b, none_b, labels=[0, 1]) - log_loss(y_b, method_b, labels=[0, 1])),
                    "delta_auprc_method_minus_none": float(average_precision_score(y_b, method_b) - average_precision_score(y_b, none_b)),
                    "delta_auroc_method_minus_none": float(roc_auc_score(y_b, method_b) - roc_auc_score(y_b, none_b)),
                    "delta_event2_none_minus_method": float(none_event2 - method_event2),
                    "delta_ece_none_minus_method": float(none_ece - method_ece),
                }
            )
    samples = pd.DataFrame(rows)
    summary_rows = []
    alpha = 1.0 - confidence_level
    for method, method_samples in samples.groupby("calibration_method", sort=False):
        for column in method_samples.columns:
            if column in {"bootstrap_idx", "calibration_method"}:
                continue
            values = method_samples[column].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "calibration_method": method,
                    "metric_delta": column,
                    "mean": float(np.mean(values)),
                    "ci_low": float(np.quantile(values, alpha / 2.0)),
                    "ci_high": float(np.quantile(values, 1.0 - alpha / 2.0)),
                    "n_bootstrap_effective": int(len(values)),
                }
            )
    return samples, pd.DataFrame(summary_rows)


def select_method(
    methods: list[str],
    candidate_metrics: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    auprc_drop_tolerance: float,
    simpler_brier_delta: float,
) -> tuple[str, list[dict[str, Any]]]:
    dev = candidate_metrics[candidate_metrics["stage"] == "development"].set_index("calibration_method")
    none_auprc = float(dev.loc["none", "auprc"])
    selection_rows = []
    eligible_methods = []
    for method in methods:
        if method == "none":
            continue
        brier_row = bootstrap_summary[
            (bootstrap_summary["calibration_method"] == method)
            & (bootstrap_summary["metric_delta"] == "delta_brier_none_minus_method")
        ].iloc[0]
        auprc_delta = float(dev.loc[method, "auprc"] - none_auprc)
        brier_ci_low = float(brier_row["ci_low"])
        brier_mean = float(brier_row["mean"])
        passes_brier = brier_ci_low > 0.0
        passes_auprc = auprc_delta >= -auprc_drop_tolerance
        is_eligible = passes_brier and passes_auprc
        row = {
            "calibration_method": method,
            "delta_brier_mean": brier_mean,
            "delta_brier_ci_low": brier_ci_low,
            "delta_brier_ci_high": float(brier_row["ci_high"]),
            "delta_auprc": auprc_delta,
            "passes_brier_ci": passes_brier,
            "passes_auprc_guard": passes_auprc,
            "eligible": is_eligible,
        }
        selection_rows.append(row)
        if is_eligible:
            eligible_methods.append(method)
    if not eligible_methods:
        return "none", selection_rows

    best_mean = max(
        row["delta_brier_mean"]
        for row in selection_rows
        if row["calibration_method"] in eligible_methods
    )
    close_methods = [
        row["calibration_method"]
        for row in selection_rows
        if row["calibration_method"] in eligible_methods
        and row["delta_brier_mean"] >= best_mean - simpler_brier_delta
    ]
    return min(close_methods, key=lambda method: SIMPLICITY[method]), selection_rows


def save_prediction_tables(
    model_dir: Path,
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    methods: list[str],
    dev_probabilities: dict[str, np.ndarray],
    test_probabilities: dict[str, np.ndarray],
    selected_method: str,
) -> None:
    metadata_cols = ["Source", "GlobalRecordID", "RecordID", "subject_id", "ICUType", "Split", "In-hospital_death"]
    dev_out = oof_df[metadata_cols].copy()
    test_out = test_df[metadata_cols].copy()
    for method in methods:
        dev_out[f"probability_{method}"] = dev_probabilities[method]
        test_out[f"probability_{method}"] = test_probabilities[method]
    dev_out["selected_probability"] = dev_probabilities[selected_method]
    test_out["selected_probability"] = test_probabilities[selected_method]
    dev_out["selected_method"] = selected_method
    test_out["selected_method"] = selected_method
    dev_out.to_csv(model_dir / "development_predictions_all_methods.csv", index=False)
    test_out.to_csv(model_dir / "test_predictions_all_methods.csv", index=False)


def save_calibration_curves(
    model_dir: Path,
    model_id: str,
    stage: str,
    y: np.ndarray,
    probabilities_by_method: dict[str, np.ndarray],
) -> None:
    curve_dir = model_dir / "calibration_curves"
    curve_dir.mkdir(parents=True, exist_ok=True)
    curves = {}
    for method, probability in probabilities_by_method.items():
        curve = calibration_curve_table(y, probability, n_bins=10)
        curve.insert(0, "stage", stage)
        curve.insert(0, "calibration_method", method)
        curve.insert(0, "model_id", model_id)
        curve.to_csv(curve_dir / f"{stage}_calibration_curve_{method}.csv", index=False)
        plot_single_curve(curve, curve_dir / f"{stage}_calibration_curve_{method}.png", f"{model_id} {stage}: {method}")
        curves[method] = curve
    plot_combined_curves(curves, curve_dir / f"{stage}_calibration_curves_all_methods.png", f"{model_id} {stage}: all methods")


def plot_single_curve(curve: pd.DataFrame, path: Path, title: str) -> None:
    valid = curve["bin_count"] > 0
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.plot(curve.loc[valid, "bin_pred_mean"], curve.loc[valid, "bin_true_rate"], marker="o")
    for _, row in curve.loc[valid].iterrows():
        ax.annotate(str(int(row["bin_count"])), (row["bin_pred_mean"], row["bin_true_rate"]), fontsize=8)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_combined_curves(curves: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="perfect")
    for method, curve in curves.items():
        valid = curve["bin_count"] > 0
        label = "raw/none" if method == "none" else method
        ax.plot(curve.loc[valid, "bin_pred_mean"], curve.loc[valid, "bin_true_rate"], marker="o", label=label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_summary_markdown(output_dir: Path, summary_df: pd.DataFrame) -> None:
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
    existing = [col for col in cols if col in summary_df.columns]
    lines = [
        "# Final Multimethod Calibration",
        "",
        "Methods: none, Platt, beta, isotonic.",
        "",
        "Selection used only development OOF predictions with grouped bootstrap by `Source + subject_id`.",
        "",
        summary_df[existing].to_markdown(index=False),
        "",
    ]
    (output_dir / "calibration_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
