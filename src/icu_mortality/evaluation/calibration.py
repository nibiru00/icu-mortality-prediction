from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from .metrics import compute_binary_classification_metrics, find_best_threshold_min_se_ppv


CALIBRATION_METHODS = ("none", "platt", "beta", "isotonic")
METHOD_SIMPLICITY_ORDER = {"none": 0, "platt": 1, "beta": 2, "isotonic": 3}
LOWER_IS_BETTER = {"brier_score", "log_loss", "ece", "event2_score"}
HIGHER_IS_BETTER = {"auroc", "auprc", "auprc_lift", "event1_score"}


@dataclass(slots=True)
class IdentityCalibrator:
    epsilon: float = 1e-6

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return clip_probabilities(scores, eps=self.epsilon)


@dataclass(slots=True)
class PlattCalibrator:
    model: LogisticRegression
    input_transform: str = "probability"
    epsilon: float = 1e-6

    def predict(self, scores: np.ndarray) -> np.ndarray:
        X = _prepare_platt_input(scores, self.input_transform, self.epsilon)
        return clip_probabilities(self.model.predict_proba(X)[:, 1], eps=self.epsilon)


@dataclass(slots=True)
class BetaCalibrator:
    model: LogisticRegression
    epsilon: float = 1e-6

    def predict(self, scores: np.ndarray) -> np.ndarray:
        X = _prepare_beta_input(scores, self.epsilon)
        return clip_probabilities(self.model.predict_proba(X)[:, 1], eps=self.epsilon)


@dataclass(slots=True)
class CalibrationCandidateResult:
    method: str
    oof_probabilities: np.ndarray
    threshold_info: dict[str, float]
    metrics: dict[str, float]
    calibration_curve: pd.DataFrame


def clip_probabilities(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def probability_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = clip_probabilities(p, eps=eps)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    platt_input: str = "probability",
    epsilon: float = 1e-6,
) -> PlattCalibrator:
    X = _prepare_platt_input(scores, platt_input, epsilon)
    model = LogisticRegression(solver="lbfgs", max_iter=1000)
    model.fit(X, np.asarray(y, dtype=int))
    return PlattCalibrator(model=model, input_transform=platt_input, epsilon=epsilon)


def fit_isotonic_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    out_of_bounds: str = "clip",
) -> IsotonicRegression:
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds=out_of_bounds)
    calibrator.fit(np.asarray(scores, dtype=float), np.asarray(y, dtype=int))
    return calibrator


def fit_beta_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-6,
) -> BetaCalibrator:
    X = _prepare_beta_input(scores, epsilon)
    model = LogisticRegression(solver="lbfgs", max_iter=1000)
    model.fit(X, np.asarray(y, dtype=int))
    return BetaCalibrator(model=model, epsilon=epsilon)


def apply_calibrator(calibrator: Any, scores: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    if calibrator is None:
        return clip_probabilities(scores, eps=epsilon)
    if hasattr(calibrator, "predict"):
        return clip_probabilities(np.asarray(calibrator.predict(scores), dtype=float), eps=epsilon)
    raise TypeError(f"Unsupported calibrator type: {type(calibrator)!r}")


def cross_validated_calibration_predictions(
    scores: np.ndarray,
    y: np.ndarray,
    method: str,
    n_splits: int = 5,
    random_state: int = 42,
    platt_input: str = "probability",
    isotonic_out_of_bounds: str = "clip",
    epsilon: float = 1e-6,
) -> np.ndarray:
    method = method.lower()
    _validate_method(method)
    scores = clip_probabilities(scores, eps=epsilon)
    y = np.asarray(y, dtype=int)
    if method == "none":
        return scores.copy()

    calibrated = np.zeros(len(y), dtype=float)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, valid_idx in splitter.split(np.zeros(len(y)), y):
        calibrator = _fit_calibrator(
            method=method,
            scores=scores[train_idx],
            y=y[train_idx],
            platt_input=platt_input,
            isotonic_out_of_bounds=isotonic_out_of_bounds,
            epsilon=epsilon,
        )
        calibrated[valid_idx] = apply_calibrator(calibrator, scores[valid_idx], epsilon=epsilon)
    return clip_probabilities(calibrated, eps=epsilon)


def evaluate_calibration_candidates(
    scores: np.ndarray,
    y: np.ndarray,
    methods: list[str],
    selection_metric: str = "brier",
    n_splits: int = 5,
    random_state: int = 42,
    platt_input: str = "probability",
    isotonic_out_of_bounds: str = "clip",
    epsilon: float = 1e-6,
    prefer_simpler_if_delta_less_than: float = 0.0005,
    record_ids: np.ndarray | None = None,
) -> tuple[CalibrationCandidateResult, list[CalibrationCandidateResult]]:
    results: list[CalibrationCandidateResult] = []
    for method in methods:
        calibrated = cross_validated_calibration_predictions(
            scores=scores,
            y=y,
            method=method,
            n_splits=n_splits,
            random_state=random_state,
            platt_input=platt_input,
            isotonic_out_of_bounds=isotonic_out_of_bounds,
            epsilon=epsilon,
        )
        result = evaluate_calibrated_probabilities(
            y_true=y,
            probabilities=calibrated,
            method=method,
            epsilon=epsilon,
            record_ids=record_ids,
        )
        results.append(result)

    selected = select_best_calibration_method(
        results=results,
        selection_metric=selection_metric,
        prefer_simpler_if_delta_less_than=prefer_simpler_if_delta_less_than,
    )
    return selected, results


def fit_final_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    selected_method: str,
    platt_input: str = "probability",
    isotonic_out_of_bounds: str = "clip",
    epsilon: float = 1e-6,
) -> Any:
    selected_method = selected_method.lower()
    _validate_method(selected_method)
    if selected_method == "none":
        return IdentityCalibrator(epsilon=epsilon)
    return _fit_calibrator(
        method=selected_method,
        scores=clip_probabilities(scores, eps=epsilon),
        y=np.asarray(y, dtype=int),
        platt_input=platt_input,
        isotonic_out_of_bounds=isotonic_out_of_bounds,
        epsilon=epsilon,
    )


def save_calibrator(path: str, calibrator: Any) -> None:
    joblib.dump(calibrator, path)


def load_calibrator(path: str) -> Any:
    return joblib.load(path)


def evaluate_calibrated_probabilities(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    method: str,
    epsilon: float = 1e-6,
    record_ids: np.ndarray | None = None,
    threshold: float | None = None,
) -> CalibrationCandidateResult:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = clip_probabilities(probabilities, eps=epsilon)
    threshold_info = (
        find_best_threshold_min_se_ppv(y_true, probabilities)
        if threshold is None
        else _threshold_info_at_fixed_threshold(y_true, probabilities, threshold)
    )
    metrics = compute_binary_classification_metrics(
        y_true=y_true,
        probabilities=probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids,
    )
    metrics["log_loss"] = float(log_loss(y_true, probabilities, labels=[0, 1]))
    curve = calibration_curve_table(y_true, probabilities, n_bins=10)
    metrics["ece"] = expected_calibration_error(curve)
    metrics["n_samples"] = float(len(y_true))
    metrics["n_positive"] = float(np.sum(y_true))
    return CalibrationCandidateResult(
        method=method,
        oof_probabilities=probabilities,
        threshold_info=threshold_info,
        metrics=metrics,
        calibration_curve=curve,
    )


def calibration_curve_table(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.shape[0] != probabilities.shape[0]:
        raise ValueError("y_true and probabilities must have the same length")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    strategy = strategy.lower()
    if strategy == "uniform":
        return _uniform_calibration_curve_table(y_true, probabilities, n_bins)
    if strategy == "quantile":
        return _quantile_calibration_curve_table(y_true, probabilities, n_bins)
    raise ValueError(f"Unsupported calibration curve strategy: {strategy!r}")


def _uniform_calibration_curve_table(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for idx in range(n_bins):
        left = bins[idx]
        right = bins[idx + 1]
        if idx == n_bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        count = int(np.sum(mask))
        if count == 0:
            pred_mean = np.nan
            true_rate = np.nan
        else:
            pred_mean = float(np.mean(probabilities[mask]))
            true_rate = float(np.mean(y_true[mask]))
        rows.append(
            {
                "bin_index": idx,
                "bin_left": float(left),
                "bin_right": float(right),
                "bin_pred_mean": pred_mean,
                "bin_true_rate": true_rate,
                "bin_count": count,
            }
        )
    return pd.DataFrame(rows)


def _quantile_calibration_curve_table(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int) -> pd.DataFrame:
    order = np.argsort(probabilities, kind="mergesort")
    index_groups = np.array_split(order, n_bins)
    rows = []
    for idx, indices in enumerate(index_groups):
        count = int(len(indices))
        if count == 0:
            left = np.nan
            right = np.nan
            pred_mean = np.nan
            true_rate = np.nan
        else:
            group_probabilities = probabilities[indices]
            left = float(np.min(group_probabilities))
            right = float(np.max(group_probabilities))
            pred_mean = float(np.mean(group_probabilities))
            true_rate = float(np.mean(y_true[indices]))
        rows.append(
            {
                "bin_index": idx,
                "bin_left": left,
                "bin_right": right,
                "bin_pred_mean": pred_mean,
                "bin_true_rate": true_rate,
                "bin_count": count,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(curve: pd.DataFrame) -> float:
    total = float(curve["bin_count"].sum())
    if total <= 0:
        return float("nan")
    valid = curve["bin_count"] > 0
    errors = np.abs(curve.loc[valid, "bin_true_rate"] - curve.loc[valid, "bin_pred_mean"])
    weights = curve.loc[valid, "bin_count"].astype(float) / total
    return float(np.sum(weights * errors))


def select_best_calibration_method(
    results: list[CalibrationCandidateResult],
    selection_metric: str,
    prefer_simpler_if_delta_less_than: float,
) -> CalibrationCandidateResult:
    metric_key = _metric_key(selection_metric)
    if metric_key in LOWER_IS_BETTER:
        best_value = min(result.metrics[metric_key] for result in results)
        eligible = [
            result
            for result in results
            if result.metrics[metric_key] <= best_value + prefer_simpler_if_delta_less_than
        ]
    elif metric_key in HIGHER_IS_BETTER:
        best_value = max(result.metrics[metric_key] for result in results)
        eligible = [
            result
            for result in results
            if result.metrics[metric_key] >= best_value - prefer_simpler_if_delta_less_than
        ]
    else:
        raise ValueError(f"Unsupported calibration selection metric: {selection_metric}")
    return min(eligible, key=lambda result: METHOD_SIMPLICITY_ORDER[result.method])


def candidate_metrics_dataframe(
    model_name: str,
    results: list[CalibrationCandidateResult],
    selection_metric: str,
) -> pd.DataFrame:
    rows = []
    for result in results:
        metrics = result.metrics
        rows.append(
            {
                "model_name": model_name,
                "calibration_method": result.method,
                "selection_metric": selection_metric,
                "brier": metrics["brier_score"],
                "log_loss": metrics["log_loss"],
                "auroc": metrics["auroc"],
                "auprc": metrics["auprc"],
                "random_auprc": metrics["random_auprc"],
                "auprc_lift": metrics["auprc_lift"],
                "event1": metrics["event1_score"],
                "event2": metrics["event2_score"],
                "ece": metrics["ece"],
                "threshold": metrics["threshold"],
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
                "precision": metrics["precision"],
                "f1": metrics["f1"],
                "n_samples": int(metrics["n_samples"]),
                "n_positive": int(metrics["n_positive"]),
                "positive_rate": metrics["positive_rate"],
            }
        )
    return pd.DataFrame(rows)


def _fit_calibrator(
    method: str,
    scores: np.ndarray,
    y: np.ndarray,
    platt_input: str,
    isotonic_out_of_bounds: str,
    epsilon: float,
) -> Any:
    if method == "platt":
        return fit_platt_calibrator(scores, y, platt_input=platt_input, epsilon=epsilon)
    if method == "beta":
        return fit_beta_calibrator(scores, y, epsilon=epsilon)
    if method == "isotonic":
        return fit_isotonic_calibrator(scores, y, out_of_bounds=isotonic_out_of_bounds)
    if method == "none":
        return IdentityCalibrator(epsilon=epsilon)
    raise ValueError(f"Unsupported calibration method: {method}")


def _prepare_platt_input(scores: np.ndarray, platt_input: str, epsilon: float) -> np.ndarray:
    scores = clip_probabilities(scores, eps=epsilon)
    if platt_input == "probability":
        prepared = scores
    elif platt_input == "logit":
        prepared = probability_to_logit(scores, eps=epsilon)
    else:
        raise ValueError(f"Unsupported platt_input: {platt_input}")
    return np.asarray(prepared, dtype=float).reshape(-1, 1)


def _prepare_beta_input(scores: np.ndarray, epsilon: float) -> np.ndarray:
    scores = clip_probabilities(scores, eps=epsilon)
    return np.column_stack([np.log(scores), np.log1p(-scores)])


def _threshold_info_at_fixed_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    from .metrics import event1_min_se_ppv

    score, sensitivity, ppv = event1_min_se_ppv(y_true, probabilities, threshold)
    return {
        "threshold": float(threshold),
        "score": float(score),
        "sensitivity": float(sensitivity),
        "ppv": float(ppv),
    }


def _metric_key(selection_metric: str) -> str:
    aliases = {
        "brier": "brier_score",
        "brier_score": "brier_score",
        "logloss": "log_loss",
        "log_loss": "log_loss",
        "ece": "ece",
        "event1": "event1_score",
        "event1_score": "event1_score",
        "event2": "event2_score",
        "event2_score": "event2_score",
        "auroc": "auroc",
        "auprc": "auprc",
        "auprc_lift": "auprc_lift",
    }
    key = aliases.get(selection_metric.lower())
    if key is None:
        raise ValueError(f"Unsupported selection metric: {selection_metric}")
    return key


def _validate_method(method: str) -> None:
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"Unsupported calibration method: {method}")
