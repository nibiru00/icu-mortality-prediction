from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def event1_min_se_ppv(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> tuple[float, float, float]:
    predictions = (probabilities >= threshold).astype(int)
    sensitivity = recall_score(y_true, predictions, zero_division=0)
    ppv = precision_score(y_true, predictions, zero_division=0)
    return min(sensitivity, ppv), float(sensitivity), float(ppv)


def find_best_threshold_min_se_ppv(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    n_positive = int(np.sum(y_true == 1))
    if n_positive == 0 or len(y_true) == 0:
        return {"threshold": 0.5, "score": 0.0, "sensitivity": 0.0, "ppv": 0.0}

    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_y = y_true[order]
    distinct_ends = np.flatnonzero(
        np.r_[sorted_probabilities[1:] != sorted_probabilities[:-1], True]
    )
    cumulative_tp = np.cumsum(sorted_y)[distinct_ends].astype(float)
    predicted_positive = (distinct_ends + 1).astype(float)
    sensitivity = cumulative_tp / float(n_positive)
    ppv = np.divide(
        cumulative_tp,
        predicted_positive,
        out=np.zeros_like(cumulative_tp, dtype=float),
        where=predicted_positive > 0,
    )
    scores = np.minimum(sensitivity, ppv)

    # Include the all-positive classifier, equivalent to threshold=0 in the
    # original exhaustive implementation.
    all_positive_sensitivity = 1.0
    all_positive_ppv = float(n_positive / len(y_true))
    all_positive_score = min(all_positive_sensitivity, all_positive_ppv)

    best_idx = int(np.argmax(scores))
    best = {
        "threshold": float(sorted_probabilities[distinct_ends[best_idx]]),
        "score": float(scores[best_idx]),
        "sensitivity": float(sensitivity[best_idx]),
        "ppv": float(ppv[best_idx]),
    }
    if all_positive_score > best["score"]:
        best = {
            "threshold": 0.0,
            "score": float(all_positive_score),
            "sensitivity": float(all_positive_sensitivity),
            "ppv": float(all_positive_ppv),
        }
    return best


def physionet2012_event2_score(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    record_ids: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    if record_ids is None:
        record_ids = np.arange(len(y_true), dtype=int)
    record_ids = np.asarray(record_ids, dtype=int).reshape(-1)

    order = np.lexsort((record_ids, probabilities))
    y_true = y_true[order]
    probabilities = probabilities[order]

    bin_size = len(y_true) // n_bins
    usable = bin_size * n_bins
    y_true = y_true[:usable]
    probabilities = probabilities[:usable]

    centroids = []
    h_total = 0.0
    for group_idx in range(n_bins):
        start = group_idx * bin_size
        end = (group_idx + 1) * bin_size
        y_group = y_true[start:end]
        p_group = probabilities[start:end]
        observed = float(np.sum(y_group))
        centroid = float(np.mean(p_group))
        expected = float(bin_size * centroid)
        h_part = (observed - expected) ** 2 / (bin_size * (centroid * (1.0 - centroid) + 0.001))
        centroids.append(centroid)
        h_total += h_part
    dr_range = centroids[-1] - centroids[0]
    return {
        "event2_score": float(h_total / dr_range) if dr_range != 0 else float("inf"),
        "event2_h_sum": float(h_total),
        "event2_risk_range": float(dr_range),
    }


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    record_ids: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    positive_rate = float(np.mean(y_true))
    auprc = float(average_precision_score(y_true, probabilities))

    metrics = {
        "auroc": float(roc_auc_score(y_true, probabilities)),
        "auprc": auprc,
        "positive_rate": positive_rate,
        "random_auprc": positive_rate,
        "auprc_lift": float(auprc / positive_rate) if positive_rate > 0 else float("inf"),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "threshold": float(threshold),
        "sensitivity": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": specificity,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }
    event1 = event1_min_se_ppv(y_true, probabilities, threshold)
    metrics["event1_score"] = float(event1[0])
    metrics.update(physionet2012_event2_score(y_true, probabilities, record_ids=record_ids))
    return metrics


def build_curve_data(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, pd.DataFrame]:
    positive_rate = float(np.mean(y_true))
    roc_fpr, roc_tpr, roc_thresholds = roc_curve(y_true, probabilities)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true, probabilities)
    calib_true, calib_pred = calibration_curve(y_true, probabilities, n_bins=10, strategy="quantile")

    return {
        "roc": pd.DataFrame(
            {
                "fpr": roc_fpr,
                "tpr": roc_tpr,
                "threshold": np.r_[roc_thresholds, np.nan][: len(roc_fpr)],
            }
        ),
        "pr": pd.DataFrame(
            {
                "precision": pr_precision[:-1],
                "recall": pr_recall[:-1],
                "threshold": pr_thresholds,
                "random_auprc": positive_rate,
            }
        ),
        "calibration": pd.DataFrame(
            {
                "predicted_probability": calib_pred,
                "observed_frequency": calib_true,
            }
        ),
    }
