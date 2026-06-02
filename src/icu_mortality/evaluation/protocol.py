from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .metrics import build_curve_data, compute_binary_classification_metrics


@dataclass(slots=True)
class CandidateEvaluation:
    params: dict[str, Any]
    oof_probabilities: np.ndarray
    selection_score: float
    fold_scores: list[float]


def expand_param_grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(param_grid)
    values = [param_grid[key] for key in keys]
    return [dict(zip(keys, combo, strict=False)) for combo in itertools.product(*values)]


def make_cv_splits(y: np.ndarray, n_splits: int, shuffle: bool, random_state: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return list(splitter.split(np.zeros(len(y)), y))


def evaluate_candidates(
    X: pd.DataFrame | pd.Series | np.ndarray,
    y: np.ndarray,
    candidates: list[dict[str, Any]],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    estimator_factory: Callable[[dict[str, Any]], Any],
    selection_metric: str = "auprc",
) -> tuple[CandidateEvaluation, list[CandidateEvaluation]]:
    evaluations: list[CandidateEvaluation] = []
    y = np.asarray(y, dtype=int)

    for params in candidates:
        oof_probabilities = np.zeros(len(y), dtype=float)
        fold_scores: list[float] = []
        for train_idx, valid_idx in cv_splits:
            estimator = estimator_factory(params)
            estimator.fit(_subset_rows(X, train_idx), y[train_idx])
            fold_probabilities = estimator.predict_proba(_subset_rows(X, valid_idx))[:, 1]
            oof_probabilities[valid_idx] = fold_probabilities
            fold_scores.append(_compute_selection_metric(y[valid_idx], fold_probabilities, selection_metric))

        selection_score = _compute_selection_metric(y, oof_probabilities, selection_metric)
        evaluations.append(
            CandidateEvaluation(
                params=params,
                oof_probabilities=oof_probabilities,
                selection_score=float(selection_score),
                fold_scores=fold_scores,
            )
        )

    best = max(evaluations, key=lambda item: item.selection_score)
    return best, evaluations


def fit_final_model(
    X: pd.DataFrame | pd.Series | np.ndarray,
    y: np.ndarray,
    estimator_factory: Callable[[dict[str, Any]], Any],
    params: dict[str, Any],
) -> Any:
    estimator = estimator_factory(params)
    estimator.fit(X, y)
    return estimator


def summarize_stage(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    record_ids: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, pd.DataFrame]]:
    metrics = compute_binary_classification_metrics(
        y_true=y_true,
        probabilities=probabilities,
        threshold=threshold,
        record_ids=record_ids,
    )
    curves = build_curve_data(y_true, probabilities)
    return metrics, curves


def _subset_rows(X: pd.DataFrame | pd.Series | np.ndarray, indices: np.ndarray) -> Any:
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[indices]
    return X[indices]


def _compute_selection_metric(y_true: np.ndarray, probabilities: np.ndarray, metric_name: str) -> float:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    if metric_name == "auprc":
        return float(average_precision_score(y_true, probabilities))
    if metric_name == "auroc":
        return float(roc_auc_score(y_true, probabilities))
    if metric_name == "neg_brier":
        return float(-brier_score_loss(y_true, probabilities))
    raise ValueError(f"Unsupported selection metric: {metric_name}")
