from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


AGGREGATION_SUFFIXES = (
    "_median",
    "_first",
    "_last",
    "_mean",
    "_min",
    "_max",
    "_std",
    "_count",
    "_missing",
    "_slope",
)
ARTICLE_PERIOD_SUFFIXES = (
    "_p1_min",
    "_p1_mean",
    "_p1_max",
    "_p2_min",
    "_p2_mean",
    "_p2_max",
)


@dataclass(slots=True)
class GroupedShapResult:
    record_id: int
    true_label: int
    predicted_probability: float
    base_value: float
    shap_values: np.ndarray
    additivity_error: float


class GroupedKernelShapExplainer:
    def __init__(
        self,
        model_fn: Callable[[pd.DataFrame], np.ndarray],
        background: pd.DataFrame,
        feature_groups: dict[str, list[str]],
        nsamples: int | str = 128,
    ) -> None:
        self.model_fn = model_fn
        self.background = background.reset_index(drop=True).copy()
        self.feature_groups = {
            group_name: [column for column in columns if column in self.background.columns]
            for group_name, columns in feature_groups.items()
        }
        self.feature_groups = {k: v for k, v in self.feature_groups.items() if v}
        self.group_names = list(self.feature_groups)
        self.nsamples = nsamples

    def explain(
        self,
        X: pd.DataFrame,
        record_ids: np.ndarray,
        y_true: np.ndarray,
    ) -> list[GroupedShapResult]:
        results: list[GroupedShapResult] = []
        X = X.reset_index(drop=True).copy()
        y_true = np.asarray(y_true, dtype=int)
        record_ids = np.asarray(record_ids, dtype=int)
        for row_idx, row in X.iterrows():
            results.append(self.explain_row(row, int(record_ids[row_idx]), int(y_true[row_idx])))
        return results

    def explain_row(self, row: pd.Series, record_id: int, true_label: int) -> GroupedShapResult:
        instance = row.to_frame().T.reset_index(drop=True)
        predicted_probability = float(self.model_fn(instance)[0])

        def grouped_mask_model(mask_matrix: np.ndarray) -> np.ndarray:
            mask_matrix = np.asarray(mask_matrix, dtype=float)
            if mask_matrix.ndim == 1:
                mask_matrix = mask_matrix.reshape(1, -1)
            outputs = []
            for mask in mask_matrix:
                masked = self._make_masked_rows(row, mask)
                outputs.append(float(np.mean(self.model_fn(masked))))
            return np.asarray(outputs, dtype=float)

        explainer = shap.KernelExplainer(
            grouped_mask_model,
            np.zeros((1, len(self.group_names)), dtype=float),
            link="identity",
        )
        shap_values = explainer.shap_values(
            np.ones((1, len(self.group_names)), dtype=float),
            nsamples=self.nsamples,
            silent=True,
        )
        shap_values = _as_1d_shap_values(shap_values)
        base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        additivity_error = float(abs(base_value + float(np.sum(shap_values)) - predicted_probability))
        return GroupedShapResult(
            record_id=record_id,
            true_label=true_label,
            predicted_probability=predicted_probability,
            base_value=base_value,
            shap_values=shap_values,
            additivity_error=additivity_error,
        )

    def _make_masked_rows(self, row: pd.Series, mask: np.ndarray) -> pd.DataFrame:
        masked = self.background.copy()
        included = mask >= 0.5
        for group_idx, is_included in enumerate(included):
            if not is_included:
                continue
            columns = self.feature_groups[self.group_names[group_idx]]
            masked.loc[:, columns] = row.loc[columns].to_numpy()
        return masked


def build_common_feature_groups(feature_columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for column in feature_columns:
        if column.startswith("ICUType"):
            group = "ICUType"
        else:
            group = _strip_known_suffix(column, AGGREGATION_SUFFIXES)
        groups.setdefault(group, []).append(column)
    return dict(sorted(groups.items(), key=lambda item: item[0].lower()))


def build_article_feature_groups(feature_columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for column in feature_columns:
        if column.startswith("ICUType_"):
            group = "ICUType"
        else:
            group = _strip_known_suffix(column, ARTICLE_PERIOD_SUFFIXES)
        groups.setdefault(group, []).append(column)
    return dict(sorted(groups.items(), key=lambda item: item[0].lower()))


def stratified_sample(
    df: pd.DataFrame,
    target_column: str,
    n_samples: int,
    random_state: int,
) -> pd.DataFrame:
    if n_samples <= 0 or n_samples >= len(df):
        return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    parts = []
    remaining = n_samples
    grouped = list(df.groupby(target_column, sort=True))
    for idx, (_, group) in enumerate(grouped):
        if idx == len(grouped) - 1:
            sample_size = min(len(group), remaining)
        else:
            sample_size = max(1, int(round(len(group) / len(df) * n_samples)))
            sample_size = min(sample_size, len(group), remaining - (len(grouped) - idx - 1))
        parts.append(group.sample(n=sample_size, random_state=random_state))
        remaining -= sample_size
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def results_to_patient_dataframe(results: list[GroupedShapResult], group_names: list[str]) -> pd.DataFrame:
    rows = []
    for result in results:
        row = {
            "RecordID": result.record_id,
            "true_label": result.true_label,
            "predicted_probability": result.predicted_probability,
            "base_value": result.base_value,
            "additivity_error": result.additivity_error,
        }
        for group_name, value in zip(group_names, result.shap_values, strict=True):
            row[f"shap_{group_name}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def global_importance_dataframe(
    model_name: str,
    patient_shap_df: pd.DataFrame,
    group_names: list[str],
) -> pd.DataFrame:
    rows = []
    for group_name in group_names:
        values = patient_shap_df[f"shap_{group_name}"].to_numpy(dtype=float)
        abs_values = np.abs(values)
        rows.append(
            {
                "model_name": model_name,
                "output_target": "final_probability",
                "group_name": group_name,
                "mean_abs_shap": float(np.mean(abs_values)),
                "mean_shap": float(np.mean(values)),
                "std_abs_shap": float(np.std(abs_values, ddof=0)),
            }
        )
    importance = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance["rank"] = np.arange(1, len(importance) + 1)
    return importance


def save_global_importance_plot(importance: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    top = importance.head(top_n).iloc[::-1]
    plt.figure(figsize=(9, max(5, 0.35 * len(top))))
    plt.barh(top["group_name"], top["mean_abs_shap"], color="#2F6B5F")
    plt.xlabel("Mean |grouped SHAP| on final probability")
    plt.ylabel("Clinical group")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def select_case_studies(patient_shap_df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    threshold_value = 0.5 if threshold is None else float(threshold)
    cases = []

    deceased = patient_shap_df[patient_shap_df["true_label"] == 1]
    survived = patient_shap_df[patient_shap_df["true_label"] == 0]
    if not deceased.empty:
        cases.append(("high_risk_true_positive", deceased.sort_values("predicted_probability", ascending=False).iloc[0]))
    if not survived.empty:
        cases.append(("low_risk_true_negative", survived.sort_values("predicted_probability", ascending=True).iloc[0]))

    borderline_idx = (patient_shap_df["predicted_probability"] - threshold_value).abs().idxmin()
    cases.append(("borderline", patient_shap_df.loc[borderline_idx]))

    false_negatives = patient_shap_df[
        (patient_shap_df["true_label"] == 1) & (patient_shap_df["predicted_probability"] < threshold_value)
    ]
    false_positives = patient_shap_df[
        (patient_shap_df["true_label"] == 0) & (patient_shap_df["predicted_probability"] >= threshold_value)
    ]
    if not false_negatives.empty:
        cases.append(("error_false_negative", false_negatives.sort_values("predicted_probability").iloc[0]))
    elif not false_positives.empty:
        cases.append(("error_false_positive", false_positives.sort_values("predicted_probability", ascending=False).iloc[0]))
    elif not deceased.empty:
        cases.append(("error_lowest_risk_deceased_candidate", deceased.sort_values("predicted_probability").iloc[0]))

    rows = []
    seen: set[tuple[str, int]] = set()
    for case_type, row in cases:
        key = (case_type, int(row["RecordID"]))
        if key in seen:
            continue
        seen.add(key)
        rows.append({"case_type": case_type, **row.to_dict()})
    return pd.DataFrame(rows)


def enrich_case_studies(case_df: pd.DataFrame, group_names: list[str], top_n: int = 5) -> pd.DataFrame:
    rows = []
    for _, row in case_df.iterrows():
        shap_pairs = [(group, float(row[f"shap_{group}"])) for group in group_names]
        positives = sorted([pair for pair in shap_pairs if pair[1] > 0], key=lambda item: item[1], reverse=True)[:top_n]
        negatives = sorted([pair for pair in shap_pairs if pair[1] < 0], key=lambda item: item[1])[:top_n]
        updated = row.to_dict()
        updated["top_positive_groups"] = "; ".join(f"{group}:{value:.4f}" for group, value in positives)
        updated["top_negative_groups"] = "; ".join(f"{group}:{value:.4f}" for group, value in negatives)
        rows.append(updated)
    return pd.DataFrame(rows)


def save_case_plot(row: pd.Series, group_names: list[str], path: Path, top_n: int = 15) -> None:
    values = np.asarray([row[f"shap_{group}"] for group in group_names], dtype=float)
    order = np.argsort(np.abs(values))[::-1][:top_n]
    selected_groups = [group_names[idx] for idx in order][::-1]
    selected_values = values[order][::-1]
    colors = ["#A33D2D" if value > 0 else "#2D5DA3" for value in selected_values]
    plt.figure(figsize=(9, max(5, 0.35 * len(selected_groups))))
    plt.barh(selected_groups, selected_values, color=colors)
    plt.axvline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Grouped SHAP contribution to final probability")
    plt.title(
        f"{row['case_type']} | RecordID={int(row['RecordID'])} | "
        f"p={float(row['predicted_probability']):.3f} | y={int(row['true_label'])}"
    )
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def case_studies_markdown(case_df: pd.DataFrame) -> str:
    lines = [
        "# Case Studies Summary",
        "",
        "These explanations describe model behavior for final predicted probability. They are not causal claims.",
        "",
    ]
    for _, row in case_df.iterrows():
        lines.extend(
            [
                f"## {row['case_type']} / RecordID {int(row['RecordID'])}",
                "",
                f"- True label: `{int(row['true_label'])}`",
                f"- Predicted probability: `{float(row['predicted_probability']):.4f}`",
                f"- Base value: `{float(row['base_value']):.4f}`",
                f"- Main risk-increasing groups: `{row.get('top_positive_groups', '')}`",
                f"- Main risk-decreasing groups: `{row.get('top_negative_groups', '')}`",
                "- Interpretation note: grouped SHAP reflects associations learned by the model, not causal effects.",
                "",
            ]
        )
    return "\n".join(lines)


def save_feature_groups(path: Path, feature_groups: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feature_groups, ensure_ascii=False, indent=2), encoding="utf-8")


def _strip_known_suffix(column: str, suffixes: tuple[str, ...]) -> str:
    for suffix in suffixes:
        if column.endswith(suffix):
            return column[: -len(suffix)]
    return column


def _as_1d_shap_values(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 2:
        arr = arr[0]
    return arr.reshape(-1)
