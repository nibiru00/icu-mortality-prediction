from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .specs import (
    SVM_ARTICLE_DESCRIPTOR_PARAMETERS,
    SVM_ARTICLE_DIRECT_TIME_SERIES,
    SVM_ARTICLE_MERGED_PARAMETERS,
    SVM_ARTICLE_PERIOD_STATS,
    SVM_ARTICLE_TIME_SERIES,
    get_svm_article_feature_names,
)


@dataclass(slots=True)
class ArticleNormalizationParams:
    lower_clip: float
    upper_clip: float
    weights: np.ndarray


class ArticleVariableNormalizer:
    def __init__(self) -> None:
        self.params_: dict[str, ArticleNormalizationParams] = {}

    def fit(self, descriptors: pd.DataFrame, time_series: pd.DataFrame) -> "ArticleVariableNormalizer":
        for variable_name in ("Age", "Gender", "Height"):
            values = descriptors[variable_name].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                continue
            self.params_[variable_name] = _fit_single_variable(values)

        for variable_name in SVM_ARTICLE_TIME_SERIES:
            values = (
                time_series.loc[time_series["ArticleParameter"] == variable_name, "Value"]
                .dropna()
                .to_numpy(dtype=float)
            )
            if len(values) == 0:
                continue
            self.params_[variable_name] = _fit_single_variable(values)
        return self

    def transform_values(self, variable_name: str, values: np.ndarray) -> np.ndarray:
        if variable_name not in self.params_:
            return np.zeros_like(values, dtype=float)
        params = self.params_[variable_name]
        clipped = np.clip(values, params.lower_clip, params.upper_clip)
        regressors = np.column_stack(
            [np.ones(len(clipped), dtype=float), clipped, np.log1p(clipped)]
        )
        return regressors @ params.weights

    def transform_scalar(self, variable_name: str, value: float | int | np.floating) -> float:
        if pd.isna(value):
            return 0.0
        arr = np.asarray([float(value)], dtype=float)
        return float(self.transform_values(variable_name, arr)[0])


def _fit_single_variable(values: np.ndarray) -> ArticleNormalizationParams:
    values = np.sort(np.asarray(values, dtype=float))
    quantiles = (np.arange(1, len(values) + 1, dtype=float) - 0.5) / len(values)
    lower_index = int(np.argmax(quantiles > 0.01))
    upper_index = int(len(values) - np.argmax((quantiles < 0.99)[::-1]) - 1)
    lower_clip = float(values[lower_index])
    upper_clip = float(values[upper_index])

    selected_values = values[lower_index : upper_index + 1]
    selected_quantiles = quantiles[lower_index : upper_index + 1]
    regressors = np.column_stack(
        [
            np.ones(len(selected_values), dtype=float),
            selected_values,
            np.log1p(selected_values),
        ]
    )
    targets = norm.ppf(selected_quantiles) / 3.0
    weights = np.linalg.lstsq(regressors, targets, rcond=None)[0]
    return ArticleNormalizationParams(
        lower_clip=lower_clip,
        upper_clip=upper_clip,
        weights=np.asarray(weights, dtype=float),
    )


def build_article_inputs(
    long_df: pd.DataFrame,
    record_ids: np.ndarray | list[int] | pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    record_ids = np.asarray(record_ids, dtype=int)
    subset = long_df[long_df["RecordID"].isin(record_ids)].copy()
    subset = subset.sort_values(["RecordID", "TimeHours", "Parameter"]).reset_index(drop=True)

    static_rows = subset[subset["TimeHours"] == 0.0]
    descriptors = (
        static_rows[static_rows["Parameter"].isin(SVM_ARTICLE_DESCRIPTOR_PARAMETERS)]
        .sort_values(["RecordID", "Parameter"])
        .groupby(["RecordID", "Parameter"], sort=True)["Value"]
        .first()
        .unstack()
        .reindex(record_ids)
    )

    ts = subset[(subset["TimeHours"] <= 48.0) & subset["Value"].notna()].copy()
    ts["ArticleParameter"] = pd.NA

    for merged_name, original_names in SVM_ARTICLE_MERGED_PARAMETERS.items():
        ts.loc[ts["Parameter"].isin(original_names), "ArticleParameter"] = merged_name

    passthrough_mask = ts["Parameter"].isin(SVM_ARTICLE_DIRECT_TIME_SERIES)
    ts.loc[passthrough_mask, "ArticleParameter"] = ts.loc[passthrough_mask, "Parameter"]

    weight_mask = (ts["Parameter"] == "Weight") & (ts["TimeHours"] > 0.0)
    ts.loc[weight_mask, "ArticleParameter"] = "Weight"
    ts = ts[ts["ArticleParameter"].notna()]

    urine_rows = (
        ts.loc[ts["ArticleParameter"] == "Urine", ["RecordID", "TimeHours", "Value"]]
        .sort_values(["RecordID", "TimeHours"])
        .copy()
    )
    if not urine_rows.empty:
        urine_rows["Value"] = urine_rows.groupby("RecordID", sort=False)["Value"].cumsum()
        urine_rows["ArticleParameter"] = "CumUrine"
        cum_urine_rows = urine_rows[["RecordID", "TimeHours", "ArticleParameter", "Value"]]
        ts = pd.concat(
            [ts[["RecordID", "TimeHours", "ArticleParameter", "Value"]], cum_urine_rows],
            ignore_index=True,
        )
    else:
        ts = ts[["RecordID", "TimeHours", "ArticleParameter", "Value"]]

    ts = ts.sort_values(["RecordID", "ArticleParameter", "TimeHours"]).reset_index(drop=True)
    return descriptors, ts


def build_article_feature_matrix(
    long_df: pd.DataFrame,
    record_ids: np.ndarray | list[int] | pd.Series,
    normalizer: ArticleVariableNormalizer,
) -> pd.DataFrame:
    record_ids = np.asarray(record_ids, dtype=int)
    descriptors, ts = build_article_inputs(long_df, record_ids)
    feature_rows: list[dict[str, float | int]] = []

    ts_groups = {record_id: group for record_id, group in ts.groupby("RecordID", sort=True)}

    for record_id in record_ids:
        descriptor_row = descriptors.loc[record_id] if record_id in descriptors.index else pd.Series(dtype=float)
        feature_row: dict[str, float | int] = {"RecordID": int(record_id)}
        for variable_name in ("Age", "Gender", "Height"):
            raw_value = descriptor_row.get(variable_name, np.nan)
            feature_row[variable_name] = normalizer.transform_scalar(variable_name, raw_value)

        icu_type = descriptor_row.get("ICUType", np.nan)
        for category in (1, 2, 3, 4):
            feature_row[f"ICUType_{category}"] = float(icu_type == category) if not pd.isna(icu_type) else 0.0

        patient_ts = ts_groups.get(int(record_id), pd.DataFrame(columns=["ArticleParameter", "TimeHours", "Value"]))
        for variable_name in SVM_ARTICLE_TIME_SERIES:
            variable_df = patient_ts[patient_ts["ArticleParameter"] == variable_name]
            transformed = _summarize_article_variable(variable_df, variable_name, normalizer)
            feature_row.update(transformed)

        feature_rows.append(feature_row)

    feature_df = pd.DataFrame(feature_rows).set_index("RecordID")
    expected = get_svm_article_feature_names()
    missing_expected = [column for column in expected if column not in feature_df.columns]
    for column in missing_expected:
        feature_df[column] = 0.0
    feature_df = feature_df[expected]
    return feature_df


def _summarize_article_variable(
    variable_df: pd.DataFrame,
    variable_name: str,
    normalizer: ArticleVariableNormalizer,
) -> dict[str, float]:
    output: dict[str, float] = {}
    if variable_df.empty:
        for period in ("p1", "p2"):
            for stat_name in SVM_ARTICLE_PERIOD_STATS:
                output[f"{variable_name}_{period}_{stat_name}"] = 0.0
        return output

    values = normalizer.transform_values(variable_name, variable_df["Value"].to_numpy(dtype=float))
    variable_df = variable_df.assign(NormalizedValue=values)
    period1 = variable_df[variable_df["TimeHours"] < 24.0]
    period2 = variable_df[(variable_df["TimeHours"] >= 24.0) & (variable_df["TimeHours"] <= 48.0)]

    if period1.empty and not period2.empty:
        period1 = period2
    if period2.empty and not period1.empty:
        period2 = period1

    for period_name, period_df in (("p1", period1), ("p2", period2)):
        if period_df.empty:
            stats = {"min": 0.0, "mean": 0.0, "max": 0.0}
        else:
            normalized_values = period_df["NormalizedValue"].to_numpy(dtype=float)
            stats = {
                "min": float(np.min(normalized_values)),
                "mean": float(np.mean(normalized_values)),
                "max": float(np.max(normalized_values)),
            }
        for stat_name, stat_value in stats.items():
            output[f"{variable_name}_{period_name}_{stat_name}"] = stat_value
    return output
