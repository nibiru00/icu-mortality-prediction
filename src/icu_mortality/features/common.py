from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .specs import (
    COMMON_AGGREGATIONS,
    COMMON_STATIC_RENAME,
    LEAKAGE_COLUMNS,
    STATIC_PARAMETERS,
    TARGET_COLUMN,
    TIME_SERIES_PARAMETERS,
)
from ..utils.io import load_dataframe, save_dataframe

LOGGER = logging.getLogger(__name__)


def build_common_feature_table(
    long_df: pd.DataFrame,
    cache_path: Path | None = None,
    include_slope: bool = False,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        LOGGER.info("Loading cached common feature table from %s", cache_path)
        return load_dataframe(cache_path)

    if include_slope:
        LOGGER.warning("Slope features requested; falling back to slower row-wise builder.")
        common_df = _build_common_feature_table_rowwise(long_df, include_slope=True)
    else:
        common_df = _build_common_feature_table_vectorized(long_df)

    if cache_path is not None:
        LOGGER.info("Saving common feature table to %s", cache_path)
        save_dataframe(common_df, cache_path)
    return common_df


def _build_common_feature_table_vectorized(long_df: pd.DataFrame) -> pd.DataFrame:
    episode_meta = (
        long_df[["Set", "RecordID", *LEAKAGE_COLUMNS, TARGET_COLUMN]]
        .drop_duplicates(subset=["Set", "RecordID"])
        .sort_values(["Set", "RecordID"])
        .reset_index(drop=True)
    )

    static_df = long_df[
        (long_df["TimeHours"] == 0.0) & (long_df["Parameter"].isin(STATIC_PARAMETERS))
    ][["Set", "RecordID", "Parameter", "Value"]].copy()
    static_df = static_df.sort_values(["Set", "RecordID", "Parameter"])
    static_wide = (
        static_df.groupby(["Set", "RecordID", "Parameter"], sort=True)["Value"]
        .first()
        .unstack()
    )
    static_wide = static_wide.rename(columns=COMMON_STATIC_RENAME)
    for static_name in [COMMON_STATIC_RENAME.get(name, name) for name in STATIC_PARAMETERS]:
        if static_name not in static_wide.columns:
            static_wide[static_name] = np.nan
        static_wide[f"{static_name}_missing"] = static_wide[static_name].isna().astype(float)
    static_wide = static_wide.reset_index()

    ts_df = long_df[long_df["Parameter"].isin(TIME_SERIES_PARAMETERS)][
        ["Set", "RecordID", "Parameter", "TimeHours", "Value"]
    ].copy()
    ts_df["FeatureParameter"] = ts_df["Parameter"]
    ts_df.loc[(ts_df["Parameter"] == "Weight") & (ts_df["TimeHours"] > 0.0), "FeatureParameter"] = "Weight_ts"
    ts_df = ts_df[~((ts_df["Parameter"] == "Weight") & (ts_df["TimeHours"] == 0.0))]
    ts_df = ts_df.dropna(subset=["Value"]).sort_values(["Set", "RecordID", "FeatureParameter", "TimeHours"])

    group_keys = ["Set", "RecordID", "FeatureParameter"]
    grouped = ts_df.groupby(group_keys, sort=True)["Value"]
    stats_df = grouped.agg(
        median="median",
        mean="mean",
        min="min",
        max="max",
        std=lambda s: float(np.std(s.to_numpy(dtype=float), ddof=0)) if len(s) > 1 else 0.0,
        count="count",
    )
    first_df = grouped.first().rename("first")
    last_df = grouped.last().rename("last")
    stats_df = stats_df.join(first_df).join(last_df)

    feature_parameters = [parameter if parameter != "Weight" else "Weight_ts" for parameter in TIME_SERIES_PARAMETERS]
    full_index = pd.MultiIndex.from_arrays(
        [
            np.repeat(episode_meta["Set"].to_numpy(), len(feature_parameters)),
            np.repeat(episode_meta["RecordID"].to_numpy(), len(feature_parameters)),
            np.tile(np.array(feature_parameters), len(episode_meta)),
        ],
        names=group_keys,
    )
    stats_df = stats_df.reindex(full_index).reset_index()
    stats_df["count"] = stats_df["count"].fillna(0.0)
    stats_df["missing"] = (stats_df["count"] == 0).astype(float)

    wide_frames = []
    for metric_name in (*COMMON_AGGREGATIONS, "missing"):
        pivot_df = stats_df.pivot(
            index=["Set", "RecordID"],
            columns="FeatureParameter",
            values=metric_name,
        )
        pivot_df.columns = [f"{column}_{metric_name}" for column in pivot_df.columns]
        wide_frames.append(pivot_df)

    ts_wide = pd.concat(wide_frames, axis=1).reset_index()
    common_df = (
        episode_meta.merge(static_wide, on=["Set", "RecordID"], how="left")
        .merge(ts_wide, on=["Set", "RecordID"], how="left")
        .sort_values(["Set", "RecordID"])
        .reset_index(drop=True)
    )
    return common_df


def _build_common_feature_table_rowwise(long_df: pd.DataFrame, include_slope: bool) -> pd.DataFrame:
    patient_groups = list(long_df.groupby(["Set", "RecordID"], sort=True))
    rows: list[dict[str, float | int | str]] = []
    for (set_name, record_id), patient_df in patient_groups:
        patient_df = patient_df.sort_values(["TimeHours", "Parameter"])
        episode_row: dict[str, float | int | str] = {"Set": set_name, "RecordID": int(record_id)}

        static_df = patient_df[patient_df["TimeHours"] == 0.0]
        for static_name in STATIC_PARAMETERS:
            output_name = COMMON_STATIC_RENAME.get(static_name, static_name)
            parameter_values = static_df.loc[static_df["Parameter"] == static_name, "Value"].dropna()
            value = float(parameter_values.iloc[0]) if not parameter_values.empty else np.nan
            episode_row[output_name] = value
            episode_row[f"{output_name}_missing"] = float(pd.isna(value))

        for leakage_name in LEAKAGE_COLUMNS:
            leakage_values = patient_df[leakage_name].dropna()
            episode_row[leakage_name] = float(leakage_values.iloc[0]) if not leakage_values.empty else np.nan
        target_values = patient_df[TARGET_COLUMN].dropna()
        episode_row[TARGET_COLUMN] = int(target_values.iloc[0]) if not target_values.empty else np.nan

        for parameter in TIME_SERIES_PARAMETERS:
            parameter_df = patient_df.loc[patient_df["Parameter"] == parameter, ["TimeHours", "Parameter", "Value"]]
            if parameter == "Weight":
                parameter_df = parameter_df[parameter_df["TimeHours"] > 0.0]
                prefix = "Weight_ts"
            else:
                prefix = parameter
            summary = _summarize_parameter(parameter_df, include_slope=include_slope)
            for agg_name in COMMON_AGGREGATIONS:
                episode_row[f"{prefix}_{agg_name}"] = summary[agg_name]
            episode_row[f"{prefix}_missing"] = summary["missing"]
            if include_slope:
                episode_row[f"{prefix}_slope"] = summary["slope"]
        rows.append(episode_row)

    return pd.DataFrame(rows).sort_values(["Set", "RecordID"]).reset_index(drop=True)


def _summarize_parameter(parameter_df: pd.DataFrame, include_slope: bool) -> dict[str, float]:
    valid_df = parameter_df.dropna(subset=["Value"]).sort_values(["TimeHours", "Parameter"])
    summary: dict[str, float] = {
        "median": np.nan,
        "first": np.nan,
        "last": np.nan,
        "mean": np.nan,
        "min": np.nan,
        "max": np.nan,
        "std": np.nan,
        "count": 0.0,
        "missing": 1.0,
    }
    if valid_df.empty:
        if include_slope:
            summary["slope"] = np.nan
        return summary

    values = valid_df["Value"].to_numpy(dtype=float)
    times = valid_df["TimeHours"].to_numpy(dtype=float)
    summary.update(
        {
            "median": float(np.median(values)),
            "first": float(values[0]),
            "last": float(values[-1]),
            "mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "std": float(np.std(values, ddof=0)) if len(values) > 1 else 0.0,
            "count": float(len(values)),
            "missing": 0.0,
        }
    )
    if include_slope:
        summary["slope"] = _linear_slope(times, values)
    return summary


def _linear_slope(times: np.ndarray, values: np.ndarray) -> float:
    if len(values) < 2 or np.allclose(times, times[0]):
        return np.nan
    coef = np.polyfit(times, values, deg=1)
    return float(coef[0])


def get_common_model_columns(common_df: pd.DataFrame) -> list[str]:
    excluded = {"Set", "RecordID", TARGET_COLUMN, *LEAKAGE_COLUMNS}
    return [column for column in common_df.columns if column not in excluded]
