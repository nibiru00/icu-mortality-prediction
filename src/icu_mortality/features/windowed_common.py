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

WINDOWS = {
    "p1": (0.0, 24.0),
    "p2": (24.0, 48.0),
}


def build_windowed_common_feature_table(
    long_df: pd.DataFrame,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        LOGGER.info("Loading cached two-window common feature table from %s", cache_path)
        return load_dataframe(cache_path)

    LOGGER.info("Building two-window common feature table")
    feature_df = _build_windowed_common_feature_table_vectorized(long_df)
    if cache_path is not None:
        LOGGER.info("Saving two-window common feature table to %s", cache_path)
        save_dataframe(feature_df, cache_path)
    return feature_df


def get_windowed_common_model_columns(feature_df: pd.DataFrame) -> list[str]:
    excluded = {"Set", "RecordID", TARGET_COLUMN, *LEAKAGE_COLUMNS}
    return [column for column in feature_df.columns if column not in excluded]


def _build_windowed_common_feature_table_vectorized(long_df: pd.DataFrame) -> pd.DataFrame:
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
    ts_df = ts_df[(ts_df["TimeHours"] >= 0.0) & (ts_df["TimeHours"] <= 48.0)]
    ts_df = ts_df.dropna(subset=["Value"]).sort_values(
        ["Set", "RecordID", "FeatureParameter", "TimeHours"]
    )
    ts_df["Window"] = np.where(ts_df["TimeHours"] < 24.0, "p1", "p2")

    group_keys = ["Set", "RecordID", "FeatureParameter", "Window"]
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
    n_episodes = len(episode_meta)
    n_parameters = len(feature_parameters)
    n_windows = len(WINDOWS)
    full_index = pd.MultiIndex.from_arrays(
        [
            np.repeat(episode_meta["Set"].to_numpy(), n_parameters * n_windows),
            np.repeat(episode_meta["RecordID"].to_numpy(), n_parameters * n_windows),
            np.tile(np.repeat(np.array(feature_parameters), n_windows), n_episodes),
            np.tile(np.array(list(WINDOWS)), n_episodes * n_parameters),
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
            columns=["FeatureParameter", "Window"],
            values=metric_name,
        )
        pivot_df.columns = [f"{parameter}_{window}_{metric_name}" for parameter, window in pivot_df.columns]
        wide_frames.append(pivot_df)

    ts_wide = pd.concat(wide_frames, axis=1).reset_index()
    return (
        episode_meta.merge(static_wide, on=["Set", "RecordID"], how="left")
        .merge(ts_wide, on=["Set", "RecordID"], how="left")
        .sort_values(["Set", "RecordID"])
        .reset_index(drop=True)
    )
