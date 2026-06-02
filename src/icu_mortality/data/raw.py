from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..features.specs import LEAKAGE_COLUMNS, TARGET_COLUMN
from ..utils.io import load_dataframe, save_dataframe

LOGGER = logging.getLogger(__name__)

SET_TO_DIR = {"A": "set-a", "B": "set-b", "C": "set-c"}
SET_TO_OUTCOME = {"A": "Outcomes-a.txt", "B": "Outcomes-b.txt", "C": "Outcomes-c.txt"}


def parse_time_to_hours(value: str) -> float:
    hours, minutes = value.split(":")
    return int(hours) + int(minutes) / 60.0


def load_outcomes(root: Path, subset: str) -> pd.DataFrame:
    outcome_path = root / SET_TO_OUTCOME[subset]
    outcomes = pd.read_csv(outcome_path)
    outcomes["Set"] = subset
    return outcomes


def build_long_measurement_table(
    root: Path,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        LOGGER.info("Loading cached long measurement table from %s", cache_path)
        return load_dataframe(cache_path)

    frames: list[pd.DataFrame] = []
    for subset, folder_name in SET_TO_DIR.items():
        folder = root / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Subset folder not found: {folder}")
        patient_files = sorted(folder.glob("*.txt"))
        LOGGER.info("Reading %s patient files from %s", len(patient_files), folder)
        for file_path in tqdm(patient_files, desc=f"Loading {subset}", unit="file"):
            patient_df = pd.read_csv(file_path)
            patient_df["Set"] = subset
            patient_df["RecordID"] = int(file_path.stem)
            patient_df["Value"] = pd.to_numeric(patient_df["Value"], errors="coerce")
            patient_df.loc[patient_df["Value"] == -1, "Value"] = np.nan
            patient_df["TimeHours"] = patient_df["Time"].map(parse_time_to_hours)
            frames.append(
                patient_df[["Set", "RecordID", "Time", "TimeHours", "Parameter", "Value"]]
            )

    long_df = pd.concat(frames, ignore_index=True)
    outcome_frames = [load_outcomes(root, subset) for subset in ("A", "B", "C")]
    outcomes = pd.concat(outcome_frames, ignore_index=True)
    long_df = long_df.merge(
        outcomes[["Set", "RecordID", *LEAKAGE_COLUMNS, TARGET_COLUMN]],
        on=["Set", "RecordID"],
        how="left",
    )
    long_df = long_df.sort_values(["Set", "RecordID", "TimeHours", "Parameter"]).reset_index(drop=True)

    if cache_path is not None:
        LOGGER.info("Saving long measurement table to %s", cache_path)
        save_dataframe(long_df, cache_path)
    return long_df
