from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.features.specs import TIME_SERIES_PARAMETERS


TARGET_COLUMN = "In-hospital_death"
STATIC_CONTINUOUS = ("Age", "Height", "Weight_admission")
STATIC_BINARY = ("Gender",)
ICUTYPE_VALUES = (1, 2, 3, 4)
DEFAULT_DYNAMIC_VARIABLES = tuple(variable for variable in TIME_SERIES_PARAMETERS if variable != "SpO2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare 48x1h harmonized sequence arrays for TCN/GRU-D. "
            "Multiple measurements inside one hour are aggregated by the last observed value."
        )
    )
    parser.add_argument(
        "--physionet-long-path",
        type=Path,
        default=Path("artifacts/processed/long_measurements.parquet"),
    )
    parser.add_argument(
        "--mimic-long-path",
        type=Path,
        default=Path("artifacts/mimic/processed/mimic_timeseries_long.parquet"),
    )
    parser.add_argument(
        "--harmonized-common-path",
        type=Path,
        default=Path("artifacts/harmonized_classical/processed/harmonized_common.parquet"),
    )
    parser.add_argument(
        "--split-path",
        type=Path,
        default=Path("artifacts/harmonized_classical/splits/harmonized_split.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/sequences/harmonized_48h_1h_last"),
    )
    parser.add_argument("--hours", type=int, default=48)
    parser.add_argument(
        "--dynamic-variables",
        nargs="*",
        default=list(DEFAULT_DYNAMIC_VARIABLES),
        help="Canonical dynamic variables to include. Defaults to PhysioNet/common variables.",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Use compressed NPZ. Smaller file, slower write/read.",
    )
    return parser.parse_args()


def load_record_table(common_path: Path, split_path: Path) -> pd.DataFrame:
    split = pd.read_csv(split_path)
    required_split = {"Source", "RecordID", "GlobalRecordID", "subject_id", "Split", TARGET_COLUMN}
    missing = required_split - set(split.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {sorted(missing)}")
    split = split[["Source", "RecordID", "GlobalRecordID", "subject_id", "Split", TARGET_COLUMN]]

    static_cols = ["Source", "RecordID", *STATIC_CONTINUOUS, *STATIC_BINARY, "ICUType"]
    common = pd.read_parquet(common_path, columns=static_cols)
    if "Source" not in common.columns:
        raise ValueError("harmonized_common must contain Source column.")
    common = common[static_cols].drop_duplicates(["Source", "RecordID"])

    records = split.merge(common, on=["Source", "RecordID"], how="left", validate="one_to_one")
    records = records.sort_values(["Split", "Source", "RecordID"]).reset_index(drop=True)
    if records[TARGET_COLUMN].isna().any():
        raise ValueError("Some records have missing target after split/common merge.")
    return records


def assign_hourly_last_values(
    values: np.ndarray,
    observed_mask: np.ndarray,
    long_df: pd.DataFrame,
    records: pd.DataFrame,
    variables: list[str],
    hours: int,
    source: str,
) -> dict[str, Any]:
    source_records = records[records["Source"] == source]
    record_to_index = dict(zip(source_records["RecordID"].astype(int), source_records.index))
    variable_to_index = {variable: index for index, variable in enumerate(variables)}

    if long_df.empty:
        return {"source": source, "rows_used": 0, "records_with_any_event": 0}

    long_df = long_df.copy()
    long_df = long_df[long_df["RecordID"].isin(record_to_index)]
    long_df = long_df[long_df["variable"].isin(variable_to_index)]
    long_df = long_df[(long_df["time_hours"] >= 0.0) & (long_df["time_hours"] < float(hours))]
    long_df = long_df[np.isfinite(long_df["value"].to_numpy(dtype=float, copy=False))]
    if long_df.empty:
        return {"source": source, "rows_used": 0, "records_with_any_event": 0}

    long_df["hour"] = np.floor(long_df["time_hours"].to_numpy(dtype=float)).astype(np.int16)
    long_df["_row_order"] = np.arange(len(long_df), dtype=np.int64)
    long_df = long_df.sort_values(["RecordID", "variable", "hour", "time_hours", "_row_order"])
    hourly = long_df.drop_duplicates(["RecordID", "variable", "hour"], keep="last")

    row_index = hourly["RecordID"].map(record_to_index).to_numpy(dtype=np.int64)
    hour_index = hourly["hour"].to_numpy(dtype=np.int64)
    variable_index = hourly["variable"].map(variable_to_index).to_numpy(dtype=np.int64)
    values[row_index, hour_index, variable_index] = hourly["value"].to_numpy(dtype=np.float32)
    observed_mask[row_index, hour_index, variable_index] = 1.0

    return {
        "source": source,
        "rows_used": int(len(hourly)),
        "records_with_any_event": int(hourly["RecordID"].nunique()),
    }


def load_physionet_long(path: Path, variables: list[str]) -> pd.DataFrame:
    columns = ["RecordID", "TimeHours", "Parameter", "Value"]
    df = pd.read_parquet(path, columns=columns)
    df = df.rename(
        columns={
            "TimeHours": "time_hours",
            "Parameter": "variable",
            "Value": "value",
        }
    )
    return df[df["variable"].isin(variables)]


def load_mimic_long(path: Path, variables: list[str]) -> pd.DataFrame:
    columns = ["RecordID", "time_hours", "variable", "value"]
    df = pd.read_parquet(path, columns=columns)
    return df[df["variable"].isin(variables)]


def compute_dynamic_statistics(
    values: np.ndarray,
    train_mask: np.ndarray,
    variables: list[str],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    means = np.zeros(len(variables), dtype=np.float32)
    stds = np.ones(len(variables), dtype=np.float32)
    rows: list[dict[str, Any]] = []
    train_values = values[train_mask]
    for index, variable in enumerate(variables):
        observed = train_values[:, :, index]
        observed = observed[np.isfinite(observed)]
        if len(observed) > 0:
            mean = float(np.mean(observed))
            std = float(np.std(observed))
            if not np.isfinite(std) or std < 1e-6:
                std = 1.0
        else:
            mean = 0.0
            std = 1.0
        means[index] = mean
        stds[index] = std
        rows.append(
            {
                "feature": variable,
                "train_observed_count": int(len(observed)),
                "train_mean": mean,
                "train_std": std,
            }
        )
    return means, stds, rows


def forward_fill_mean_impute_and_normalize(
    values: np.ndarray,
    train_means: np.ndarray,
    train_stds: np.ndarray,
) -> np.ndarray:
    filled = np.empty_like(values, dtype=np.float32)
    for feature_index in range(values.shape[2]):
        feature_frame = pd.DataFrame(values[:, :, feature_index])
        feature_filled = feature_frame.ffill(axis=1).fillna(float(train_means[feature_index])).to_numpy(
            dtype=np.float32
        )
        filled[:, :, feature_index] = (feature_filled - train_means[feature_index]) / train_stds[feature_index]
    return filled


def compute_deltas(observed_mask: np.ndarray) -> np.ndarray:
    deltas = np.zeros_like(observed_mask, dtype=np.float32)
    deltas[:, 0, :] = np.where(observed_mask[:, 0, :] > 0.0, 0.0, 1.0)
    for hour in range(1, observed_mask.shape[1]):
        deltas[:, hour, :] = np.where(observed_mask[:, hour, :] > 0.0, 0.0, deltas[:, hour - 1, :] + 1.0)
    return deltas


def build_static_channels(records: pd.DataFrame, train_mask: np.ndarray, hours: int) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    rows = len(records)
    channels: list[np.ndarray] = []
    names: list[str] = []
    metadata: dict[str, Any] = {"continuous": {}, "binary": {}, "icutype_values": list(ICUTYPE_VALUES)}

    for column in STATIC_CONTINUOUS:
        raw = pd.to_numeric(records[column], errors="coerce").to_numpy(dtype=np.float32)
        train_values = raw[train_mask]
        train_values = train_values[np.isfinite(train_values)]
        mean = float(np.mean(train_values)) if len(train_values) else 0.0
        std = float(np.std(train_values)) if len(train_values) else 1.0
        if not np.isfinite(std) or std < 1e-6:
            std = 1.0
        missing = ~np.isfinite(raw)
        normalized = (np.where(missing, mean, raw) - mean) / std
        channels.append(normalized.astype(np.float32))
        names.append(column)
        channels.append(missing.astype(np.float32))
        names.append(f"{column}_missing")
        metadata["continuous"][column] = {
            "train_mean": mean,
            "train_std": std,
            "missing_count": int(missing.sum()),
        }

    for column in STATIC_BINARY:
        raw = pd.to_numeric(records[column], errors="coerce").to_numpy(dtype=np.float32)
        train_values = raw[train_mask]
        train_values = train_values[np.isfinite(train_values)]
        fill_value = float(np.round(np.mean(train_values))) if len(train_values) else 0.0
        missing = ~np.isfinite(raw)
        filled = np.where(missing, fill_value, raw)
        channels.append(filled.astype(np.float32))
        names.append(column)
        channels.append(missing.astype(np.float32))
        names.append(f"{column}_missing")
        metadata["binary"][column] = {
            "train_fill_value": fill_value,
            "missing_count": int(missing.sum()),
        }

    icutype = pd.to_numeric(records["ICUType"], errors="coerce").to_numpy(dtype=np.float32)
    icutype_missing = ~np.isfinite(icutype)
    for value in ICUTYPE_VALUES:
        channels.append((icutype == float(value)).astype(np.float32))
        names.append(f"ICUType_{value}")
    channels.append(icutype_missing.astype(np.float32))
    names.append("ICUType_missing")
    metadata["icutype_missing_count"] = int(icutype_missing.sum())

    static_matrix = np.stack(channels, axis=1).astype(np.float32)
    repeated = np.repeat(static_matrix[:, None, :], hours, axis=1)
    if repeated.shape[0] != rows:
        raise AssertionError("Static channel row count mismatch.")
    return repeated, names, metadata


def save_outputs(
    output_dir: Path,
    arrays: dict[str, np.ndarray],
    records: pd.DataFrame,
    metadata: dict[str, Any],
    dynamic_stats: list[dict[str, Any]],
    compress: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "sequence_dataset.npz"
    if compress:
        np.savez_compressed(npz_path, **arrays)
    else:
        np.savez(npz_path, **arrays)

    index_columns = ["Source", "RecordID", "GlobalRecordID", "subject_id", "Split", TARGET_COLUMN]
    records[index_columns].to_csv(output_dir / "sequence_index.csv", index=False)
    pd.DataFrame(dynamic_stats).to_csv(output_dir / "dynamic_train_statistics.csv", index=False)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    variables = list(dict.fromkeys(args.dynamic_variables))
    records = load_record_table(args.harmonized_common_path, args.split_path)
    train_mask = records["Split"].eq("train").to_numpy()

    n_records = len(records)
    values = np.full((n_records, args.hours, len(variables)), np.nan, dtype=np.float32)
    observed_mask = np.zeros((n_records, args.hours, len(variables)), dtype=np.float32)

    physionet_long = load_physionet_long(args.physionet_long_path, variables)
    mimic_long = load_mimic_long(args.mimic_long_path, variables)
    source_summaries = [
        assign_hourly_last_values(values, observed_mask, physionet_long, records, variables, args.hours, "physionet"),
        assign_hourly_last_values(values, observed_mask, mimic_long, records, variables, args.hours, "mimic"),
    ]

    dynamic_means, dynamic_stds, dynamic_stats = compute_dynamic_statistics(values, train_mask, variables)
    dynamic_x = forward_fill_mean_impute_and_normalize(values, dynamic_means, dynamic_stds)
    dynamic_delta = compute_deltas(observed_mask)

    static_x, static_names, static_metadata = build_static_channels(records, train_mask, args.hours)
    static_mask = np.ones_like(static_x, dtype=np.float32)
    static_delta = np.zeros_like(static_x, dtype=np.float32)

    x = np.concatenate([dynamic_x, static_x], axis=2).astype(np.float32)
    mask = np.concatenate([observed_mask, static_mask], axis=2).astype(np.float32)
    delta = np.concatenate([dynamic_delta, static_delta], axis=2).astype(np.float32)
    feature_names = variables + static_names

    split_values = records["Split"].astype(str).to_numpy(dtype="<U8")
    source_values = records["Source"].astype(str).to_numpy(dtype="<U16")
    arrays = {
        "x": x,
        "mask": mask,
        "delta": delta,
        "y": records[TARGET_COLUMN].to_numpy(dtype=np.int64),
        "split": split_values,
        "source": source_values,
        "record_id": records["RecordID"].to_numpy(dtype=np.int64),
    }

    metadata = {
        "format_version": 1,
        "task": "in_hospital_mortality",
        "hours": args.hours,
        "binning": "floor(time_hours), one-hour bins [0, 48)",
        "within_hour_aggregation": "last observed value",
        "imputation": "forward-fill per patient/feature; pre-first and never-observed values filled with train observed mean",
        "normalization": "dynamic and continuous static features standardized with train-only observed statistics",
        "delta_definition": "hours since last observation; missing at first hour starts at 1",
        "feature_names": feature_names,
        "dynamic_variables": variables,
        "static_features": static_names,
        "source_summaries": source_summaries,
        "static_metadata": static_metadata,
        "split_counts": records["Split"].value_counts().to_dict(),
        "source_counts": records["Source"].value_counts().to_dict(),
        "positive_rate_by_split": records.groupby("Split")[TARGET_COLUMN].mean().to_dict(),
        "notes": [
            "TroponinI is present for PhysioNet and absent in MIMIC; missingness is represented by the mask.",
            "SpO2 is not included by default because it is MIMIC-only in the current harmonized setup.",
            "No test-set statistics are used for imputation or normalization.",
        ],
    }
    save_outputs(args.output_dir, arrays, records, metadata, dynamic_stats, args.compress)
    print(f"Saved sequence dataset to {args.output_dir / 'sequence_dataset.npz'}")
    print(f"Shape x={x.shape}, mask={mask.shape}, delta={delta.shape}")
    print(json.dumps({"split_counts": metadata["split_counts"], "source_summaries": source_summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
