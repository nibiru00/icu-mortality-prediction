from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import load_config
from icu_mortality.evaluation.metrics import find_best_threshold_min_se_ppv
from icu_mortality.evaluation.protocol import fit_final_model, summarize_stage
from icu_mortality.features.specs import (
    COMMON_AGGREGATIONS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    TIME_SERIES_PARAMETERS,
)
from icu_mortality.models.catboost_model import build_catboost_estimator
from icu_mortality.models.logistic import build_logistic_estimator
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.models.svm_glm import ArticleSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_json, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_harmonized_classical_experiments")

SERVICE_COLUMNS = {
    "Set",
    "Split",
    "Source",
    "RecordID",
    "GlobalRecordID",
    "subject_id",
    TARGET_COLUMN,
    *LEAKAGE_COLUMNS,
}

MIMIC_ICUTYPE_MAP = {
    "CCU": 1.0,
    "CVICU/CSRU-like": 2.0,
    "MICU": 3.0,
    "SICU/TSICU": 4.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Optuna-tuned LogReg/CatBoost and fixed SVM+GLM protocols on "
            "PhysioNet, MIMIC, and harmonized PhysioNet+MIMIC feature spaces."
        )
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "harmonized_classical",
    )
    parser.add_argument(
        "--physionet-common",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "processed" / "common_features.parquet",
    )
    parser.add_argument(
        "--physionet-long",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "processed" / "long_measurements.parquet",
    )
    parser.add_argument(
        "--mimic-long",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_timeseries_long.parquet",
    )
    parser.add_argument(
        "--mimic-static",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_static_features.parquet",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("logistic", "catboost", "svm_glm", "svm_common_glm"),
        default=("logistic", "catboost", "svm_glm", "svm_common_glm"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("physionet", "mimic", "harmonized"),
        default=("physionet", "mimic", "harmonized"),
    )
    parser.add_argument("--logistic-trials", type=int, default=30)
    parser.add_argument("--catboost-trials", type=int, default=20)
    parser.add_argument("--physionet-val-fraction", type=float, default=0.15)
    parser.add_argument("--mimic-val-fraction", type=float, default=0.15)
    parser.add_argument("--mimic-test-fraction", type=float, default=0.15)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--force-rebuild-features", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = make_paths(args.output_dir)
    configure_logging(paths["logs"] / "pipeline.log")
    set_global_seed(config.random_seed)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    LOGGER.info("Loading/building feature spaces")
    physio_common = load_physionet_common(args.physionet_common)
    mimic_common = build_or_load_mimic_common(
        mimic_long_path=args.mimic_long,
        mimic_static_path=args.mimic_static,
        cache_path=paths["processed"] / "mimic_common_features.parquet",
        force=args.force_rebuild_features,
    )
    physio_common, mimic_common, harmonized_common = align_feature_spaces(physio_common, mimic_common)
    save_dataframe(physio_common, paths["processed"] / "physionet_common_aligned.parquet")
    save_dataframe(mimic_common, paths["processed"] / "mimic_common_aligned.parquet")
    save_dataframe(harmonized_common, paths["processed"] / "harmonized_common.parquet")

    LOGGER.info("Creating frozen splits")
    physio_split = create_physionet_split(
        physio_common,
        val_fraction=args.physionet_val_fraction,
        random_state=config.random_seed,
    )
    mimic_split = create_mimic_split(
        mimic_common,
        val_fraction=args.mimic_val_fraction,
        test_fraction=args.mimic_test_fraction,
        random_state=config.random_seed,
    )
    harmonized_split = pd.concat([physio_split, mimic_split], ignore_index=True)
    save_dataframe(physio_split, paths["splits"] / "physionet_split.csv")
    save_dataframe(mimic_split, paths["splits"] / "mimic_split.csv")
    save_dataframe(harmonized_split, paths["splits"] / "harmonized_split.csv")
    write_split_summary(paths["splits"] / "split_summary.json", physio_split, mimic_split, harmonized_split)

    article_longs = {
        "physionet": pd.read_parquet(args.physionet_long) if args.physionet_long.exists() else None,
        "mimic": build_or_load_mimic_article_long(
            mimic_long_path=args.mimic_long,
            mimic_static_path=args.mimic_static,
            cache_path=paths["processed"] / "mimic_article_long.parquet",
            force=args.force_rebuild_features,
        ),
    }
    article_longs["harmonized"] = pd.concat(
        [article_longs["physionet"], article_longs["mimic"]],
        ignore_index=True,
    )

    dataset_frames = {
        "physionet": physio_common.merge(
            physio_split[["Source", "RecordID", "Split"]],
            on=["Source", "RecordID"],
            how="inner",
        ),
        "mimic": mimic_common.merge(
            mimic_split[["Source", "RecordID", "Split"]],
            on=["Source", "RecordID"],
            how="inner",
        ),
        "harmonized": harmonized_common.merge(
            harmonized_split[["Source", "RecordID", "Split"]],
            on=["Source", "RecordID"],
            how="inner",
        ),
    }

    final_rows: list[dict[str, Any]] = []
    for dataset_name in args.datasets:
        dataset_df = dataset_frames[dataset_name].copy()
        feature_columns = get_model_feature_columns(dataset_df, dataset_name)
        save_text(paths["feature_lists"] / f"{dataset_name}_features.txt", "\n".join(feature_columns) + "\n")

        for model_name in args.models:
            if dataset_name == "physionet" and model_name in {"svm_glm", "svm_common_glm"}:
                LOGGER.info("Skipping %s/%s: already covered by the main PhysioNet experiment.", dataset_name, model_name)
                continue
            output_prefix = f"{dataset_name}_{model_name}"
            if args.skip_existing and (paths["metrics"] / f"{output_prefix}_test_metrics.json").exists():
                LOGGER.info("Skipping existing result: %s", output_prefix)
                continue
            LOGGER.info("Running dataset=%s model=%s n_features=%s", dataset_name, model_name, len(feature_columns))
            row_block = run_dataset_model_protocol(
                config=config,
                paths=paths,
                dataset_name=dataset_name,
                model_name=model_name,
                dataset_df=dataset_df,
                feature_columns=feature_columns,
                article_long_df=article_longs[dataset_name],
                logistic_trials=args.logistic_trials,
                catboost_trials=args.catboost_trials,
                cv_splits=args.cv_splits,
            )
            final_rows.extend(row_block)

    final_metrics_path = paths["metrics"] / "final_metrics.csv"
    existing = pd.read_csv(final_metrics_path) if final_metrics_path.exists() and args.skip_existing else pd.DataFrame()
    final_metrics = pd.concat([existing, pd.DataFrame(final_rows)], ignore_index=True)
    if not final_metrics.empty:
        final_metrics = final_metrics.drop_duplicates(
            subset=["dataset", "model", "test_scope"],
            keep="last",
        )
    save_dataframe(final_metrics, final_metrics_path)
    write_markdown_summary(paths["docs"] / "harmonized_classical_experiments_summary.md", final_metrics)
    LOGGER.info("Finished. Final metrics: %s", final_metrics_path)


def make_paths(output_dir: Path) -> dict[str, Path]:
    paths = {
        "base": output_dir,
        "processed": output_dir / "processed",
        "splits": output_dir / "splits",
        "optuna": output_dir / "optuna",
        "models": output_dir / "models",
        "oof": output_dir / "oof",
        "test_predictions": output_dir / "test_predictions",
        "metrics": output_dir / "metrics",
        "configs": output_dir / "configs",
        "feature_lists": output_dir / "feature_lists",
        "docs": output_dir / "docs",
        "logs": output_dir / "logs",
    }
    for path in paths.values():
        ensure_directory(path)
    return paths


def load_physionet_common(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["Source"] = "physionet"
    df["GlobalRecordID"] = "physionet_" + df["RecordID"].astype(str)
    df["subject_id"] = df["RecordID"].astype(str)
    return df


def build_or_load_mimic_common(
    mimic_long_path: Path,
    mimic_static_path: Path,
    cache_path: Path,
    force: bool,
) -> pd.DataFrame:
    if cache_path.exists() and not force:
        LOGGER.info("Loading cached MIMIC common features: %s", cache_path)
        return pd.read_parquet(cache_path)

    LOGGER.info("Building MIMIC common features from %s", mimic_long_path)
    static = pd.read_parquet(mimic_static_path).copy()
    static["Set"] = "MIMIC"
    static["Source"] = "mimic"
    static["GlobalRecordID"] = "mimic_" + static["RecordID"].astype(str)
    static["subject_id"] = static["subject_id"].astype(str)
    static["Gender"] = static["Gender"].map({"F": 0.0, "M": 1.0}).astype(float)
    static["ICUType"] = static["ICUType"].map(MIMIC_ICUTYPE_MAP).astype(float)
    static["SAPS-I"] = np.nan
    static["SOFA"] = np.nan
    static["Length_of_stay"] = np.nan
    static["Survival"] = np.nan

    episode_meta = static[
        [
            "Set",
            "Source",
            "GlobalRecordID",
            "subject_id",
            "RecordID",
            "SAPS-I",
            "SOFA",
            "Length_of_stay",
            "Survival",
            TARGET_COLUMN,
            "Age",
            "Gender",
            "Height",
            "ICUType",
            "Weight_admission",
        ]
    ].copy()
    for column in ["Age", "Gender", "Height", "ICUType", "Weight_admission"]:
        episode_meta[f"{column}_missing"] = episode_meta[column].isna().astype(float)

    long_df = pd.read_parquet(
        mimic_long_path,
        columns=["RecordID", "time_hours", "variable", "value"],
    )
    long_df = long_df.rename(
        columns={
            "time_hours": "TimeHours",
            "variable": "Parameter",
            "value": "Value",
        }
    )
    long_df = long_df[(long_df["TimeHours"] >= 0.0) & (long_df["TimeHours"] <= 48.0)].copy()
    long_df["FeatureParameter"] = long_df["Parameter"]
    long_df.loc[
        (long_df["Parameter"] == "Weight") & (long_df["TimeHours"] > 0.0),
        "FeatureParameter",
    ] = "Weight_ts"
    long_df = long_df[~((long_df["Parameter"] == "Weight") & (long_df["TimeHours"] == 0.0))]
    feature_parameters = [
        parameter if parameter != "Weight" else "Weight_ts"
        for parameter in TIME_SERIES_PARAMETERS
        if parameter != "TroponinI"
    ]
    long_df = long_df[long_df["FeatureParameter"].isin(feature_parameters)].dropna(subset=["Value"])
    long_df = long_df.sort_values(["RecordID", "FeatureParameter", "TimeHours"])

    grouped = long_df.groupby(["RecordID", "FeatureParameter"], sort=True)["Value"]
    stats = grouped.agg(
        median="median",
        mean="mean",
        min="min",
        max="max",
        std=lambda s: float(np.std(s.to_numpy(dtype=float), ddof=0)) if len(s) > 1 else 0.0,
        count="count",
    )
    stats = stats.join(grouped.first().rename("first")).join(grouped.last().rename("last"))
    full_index = pd.MultiIndex.from_product(
        [episode_meta["RecordID"].to_numpy(), feature_parameters],
        names=["RecordID", "FeatureParameter"],
    )
    stats = stats.reindex(full_index).reset_index()
    stats["count"] = stats["count"].fillna(0.0)
    stats["missing"] = (stats["count"] == 0).astype(float)

    wide_frames = []
    for metric_name in (*COMMON_AGGREGATIONS, "missing"):
        pivot = stats.pivot(index="RecordID", columns="FeatureParameter", values=metric_name)
        pivot.columns = [f"{column}_{metric_name}" for column in pivot.columns]
        wide_frames.append(pivot)
    ts_wide = pd.concat(wide_frames, axis=1).reset_index()

    common = episode_meta.merge(ts_wide, on="RecordID", how="left").sort_values("RecordID").reset_index(drop=True)
    save_dataframe(common, cache_path)
    return common


def build_or_load_mimic_article_long(
    mimic_long_path: Path,
    mimic_static_path: Path,
    cache_path: Path,
    force: bool,
) -> pd.DataFrame:
    if cache_path.exists() and not force:
        LOGGER.info("Loading cached MIMIC article-style long table: %s", cache_path)
        return pd.read_parquet(cache_path)

    static = pd.read_parquet(mimic_static_path).copy()
    static["Gender"] = static["Gender"].map({"F": 0.0, "M": 1.0}).astype(float)
    static["ICUType"] = static["ICUType"].map(MIMIC_ICUTYPE_MAP).astype(float)
    static_rows = []
    for _, row in static.iterrows():
        for parameter, value in (
            ("Age", row.get("Age")),
            ("Gender", row.get("Gender")),
            ("Height", row.get("Height")),
            ("ICUType", row.get("ICUType")),
            ("Weight", row.get("Weight_admission")),
        ):
            static_rows.append(
                {
                    "Set": "MIMIC",
                    "RecordID": int(row["RecordID"]),
                    "TimeHours": 0.0,
                    "Parameter": parameter,
                    "Value": value,
                    TARGET_COLUMN: int(row[TARGET_COLUMN]),
                }
            )
    dynamic = pd.read_parquet(
        mimic_long_path,
        columns=["RecordID", "time_hours", "variable", "value"],
    ).rename(
        columns={
            "time_hours": "TimeHours",
            "variable": "Parameter",
            "value": "Value",
        }
    )
    dynamic = dynamic[(dynamic["TimeHours"] >= 0.0) & (dynamic["TimeHours"] <= 48.0)].copy()
    dynamic = dynamic.merge(static[["RecordID", TARGET_COLUMN]], on="RecordID", how="left")
    dynamic["Set"] = "MIMIC"
    article_long = pd.concat(
        [
            pd.DataFrame(static_rows),
            dynamic[["Set", "RecordID", "TimeHours", "Parameter", "Value", TARGET_COLUMN]],
        ],
        ignore_index=True,
    )
    save_dataframe(article_long, cache_path)
    return article_long


def align_feature_spaces(
    physio_common: pd.DataFrame,
    mimic_common: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for column in physio_common.columns:
        if column not in mimic_common.columns:
            mimic_common[column] = missing_default_for_column(column)
    for column in mimic_common.columns:
        if column not in physio_common.columns:
            physio_common[column] = missing_default_for_column(column)
    ordered = list(dict.fromkeys(list(physio_common.columns) + list(mimic_common.columns)))
    physio_common = physio_common[ordered].copy()
    mimic_common = mimic_common[ordered].copy()
    harmonized = pd.concat([physio_common, mimic_common], ignore_index=True)
    return physio_common, mimic_common, harmonized


def missing_default_for_column(column: str) -> Any:
    if column.endswith("_count"):
        return 0.0
    if column.endswith("_missing"):
        return 1.0
    if column in LEAKAGE_COLUMNS:
        return np.nan
    return np.nan


def create_physionet_split(df: pd.DataFrame, val_fraction: float, random_state: int) -> pd.DataFrame:
    split = df[["Source", "RecordID", "GlobalRecordID", "subject_id", TARGET_COLUMN, "ICUType", "Set"]].copy()
    split["Split"] = "test"
    dev_mask = split["Set"].isin(["A", "B"])
    dev = split[dev_mask].reset_index()
    strata = make_strata(dev[TARGET_COLUMN], dev["ICUType"])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=random_state)
    train_idx, val_idx = next(splitter.split(np.zeros(len(dev)), strata))
    split.loc[dev.loc[train_idx, "index"], "Split"] = "train"
    split.loc[dev.loc[val_idx, "index"], "Split"] = "val"
    split.loc[split["Set"] == "C", "Split"] = "test"
    return split.drop(columns=["Set"])

# def create_physionet_split_cv(df: pd.DataFrame, val_fraction: float, random_state: int) -> pd.DataFrame:



def create_mimic_split(
    df: pd.DataFrame,
    val_fraction: float,
    test_fraction: float,
    random_state: int,
) -> pd.DataFrame:
    subject = (
        df.groupby("subject_id", sort=True)
        .agg(
            y_any=(TARGET_COLUMN, "max"),
            ICUType=("ICUType", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else np.nan),
        )
        .reset_index()
    )
    strata = make_strata(subject["y_any"], subject["ICUType"])
    train_subjects, temp_subjects = stratified_subject_split(
        subject,
        strata,
        test_size=val_fraction + test_fraction,
        random_state=random_state,
    )
    temp = subject[subject["subject_id"].isin(temp_subjects)].reset_index(drop=True)
    temp_strata = make_strata(temp["y_any"], temp["ICUType"])
    val_relative = val_fraction / (val_fraction + test_fraction)
    val_subjects, test_subjects = stratified_subject_split(
        temp,
        temp_strata,
        test_size=1.0 - val_relative,
        random_state=random_state + 1,
    )

    split = df[["Source", "RecordID", "GlobalRecordID", "subject_id", TARGET_COLUMN, "ICUType"]].copy()
    split["Split"] = np.select(
        [
            split["subject_id"].isin(train_subjects),
            split["subject_id"].isin(val_subjects),
            split["subject_id"].isin(test_subjects),
        ],
        ["train", "val", "test"],
        default="ERROR",
    )
    if (split["Split"] == "ERROR").any():
        raise AssertionError("Some MIMIC records were not assigned to a split.")
    assert_no_subject_overlap(split)
    return split


def stratified_subject_split(
    subject_df: pd.DataFrame,
    strata: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[set[str], set[str]]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    try:
        first_idx, second_idx = next(splitter.split(np.zeros(len(subject_df)), strata))
    except ValueError:
        LOGGER.warning("Falling back to target-only subject stratification.")
        first_idx, second_idx = next(splitter.split(np.zeros(len(subject_df)), subject_df["y_any"]))
    return set(subject_df.iloc[first_idx]["subject_id"]), set(subject_df.iloc[second_idx]["subject_id"])


def make_strata(y: pd.Series | np.ndarray, icu_type: pd.Series | np.ndarray) -> pd.Series:
    y_series = pd.Series(y).astype(int).astype(str)
    icu_series = pd.Series(icu_type).fillna("missing").astype(str)
    raw = y_series + "_" + icu_series
    counts = raw.value_counts()
    rare = raw.map(counts) < 2
    raw.loc[rare] = y_series.loc[rare]
    return raw


def assert_no_subject_overlap(split: pd.DataFrame) -> None:
    by_split = {
        split_name: set(group["subject_id"].astype(str))
        for split_name, group in split.groupby("Split")
    }
    for left_name, left_values in by_split.items():
        for right_name, right_values in by_split.items():
            if left_name >= right_name:
                continue
            overlap = left_values & right_values
            if overlap:
                raise AssertionError(f"Subject leakage between {left_name} and {right_name}: {len(overlap)} subjects")


def write_split_summary(path: Path, *splits: pd.DataFrame) -> None:
    summary: dict[str, Any] = {}
    names = ["physionet", "mimic", "harmonized"]
    for name, split in zip(names, splits, strict=True):
        rows = []
        for split_name, group in split.groupby("Split", sort=True):
            rows.append(
                {
                    "split": split_name,
                    "n_records": int(len(group)),
                    "n_subjects": int(group["subject_id"].nunique()),
                    "n_positive": int(group[TARGET_COLUMN].sum()),
                    "positive_rate": float(group[TARGET_COLUMN].mean()),
                    "source_counts": dict(Counter(group["Source"])),
                }
            )
        summary[name] = rows
    save_json(path, summary)


def get_model_feature_columns(df: pd.DataFrame, dataset_name: str) -> list[str]:
    columns = [column for column in df.columns if column not in SERVICE_COLUMNS]
    columns = [
        column
        for column in columns
        if not (
            column.endswith("_x")
            or column.endswith("_y")
            or "RecordID" in column
            or column == "subject_id"
        )
    ]
    if dataset_name in {"mimic", "harmonized"}:
        columns = [column for column in columns if not column.startswith("TroponinI_")]
    forbidden = set(columns) & SERVICE_COLUMNS
    if forbidden:
        raise AssertionError(f"Forbidden feature columns: {sorted(forbidden)}")
    return columns


def run_dataset_model_protocol(
    config,
    paths: dict[str, Path],
    dataset_name: str,
    model_name: str,
    dataset_df: pd.DataFrame,
    feature_columns: list[str],
    article_long_df: pd.DataFrame | None,
    logistic_trials: int,
    catboost_trials: int,
    cv_splits: int,
) -> list[dict[str, Any]]:
    train_df = dataset_df[dataset_df["Split"] == "train"].reset_index(drop=True)
    val_df = dataset_df[dataset_df["Split"] == "val"].reset_index(drop=True)
    dev_df = dataset_df[dataset_df["Split"].isin(["train", "val"])].reset_index(drop=True)
    test_df = dataset_df[dataset_df["Split"] == "test"].reset_index(drop=True)
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"Dataset {dataset_name} has an empty train/val/test split.")

    best_params = fixed_params_for_model(model_name, config)
    if model_name == "logistic":
        optuna_path = paths["optuna"] / f"{dataset_name}_{model_name}_trials.csv"
        if optuna_path.exists():
            best_params = best_params_from_optuna_csv(optuna_path, model_name)
            LOGGER.info("Loaded existing Optuna best params from %s: %s", optuna_path, best_params)
        else:
            best_params, study_df = tune_logistic(
                train_df[feature_columns],
                train_df[TARGET_COLUMN].to_numpy(dtype=int),
                val_df[feature_columns],
                val_df[TARGET_COLUMN].to_numpy(dtype=int),
                n_trials=logistic_trials,
                random_state=config.random_seed,
            )
            save_dataframe(study_df, optuna_path)
    elif model_name == "catboost":
        optuna_path = paths["optuna"] / f"{dataset_name}_{model_name}_trials.csv"
        if optuna_path.exists():
            best_params = best_params_from_optuna_csv(optuna_path, model_name)
            LOGGER.info("Loaded existing Optuna best params from %s: %s", optuna_path, best_params)
        else:
            best_params, study_df = tune_catboost(
                config,
                train_df[feature_columns],
                train_df[TARGET_COLUMN].to_numpy(dtype=int),
                val_df[feature_columns],
                val_df[TARGET_COLUMN].to_numpy(dtype=int),
                n_trials=catboost_trials,
                random_state=config.random_seed,
            )
            save_dataframe(study_df, optuna_path)

    estimator_factory, X_dev, X_test = make_estimator_and_inputs(
        config=config,
        model_name=model_name,
        feature_columns=feature_columns,
        dev_df=dev_df,
        test_df=test_df,
        article_long_df=article_long_df,
    )
    y_dev = dev_df[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)
    groups_dev = dev_df["subject_id"].astype(str).to_numpy()
    record_ids_dev = dev_df["RecordID"].to_numpy(dtype=int)
    record_ids_test = test_df["RecordID"].to_numpy(dtype=int)

    oof_splits = make_oof_splits(
        y=y_dev,
        groups=groups_dev,
        n_splits=cv_splits,
        random_state=config.random_seed,
    )
    oof_probabilities = make_oof_predictions(X_dev, y_dev, oof_splits, estimator_factory, best_params)
    threshold_info = find_best_threshold_min_se_ppv(y_dev, oof_probabilities)
    final_model = fit_final_model(X_dev, y_dev, estimator_factory, best_params)
    test_probabilities = final_model.predict_proba(X_test)[:, 1]

    dev_metrics, dev_curves = summarize_stage(y_dev, oof_probabilities, threshold_info["threshold"], record_ids_dev)
    test_metrics, test_curves = summarize_stage(y_test, test_probabilities, threshold_info["threshold"], record_ids_test)

    prefix = f"{dataset_name}_{model_name}"
    persist_outputs(
        paths=paths,
        prefix=prefix,
        dataset_name=dataset_name,
        model_name=model_name,
        best_params=best_params,
        feature_columns=feature_columns,
        threshold_info=threshold_info,
        final_model=final_model,
        dev_df=dev_df,
        test_df=test_df,
        oof_probabilities=oof_probabilities,
        test_probabilities=test_probabilities,
        dev_metrics=dev_metrics,
        test_metrics=test_metrics,
        dev_curves=dev_curves,
        test_curves=test_curves,
    )

    rows = [
        metrics_row(
            dataset_name=dataset_name,
            model_name=model_name,
            test_scope="pooled" if dataset_name == "harmonized" else dataset_name,
            n_features=len(feature_columns),
            n_train=len(train_df),
            n_val=len(val_df),
            n_dev=len(dev_df),
            n_test=len(test_df),
            metrics=test_metrics,
            threshold=threshold_info["threshold"],
            best_params=best_params,
        )
    ]
    if dataset_name == "harmonized":
        for source_name, source_test in test_df.groupby("Source", sort=True):
            mask = test_df["Source"].to_numpy() == source_name
            source_metrics, _ = summarize_stage(
                source_test[TARGET_COLUMN].to_numpy(dtype=int),
                test_probabilities[mask],
                threshold_info["threshold"],
                source_test["RecordID"].to_numpy(dtype=int),
            )
            save_json(paths["metrics"] / f"{prefix}_test_{source_name}_metrics.json", source_metrics)
            rows.append(
                metrics_row(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    test_scope=source_name,
                    n_features=len(feature_columns),
                    n_train=len(train_df),
                    n_val=len(val_df),
                    n_dev=len(dev_df),
                    n_test=len(source_test),
                    metrics=source_metrics,
                    threshold=threshold_info["threshold"],
                    best_params=best_params,
                )
            )
    return rows


def tune_logistic(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
    random_state: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        params["solver"] = "lbfgs" if params["penalty"] == "l2" else "liblinear"
        model = build_logistic_estimator(X_train, params)
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, probability))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    best_params["solver"] = "lbfgs" if best_params["penalty"] == "l2" else "liblinear"
    return best_params, study.trials_dataframe()


def tune_catboost(
    config,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
    random_state: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "auto_class_weights": trial.suggest_categorical("auto_class_weights", [None, "Balanced"]),
        }
        model = build_catboost_estimator(
            params=params,
            iterations=config.catboost.iterations,
            eval_fraction=config.cv.catboost_eval_fraction,
            early_stopping_rounds=config.catboost.early_stopping_rounds,
            loss_function=config.catboost.loss_function,
            random_state=random_state,
        )
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, probability))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), study.trials_dataframe()


def best_params_from_optuna_csv(path: Path, model_name: str) -> dict[str, Any]:
    trials = pd.read_csv(path)
    complete = trials[trials["state"] == "COMPLETE"].copy()
    if complete.empty:
        raise ValueError(f"No COMPLETE Optuna trials found in {path}")
    best = complete.sort_values("value", ascending=False).iloc[0]
    if model_name == "logistic":
        penalty = str(best["params_penalty"])
        params = {
            "penalty": penalty,
            "C": float(best["params_C"]),
            "class_weight": none_if_nan(best.get("params_class_weight")),
            "solver": "lbfgs" if penalty == "l2" else "liblinear",
        }
        return params
    if model_name == "catboost":
        return {
            "depth": int(best["params_depth"]),
            "learning_rate": float(best["params_learning_rate"]),
            "l2_leaf_reg": float(best["params_l2_leaf_reg"]),
            "auto_class_weights": none_if_nan(best.get("params_auto_class_weights")),
        }
    raise ValueError(model_name)


def none_if_nan(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if pd.isna(value):
        return None
    return value


def fixed_params_for_model(model_name: str, config) -> dict[str, Any]:
    if model_name == "logistic":
        return {"penalty": "l2", "C": 1.0, "class_weight": None}
    if model_name == "catboost":
        return {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 10.0, "auto_class_weights": "Balanced"}
    if model_name in {"svm_glm", "svm_common_glm"}:
        return {}
    raise ValueError(model_name)


def make_estimator_and_inputs(
    config,
    model_name: str,
    feature_columns: list[str],
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    article_long_df: pd.DataFrame | None,
) -> tuple[Callable[[dict[str, Any]], Any], Any, Any]:
    if model_name == "logistic":
        return (
            lambda params: build_logistic_estimator(dev_df[feature_columns], params),
            dev_df[feature_columns],
            test_df[feature_columns],
        )
    if model_name == "catboost":
        return (
            lambda params: build_catboost_estimator(
                params=params,
                iterations=config.catboost.iterations,
                eval_fraction=config.cv.catboost_eval_fraction,
                early_stopping_rounds=config.catboost.early_stopping_rounds,
                loss_function=config.catboost.loss_function,
                random_state=config.random_seed,
            ),
            dev_df[feature_columns],
            test_df[feature_columns],
        )
    if model_name == "svm_common_glm":
        return (
            lambda _: CommonSpaceSVMGLMClassifier(
                nus=config.svm_glm.nus,
                gammas=config.svm_glm.gammas,
                degree=config.svm_glm.degree,
                coef0=config.svm_glm.coef0,
                meta_cv_splits=config.cv.svm_meta_cv_splits,
                random_state=config.random_seed,
                cache_size=config.svm_glm.cache_size,
            ),
            dev_df[feature_columns],
            test_df[feature_columns],
        )
    if model_name == "svm_glm":
        if article_long_df is None:
            raise ValueError("Article-style SVM requires article_long_df.")
        return (
            lambda _: ArticleSVMGLMClassifier(
                long_df=article_long_df,
                nus=config.svm_glm.nus,
                gammas=config.svm_glm.gammas,
                degree=config.svm_glm.degree,
                coef0=config.svm_glm.coef0,
                meta_cv_splits=config.cv.svm_meta_cv_splits,
                random_state=config.random_seed,
                cache_size=config.svm_glm.cache_size,
            ),
            dev_df["RecordID"],
            test_df["RecordID"],
        )
    raise ValueError(model_name)


def make_oof_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    has_repeated_groups = len(np.unique(groups)) < len(groups)
    if has_repeated_groups:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(splitter.split(np.zeros(len(y)), y, groups))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(np.zeros(len(y)), y))


def make_oof_predictions(
    X: Any,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    estimator_factory: Callable[[dict[str, Any]], Any],
    params: dict[str, Any],
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for fold_id, (train_idx, valid_idx) in enumerate(cv_splits, start=1):
        LOGGER.info("OOF fold %s/%s: train=%s valid=%s", fold_id, len(cv_splits), len(train_idx), len(valid_idx))
        estimator = estimator_factory(params)
        estimator.fit(subset_rows(X, train_idx), y[train_idx])
        oof[valid_idx] = estimator.predict_proba(subset_rows(X, valid_idx))[:, 1]
    return oof


def subset_rows(X: Any, indices: np.ndarray) -> Any:
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[indices]
    return X[indices]


def persist_outputs(
    paths: dict[str, Path],
    prefix: str,
    dataset_name: str,
    model_name: str,
    best_params: dict[str, Any],
    feature_columns: list[str],
    threshold_info: dict[str, float],
    final_model: Any,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_probabilities: np.ndarray,
    test_probabilities: np.ndarray,
    dev_metrics: dict[str, float],
    test_metrics: dict[str, float],
    dev_curves: dict[str, pd.DataFrame],
    test_curves: dict[str, pd.DataFrame],
) -> None:
    joblib.dump(final_model, paths["models"] / f"{prefix}.joblib")
    save_dataframe(
        dev_df[["Source", "GlobalRecordID", "RecordID", "subject_id", "Split", TARGET_COLUMN]].assign(
            oof_probability=oof_probabilities
        ),
        paths["oof"] / f"{prefix}_oof_predictions.csv",
    )
    save_dataframe(
        test_df[["Source", "GlobalRecordID", "RecordID", "subject_id", "Split", TARGET_COLUMN]].assign(
            probability=test_probabilities
        ),
        paths["test_predictions"] / f"{prefix}_test_predictions.csv",
    )
    save_json(paths["metrics"] / f"{prefix}_dev_metrics.json", dev_metrics)
    save_json(paths["metrics"] / f"{prefix}_test_metrics.json", test_metrics)
    save_json(paths["metrics"] / f"{prefix}_threshold.json", threshold_info)
    save_json(paths["configs"] / f"{prefix}.json", {
        "dataset": dataset_name,
        "model": model_name,
        "best_params": serializable(best_params),
        "n_features": len(feature_columns),
        "feature_columns": feature_columns,
        "threshold_selection": threshold_info,
        "note": "Hyperparameters selected on train/val; threshold selected only from development OOF predictions.",
    })
    for curve_name, curve_df in dev_curves.items():
        save_dataframe(curve_df, paths["metrics"] / f"{prefix}_dev_{curve_name}.csv")
    for curve_name, curve_df in test_curves.items():
        save_dataframe(curve_df, paths["metrics"] / f"{prefix}_test_{curve_name}.csv")


def metrics_row(
    dataset_name: str,
    model_name: str,
    test_scope: str,
    n_features: int,
    n_train: int,
    n_val: int,
    n_dev: int,
    n_test: int,
    metrics: dict[str, float],
    threshold: float,
    best_params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "model": model_name,
        "test_scope": test_scope,
        "n_features": n_features,
        "n_train": n_train,
        "n_val": n_val,
        "n_dev": n_dev,
        "n_test": n_test,
        "positive_rate": metrics["positive_rate"],
        "random_auprc": metrics["random_auprc"],
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "auprc_lift": metrics["auprc_lift"],
        "brier": metrics["brier_score"],
        "event1": metrics["event1_score"],
        "event2": metrics["event2_score"],
        "selected_threshold": threshold,
        "best_params": json.dumps(serializable(best_params), ensure_ascii=False),
    }


def serializable(payload: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for key, value in payload.items():
        if isinstance(value, np.generic):
            output[key] = value.item()
        else:
            output[key] = value
    return output


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_markdown_summary(path: Path, metrics_df: pd.DataFrame) -> None:
    if metrics_df.empty:
        save_text(path, "# Harmonized Classical Experiments\n\nNo completed metrics yet.\n")
        return
    display = metrics_df.copy()
    for column in ["positive_rate", "auroc", "auprc", "random_auprc", "auprc_lift", "brier", "event1", "event2"]:
        display[column] = display[column].map(lambda x: f"{x:.6f}")
    columns = [
        "dataset",
        "model",
        "test_scope",
        "n_train",
        "n_val",
        "n_test",
        "positive_rate",
        "auroc",
        "auprc",
        "random_auprc",
        "auprc_lift",
        "brier",
        "event1",
        "event2",
    ]
    text = "\n".join(
        [
            "# Harmonized Classical Experiments",
            "",
            "Гиперпараметры LogReg и CatBoost подбирались Optuna отдельно для каждого датасета.",
            "Порог для threshold-based метрик выбирался только по OOF predictions на development части.",
            "MIMIC split сделан по `subject_id`, чтобы госпитализации одного пациента не попадали в разные splits.",
            "",
            display[columns].to_markdown(index=False),
            "",
        ]
    )
    save_text(path, text)


if __name__ == "__main__":
    main()
