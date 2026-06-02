from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import load_config
from icu_mortality.evaluation.metrics import find_best_threshold_min_se_ppv
from icu_mortality.evaluation.protocol import evaluate_candidates, summarize_stage
from icu_mortality.features.specs import (
    COMMON_AGGREGATIONS,
    LEAKAGE_COLUMNS,
    STATIC_PARAMETERS,
    TARGET_COLUMN,
    TIME_SERIES_PARAMETERS,
)
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_json, save_text, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_mimic_svm_common_window_oof_comparison")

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "MIMIC robustness experiment: compare common-space SVM+GLM 48h aggregation "
            "with two 24h windows using identical group-aware OOF folds on MIMIC train+val."
        )
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument(
        "--mimic-48h-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "harmonized_classical" / "processed" / "mimic_common_aligned.parquet",
    )
    parser.add_argument(
        "--mimic-long-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_timeseries_long.parquet",
    )
    parser.add_argument(
        "--mimic-static-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_static_features.parquet",
    )
    parser.add_argument(
        "--mimic-split-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "harmonized_classical" / "splits" / "mimic_split.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mimic_svm_common_window_oof_comparison",
    )
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--force-rebuild-features", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_global_seed(config.random_seed)
    paths = _make_output_paths(args.output_dir)
    configure_logging(paths["logs"] / "pipeline.log")

    split = pd.read_csv(args.mimic_split_path)
    split["Source"] = "mimic"
    dev_split = split[split["Split"].isin(["train", "val"])].copy()
    if dev_split.empty:
        raise ValueError("MIMIC development split is empty.")

    LOGGER.info("Loading 48h MIMIC common features")
    mimic_48h = _load_mimic_48h_features(args.mimic_48h_path, split)
    dev_48h = (
        mimic_48h[mimic_48h["Split"].isin(["train", "val"])]
        .sort_values("RecordID")
        .reset_index(drop=True)
    )

    LOGGER.info("Loading/building two-window MIMIC common features")
    two24h_path = paths["processed"] / "mimic_windowed_common_features.parquet"
    if two24h_path.exists() and not args.force_rebuild_features:
        LOGGER.info("Loading cached two-window MIMIC features from %s", two24h_path)
        mimic_two24h = pd.read_parquet(two24h_path)
    else:
        mimic_two24h = _build_mimic_two24h_features(
            mimic_long_path=args.mimic_long_path,
            mimic_static_path=args.mimic_static_path,
            split=split,
            selected_record_ids=set(dev_split["RecordID"].astype(int)),
        )
        save_dataframe(mimic_two24h, two24h_path)
    dev_two24h = (
        mimic_two24h[mimic_two24h["Split"].isin(["train", "val"])]
        .sort_values("RecordID")
        .reset_index(drop=True)
    )
    _assert_aligned_dev(dev_48h, dev_two24h)
    if dev_48h["Split"].eq("test").any() or dev_two24h["Split"].eq("test").any():
        raise AssertionError("MIMIC test leaked into OOF development frame.")

    y_dev = dev_48h[TARGET_COLUMN].to_numpy(dtype=int)
    groups = dev_48h["subject_id"].astype(str).to_numpy()
    record_ids = dev_48h["RecordID"].to_numpy(dtype=int)
    cv_splits = _make_group_oof_splits(
        y=y_dev,
        groups=groups,
        n_splits=config.cv.n_splits,
        random_state=config.random_seed,
    )
    _save_fold_assignments(paths["folds"] / "shared_group_oof_folds.csv", dev_48h, cv_splits)

    feature_48h = _mimic_feature_columns(dev_48h)
    feature_two24h = _mimic_feature_columns(dev_two24h)
    save_text(paths["feature_lists"] / "mimic_svm_common_glm_48h_features.txt", "\n".join(feature_48h) + "\n")
    save_text(
        paths["feature_lists"] / "mimic_svm_common_glm_two24h_features.txt",
        "\n".join(feature_two24h) + "\n",
    )
    LOGGER.info("48h features: %s; two24h features: %s", len(feature_48h), len(feature_two24h))

    estimator_factory = _make_svm_common_factory(config)
    results: dict[str, dict[str, Any]] = {}
    for model_key, frame, feature_columns in [
        ("mimic_svm_common_glm_48h", dev_48h, feature_48h),
        ("mimic_svm_common_glm_two24h", dev_two24h, feature_two24h),
    ]:
        LOGGER.info("Running OOF evaluation for %s", model_key)
        best, evaluations = evaluate_candidates(
            X=frame[feature_columns],
            y=y_dev,
            candidates=[{}],
            cv_splits=cv_splits,
            estimator_factory=estimator_factory,
            selection_metric=config.svm_glm.selection_metric,
        )
        threshold_info = find_best_threshold_min_se_ppv(y_dev, best.oof_probabilities)
        metrics, curves = summarize_stage(
            y_true=y_dev,
            probabilities=best.oof_probabilities,
            threshold=threshold_info["threshold"],
            record_ids=record_ids,
        )
        _save_oof_outputs(
            paths=paths,
            model_key=model_key,
            dev_frame=dev_48h,
            probabilities=best.oof_probabilities,
            threshold_info=threshold_info,
            metrics=metrics,
            curves=curves,
            evaluations=evaluations,
        )
        results[model_key] = {
            "probabilities": best.oof_probabilities,
            "threshold": threshold_info["threshold"],
            "metrics": metrics,
            "n_features": len(feature_columns),
        }

    full_metrics = _make_metrics_table(results)
    save_dataframe(full_metrics, paths["metrics"] / "oof_metrics.csv")
    comparison = _paired_bootstrap(
        y_true=y_dev,
        record_ids=record_ids,
        p_48h=results["mimic_svm_common_glm_48h"]["probabilities"],
        p_two24h=results["mimic_svm_common_glm_two24h"]["probabilities"],
        threshold_48h=float(results["mimic_svm_common_glm_48h"]["threshold"]),
        threshold_two24h=float(results["mimic_svm_common_glm_two24h"]["threshold"]),
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )
    save_dataframe(comparison["samples"], paths["bootstrap"] / "bootstrap_samples.csv")
    save_dataframe(comparison["summary"], paths["bootstrap"] / "bootstrap_summary.csv")

    run_config = {
        "protocol": "mimic_dev_oof_common_space_svm_glm_48h_vs_two24h",
        "role": "robustness_check_for_window_choice_hypothesis",
        "mimic_test_used": False,
        "development_splits": ["train", "val"],
        "n_development": int(len(dev_48h)),
        "n_subjects": int(dev_48h["subject_id"].nunique()),
        "positive_rate": float(np.mean(y_dev)),
        "n_positive": int(y_dev.sum()),
        "n_features_48h": int(len(feature_48h)),
        "n_features_two24h": int(len(feature_two24h)),
        "cv": {
            "n_splits": config.cv.n_splits,
            "splitter": "StratifiedGroupKFold",
            "group": "subject_id",
            "random_state": config.random_seed,
            "svm_meta_cv_splits": config.cv.svm_meta_cv_splits,
        },
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_random_state": args.random_state,
        "threshold_48h": float(results["mimic_svm_common_glm_48h"]["threshold"]),
        "threshold_two24h": float(results["mimic_svm_common_glm_two24h"]["threshold"]),
    }
    save_json(paths["base"] / "run_config.json", run_config)
    _write_report(
        paths["docs"] / "mimic_svm_common_window_oof_comparison.md",
        full_metrics=full_metrics,
        bootstrap_summary=comparison["summary"],
        run_config=run_config,
    )

    LOGGER.info("Finished. Metrics saved to %s", paths["metrics"] / "oof_metrics.csv")
    print(full_metrics.to_string(index=False))
    print(comparison["summary"].to_string(index=False))


def _make_output_paths(output_dir: Path) -> dict[str, Path]:
    paths = {
        "base": output_dir,
        "processed": output_dir / "processed",
        "oof": output_dir / "oof",
        "metrics": output_dir / "metrics",
        "bootstrap": output_dir / "bootstrap",
        "feature_lists": output_dir / "feature_lists",
        "folds": output_dir / "folds",
        "docs": output_dir / "docs",
        "logs": output_dir / "logs",
    }
    for path in paths.values():
        ensure_directory(path)
    return paths


def _load_mimic_48h_features(path: Path, split: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    if "Source" not in df.columns:
        df["Source"] = "mimic"
    df["Source"] = "mimic"
    split_cols = split[["Source", "RecordID", "Split"]].copy()
    if "Split" in df.columns:
        df = df.drop(columns=["Split"])
    df = df.merge(split_cols, on=["Source", "RecordID"], how="inner", validate="one_to_one")
    df["RecordID"] = df["RecordID"].astype(int)
    return df


def _build_mimic_two24h_features(
    mimic_long_path: Path,
    mimic_static_path: Path,
    split: pd.DataFrame,
    selected_record_ids: set[int],
) -> pd.DataFrame:
    static = pd.read_parquet(mimic_static_path).copy()
    static = static[static["RecordID"].astype(int).isin(selected_record_ids)].copy()
    split_subset = split[split["RecordID"].astype(int).isin(selected_record_ids)][
        ["Source", "RecordID", "GlobalRecordID", "subject_id", "Split", TARGET_COLUMN, "ICUType"]
    ].copy()
    static = static.drop(columns=[TARGET_COLUMN, "ICUType"], errors="ignore")
    meta = split_subset.merge(static, on=["RecordID", "subject_id"], how="left", validate="one_to_one")
    meta["Set"] = "MIMIC"
    meta["Gender"] = meta["Gender"].map({"F": 0.0, "M": 1.0}).astype(float)
    meta["SAPS-I"] = np.nan
    meta["SOFA"] = np.nan
    meta["Length_of_stay"] = np.nan
    meta["Survival"] = np.nan
    meta = meta[
        [
            "Set",
            "Source",
            "GlobalRecordID",
            "subject_id",
            "RecordID",
            "Split",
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
        meta[f"{column}_missing"] = meta[column].isna().astype(float)

    long_df = pd.read_parquet(
        mimic_long_path,
        columns=["RecordID", "time_hours", "variable", "value"],
    )
    long_df = long_df[long_df["RecordID"].astype(int).isin(selected_record_ids)].rename(
        columns={"time_hours": "TimeHours", "variable": "Parameter", "value": "Value"}
    )
    long_df = long_df[(long_df["TimeHours"] >= 0.0) & (long_df["TimeHours"] <= 48.0)].copy()
    long_df["FeatureParameter"] = long_df["Parameter"]
    long_df.loc[(long_df["Parameter"] == "Weight") & (long_df["TimeHours"] > 0.0), "FeatureParameter"] = "Weight_ts"
    long_df = long_df[~((long_df["Parameter"] == "Weight") & (long_df["TimeHours"] == 0.0))]

    feature_parameters = [
        parameter if parameter != "Weight" else "Weight_ts"
        for parameter in TIME_SERIES_PARAMETERS
        if parameter != "TroponinI"
    ]
    long_df = long_df[long_df["FeatureParameter"].isin(feature_parameters)].dropna(subset=["Value"])
    long_df = long_df.sort_values(["RecordID", "FeatureParameter", "TimeHours"])
    long_df["Window"] = np.where(long_df["TimeHours"] < 24.0, "p1", "p2")

    grouped = long_df.groupby(["RecordID", "FeatureParameter", "Window"], sort=True)["Value"]
    stats = grouped.agg(
        median="median",
        mean="mean",
        min="min",
        max="max",
        std=lambda s: float(np.std(s.to_numpy(dtype=float), ddof=0)) if len(s) > 1 else 0.0,
        count="count",
    )
    stats = stats.join(grouped.first().rename("first")).join(grouped.last().rename("last"))

    windows = ("p1", "p2")
    full_index = pd.MultiIndex.from_product(
        [meta["RecordID"].to_numpy(dtype=int), feature_parameters, windows],
        names=["RecordID", "FeatureParameter", "Window"],
    )
    stats = stats.reindex(full_index).reset_index()
    stats["count"] = stats["count"].fillna(0.0)
    stats["missing"] = (stats["count"] == 0).astype(float)

    wide_frames = []
    for metric_name in (*COMMON_AGGREGATIONS, "missing"):
        pivot = stats.pivot(index="RecordID", columns=["FeatureParameter", "Window"], values=metric_name)
        pivot.columns = [f"{parameter}_{window}_{metric_name}" for parameter, window in pivot.columns]
        wide_frames.append(pivot)
    ts_wide = pd.concat(wide_frames, axis=1).reset_index()
    return meta.merge(ts_wide, on="RecordID", how="left").sort_values("RecordID").reset_index(drop=True)


def _mimic_feature_columns(df: pd.DataFrame) -> list[str]:
    columns = [column for column in df.columns if column not in SERVICE_COLUMNS]
    columns = [
        column
        for column in columns
        if not (
            column.endswith("_x")
            or column.endswith("_y")
            or "RecordID" in column
            or column == "subject_id"
            or column.startswith("TroponinI_")
        )
    ]
    forbidden = set(columns) & SERVICE_COLUMNS
    if forbidden:
        raise AssertionError(f"Forbidden feature columns: {sorted(forbidden)}")
    return columns


def _make_group_oof_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def _assert_aligned_dev(dev_48h: pd.DataFrame, dev_two24h: pd.DataFrame) -> None:
    key_columns = ["RecordID", "subject_id", "Split", TARGET_COLUMN]
    left = dev_48h[key_columns].reset_index(drop=True).copy()
    right = dev_two24h[key_columns].reset_index(drop=True).copy()
    for frame in (left, right):
        frame["RecordID"] = frame["RecordID"].astype(int)
        frame["subject_id"] = frame["subject_id"].astype(str)
        frame["Split"] = frame["Split"].astype(str)
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
    if len(left) != len(right) or not np.array_equal(left.to_numpy(dtype=object), right.to_numpy(dtype=object)):
        raise AssertionError("48h and two24h MIMIC development rows are not aligned.")


def _save_fold_assignments(path: Path, dev_df: pd.DataFrame, cv_splits: list[tuple[np.ndarray, np.ndarray]]) -> None:
    assignments = pd.DataFrame(
        {
            "RecordID": dev_df["RecordID"].to_numpy(dtype=int),
            "subject_id": dev_df["subject_id"].astype(str).to_numpy(),
            "Split": dev_df["Split"].astype(str).to_numpy(),
            TARGET_COLUMN: dev_df[TARGET_COLUMN].to_numpy(dtype=int),
            "fold": -1,
        }
    )
    for fold_id, (_, valid_idx) in enumerate(cv_splits, start=1):
        assignments.loc[valid_idx, "fold"] = fold_id
    if (assignments["fold"] < 0).any():
        raise AssertionError("Some development rows were not assigned to an OOF fold.")
    save_dataframe(assignments, path)


def _make_svm_common_factory(config):
    return lambda _: CommonSpaceSVMGLMClassifier(
        nus=config.svm_glm.nus,
        gammas=config.svm_glm.gammas,
        degree=config.svm_glm.degree,
        coef0=config.svm_glm.coef0,
        meta_cv_splits=config.cv.svm_meta_cv_splits,
        random_state=config.random_seed,
        cache_size=config.svm_glm.cache_size,
    )


def _save_oof_outputs(
    paths: dict[str, Path],
    model_key: str,
    dev_frame: pd.DataFrame,
    probabilities: np.ndarray,
    threshold_info: dict[str, float],
    metrics: dict[str, float],
    curves: dict[str, pd.DataFrame],
    evaluations: list[Any],
) -> None:
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": dev_frame["RecordID"].to_numpy(dtype=int),
                "subject_id": dev_frame["subject_id"].astype(str).to_numpy(),
                "Split": dev_frame["Split"].astype(str).to_numpy(),
                TARGET_COLUMN: dev_frame[TARGET_COLUMN].to_numpy(dtype=int),
                "oof_probability": probabilities,
            }
        ),
        paths["oof"] / f"{model_key}_oof_predictions.csv",
    )
    save_json(paths["metrics"] / f"{model_key}_threshold.json", {"threshold_selection": threshold_info})
    save_json(paths["metrics"] / f"{model_key}_oof_metrics.json", metrics)
    for curve_name, curve_df in curves.items():
        save_dataframe(curve_df, paths["metrics"] / f"{model_key}_oof_{curve_name}.csv")
    save_dataframe(
        pd.DataFrame(
            [
                {
                    "candidate_params": str(evaluation.params),
                    "selection_score": evaluation.selection_score,
                    "fold_scores": str(evaluation.fold_scores),
                }
                for evaluation in evaluations
            ]
        ),
        paths["metrics"] / f"{model_key}_candidate_scores.csv",
    )


def _make_metrics_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model_key, payload in results.items():
        metrics = payload["metrics"]
        rows.append(
            {
                "model": model_key,
                "development_splits": "train+val",
                "n_features": payload["n_features"],
                "positive_rate": metrics["positive_rate"],
                "random_auprc": metrics["random_auprc"],
                "auroc": metrics["auroc"],
                "auprc": metrics["auprc"],
                "auprc_lift": metrics["auprc_lift"],
                "brier": metrics["brier_score"],
                "event1": metrics["event1_score"],
                "event2": metrics["event2_score"],
                "threshold": payload["threshold"],
            }
        )
    return pd.DataFrame(rows)


def _paired_bootstrap(
    y_true: np.ndarray,
    record_ids: np.ndarray,
    p_48h: np.ndarray,
    p_two24h: np.ndarray,
    threshold_48h: float,
    threshold_two24h: float,
    n_bootstrap: int,
    random_state: int,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    rows = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        y_b = y_true[indices]
        record_ids_b = record_ids[indices]
        m48 = _compute_bootstrap_metrics(y_b, p_48h[indices], record_ids_b, threshold_48h)
        m24 = _compute_bootstrap_metrics(y_b, p_two24h[indices], record_ids_b, threshold_two24h)
        rows.append(
            {
                "delta_auroc_48h_minus_two24h": m48["auroc"] - m24["auroc"],
                "delta_auprc_48h_minus_two24h": m48["auprc"] - m24["auprc"],
                "delta_brier_improvement_48h": m24["brier"] - m48["brier"],
                "delta_event1_48h_minus_two24h": m48["event1"] - m24["event1"],
                "delta_event2_improvement_48h": m24["event2"] - m48["event2"],
            }
        )
    samples = pd.DataFrame(rows)
    return {"samples": samples, "summary": _summarize_bootstrap(samples)}


def _compute_bootstrap_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    record_ids: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(np.unique(y_true)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true, probabilities))
        auprc = float(average_precision_score(y_true, probabilities))
    y_pred = (probabilities >= threshold).astype(int)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)
    ppv = precision_score(y_true, y_pred, zero_division=0)
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier": float(brier_score_loss(y_true, probabilities)),
        "event1": float(min(sensitivity, ppv)),
        "event2": _physionet_event2(y_true, probabilities, record_ids),
    }


def _physionet_event2(y_true: np.ndarray, probabilities: np.ndarray, record_ids: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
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
    risk_range = centroids[-1] - centroids[0]
    return float(h_total / risk_range) if risk_range != 0 else float("inf")


def _summarize_bootstrap(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in samples.columns:
        values = samples[column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        rows.append(
            {
                "delta_metric": column,
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "ci_low_2_5": float(np.quantile(values, 0.025)),
                "ci_high_97_5": float(np.quantile(values, 0.975)),
                "p_delta_gt_0": float(np.mean(values > 0)),
                "p_delta_lt_0": float(np.mean(values < 0)),
            }
        )
    return pd.DataFrame(rows)


def _write_report(path: Path, full_metrics: pd.DataFrame, bootstrap_summary: pd.DataFrame, run_config: dict[str, Any]) -> None:
    lines = [
        "# MIMIC OOF comparison: common-space SVM+GLM 48h vs two 24h windows",
        "",
        "Эксперимент проверяет гипотезу о выборе временного окна на MIMIC-derived PhysioNet-like dataset.",
        "Используются только MIMIC `train + val` и OOF-предсказания. MIMIC test не используется.",
        "",
        "## Protocol",
        "",
        f"- Development rows: `{run_config['n_development']}`",
        f"- Subjects: `{run_config['n_subjects']}`",
        f"- Positive rate: `{run_config['positive_rate']:.6f}`",
        f"- 48h features: `{run_config['n_features_48h']}`",
        f"- two24h features: `{run_config['n_features_two24h']}`",
        f"- Shared OOF folds: `{run_config['cv']['n_splits']}`",
        f"- Fold splitter: `{run_config['cv']['splitter']}`, group = `{run_config['cv']['group']}`",
        f"- Bootstrap samples: `{run_config['n_bootstrap']}`",
        "",
        "Положительная разница означает преимущество 48h-версии:",
        "",
        "- `AUROC_48h - AUROC_two24h`",
        "- `AUPRC_48h - AUPRC_two24h`",
        "- `Brier_two24h - Brier_48h`, так как меньше Brier лучше",
        "- `Event1_48h - Event1_two24h`",
        "- `Event2_two24h - Event2_48h`, так как меньше Event2 лучше",
        "",
        "## OOF metrics",
        "",
        full_metrics.to_markdown(index=False),
        "",
        "## Paired bootstrap summary",
        "",
        bootstrap_summary.to_markdown(index=False),
        "",
        "## Interpretation guide",
        "",
        "Если 95% CI полностью выше 0, это поддерживает 48h-версию по данной метрике.",
        "Если CI пересекает 0, устойчивого различия по данной метрике не обнаружено.",
        "Если CI полностью ниже 0, это поддерживает two24h-версию по данной метрике.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
