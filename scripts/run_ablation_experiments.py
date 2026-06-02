from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import load_config
from icu_mortality.evaluation.metrics import find_best_threshold_min_se_ppv
from icu_mortality.evaluation.protocol import (
    CandidateEvaluation,
    evaluate_candidates,
    fit_final_model,
    make_cv_splits,
    summarize_stage,
)
from icu_mortality.features.specs import LEAKAGE_COLUMNS, TARGET_COLUMN
from icu_mortality.models.catboost_model import build_catboost_estimator
from icu_mortality.models.logistic import build_logistic_estimator
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_joblib, save_json, save_text, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_ablation_experiments")

SERVICE_TARGET_LEAKAGE_COLUMNS = {"Set", "RecordID", TARGET_COLUMN, *LEAKAGE_COLUMNS}
DEFAULT_EXPERIMENTS = (
    "full_common",
    "no_observation_process",
    "no_gcs",
    "no_gcs_no_observation_process",
    "no_treatment_intensity",
    "no_clinically_mediated",
    "only_observation_process",
    "only_gcs",
    "only_values_no_process",
)
DEFAULT_MODELS = ("logistic", "catboost", "svm_common_glm")
MAIN_LOGISTIC_PARAMS = {"penalty": "l1", "C": 0.1, "class_weight": None}
MAIN_CATBOOST_PARAMS = {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 10.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run common-space ablation experiments without modifying the main experiment artifacts."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.json")
    parser.add_argument(
        "--common-features-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "processed" / "common_features.parquet",
    )
    parser.add_argument(
        "--long-measurements-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "processed" / "long_measurements.parquet",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "ablations")
    parser.add_argument("--docs-path", type=Path, default=PROJECT_ROOT / "docs" / "ablation_results_summary.md")
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--experiments", nargs="+", choices=DEFAULT_EXPERIMENTS, default=list(DEFAULT_EXPERIMENTS))
    parser.add_argument(
        "--skip-set-a-svm",
        action="store_true",
        help="Skip the extra set_A-only Common-space SVM no-count/no-missing experiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = _make_paths(args.output_dir)
    configure_logging(paths["logs"] / "pipeline.log")
    set_global_seed(config.random_seed)

    LOGGER.info("Loaded config: %s", args.config)
    LOGGER.info("Loading common features from %s", args.common_features_path)
    common_df = pd.read_parquet(args.common_features_path)
    long_df = _load_long_measurements(args.long_measurements_path)
    feature_df = make_ablation_common_features(common_df, long_df)
    save_dataframe(feature_df, paths["processed"] / "ablation_common_features.parquet")

    base_features = get_base_model_features(feature_df)
    _assert_no_forbidden_columns(base_features)
    experiment_specs = build_experiment_specs(base_features)

    dev_df = feature_df[feature_df["Set"].isin(["A", "B"])].reset_index(drop=True)
    test_c_df = feature_df[feature_df["Set"] == "C"].reset_index(drop=True)
    y_dev = dev_df[TARGET_COLUMN].to_numpy(dtype=int)
    y_test_c = test_c_df[TARGET_COLUMN].to_numpy(dtype=int)
    cv_splits = make_cv_splits(
        y=y_dev,
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )

    final_rows: list[dict[str, Any]] = []
    for experiment_name in args.experiments:
        spec = experiment_specs[experiment_name]
        feature_columns = spec["features"]
        _assert_no_forbidden_columns(feature_columns)
        if not feature_columns:
            raise ValueError(f"Experiment {experiment_name} has no features.")
        LOGGER.info(
            "Experiment %s: n_features=%s, removed=%s",
            experiment_name,
            len(feature_columns),
            spec["removed_feature_groups"],
        )
        save_text(paths["feature_lists"] / f"{experiment_name}_features.txt", "\n".join(feature_columns) + "\n")

        X_dev = dev_df[feature_columns]
        X_test_c = test_c_df[feature_columns]
        for model_name in args.models:
            row = run_model_protocol(
                config=config,
                paths=paths,
                experiment_name=experiment_name,
                model_name=model_name,
                X_train=X_dev,
                y_train=y_dev,
                record_ids_train=dev_df["RecordID"].to_numpy(dtype=int),
                X_test=X_test_c,
                y_test=y_test_c,
                record_ids_test=test_c_df["RecordID"].to_numpy(dtype=int),
                test_set_name="C",
                train_sets="A+B",
                cv_splits=cv_splits,
                feature_columns=feature_columns,
                removed_feature_groups=spec["removed_feature_groups"],
                notes=spec["notes"],
            )
            final_rows.append(row)

    if not args.skip_set_a_svm:
        final_rows.extend(
            run_extra_set_a_svm_no_process(
                config=config,
                paths=paths,
                feature_df=feature_df,
                base_features=base_features,
            )
        )

    final_metrics = pd.DataFrame(final_rows)
    save_dataframe(final_metrics, paths["metrics"] / "final_metrics.csv")
    write_summary(args.docs_path, final_metrics)
    LOGGER.info("Ablation experiments finished. Metrics saved to %s", paths["metrics"] / "final_metrics.csv")


def _make_paths(output_dir: Path) -> dict[str, Path]:
    paths = {
        "base": output_dir,
        "configs": output_dir / "configs",
        "feature_lists": output_dir / "feature_lists",
        "oof": output_dir / "oof",
        "test_predictions": output_dir / "test_predictions",
        "metrics": output_dir / "metrics",
        "models": output_dir / "models",
        "processed": output_dir / "processed",
        "logs": output_dir / "logs",
    }
    for path in paths.values():
        ensure_directory(path)
    return paths


def _load_long_measurements(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        LOGGER.warning(
            "Long measurements not found at %s. Urine_total_24h cannot be computed exactly; "
            "falling back to available common aggregates.",
            path,
        )
        return None
    LOGGER.info("Loading long measurements from %s", path)
    return pd.read_parquet(path)


def make_ablation_common_features(common_df: pd.DataFrame, long_df: pd.DataFrame | None) -> pd.DataFrame:
    df = common_df.copy()
    df = _replace_mechvent_features(df)
    df = _replace_urine_features(df, long_df)
    return df


def _replace_mechvent_features(df: pd.DataFrame) -> pd.DataFrame:
    mechvent_columns = [column for column in df.columns if column.startswith("MechVent_")]
    if "MechVent_max" in df.columns:
        mechvent_binary = (pd.to_numeric(df["MechVent_max"], errors="coerce").fillna(0.0) > 0.0).astype(float)
    elif "MechVent_count" in df.columns:
        mechvent_binary = (pd.to_numeric(df["MechVent_count"], errors="coerce").fillna(0.0) > 0.0).astype(float)
    else:
        mechvent_binary = pd.Series(np.zeros(len(df), dtype=float), index=df.index)
    df = df.drop(columns=mechvent_columns, errors="ignore")
    df["MechVent"] = mechvent_binary
    LOGGER.info("Replaced %s MechVent aggregate columns with binary MechVent.", len(mechvent_columns))
    return df


def _replace_urine_features(df: pd.DataFrame, long_df: pd.DataFrame | None) -> pd.DataFrame:
    urine_columns = [column for column in df.columns if column.startswith("Urine_")]
    df = df.drop(columns=urine_columns, errors="ignore")
    urine_summary = _compute_urine_summary_from_long(df, long_df)
    df = df.merge(urine_summary, on=["Set", "RecordID"], how="left")
    df["Urine_count"] = df["Urine_count"].fillna(0.0)
    df["Urine_missing"] = df["Urine_missing"].fillna(1.0)
    LOGGER.info("Replaced %s Urine aggregate columns with total/rate/count/missing features.", len(urine_columns))
    return df


def _compute_urine_summary_from_long(df: pd.DataFrame, long_df: pd.DataFrame | None) -> pd.DataFrame:
    index_df = df[["Set", "RecordID"]].drop_duplicates().copy()
    if long_df is None:
        total_48h = (
            pd.to_numeric(df.get("Urine_mean", np.nan), errors="coerce")
            * pd.to_numeric(df.get("Urine_count", np.nan), errors="coerce")
        )
        fallback = index_df.copy()
        fallback["Urine_total_48h"] = total_48h
        fallback["Urine_total_24h"] = np.nan
        fallback["Urine_rate_per_hour"] = total_48h / 48.0
        fallback["Urine_count"] = pd.to_numeric(df.get("Urine_count", 0.0), errors="coerce").fillna(0.0)
        fallback["Urine_missing"] = (fallback["Urine_count"] == 0.0).astype(float)
        return fallback

    urine = long_df[
        (long_df["Parameter"] == "Urine")
        & (long_df["TimeHours"] <= 48.0)
        & (long_df["Value"].notna())
    ][["Set", "RecordID", "TimeHours", "Value"]].copy()
    urine["Value"] = pd.to_numeric(urine["Value"], errors="coerce")
    urine = urine.dropna(subset=["Value"])
    if urine.empty:
        summary = index_df.copy()
        summary["Urine_total_48h"] = np.nan
        summary["Urine_total_24h"] = np.nan
        summary["Urine_rate_per_hour"] = np.nan
        summary["Urine_count"] = 0.0
        summary["Urine_missing"] = 1.0
        return summary

    total_48h = urine.groupby(["Set", "RecordID"], sort=True)["Value"].sum().rename("Urine_total_48h")
    total_24h = (
        urine[urine["TimeHours"] <= 24.0]
        .groupby(["Set", "RecordID"], sort=True)["Value"]
        .sum()
        .rename("Urine_total_24h")
    )
    count_48h = urine.groupby(["Set", "RecordID"], sort=True)["Value"].count().rename("Urine_count")
    summary = index_df.set_index(["Set", "RecordID"]).join([total_48h, total_24h, count_48h]).reset_index()
    summary["Urine_rate_per_hour"] = summary["Urine_total_48h"] / 48.0
    summary["Urine_count"] = summary["Urine_count"].fillna(0.0)
    summary["Urine_missing"] = (summary["Urine_count"] == 0.0).astype(float)
    return summary


def get_base_model_features(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in SERVICE_TARGET_LEAKAGE_COLUMNS]


def build_experiment_specs(base_features: list[str]) -> dict[str, dict[str, Any]]:
    observation = {column for column in base_features if is_observation_process_feature(column)}
    gcs = {column for column in base_features if is_gcs_feature(column)}
    treatment = {column for column in base_features if is_treatment_intensity_feature(column)}
    all_features = set(base_features)

    specs = {
        "full_common": {
            "features": base_features,
            "removed_feature_groups": "none",
            "notes": "Modified common feature space: binary MechVent and dedicated Urine totals/rate.",
        },
        "no_observation_process": {
            "features": _ordered_difference(base_features, observation),
            "removed_feature_groups": "observation_process",
            "notes": "Removed *_count and *_missing features.",
        },
        "no_gcs": {
            "features": _ordered_difference(base_features, gcs),
            "removed_feature_groups": "gcs",
            "notes": "Removed all GCS-derived features.",
        },
        "no_gcs_no_observation_process": {
            "features": _ordered_difference(base_features, gcs | observation),
            "removed_feature_groups": "gcs;observation_process",
            "notes": "Removed GCS-derived plus *_count/*_missing features.",
        },
        "no_treatment_intensity": {
            "features": _ordered_difference(base_features, treatment),
            "removed_feature_groups": "treatment_intensity",
            "notes": "Removed FiO2 and MechVent features.",
        },
        "no_clinically_mediated": {
            "features": _ordered_difference(base_features, gcs | treatment | observation),
            "removed_feature_groups": "gcs;treatment_intensity;observation_process",
            "notes": "Removed GCS, FiO2, MechVent, *_count and *_missing features.",
        },
        "only_observation_process": {
            "features": [column for column in base_features if column in observation],
            "removed_feature_groups": "values;gcs;treatment_intensity_except_process_suffix",
            "notes": "Only *_count and *_missing features retained.",
        },
        "only_gcs": {
            "features": [column for column in base_features if column in gcs],
            "removed_feature_groups": "all_except_gcs",
            "notes": "Only GCS-derived features retained.",
        },
        "only_values_no_process": {
            "features": _ordered_difference(base_features, observation),
            "removed_feature_groups": "observation_process",
            "notes": "Value-only common feature space: removed *_count and *_missing features.",
        },
    }

    LOGGER.info(
        "Feature groups: observation=%s, gcs=%s, treatment=%s, all=%s",
        len(observation),
        len(gcs),
        len(treatment),
        len(all_features),
    )
    for name, spec in specs.items():
        LOGGER.info("%s: %s features", name, len(spec["features"]))
    return specs


def _ordered_difference(features: list[str], remove: set[str]) -> list[str]:
    return [column for column in features if column not in remove]


def is_observation_process_feature(column: str) -> bool:
    return column.endswith("_count") or column.endswith("_missing")


def is_gcs_feature(column: str) -> bool:
    return column == "GCS" or column.startswith("GCS_")


def is_treatment_intensity_feature(column: str) -> bool:
    return column in {"FiO2", "MechVent"} or column.startswith("FiO2_") or column.startswith("MechVent_")


def _assert_no_forbidden_columns(feature_columns: list[str]) -> None:
    forbidden = SERVICE_TARGET_LEAKAGE_COLUMNS.intersection(feature_columns)
    if forbidden:
        raise AssertionError(f"Forbidden service/target/leakage columns in model input: {sorted(forbidden)}")


def run_model_protocol(
    config,
    paths: dict[str, Path],
    experiment_name: str,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    record_ids_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    record_ids_test: np.ndarray,
    test_set_name: str,
    train_sets: str,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    feature_columns: list[str],
    removed_feature_groups: str,
    notes: str,
) -> dict[str, Any]:
    LOGGER.info("Running %s / %s on train=%s test=%s", experiment_name, model_name, train_sets, test_set_name)
    params = fixed_params_for_model(model_name)
    best, evaluations = evaluate_candidates(
        X=X_train,
        y=y_train,
        candidates=[params],
        cv_splits=cv_splits,
        estimator_factory=model_factory(config, model_name, X_train),
        selection_metric=selection_metric_for_model(config, model_name),
    )
    threshold_info = find_best_threshold_min_se_ppv(y_train, best.oof_probabilities)
    final_model = fit_final_model(
        X=X_train,
        y=y_train,
        estimator_factory=model_factory(config, model_name, X_train),
        params=best.params,
    )
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    dev_metrics, _ = summarize_stage(
        y_true=y_train,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_train,
    )
    test_metrics, _ = summarize_stage(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_test,
    )
    prefix = f"{experiment_name}_{model_name}"
    if test_set_name != "C" or train_sets != "A+B":
        prefix = f"{prefix}_train_{train_sets.lower().replace('+', '')}_test_{test_set_name.lower()}"

    save_joblib(paths["models"] / f"{prefix}.joblib", final_model)
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": record_ids_train,
                TARGET_COLUMN: y_train,
                "oof_probability": best.oof_probabilities,
            }
        ),
        paths["oof"] / f"{prefix}_oof_predictions.csv",
    )
    test_suffix = "test_predictions" if test_set_name == "C" and train_sets == "A+B" else f"set_{test_set_name.lower()}_test_predictions"
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": record_ids_test,
                TARGET_COLUMN: y_test,
                "probability": test_probabilities,
            }
        ),
        paths["test_predictions"] / f"{prefix}_{test_suffix}.csv",
    )
    save_json(
        paths["configs"] / f"{prefix}.json",
        {
            "experiment_name": experiment_name,
            "model_name": model_name,
            "train_sets": train_sets,
            "test_set": test_set_name,
            "n_features": len(feature_columns),
            "feature_columns": feature_columns,
            "removed_feature_groups": removed_feature_groups,
            "fixed_params": serializable_params(best.params),
            "threshold_selection": threshold_info,
            "cv": {
                "n_splits": config.cv.n_splits,
                "shuffle": config.cv.shuffle,
                "random_state": config.cv.random_state,
                "svm_meta_cv_splits": config.cv.svm_meta_cv_splits,
            },
            "notes": notes,
        },
    )
    save_candidate_scores(paths["metrics"] / f"{prefix}_candidate_scores.csv", evaluations)
    save_json(paths["metrics"] / f"{prefix}_dev_metrics.json", dev_metrics)
    save_json(paths["metrics"] / f"{prefix}_test_{test_set_name.lower()}_metrics.json", test_metrics)

    return final_metrics_row(
        experiment_name=experiment_name,
        model_name=model_name,
        n_features=len(feature_columns),
        removed_feature_groups=removed_feature_groups,
        train_sets=train_sets,
        test_set=test_set_name,
        metrics=test_metrics,
        selected_threshold=threshold_info["threshold"],
        notes=notes,
    )


def fixed_params_for_model(model_name: str) -> dict[str, Any]:
    if model_name == "logistic":
        return dict(MAIN_LOGISTIC_PARAMS)
    if model_name == "catboost":
        return dict(MAIN_CATBOOST_PARAMS)
    if model_name == "svm_common_glm":
        return {}
    raise ValueError(f"Unsupported model: {model_name}")


def selection_metric_for_model(config, model_name: str) -> str:
    if model_name == "logistic":
        return config.logistic.selection_metric
    if model_name == "catboost":
        return config.catboost.selection_metric
    if model_name == "svm_common_glm":
        return config.svm_glm.selection_metric
    raise ValueError(f"Unsupported model: {model_name}")


def model_factory(config, model_name: str, X_reference: pd.DataFrame) -> Callable[[dict[str, Any]], Any]:
    if model_name == "logistic":
        return lambda params: build_logistic_estimator(X_reference, params)
    if model_name == "catboost":
        return lambda params: build_catboost_estimator(
            params=params,
            iterations=config.catboost.iterations,
            eval_fraction=config.cv.catboost_eval_fraction,
            early_stopping_rounds=config.catboost.early_stopping_rounds,
            loss_function=config.catboost.loss_function,
            random_state=config.cv.random_state,
        )
    if model_name == "svm_common_glm":
        return lambda _: CommonSpaceSVMGLMClassifier(
            nus=config.svm_glm.nus,
            gammas=config.svm_glm.gammas,
            degree=config.svm_glm.degree,
            coef0=config.svm_glm.coef0,
            meta_cv_splits=config.cv.svm_meta_cv_splits,
            random_state=config.cv.random_state,
            cache_size=config.svm_glm.cache_size,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def save_candidate_scores(path: Path, evaluations: list[CandidateEvaluation]) -> None:
    save_dataframe(
        pd.DataFrame(
            [
                {
                    "candidate_params": json.dumps(serializable_params(evaluation.params), ensure_ascii=False),
                    "selection_score": evaluation.selection_score,
                    "fold_scores": json.dumps(evaluation.fold_scores),
                }
                for evaluation in evaluations
            ]
        ),
        path,
    )


def serializable_params(params: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.generic):
            output[key] = value.item()
        else:
            output[key] = value
    return output


def final_metrics_row(
    experiment_name: str,
    model_name: str,
    n_features: int,
    removed_feature_groups: str,
    train_sets: str,
    test_set: str,
    metrics: dict[str, float],
    selected_threshold: float,
    notes: str,
) -> dict[str, Any]:
    return {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "n_features": n_features,
        "removed_feature_groups": removed_feature_groups,
        "train_sets": train_sets,
        "test_set": test_set,
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "random_auprc": metrics["random_auprc"],
        "auprc_lift": metrics["auprc_lift"],
        "brier": metrics["brier_score"],
        "event1": metrics["event1_score"],
        "event2": metrics["event2_score"],
        "selected_threshold": selected_threshold,
        "notes": notes,
    }


def run_extra_set_a_svm_no_process(
    config,
    paths: dict[str, Path],
    feature_df: pd.DataFrame,
    base_features: list[str],
) -> list[dict[str, Any]]:
    experiment_name = "set_a_svm_common_no_observation_process"
    feature_columns = [column for column in base_features if not is_observation_process_feature(column)]
    _assert_no_forbidden_columns(feature_columns)
    if not feature_columns:
        raise ValueError(f"Experiment {experiment_name} has no features.")
    save_text(paths["feature_lists"] / f"{experiment_name}_features.txt", "\n".join(feature_columns) + "\n")

    train_df = feature_df[feature_df["Set"] == "A"].reset_index(drop=True)
    test_b_df = feature_df[feature_df["Set"] == "B"].reset_index(drop=True)
    test_c_df = feature_df[feature_df["Set"] == "C"].reset_index(drop=True)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    cv_splits = make_cv_splits(
        y=y_train,
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )
    rows = []
    for test_set_name, test_df in (("B", test_b_df), ("C", test_c_df)):
        rows.append(
            run_model_protocol(
                config=config,
                paths=paths,
                experiment_name=experiment_name,
                model_name="svm_common_glm",
                X_train=train_df[feature_columns],
                y_train=y_train,
                record_ids_train=train_df["RecordID"].to_numpy(dtype=int),
                X_test=test_df[feature_columns],
                y_test=test_df[TARGET_COLUMN].to_numpy(dtype=int),
                record_ids_test=test_df["RecordID"].to_numpy(dtype=int),
                test_set_name=test_set_name,
                train_sets="A",
                cv_splits=cv_splits,
                feature_columns=feature_columns,
                removed_feature_groups="observation_process",
                notes="Extra set_A-only Common-space SVM+GLM with modified common features and no *_count/*_missing.",
            )
        )
    return rows


def write_summary(path: Path, metrics_df: pd.DataFrame) -> None:
    main_df = metrics_df[(metrics_df["train_sets"] == "A+B") & (metrics_df["test_set"] == "C")].copy()
    display_cols = [
        "experiment_name",
        "model_name",
        "n_features",
        "auroc",
        "auprc",
        "random_auprc",
        "brier",
        "event1",
        "event2",
    ]
    display = main_df[display_cols].copy()
    for column in ["auroc", "auprc", "random_auprc", "brier", "event1", "event2"]:
        display[column] = display[column].map(lambda value: f"{value:.6f}")

    lines = [
        "# Ablation Results Summary",
        "",
        "## Цель",
        "",
        "Ablation study оценивает, насколько модели зависят от групп признаков, которые могут отражать не только физиологическое состояние пациента, но и процесс наблюдения, клиническую оценку и интенсивность терапии.",
        "",
        "## Группы признаков",
        "",
        "- Физиологические и лабораторные значения: агрегаты vitals/labs за первые 48 часов.",
        "- Клиническая оценка: `GCS_*` признаки, отражающие уровень сознания.",
        "- Интенсивность терапии: `FiO2_*` и бинарный `MechVent`.",
        "- Процесс наблюдения: признаки `*_count` и `*_missing`, отражающие частоту/наличие измерений.",
        "",
        "В ablation-ready common feature space `MechVent` заменен на бинарный признак, а `Urine` представлен как `Urine_total_48h`, `Urine_total_24h`, `Urine_rate_per_hour`, `Urine_count`, `Urine_missing`.",
        "",
        "## Финальные метрики на set_C",
        "",
        display.to_markdown(index=False),
        "",
        "## Краткая интерпретация",
        "",
        *_interpret_ablation_results(main_df),
        "",
        "## Ограничения",
        "",
        "Некоторые признаки доступны в первые 48 часов и формально корректны для прогнозирования, но частично отражают клиническую практику, интенсивность мониторинга или уже сформированную клиническую оценку. Поэтому их важность не следует интерпретировать как обнаружение новых физиологических механизмов.",
    ]
    save_text(path, "\n".join(lines) + "\n")


def _interpret_ablation_results(main_df: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    if main_df.empty:
        return ["- Метрики отсутствуют."]

    for model_name, group in main_df.groupby("model_name", sort=True):
        full = group[group["experiment_name"] == "full_common"]
        if full.empty:
            continue
        full_auprc = float(full.iloc[0]["auprc"])
        full_auroc = float(full.iloc[0]["auroc"])
        only_obs = group[group["experiment_name"] == "only_observation_process"]
        no_obs = group[group["experiment_name"] == "no_observation_process"]
        no_gcs = group[group["experiment_name"] == "no_gcs"]
        no_clin = group[group["experiment_name"] == "no_clinically_mediated"]
        bits = [f"- `{model_name}` full_common: AUROC={full_auroc:.3f}, AUPRC={full_auprc:.3f}."]
        if not no_obs.empty:
            bits.append(f"Без observation-process AUPRC={float(no_obs.iloc[0]['auprc']):.3f}.")
        if not no_gcs.empty:
            bits.append(f"Без GCS AUPRC={float(no_gcs.iloc[0]['auprc']):.3f}.")
        if not no_clin.empty:
            bits.append(f"Без GCS/FiO2/MechVent/count/missing AUPRC={float(no_clin.iloc[0]['auprc']):.3f}.")
        if not only_obs.empty:
            bits.append(f"Только observation-process AUPRC={float(only_obs.iloc[0]['auprc']):.3f}.")
        lines.append(" ".join(bits))
    return lines


if __name__ == "__main__":
    main()
