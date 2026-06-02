from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import load_config
from icu_mortality.data.raw import build_long_measurement_table
from icu_mortality.evaluation.metrics import find_best_threshold_min_se_ppv
from icu_mortality.evaluation.protocol import summarize_stage
from icu_mortality.features.common import build_common_feature_table, get_common_model_columns
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.models.svm_common import CommonSpaceSVMGLMNoCVClassifier
from icu_mortality.models.svm_glm import ArticleSVMGLMNoCVClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_joblib, save_json, save_text, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_set_a_svm_no_cv_experiment")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train set_A SVM-GLM variants without inner CV/meta OOF fitting."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "set_a_svm_no_cv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_global_seed(config.random_seed)

    paths = _make_output_paths(args.output_dir)
    configure_logging(paths["logs"] / "pipeline.log")
    LOGGER.info("Loaded config: %s", args.config)
    LOGGER.info("Output dir: %s", args.output_dir)

    long_df = build_long_measurement_table(
        root=config.paths.raw_data_root,
        cache_path=config.paths.processed_dir / "long_measurements.parquet",
        force_rebuild=config.common_features.force_rebuild,
    )
    common_df = build_common_feature_table(
        long_df=long_df,
        cache_path=config.paths.processed_dir / "common_features.parquet",
        include_slope=config.common_features.include_slope,
        force_rebuild=config.common_features.force_rebuild,
    )

    set_a = common_df[common_df["Set"] == "A"].reset_index(drop=True)
    set_b = common_df[common_df["Set"] == "B"].reset_index(drop=True)
    set_c = common_df[common_df["Set"] == "C"].reset_index(drop=True)
    feature_columns = get_common_model_columns(set_a)

    save_text(paths["feature_lists"] / "common_space_features.txt", "\n".join(feature_columns) + "\n")
    save_json(paths["configs"] / "run_config.json", _run_config_payload(args, config, set_a, set_b, set_c))

    article_model = ArticleSVMGLMNoCVClassifier(
        long_df=long_df,
        nus=config.svm_glm.nus,
        gammas=config.svm_glm.gammas,
        degree=config.svm_glm.degree,
        coef0=config.svm_glm.coef0,
        meta_cv_splits=0,
        random_state=config.cv.random_state,
        cache_size=config.svm_glm.cache_size,
    )
    common_model = CommonSpaceSVMGLMNoCVClassifier(
        nus=config.svm_glm.nus,
        gammas=config.svm_glm.gammas,
        degree=config.svm_glm.degree,
        coef0=config.svm_glm.coef0,
        meta_cv_splits=0,
        random_state=config.cv.random_state,
        cache_size=config.svm_glm.cache_size,
    )

    rows: list[dict[str, Any]] = []
    rows.extend(
        _fit_predict_evaluate(
            model_name="article_svm_glm_no_cv",
            model=article_model,
            X_train=set_a["RecordID"],
            y_train=set_a[TARGET_COLUMN].to_numpy(dtype=int),
            train_record_ids=set_a["RecordID"].to_numpy(dtype=int),
            tests={
                "B": (set_b["RecordID"], set_b[TARGET_COLUMN].to_numpy(dtype=int), set_b["RecordID"].to_numpy(dtype=int)),
                "C": (set_c["RecordID"], set_c[TARGET_COLUMN].to_numpy(dtype=int), set_c["RecordID"].to_numpy(dtype=int)),
            },
            paths=paths,
            params={
                "feature_space": "article_style_two_24h_windows",
                "meta_training": "in_sample_no_cv",
                "nus": list(config.svm_glm.nus),
                "gammas": list(config.svm_glm.gammas),
                "kernel": "poly",
                "degree": config.svm_glm.degree,
                "coef0": config.svm_glm.coef0,
            },
        )
    )
    rows.extend(
        _fit_predict_evaluate(
            model_name="common_svm_glm_no_cv",
            model=common_model,
            X_train=set_a[feature_columns],
            y_train=set_a[TARGET_COLUMN].to_numpy(dtype=int),
            train_record_ids=set_a["RecordID"].to_numpy(dtype=int),
            tests={
                "B": (
                    set_b[feature_columns],
                    set_b[TARGET_COLUMN].to_numpy(dtype=int),
                    set_b["RecordID"].to_numpy(dtype=int),
                ),
                "C": (
                    set_c[feature_columns],
                    set_c[TARGET_COLUMN].to_numpy(dtype=int),
                    set_c["RecordID"].to_numpy(dtype=int),
                ),
            },
            paths=paths,
            params={
                "feature_space": "common_48h_patient_level",
                "n_features": len(feature_columns),
                "meta_training": "in_sample_no_cv",
                "nus": list(config.svm_glm.nus),
                "gammas": list(config.svm_glm.gammas),
                "kernel": "poly",
                "degree": config.svm_glm.degree,
                "coef0": config.svm_glm.coef0,
            },
        )
    )

    metrics_df = pd.DataFrame(rows)
    save_dataframe(metrics_df, paths["metrics"] / "final_metrics.csv")

    comparison = _build_comparison_table(metrics_df)
    save_dataframe(comparison, paths["metrics"] / "comparison_with_set_a_cv.csv")
    _write_report(paths["docs"] / "set_a_svm_no_cv_report.md", metrics_df, comparison)
    LOGGER.info("Saved metrics to %s", paths["metrics"] / "final_metrics.csv")


def _fit_predict_evaluate(
    model_name: str,
    model: Any,
    X_train: pd.DataFrame | pd.Series,
    y_train: np.ndarray,
    train_record_ids: np.ndarray,
    tests: dict[str, tuple[pd.DataFrame | pd.Series, np.ndarray, np.ndarray]],
    paths: dict[str, Path],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    LOGGER.info("Fitting %s on set_A without inner CV", model_name)
    model.fit(X_train, y_train)
    train_probability = model.predict_proba(X_train)[:, 1]
    threshold_info = find_best_threshold_min_se_ppv(y_train, train_probability)
    train_metrics, _ = summarize_stage(
        y_true=y_train,
        probabilities=train_probability,
        threshold=threshold_info["threshold"],
        record_ids=train_record_ids,
    )

    save_joblib(paths["models"] / f"{model_name}.joblib", model)
    save_json(paths["configs"] / f"{model_name}.json", params)
    save_json(paths["metrics"] / f"{model_name}_threshold.json", threshold_info)
    save_json(paths["metrics"] / f"{model_name}_set_a_train_in_sample_metrics.json", train_metrics)
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": train_record_ids,
                TARGET_COLUMN: y_train,
                "probability": train_probability,
                "prediction_source": "set_A_in_sample",
            }
        ),
        paths["train_predictions"] / f"{model_name}_set_a_in_sample_predictions.csv",
    )

    rows: list[dict[str, Any]] = []
    for test_name, (X_test, y_test, record_ids_test) in tests.items():
        LOGGER.info("Predicting %s on set_%s", model_name, test_name)
        probability = model.predict_proba(X_test)[:, 1]
        test_metrics, _ = summarize_stage(
            y_true=y_test,
            probabilities=probability,
            threshold=threshold_info["threshold"],
            record_ids=record_ids_test,
        )
        save_json(paths["metrics"] / f"{model_name}_set_{test_name.lower()}_metrics.json", test_metrics)
        save_dataframe(
            pd.DataFrame(
                {
                    "RecordID": record_ids_test,
                    TARGET_COLUMN: y_test,
                    "probability": probability,
                }
            ),
            paths["test_predictions"] / f"{model_name}_set_{test_name.lower()}_predictions.csv",
        )
        rows.append(_metrics_row(model_name, test_name, train_metrics, test_metrics, threshold_info, params))
    return rows


def _metrics_row(
    model_name: str,
    test_set: str,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    threshold_info: dict[str, float],
    params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model_name,
        "train_set": "A",
        "meta_training": "in_sample_no_cv",
        "threshold_selection": "set_A_in_sample",
        "test_set": test_set,
        "train_auroc": train_metrics["auroc"],
        "train_auprc": train_metrics["auprc"],
        "train_brier": train_metrics["brier_score"],
        "train_event1": train_metrics["event1_score"],
        "train_event2": train_metrics["event2_score"],
        "test_positive_rate": test_metrics["positive_rate"],
        "test_random_auprc": test_metrics["random_auprc"],
        "test_auroc": test_metrics["auroc"],
        "test_auprc": test_metrics["auprc"],
        "test_auprc_lift": test_metrics["auprc_lift"],
        "test_brier": test_metrics["brier_score"],
        "test_event1": test_metrics["event1_score"],
        "test_event2": test_metrics["event2_score"],
        "selected_threshold": threshold_info["threshold"],
        "params": json.dumps(params, ensure_ascii=False),
    }


def _build_comparison_table(no_cv_metrics: pd.DataFrame) -> pd.DataFrame:
    cv_path = PROJECT_ROOT / "artifacts" / "set_a_protocol" / "metrics" / "final_metrics.csv"
    if not cv_path.exists():
        return pd.DataFrame()

    cv = pd.read_csv(cv_path)
    cv = cv[cv["model"].isin(["svm_glm", "svm_common_glm"])].copy()
    cv["variant"] = np.where(cv["model"].eq("svm_glm"), "article_cv_oof", "common_cv_oof")
    cv_renamed = cv.rename(
        columns={
            "test_auroc": "auroc",
            "test_auprc": "auprc",
            "test_brier": "brier",
            "test_event1": "event1",
            "test_event2": "event2",
            "threshold": "selected_threshold",
        }
    )
    cv_view = cv_renamed[
        ["variant", "model", "test_set", "auroc", "auprc", "brier", "event1", "event2", "selected_threshold"]
    ].copy()

    no_cv = no_cv_metrics.copy()
    no_cv["variant"] = np.where(
        no_cv["model"].eq("article_svm_glm_no_cv"),
        "article_no_cv_in_sample",
        "common_no_cv_in_sample",
    )
    no_cv_view = no_cv.rename(
        columns={
            "test_auroc": "auroc",
            "test_auprc": "auprc",
            "test_brier": "brier",
            "test_event1": "event1",
            "test_event2": "event2",
        }
    )[
        ["variant", "model", "test_set", "auroc", "auprc", "brier", "event1", "event2", "selected_threshold"]
    ].copy()
    return pd.concat([cv_view, no_cv_view], ignore_index=True)


def _run_config_payload(args: argparse.Namespace, config: Any, set_a: pd.DataFrame, set_b: pd.DataFrame, set_c: pd.DataFrame) -> dict[str, Any]:
    return {
        "protocol": "train_on_set_A_no_inner_cv_no_oof_meta_model",
        "config": str(args.config),
        "output_dir": str(args.output_dir),
        "random_state": config.cv.random_state,
        "n_set_A": int(len(set_a)),
        "n_set_B": int(len(set_b)),
        "n_set_C": int(len(set_c)),
        "positive_rate_A": float(set_a[TARGET_COLUMN].mean()),
        "positive_rate_B": float(set_b[TARGET_COLUMN].mean()),
        "positive_rate_C": float(set_c[TARGET_COLUMN].mean()),
        "warning": "Threshold and meta-model are fit using in-sample set_A predictions. This is historical-comparison sensitivity analysis, not the main no-leakage protocol.",
    }


def _make_output_paths(base: Path) -> dict[str, Path]:
    paths = {
        "base": base,
        "configs": base / "configs",
        "docs": base / "docs",
        "feature_lists": base / "feature_lists",
        "logs": base / "logs",
        "metrics": base / "metrics",
        "models": base / "models",
        "test_predictions": base / "test_predictions",
        "train_predictions": base / "train_predictions",
    }
    for path in paths.values():
        ensure_directory(path)
    return paths


def _write_report(path: Path, metrics_df: pd.DataFrame, comparison_df: pd.DataFrame) -> None:
    lines = [
        "# Set A SVM-GLM no-CV sensitivity experiment",
        "",
        "Эксперимент обучает две каскадные SVM-GLM модели только на `set_A` и оценивает их на `set_B` и `set_C`.",
        "В отличие от основной реализации, GLM второго уровня обучается на in-sample выходах SVM, а не на OOF-скорах.",
        "Порог для Event1 также выбирается на in-sample предсказаниях `set_A`.",
        "",
        "Такой протокол нужен только для исторического сравнения со статьёй и анализа влияния строгой схемы; он не заменяет основной no-leakage pipeline.",
        "",
        "## No-CV results",
        "",
        _to_markdown(metrics_df),
        "",
    ]
    if not comparison_df.empty:
        lines.extend(
            [
                "## Comparison with set_A OOF/CV SVM-GLM",
                "",
                _to_markdown(comparison_df),
                "",
            ]
        )
    save_text(path, "\n".join(lines))


def _to_markdown(df: pd.DataFrame) -> str:
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.6f}")
    columns = list(display.columns)
    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
