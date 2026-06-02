from __future__ import annotations

import argparse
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
from icu_mortality.evaluation.plots import save_probability_diagnostics
from icu_mortality.evaluation.protocol import (
    evaluate_candidates,
    expand_param_grid,
    fit_final_model,
    make_cv_splits,
    summarize_stage,
)
from icu_mortality.features.common import build_common_feature_table, get_common_model_columns
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.models.catboost_model import build_catboost_estimator
from icu_mortality.models.logistic import build_logistic_estimator
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.models.svm_glm import ArticleSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_joblib, save_json, save_text, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_set_a_protocol")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sensitivity experiment: train/select only on set_A, test on set_B and set_C."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "set_a_protocol")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("logistic", "catboost", "svm_glm", "svm_common_glm"),
        default=("logistic", "catboost", "svm_glm", "svm_common_glm"),
    )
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

    set_a_df = common_df[common_df["Set"] == "A"].reset_index(drop=True)
    set_b_df = common_df[common_df["Set"] == "B"].reset_index(drop=True)
    set_c_df = common_df[common_df["Set"] == "C"].reset_index(drop=True)
    feature_columns = get_common_model_columns(set_a_df)

    X_a = set_a_df[feature_columns]
    y_a = set_a_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_a = set_a_df["RecordID"].to_numpy(dtype=int)
    X_b = set_b_df[feature_columns]
    y_b = set_b_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_b = set_b_df["RecordID"].to_numpy(dtype=int)
    X_c = set_c_df[feature_columns]
    y_c = set_c_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_c = set_c_df["RecordID"].to_numpy(dtype=int)
    cv_splits = make_cv_splits(
        y=y_a,
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )

    summary_rows = []
    if "logistic" in args.models:
        summary_rows.extend(
            _run_common_feature_model(
                model_name="logistic",
                X_dev=X_a,
                y_dev=y_a,
                record_ids_dev=record_ids_a,
                tests={"B": (X_b, y_b, record_ids_b), "C": (X_c, y_c, record_ids_c)},
                cv_splits=cv_splits,
                candidates=expand_param_grid(config.logistic.param_grid),
                estimator_factory=lambda params: build_logistic_estimator(X_a, params),
                selection_metric=config.logistic.selection_metric,
                paths=paths,
            )
        )
    if "catboost" in args.models:
        summary_rows.extend(
            _run_common_feature_model(
                model_name="catboost",
                X_dev=X_a,
                y_dev=y_a,
                record_ids_dev=record_ids_a,
                tests={"B": (X_b, y_b, record_ids_b), "C": (X_c, y_c, record_ids_c)},
                cv_splits=cv_splits,
                candidates=expand_param_grid(config.catboost.param_grid),
                estimator_factory=lambda params: build_catboost_estimator(
                    params=params,
                    iterations=config.catboost.iterations,
                    eval_fraction=config.cv.catboost_eval_fraction,
                    early_stopping_rounds=config.catboost.early_stopping_rounds,
                    loss_function=config.catboost.loss_function,
                    random_state=config.cv.random_state,
                ),
                selection_metric=config.catboost.selection_metric,
                paths=paths,
            )
        )
    if "svm_glm" in args.models:
        summary_rows.extend(
            _run_record_id_model(
                model_name="svm_glm",
                X_dev=set_a_df["RecordID"],
                y_dev=y_a,
                record_ids_dev=record_ids_a,
                tests={
                    "B": (set_b_df["RecordID"], y_b, record_ids_b),
                    "C": (set_c_df["RecordID"], y_c, record_ids_c),
                },
                cv_splits=cv_splits,
                candidates=[{}],
                estimator_factory=lambda _: ArticleSVMGLMClassifier(
                    long_df=long_df,
                    nus=config.svm_glm.nus,
                    gammas=config.svm_glm.gammas,
                    degree=config.svm_glm.degree,
                    coef0=config.svm_glm.coef0,
                    meta_cv_splits=config.cv.svm_meta_cv_splits,
                    random_state=config.cv.random_state,
                    cache_size=config.svm_glm.cache_size,
                ),
                selection_metric=config.svm_glm.selection_metric,
                best_params={"nus": list(config.svm_glm.nus), "gammas": list(config.svm_glm.gammas)},
                paths=paths,
            )
        )
    if "svm_common_glm" in args.models:
        summary_rows.extend(
            _run_common_feature_model(
                model_name="svm_common_glm",
                X_dev=X_a,
                y_dev=y_a,
                record_ids_dev=record_ids_a,
                tests={"B": (X_b, y_b, record_ids_b), "C": (X_c, y_c, record_ids_c)},
                cv_splits=cv_splits,
                candidates=[{}],
                estimator_factory=lambda _: CommonSpaceSVMGLMClassifier(
                    nus=config.svm_glm.nus,
                    gammas=config.svm_glm.gammas,
                    degree=config.svm_glm.degree,
                    coef0=config.svm_glm.coef0,
                    meta_cv_splits=config.cv.svm_meta_cv_splits,
                    random_state=config.cv.random_state,
                    cache_size=config.svm_glm.cache_size,
                ),
                selection_metric=config.svm_glm.selection_metric,
                paths=paths,
                best_params_override={
                    "feature_space": "common_343",
                    "nus": list(config.svm_glm.nus),
                    "gammas": list(config.svm_glm.gammas),
                },
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    save_dataframe(summary_df, paths["metrics"] / "final_metrics.csv")
    save_json(
        paths["base"] / "run_config.json",
        {
            "protocol": "train_select_threshold_on_set_A_only_test_on_set_B_and_set_C",
            "config": str(args.config),
            "models": list(args.models),
            "cv": {
                "n_splits": config.cv.n_splits,
                "shuffle": config.cv.shuffle,
                "random_state": config.cv.random_state,
                "svm_meta_cv_splits": config.cv.svm_meta_cv_splits,
            },
            "n_set_A": int(len(set_a_df)),
            "n_set_B": int(len(set_b_df)),
            "n_set_C": int(len(set_c_df)),
            "positive_rate_A": float(np.mean(y_a)),
            "positive_rate_B": float(np.mean(y_b)),
            "positive_rate_C": float(np.mean(y_c)),
        },
    )
    _write_summary_doc(paths["docs"] / "set_a_protocol_summary.md", summary_df)
    LOGGER.info("Finished. Metrics saved to %s", paths["metrics"] / "final_metrics.csv")


def _run_common_feature_model(
    model_name: str,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    tests: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    candidates: list[dict[str, Any]],
    estimator_factory,
    selection_metric: str,
    paths: dict[str, Path],
    best_params_override: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    LOGGER.info("Running %s in set_A-only protocol", model_name)
    best, evaluations = evaluate_candidates(
        X=X_dev,
        y=y_dev,
        candidates=candidates,
        cv_splits=cv_splits,
        estimator_factory=estimator_factory,
        selection_metric=selection_metric,
    )
    final_model = fit_final_model(X_dev, y_dev, estimator_factory, best.params)
    best_params = best_params_override if best_params_override is not None else best.params
    return _persist_and_summarize(
        model_name=model_name,
        final_model=final_model,
        best=best,
        evaluations=evaluations,
        best_params=best_params,
        y_dev=y_dev,
        record_ids_dev=record_ids_dev,
        tests=tests,
        paths=paths,
    )


def _run_record_id_model(
    model_name: str,
    X_dev: pd.Series,
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    tests: dict[str, tuple[pd.Series, np.ndarray, np.ndarray]],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    candidates: list[dict[str, Any]],
    estimator_factory,
    selection_metric: str,
    best_params: dict[str, Any],
    paths: dict[str, Path],
) -> list[dict[str, Any]]:
    LOGGER.info("Running %s in set_A-only protocol", model_name)
    best, evaluations = evaluate_candidates(
        X=X_dev,
        y=y_dev,
        candidates=candidates,
        cv_splits=cv_splits,
        estimator_factory=estimator_factory,
        selection_metric=selection_metric,
    )
    final_model = fit_final_model(X_dev, y_dev, estimator_factory, best.params)
    return _persist_and_summarize(
        model_name=model_name,
        final_model=final_model,
        best=best,
        evaluations=evaluations,
        best_params=best_params,
        y_dev=y_dev,
        record_ids_dev=record_ids_dev,
        tests=tests,
        paths=paths,
    )


def _persist_and_summarize(
    model_name: str,
    final_model,
    best,
    evaluations,
    best_params: dict[str, Any],
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    tests: dict[str, tuple[Any, np.ndarray, np.ndarray]],
    paths: dict[str, Path],
) -> list[dict[str, Any]]:
    threshold_info = find_best_threshold_min_se_ppv(y_dev, best.oof_probabilities)
    dev_metrics, dev_curves = summarize_stage(
        y_true=y_dev,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_dev,
    )
    save_joblib(paths["models"] / f"{model_name}.joblib", final_model)
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": record_ids_dev,
                TARGET_COLUMN: y_dev,
                "oof_probability": best.oof_probabilities,
            }
        ),
        paths["oof"] / f"{model_name}_set_a_oof_predictions.csv",
    )
    _save_metrics_and_curves(paths, model_name, "set_a_dev", dev_metrics, dev_curves)
    save_json(paths["metrics"] / f"{model_name}_best_params.json", {"best_params": best_params})
    save_json(paths["metrics"] / f"{model_name}_threshold.json", {"threshold_selection": threshold_info})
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
        paths["metrics"] / f"{model_name}_candidate_scores.csv",
    )

    rows = []
    for test_name, (X_test, y_test, record_ids_test) in tests.items():
        probabilities = final_model.predict_proba(X_test)[:, 1]
        test_metrics, test_curves = summarize_stage(
            y_true=y_test,
            probabilities=probabilities,
            threshold=threshold_info["threshold"],
            record_ids=record_ids_test,
        )
        save_dataframe(
            pd.DataFrame(
                {
                    "RecordID": record_ids_test,
                    TARGET_COLUMN: y_test,
                    "probability": probabilities,
                }
            ),
            paths["test_predictions"] / f"{model_name}_set_{test_name.lower()}_predictions.csv",
        )
        _save_metrics_and_curves(paths, model_name, f"set_{test_name.lower()}_test", test_metrics, test_curves)
        rows.append(_metrics_row(model_name, test_name, dev_metrics, test_metrics, best_params))
    return rows


def _save_metrics_and_curves(
    paths: dict[str, Path],
    model_name: str,
    stage: str,
    metrics: dict[str, float],
    curves: dict[str, pd.DataFrame],
) -> None:
    save_json(paths["metrics"] / f"{model_name}_{stage}_metrics.json", metrics)
    for curve_name, curve_df in curves.items():
        save_dataframe(curve_df, paths["metrics"] / f"{model_name}_{stage}_{curve_name}.csv")
    save_probability_diagnostics(model_name, stage, curves, paths["figures"])


def _metrics_row(
    model_name: str,
    test_set: str,
    dev_metrics: dict[str, float],
    test_metrics: dict[str, float],
    best_params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model_name,
        "train_selection_set": "A",
        "test_set": test_set,
        "dev_positive_rate": dev_metrics["positive_rate"],
        "dev_random_auprc": dev_metrics["random_auprc"],
        "dev_auroc": dev_metrics["auroc"],
        "dev_auprc": dev_metrics["auprc"],
        "dev_auprc_lift": dev_metrics["auprc_lift"],
        "dev_brier": dev_metrics["brier_score"],
        "dev_event1": dev_metrics["event1_score"],
        "dev_event2": dev_metrics["event2_score"],
        "test_positive_rate": test_metrics["positive_rate"],
        "test_random_auprc": test_metrics["random_auprc"],
        "test_auroc": test_metrics["auroc"],
        "test_auprc": test_metrics["auprc"],
        "test_auprc_lift": test_metrics["auprc_lift"],
        "test_brier": test_metrics["brier_score"],
        "test_event1": test_metrics["event1_score"],
        "test_event2": test_metrics["event2_score"],
        "threshold": dev_metrics["threshold"],
        "best_params": str(best_params),
    }


def _make_output_paths(base: Path) -> dict[str, Path]:
    paths = {
        "base": base,
        "models": base / "models",
        "oof": base / "oof",
        "test_predictions": base / "test_predictions",
        "metrics": base / "metrics",
        "figures": base / "figures",
        "docs": base / "docs",
        "logs": base / "logs",
    }
    for path in paths.values():
        ensure_directory(path)
    return paths


def _write_summary_doc(path: Path, summary_df: pd.DataFrame) -> None:
    display = summary_df[
        [
            "model",
            "test_set",
            "test_auroc",
            "test_auprc",
            "test_random_auprc",
            "test_brier",
            "test_event1",
            "test_event2",
        ]
    ].copy()
    lines = [
        "# Set A Only Sensitivity Experiment",
        "",
        "All hyperparameter selection, threshold selection, and OOF development evaluation use only `set_A`.",
        "`set_B` and `set_C` are used only as independent test sets.",
        "",
        "## Results",
        "",
        _dataframe_to_markdown(display),
        "",
        "## Interpretation",
        "",
        "This experiment is intended for historical comparability and sensitivity analysis. It should not replace the main `set_A + set_B -> set_C` protocol.",
    ]
    save_text(path, "\n".join(lines))


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
