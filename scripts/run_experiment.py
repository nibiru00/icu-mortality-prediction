from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import ExperimentConfig, load_config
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
from icu_mortality.reporting import (
    write_assumptions_and_decisions,
    write_experiment_summary,
    write_feature_summary,
    write_leakage_audit,
    write_notebook_audit,
)
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_joblib, save_json, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging

LOGGER = logging.getLogger("run_experiment")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Запуск экспериментов по предсказанию ICU mortality.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.json"),
        help="Путь к JSON-конфигу эксперимента.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("logistic", "catboost", "svm_glm", "svm_common_glm"),
        default=("logistic", "catboost", "svm_glm"),
        help="Какие модели запускать.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Только подготовить processed datasets и docs, без обучения моделей.",
    )
    parser.add_argument(
        "--smoke-size",
        type=int,
        default=0,
        help="Если > 0, запустить модели на stratified development subset указанного размера.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    configure_logging(config.paths.logs_dir / "pipeline.log")
    set_global_seed(config.random_seed)
    _ensure_project_directories(config)
    LOGGER.info("Загружен конфиг: %s", args.config)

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

    write_notebook_audit(config.paths.docs_dir / "notebook_audit.md")
    write_assumptions_and_decisions(config.paths.docs_dir / "assumptions_and_decisions.md")
    write_leakage_audit(config.paths.docs_dir / "leakage_audit.md")
    write_feature_summary(config.paths.docs_dir / "feature_summary.md", common_df)
    write_experiment_summary(config.paths.docs_dir / "experiment_summary.md", config=config)

    if args.prepare_only:
        LOGGER.info("Подготовка завершена успешно.")
        return

    common_dev_df = common_df[common_df["Set"].isin(["A", "B"])].reset_index(drop=True)
    common_test_df = common_df[common_df["Set"] == "C"].reset_index(drop=True)

    if args.smoke_size > 0:
        common_dev_df = _sample_smoke_subset(common_dev_df, args.smoke_size, seed=config.random_seed)
        long_df = long_df[long_df["RecordID"].isin(common_dev_df["RecordID"]) | (long_df["Set"] == "C")]
        LOGGER.info("Включён smoke mode: используется %s development episodes.", len(common_dev_df))

    common_feature_columns = get_common_model_columns(common_dev_df)
    X_dev_common = common_dev_df[common_feature_columns]
    y_dev = common_dev_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_dev = common_dev_df["RecordID"].to_numpy(dtype=int)
    X_test_common = common_test_df[common_feature_columns]
    y_test = common_test_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_test = common_test_df["RecordID"].to_numpy(dtype=int)
    cv_splits = make_cv_splits(
        y=y_dev,
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )

    summary_rows: list[dict[str, float | str]] = []
    if "logistic" in args.models:
        summary_rows.append(
            run_logistic_experiment(
                config=config,
                X_dev=X_dev_common,
                y_dev=y_dev,
                record_ids_dev=record_ids_dev,
                X_test=X_test_common,
                y_test=y_test,
                record_ids_test=record_ids_test,
                cv_splits=cv_splits,
            )
        )
    if "catboost" in args.models:
        summary_rows.append(
            run_catboost_experiment(
                config=config,
                X_dev=X_dev_common,
                y_dev=y_dev,
                record_ids_dev=record_ids_dev,
                X_test=X_test_common,
                y_test=y_test,
                record_ids_test=record_ids_test,
                cv_splits=cv_splits,
            )
        )
    if "svm_glm" in args.models:
        summary_rows.append(
            run_svm_glm_experiment(
                config=config,
                long_df=long_df,
                dev_df=common_dev_df,
                test_df=common_test_df,
                cv_splits=cv_splits,
            )
        )
    if "svm_common_glm" in args.models:
        summary_rows.append(
            run_svm_common_glm_experiment(
                config=config,
                X_dev=X_dev_common,
                y_dev=y_dev,
                record_ids_dev=record_ids_dev,
                X_test=X_test_common,
                y_test=y_test,
                record_ids_test=record_ids_test,
                cv_splits=cv_splits,
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    save_dataframe(summary_df, config.paths.metrics_dir / "final_metrics.csv")
    write_experiment_summary(
        config.paths.docs_dir / "experiment_summary.md",
        config=config,
        results_df=summary_df,
    )
    LOGGER.info("Эксперимент завершён. Итоговые метрики сохранены в %s", config.paths.metrics_dir / "final_metrics.csv")


def run_logistic_experiment(
    config: ExperimentConfig,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    record_ids_test: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | str]:
    model_name = "logistic"
    LOGGER.info("Запуск эксперимента %s", model_name)
    candidates = expand_param_grid(config.logistic.param_grid)
    best, evaluations = evaluate_candidates(
        X=X_dev,
        y=y_dev,
        candidates=candidates,
        cv_splits=cv_splits,
        estimator_factory=lambda params: build_logistic_estimator(X_dev, params),
        selection_metric=config.logistic.selection_metric,
    )
    threshold_info = find_best_threshold_min_se_ppv(y_dev, best.oof_probabilities)
    final_model = fit_final_model(
        X=X_dev,
        y=y_dev,
        estimator_factory=lambda params: build_logistic_estimator(X_dev, params),
        params=best.params,
    )
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    dev_metrics, dev_curves = summarize_stage(
        y_true=y_dev,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_dev,
    )
    test_metrics, test_curves = summarize_stage(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_test,
    )
    _persist_model_outputs(
        config=config,
        model_name=model_name,
        best_params=best.params,
        evaluations=evaluations,
        final_model=final_model,
        dev_df=pd.DataFrame(
            {
                "RecordID": record_ids_dev,
                TARGET_COLUMN: y_dev,
                "oof_probability": best.oof_probabilities,
            }
        ),
        test_df=pd.DataFrame(
            {
                "RecordID": record_ids_test,
                TARGET_COLUMN: y_test,
                "probability": test_probabilities,
            }
        ),
        dev_metrics=dev_metrics,
        test_metrics=test_metrics,
        dev_curves=dev_curves,
        test_curves=test_curves,
        threshold_info=threshold_info,
    )
    return _metrics_row(model_name, dev_metrics, test_metrics, best.params)


def run_catboost_experiment(
    config: ExperimentConfig,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    record_ids_test: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | str]:
    model_name = "catboost"
    LOGGER.info("Запуск эксперимента %s", model_name)
    candidates = expand_param_grid(config.catboost.param_grid)
    best, evaluations = evaluate_candidates(
        X=X_dev,
        y=y_dev,
        candidates=candidates,
        cv_splits=cv_splits,
        estimator_factory=lambda params: build_catboost_estimator(
            params=params,
            iterations=config.catboost.iterations,
            eval_fraction=config.cv.catboost_eval_fraction,
            early_stopping_rounds=config.catboost.early_stopping_rounds,
            loss_function=config.catboost.loss_function,
            random_state=config.cv.random_state,
        ),
        selection_metric=config.catboost.selection_metric,
    )
    threshold_info = find_best_threshold_min_se_ppv(y_dev, best.oof_probabilities)
    final_model = fit_final_model(
        X=X_dev,
        y=y_dev,
        estimator_factory=lambda params: build_catboost_estimator(
            params=params,
            iterations=config.catboost.iterations,
            eval_fraction=config.cv.catboost_eval_fraction,
            early_stopping_rounds=config.catboost.early_stopping_rounds,
            loss_function=config.catboost.loss_function,
            random_state=config.cv.random_state,
        ),
        params=best.params,
    )
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    dev_metrics, dev_curves = summarize_stage(
        y_true=y_dev,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_dev,
    )
    test_metrics, test_curves = summarize_stage(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_test,
    )
    _persist_model_outputs(
        config=config,
        model_name=model_name,
        best_params=best.params,
        evaluations=evaluations,
        final_model=final_model,
        dev_df=pd.DataFrame(
            {
                "RecordID": record_ids_dev,
                TARGET_COLUMN: y_dev,
                "oof_probability": best.oof_probabilities,
            }
        ),
        test_df=pd.DataFrame(
            {
                "RecordID": record_ids_test,
                TARGET_COLUMN: y_test,
                "probability": test_probabilities,
            }
        ),
        dev_metrics=dev_metrics,
        test_metrics=test_metrics,
        dev_curves=dev_curves,
        test_curves=test_curves,
        threshold_info=threshold_info,
    )
    return _metrics_row(model_name, dev_metrics, test_metrics, best.params)


def run_svm_glm_experiment(
    config: ExperimentConfig,
    long_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | str]:
    model_name = "svm_glm"
    LOGGER.info("Запуск эксперимента %s", model_name)
    dev_record_ids = dev_df["RecordID"]
    y_dev = dev_df[TARGET_COLUMN].to_numpy(dtype=int)
    test_record_ids = test_df["RecordID"]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)
    best, evaluations = evaluate_candidates(
        X=dev_record_ids,
        y=y_dev,
        candidates=[{}],
        cv_splits=cv_splits,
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
    )
    threshold_info = find_best_threshold_min_se_ppv(y_dev, best.oof_probabilities)
    final_model = fit_final_model(
        X=dev_record_ids,
        y=y_dev,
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
        params={},
    )
    test_probabilities = final_model.predict_proba(test_record_ids)[:, 1]
    dev_metrics, dev_curves = summarize_stage(
        y_true=y_dev,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=dev_record_ids.to_numpy(dtype=int),
    )
    test_metrics, test_curves = summarize_stage(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=test_record_ids.to_numpy(dtype=int),
    )
    _persist_model_outputs(
        config=config,
        model_name=model_name,
        best_params={"nus": list(config.svm_glm.nus), "gammas": list(config.svm_glm.gammas)},
        evaluations=evaluations,
        final_model=final_model,
        dev_df=pd.DataFrame(
            {
                "RecordID": dev_record_ids.to_numpy(dtype=int),
                TARGET_COLUMN: y_dev,
                "oof_probability": best.oof_probabilities,
            }
        ),
        test_df=pd.DataFrame(
            {
                "RecordID": test_record_ids.to_numpy(dtype=int),
                TARGET_COLUMN: y_test,
                "probability": test_probabilities,
            }
        ),
        dev_metrics=dev_metrics,
        test_metrics=test_metrics,
        dev_curves=dev_curves,
        test_curves=test_curves,
        threshold_info=threshold_info,
    )
    return _metrics_row(model_name, dev_metrics, test_metrics, {"paper_reproduction": True})


def run_svm_common_glm_experiment(
    config: ExperimentConfig,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    record_ids_test: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | str]:
    model_name = "svm_common_glm"
    LOGGER.info("Running %s experiment", model_name)
    best, evaluations = evaluate_candidates(
        X=X_dev,
        y=y_dev,
        candidates=[{}],
        cv_splits=cv_splits,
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
    )
    threshold_info = find_best_threshold_min_se_ppv(y_dev, best.oof_probabilities)
    final_model = fit_final_model(
        X=X_dev,
        y=y_dev,
        estimator_factory=lambda _: CommonSpaceSVMGLMClassifier(
            nus=config.svm_glm.nus,
            gammas=config.svm_glm.gammas,
            degree=config.svm_glm.degree,
            coef0=config.svm_glm.coef0,
            meta_cv_splits=config.cv.svm_meta_cv_splits,
            random_state=config.cv.random_state,
            cache_size=config.svm_glm.cache_size,
        ),
        params={},
    )
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    dev_metrics, dev_curves = summarize_stage(
        y_true=y_dev,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_dev,
    )
    test_metrics, test_curves = summarize_stage(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_test,
    )
    best_params = {
        "feature_space": "common_343",
        "missing_strategy": "article_like_train_fold_normalization_with_zero_missing",
        "nus": list(config.svm_glm.nus),
        "gammas": list(config.svm_glm.gammas),
    }
    _persist_model_outputs(
        config=config,
        model_name=model_name,
        best_params=best_params,
        evaluations=evaluations,
        final_model=final_model,
        dev_df=pd.DataFrame(
            {
                "RecordID": record_ids_dev,
                TARGET_COLUMN: y_dev,
                "oof_probability": best.oof_probabilities,
            }
        ),
        test_df=pd.DataFrame(
            {
                "RecordID": record_ids_test,
                TARGET_COLUMN: y_test,
                "probability": test_probabilities,
            }
        ),
        dev_metrics=dev_metrics,
        test_metrics=test_metrics,
        dev_curves=dev_curves,
        test_curves=test_curves,
        threshold_info=threshold_info,
    )
    return _metrics_row(model_name, dev_metrics, test_metrics, best_params)


def _persist_model_outputs(
    config: ExperimentConfig,
    model_name: str,
    best_params: dict[str, object],
    evaluations,
    final_model,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dev_metrics: dict[str, float],
    test_metrics: dict[str, float],
    dev_curves: dict[str, pd.DataFrame],
    test_curves: dict[str, pd.DataFrame],
    threshold_info: dict[str, float],
) -> None:
    save_joblib(config.paths.models_dir / f"{model_name}.joblib", final_model)
    save_dataframe(dev_df, config.paths.oof_dir / f"{model_name}_oof_predictions.csv")
    save_dataframe(test_df, config.paths.test_predictions_dir / f"{model_name}_set_c_predictions.csv")
    save_json(config.paths.metrics_dir / f"{model_name}_best_params.json", {"best_params": best_params})
    save_json(config.paths.metrics_dir / f"{model_name}_threshold.json", {"threshold_selection": threshold_info})
    save_json(config.paths.metrics_dir / f"{model_name}_dev_metrics.json", dev_metrics)
    save_json(config.paths.metrics_dir / f"{model_name}_test_metrics.json", test_metrics)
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
        config.paths.metrics_dir / f"{model_name}_candidate_scores.csv",
    )
    for curve_name, curve_df in dev_curves.items():
        save_dataframe(curve_df, config.paths.metrics_dir / f"{model_name}_dev_{curve_name}.csv")
    for curve_name, curve_df in test_curves.items():
        save_dataframe(curve_df, config.paths.metrics_dir / f"{model_name}_test_{curve_name}.csv")
    save_probability_diagnostics(model_name, "dev", dev_curves, config.paths.figures_dir)
    save_probability_diagnostics(model_name, "test", test_curves, config.paths.figures_dir)


def _ensure_project_directories(config: ExperimentConfig) -> None:
    for path in (
        config.paths.artifacts_dir,
        config.paths.processed_dir,
        config.paths.oof_dir,
        config.paths.test_predictions_dir,
        config.paths.models_dir,
        config.paths.metrics_dir,
        config.paths.figures_dir,
        config.paths.docs_dir,
        config.paths.logs_dir,
    ):
        ensure_directory(path)


def _sample_smoke_subset(df: pd.DataFrame, n_samples: int, seed: int) -> pd.DataFrame:
    parts = []
    for _, group in df.groupby(TARGET_COLUMN, sort=True):
        sample_size = max(1, round(len(group) / len(df) * n_samples))
        parts.append(group.sample(sample_size, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def _metrics_row(
    model_name: str,
    dev_metrics: dict[str, float],
    test_metrics: dict[str, float],
    best_params: dict[str, object],
) -> dict[str, float | str]:
    return {
        "model": model_name,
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


if __name__ == "__main__":
    main()
