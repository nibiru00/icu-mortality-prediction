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
from icu_mortality.evaluation.protocol import evaluate_candidates, fit_final_model, make_cv_splits, summarize_stage
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.features.windowed_common import (
    build_windowed_common_feature_table,
    get_windowed_common_model_columns,
)
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_joblib, save_json, save_text, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_set_a_windowed_svm_common")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set-A-only Common-space SVM+GLM with raw two-window 24h aggregation."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "set_a_windowed_svm_common",
    )
    parser.add_argument("--force-rebuild-features", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_global_seed(config.random_seed)
    paths = _make_output_paths(args.output_dir)
    configure_logging(paths["logs"] / "pipeline.log")

    LOGGER.info("Loaded config: %s", args.config)
    long_df = build_long_measurement_table(
        root=config.paths.raw_data_root,
        cache_path=config.paths.processed_dir / "long_measurements.parquet",
        force_rebuild=config.common_features.force_rebuild,
    )
    feature_df = build_windowed_common_feature_table(
        long_df=long_df,
        cache_path=paths["processed"] / "windowed_common_features.parquet",
        force_rebuild=args.force_rebuild_features,
    )
    feature_columns = get_windowed_common_model_columns(feature_df)
    LOGGER.info("Two-window model input features: %s", len(feature_columns))

    set_a_df = feature_df[feature_df["Set"] == "A"].reset_index(drop=True)
    set_b_df = feature_df[feature_df["Set"] == "B"].reset_index(drop=True)
    set_c_df = feature_df[feature_df["Set"] == "C"].reset_index(drop=True)
    X_a = set_a_df[feature_columns]
    y_a = set_a_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_a = set_a_df["RecordID"].to_numpy(dtype=int)
    tests = {
        "B": (
            set_b_df[feature_columns],
            set_b_df[TARGET_COLUMN].to_numpy(dtype=int),
            set_b_df["RecordID"].to_numpy(dtype=int),
        ),
        "C": (
            set_c_df[feature_columns],
            set_c_df[TARGET_COLUMN].to_numpy(dtype=int),
            set_c_df["RecordID"].to_numpy(dtype=int),
        ),
    }
    cv_splits = make_cv_splits(
        y=y_a,
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )

    model_name = "svm_common_glm_windowed_24h"
    estimator_factory = lambda _: CommonSpaceSVMGLMClassifier(
        nus=config.svm_glm.nus,
        gammas=config.svm_glm.gammas,
        degree=config.svm_glm.degree,
        coef0=config.svm_glm.coef0,
        meta_cv_splits=config.cv.svm_meta_cv_splits,
        random_state=config.cv.random_state,
        cache_size=config.svm_glm.cache_size,
    )
    best, evaluations = evaluate_candidates(
        X=X_a,
        y=y_a,
        candidates=[{}],
        cv_splits=cv_splits,
        estimator_factory=estimator_factory,
        selection_metric=config.svm_glm.selection_metric,
    )
    threshold_info = find_best_threshold_min_se_ppv(y_a, best.oof_probabilities)
    final_model = fit_final_model(X_a, y_a, estimator_factory, {})
    best_params = {
        "feature_space": "windowed_common_two_24h_windows",
        "n_features": len(feature_columns),
        "windows": {"p1": "0 <= TimeHours < 24", "p2": "24 <= TimeHours <= 48"},
        "nus": list(config.svm_glm.nus),
        "gammas": list(config.svm_glm.gammas),
    }

    dev_metrics, dev_curves = summarize_stage(
        y_true=y_a,
        probabilities=best.oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_a,
    )
    save_joblib(paths["models"] / f"{model_name}.joblib", final_model)
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": record_ids_a,
                TARGET_COLUMN: y_a,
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

    summary_df = pd.DataFrame(rows)
    save_dataframe(summary_df, paths["metrics"] / "final_metrics.csv")
    _write_summary_doc(paths["docs"] / "windowed_svm_common_summary.md", summary_df, best_params)
    save_json(
        paths["base"] / "run_config.json",
        {
            "protocol": "set_A_only_common_space_svm_glm_two_24h_windows",
            "config": str(args.config),
            "model_name": model_name,
            "n_features": len(feature_columns),
            "n_set_A": int(len(set_a_df)),
            "n_set_B": int(len(set_b_df)),
            "n_set_C": int(len(set_c_df)),
            "positive_rate_A": float(np.mean(y_a)),
            "positive_rate_B": float(np.mean(tests["B"][1])),
            "positive_rate_C": float(np.mean(tests["C"][1])),
            "cv": {
                "n_splits": config.cv.n_splits,
                "random_state": config.cv.random_state,
                "svm_meta_cv_splits": config.cv.svm_meta_cv_splits,
            },
        },
    )
    LOGGER.info("Finished. Metrics saved to %s", paths["metrics"] / "final_metrics.csv")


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
        "processed": base / "processed",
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


def _write_summary_doc(path: Path, summary_df: pd.DataFrame, best_params: dict[str, Any]) -> None:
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
        "# Set A: Common-space SVM+GLM с двумя 24-часовыми окнами",
        "",
        "Это отдельный sensitivity experiment. Основной эксперимент и его артефакты не изменяются.",
        "",
        "Протокол:",
        "",
        "- Обучение, выбор гиперпараметров, OOF-оценка и выбор threshold используют только `set_A`.",
        "- `set_B` и `set_C` используются только как независимые test-наборы.",
        "- Динамические признаки строятся как common-space агрегаты отдельно для `p1: 0-24h` и `p2: 24-48h`.",
        "- SVM-нормализация в стиле статьи fit'ится только внутри соответствующего train-fold или final fit.",
        "",
        f"Число входных признаков модели: `{best_params['n_features']}`",
        "",
        "## Результаты",
        "",
        _dataframe_to_markdown(display),
    ]
    save_text(path, "\n".join(lines))


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6f}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
