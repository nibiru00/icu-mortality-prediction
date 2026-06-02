from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import load_config
from icu_mortality.evaluation.metrics import find_best_threshold_min_se_ppv
from icu_mortality.evaluation.protocol import make_cv_splits, summarize_stage
from icu_mortality.features.common import get_common_model_columns
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_json
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_svm_common_meta_cv_sensitivity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run additional PhysioNet Common-space SVM+GLM sensitivity experiments "
            "with different inner meta-model OOF fold counts."
        )
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.json")
    parser.add_argument(
        "--features-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "processed" / "common_features.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "sensitivity_svm_common_meta_cv",
    )
    parser.add_argument("--meta-cv-splits", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--outer-cv-splits", type=int, default=5)
    parser.add_argument("--cache-size", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    ensure_directory(args.output_dir)
    configure_logging(args.output_dir / "pipeline.log")

    LOGGER.info("Loading features from %s", args.features_path)
    common_df = pd.read_parquet(args.features_path)
    dev_df = common_df[common_df["Set"].isin(["A", "B"])].reset_index(drop=True)
    test_df = common_df[common_df["Set"] == "C"].reset_index(drop=True)
    feature_columns = get_common_model_columns(dev_df)

    X_dev = dev_df[feature_columns]
    y_dev = dev_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_dev = dev_df["RecordID"].to_numpy(dtype=int)
    X_test = test_df[feature_columns]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids_test = test_df["RecordID"].to_numpy(dtype=int)

    cv_splits = make_cv_splits(
        y=y_dev,
        n_splits=args.outer_cv_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )

    run_config = {
        "protocol": "additional_sensitivity_common_space_svm_glm_meta_cv_splits",
        "note": (
            "Main experiment is not overwritten. Development pool is set_A+set_B; "
            "set_C is used only once for final test evaluation. Threshold is selected "
            "only on development OOF predictions."
        ),
        "config": str(args.config),
        "features_path": str(args.features_path),
        "outer_cv_splits": args.outer_cv_splits,
        "meta_cv_splits": args.meta_cv_splits,
        "random_state": config.cv.random_state,
        "n_dev": int(len(dev_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_columns)),
        "positive_rate_dev": float(np.mean(y_dev)),
        "positive_rate_test": float(np.mean(y_test)),
        "svm_params": {
            "nus": list(config.svm_glm.nus),
            "gammas": list(config.svm_glm.gammas),
            "kernel": "poly",
            "degree": config.svm_glm.degree,
            "coef0": config.svm_glm.coef0,
            "meta_link": "probit",
            "cache_size": args.cache_size,
        },
    }
    save_json(args.output_dir / "run_config.json", run_config)
    save_dataframe(pd.DataFrame({"feature": feature_columns}), args.output_dir / "feature_list.csv")

    summary_rows: list[dict[str, Any]] = []
    for meta_splits in args.meta_cv_splits:
        row = run_one_setting(
            config=config,
            output_dir=args.output_dir,
            meta_splits=meta_splits,
            cache_size=args.cache_size,
            X_dev=X_dev,
            y_dev=y_dev,
            record_ids_dev=record_ids_dev,
            X_test=X_test,
            y_test=y_test,
            record_ids_test=record_ids_test,
            cv_splits=cv_splits,
        )
        summary_rows.append(row)
        save_dataframe(pd.DataFrame(summary_rows), args.output_dir / "final_metrics.csv")

    summary_df = pd.DataFrame(summary_rows)
    save_dataframe(summary_df, args.output_dir / "final_metrics.csv")
    write_summary_markdown(summary_df, args.output_dir / "README.md")
    LOGGER.info("Finished. Metrics saved to %s", args.output_dir / "final_metrics.csv")


def run_one_setting(
    *,
    config: Any,
    output_dir: Path,
    meta_splits: int,
    cache_size: int,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    record_ids_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    record_ids_test: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    started = time.perf_counter()
    model_key = f"svm_common_glm_meta{meta_splits}"
    LOGGER.info("Running %s", model_key)

    oof_probabilities = np.zeros(len(y_dev), dtype=float)
    fold_rows: list[dict[str, Any]] = []
    for fold_id, (train_idx, valid_idx) in enumerate(cv_splits, start=1):
        LOGGER.info(
            "%s outer fold %s/%s: train=%s valid=%s",
            model_key,
            fold_id,
            len(cv_splits),
            len(train_idx),
            len(valid_idx),
        )
        estimator = make_model(config, meta_splits, cache_size, random_state=config.cv.random_state)
        fold_started = time.perf_counter()
        estimator.fit(X_dev.iloc[train_idx], y_dev[train_idx])
        fold_prob = estimator.predict_proba(X_dev.iloc[valid_idx])[:, 1]
        oof_probabilities[valid_idx] = fold_prob
        fold_rows.append(
            {
                "model": model_key,
                "fold": fold_id,
                "train_size": int(len(train_idx)),
                "valid_size": int(len(valid_idx)),
                "valid_positive_rate": float(np.mean(y_dev[valid_idx])),
                "elapsed_seconds": float(time.perf_counter() - fold_started),
            }
        )

    threshold_info = find_best_threshold_min_se_ppv(y_dev, oof_probabilities)
    LOGGER.info("%s threshold selected on OOF: %s", model_key, threshold_info)

    final_model = make_model(config, meta_splits, cache_size, random_state=config.cv.random_state)
    final_model.fit(X_dev, y_dev)
    test_probabilities = final_model.predict_proba(X_test)[:, 1]

    dev_metrics, dev_curves = summarize_stage(
        y_true=y_dev,
        probabilities=oof_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_dev,
    )
    test_metrics, test_curves = summarize_stage(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold_info["threshold"],
        record_ids=record_ids_test,
    )

    joblib.dump(final_model, output_dir / f"{model_key}.joblib")
    save_dataframe(pd.DataFrame(fold_rows), output_dir / f"{model_key}_folds.csv")
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": record_ids_dev,
                TARGET_COLUMN: y_dev,
                "oof_probability": oof_probabilities,
            }
        ),
        output_dir / f"{model_key}_oof_predictions.csv",
    )
    save_dataframe(
        pd.DataFrame(
            {
                "RecordID": record_ids_test,
                TARGET_COLUMN: y_test,
                "probability": test_probabilities,
            }
        ),
        output_dir / f"{model_key}_set_c_predictions.csv",
    )
    save_json(output_dir / f"{model_key}_threshold.json", {"threshold_selection": threshold_info})
    save_json(output_dir / f"{model_key}_dev_metrics.json", dev_metrics)
    save_json(output_dir / f"{model_key}_test_metrics.json", test_metrics)
    for curve_name, curve_df in dev_curves.items():
        save_dataframe(curve_df, output_dir / f"{model_key}_dev_{curve_name}.csv")
    for curve_name, curve_df in test_curves.items():
        save_dataframe(curve_df, output_dir / f"{model_key}_test_{curve_name}.csv")

    elapsed_seconds = float(time.perf_counter() - started)
    row = {
        "model": model_key,
        "train_sets": "A+B",
        "test_set": "C",
        "outer_cv_splits": len(cv_splits),
        "meta_cv_splits": int(meta_splits),
        "n_dev": int(len(y_dev)),
        "n_test": int(len(y_test)),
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
        "threshold": threshold_info["threshold"],
        "elapsed_seconds": elapsed_seconds,
    }
    LOGGER.info("%s metrics:\n%s", model_key, pd.DataFrame([row]).to_string(index=False))
    return row


def make_model(config: Any, meta_splits: int, cache_size: int, random_state: int) -> CommonSpaceSVMGLMClassifier:
    return CommonSpaceSVMGLMClassifier(
        nus=tuple(config.svm_glm.nus),
        gammas=tuple(config.svm_glm.gammas),
        kernel="poly",
        degree=config.svm_glm.degree,
        coef0=config.svm_glm.coef0,
        meta_link="probit",
        meta_cv_splits=meta_splits,
        random_state=random_state,
        cache_size=cache_size,
    )


def write_summary_markdown(summary_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Common-space SVM-GLM meta-CV sensitivity",
        "",
        "Дополнительный эксперимент. Основные результаты не перезаписывались.",
        "",
        "- Development pool: `set_A + set_B`.",
        "- Final test: `set_C`.",
        "- Внешняя OOF-оценка: 5-fold StratifiedKFold на development pool.",
        "- Изменяемый параметр: число внутренних фолдов `meta_cv_splits` для получения OOF SVM-скоров внутри SVM-GLM.",
        "- Threshold выбран только по OOF-predictions development pool.",
        "",
        summary_df.to_markdown(index=False),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
