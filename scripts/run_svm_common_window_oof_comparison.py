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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.config import load_config
from icu_mortality.data.raw import build_long_measurement_table
from icu_mortality.evaluation.metrics import find_best_threshold_min_se_ppv
from icu_mortality.evaluation.protocol import evaluate_candidates, make_cv_splits, summarize_stage
from icu_mortality.features.common import build_common_feature_table, get_common_model_columns
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.features.windowed_common import (
    build_windowed_common_feature_table,
    get_windowed_common_model_columns,
)
from icu_mortality.models.svm_common import CommonSpaceSVMGLMClassifier
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_json, save_text, set_global_seed
from icu_mortality.utils.logging_utils import configure_logging


LOGGER = logging.getLogger("run_svm_common_window_oof_comparison")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare common-space SVM+GLM with 48h aggregation versus two 24h windows "
            "using identical OOF folds on PhysioNet set_A+set_B. set_C is not evaluated."
        )
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "svm_common_window_oof_comparison",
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

    LOGGER.info("Loading/building PhysioNet long table")
    long_df = build_long_measurement_table(
        root=config.paths.raw_data_root,
        cache_path=config.paths.processed_dir / "long_measurements.parquet",
        force_rebuild=config.common_features.force_rebuild,
    )

    LOGGER.info("Loading/building 48h common feature table")
    common_48h = build_common_feature_table(
        long_df=long_df,
        cache_path=config.paths.processed_dir / "common_features.parquet",
        include_slope=config.common_features.include_slope,
        force_rebuild=config.common_features.force_rebuild or args.force_rebuild_features,
    )
    LOGGER.info("Loading/building two-window common feature table")
    common_two24h = build_windowed_common_feature_table(
        long_df=long_df,
        cache_path=paths["processed"] / "windowed_common_features.parquet",
        force_rebuild=args.force_rebuild_features,
    )

    dev_48h = common_48h[common_48h["Set"].isin(["A", "B"])].sort_values(["Set", "RecordID"]).reset_index(drop=True)
    dev_two24h = (
        common_two24h[common_two24h["Set"].isin(["A", "B"])]
        .sort_values(["Set", "RecordID"])
        .reset_index(drop=True)
    )
    _assert_aligned_dev(dev_48h, dev_two24h)
    if dev_48h["Set"].eq("C").any() or dev_two24h["Set"].eq("C").any():
        raise AssertionError("set_C leaked into development frame.")

    y_dev = dev_48h[TARGET_COLUMN].to_numpy(dtype=int)
    record_ids = dev_48h["RecordID"].to_numpy(dtype=int)
    set_values = dev_48h["Set"].astype(str).to_numpy()
    cv_splits = make_cv_splits(
        y=y_dev,
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        random_state=config.cv.random_state,
    )
    _save_fold_assignments(paths["folds"] / "shared_oof_folds.csv", dev_48h, cv_splits)

    feature_48h = get_common_model_columns(dev_48h)
    feature_two24h = get_windowed_common_model_columns(dev_two24h)
    save_text(paths["feature_lists"] / "svm_common_glm_48h_features.txt", "\n".join(feature_48h) + "\n")
    save_text(paths["feature_lists"] / "svm_common_glm_two24h_features.txt", "\n".join(feature_two24h) + "\n")

    LOGGER.info("48h features: %s; two24h features: %s", len(feature_48h), len(feature_two24h))
    estimator_factory = _make_svm_common_factory(config)

    results: dict[str, dict[str, Any]] = {}
    for model_key, frame, feature_columns in [
        ("svm_common_glm_48h", dev_48h, feature_48h),
        ("svm_common_glm_two24h", dev_two24h, feature_two24h),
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
        p_48h=results["svm_common_glm_48h"]["probabilities"],
        p_two24h=results["svm_common_glm_two24h"]["probabilities"],
        threshold_48h=float(results["svm_common_glm_48h"]["threshold"]),
        threshold_two24h=float(results["svm_common_glm_two24h"]["threshold"]),
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )
    save_dataframe(comparison["samples"], paths["bootstrap"] / "bootstrap_samples.csv")
    save_dataframe(comparison["summary"], paths["bootstrap"] / "bootstrap_summary.csv")

    run_config = {
        "protocol": "physionet_ab_oof_common_space_svm_glm_48h_vs_two24h",
        "config": str(Path(args.config).resolve()),
        "n_development": int(len(dev_48h)),
        "sets_used": ["A", "B"],
        "set_c_used": False,
        "positive_rate": float(np.mean(y_dev)),
        "n_positive": int(y_dev.sum()),
        "n_features_48h": int(len(feature_48h)),
        "n_features_two24h": int(len(feature_two24h)),
        "cv": {
            "n_splits": config.cv.n_splits,
            "shuffle": config.cv.shuffle,
            "random_state": config.cv.random_state,
            "svm_meta_cv_splits": config.cv.svm_meta_cv_splits,
        },
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_random_state": args.random_state,
        "threshold_48h": float(results["svm_common_glm_48h"]["threshold"]),
        "threshold_two24h": float(results["svm_common_glm_two24h"]["threshold"]),
    }
    save_json(paths["base"] / "run_config.json", run_config)
    _write_report(
        paths["docs"] / "svm_common_window_oof_comparison.md",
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


def _assert_aligned_dev(dev_48h: pd.DataFrame, dev_two24h: pd.DataFrame) -> None:
    key_columns = ["Set", "RecordID", TARGET_COLUMN]
    left = dev_48h[key_columns].reset_index(drop=True)
    right = dev_two24h[key_columns].reset_index(drop=True)
    if len(left) != len(right) or not left.equals(right):
        mismatch_path = PROJECT_ROOT / "artifacts" / "svm_common_window_oof_comparison" / "alignment_mismatch_debug.csv"
        left.add_prefix("48h_").join(right.add_prefix("two24h_")).to_csv(mismatch_path, index=False)
        raise AssertionError(f"48h and two24h development rows are not aligned. Debug saved to {mismatch_path}")


def _save_fold_assignments(path: Path, dev_df: pd.DataFrame, cv_splits: list[tuple[np.ndarray, np.ndarray]]) -> None:
    assignments = pd.DataFrame(
        {
            "Set": dev_df["Set"].to_numpy(),
            "RecordID": dev_df["RecordID"].to_numpy(dtype=int),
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
        random_state=config.cv.random_state,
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
                "Set": dev_frame["Set"].to_numpy(),
                "RecordID": dev_frame["RecordID"].to_numpy(dtype=int),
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
                "development_sets": "A+B",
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
        "# A+B OOF comparison: common-space SVM+GLM 48h vs two 24h windows",
        "",
        "Эксперимент сравнивает две версии common-space SVM+GLM только на development pool `set_A + set_B`.",
        "`set_C` не используется ни для обучения, ни для выбора, ни для расчета bootstrap-статистик.",
        "",
        "## Protocol",
        "",
        f"- Development rows: `{run_config['n_development']}`",
        f"- Positive rate: `{run_config['positive_rate']:.6f}`",
        f"- 48h features: `{run_config['n_features_48h']}`",
        f"- two24h features: `{run_config['n_features_two24h']}`",
        f"- Shared OOF folds: `{run_config['cv']['n_splits']}`",
        f"- SVM meta-model inner folds: `{run_config['cv']['svm_meta_cv_splits']}`",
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
