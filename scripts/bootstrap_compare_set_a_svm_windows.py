from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paired bootstrap comparison of set_A-trained common-space SVM+GLM "
            "with 48h aggregation versus two 24h windows on set_B."
        )
    )
    parser.add_argument(
        "--pred-48h",
        type=Path,
        default=Path("artifacts/set_a_protocol/test_predictions/svm_common_glm_set_b_predictions.csv"),
    )
    parser.add_argument(
        "--pred-two24h",
        type=Path,
        default=Path(
            "artifacts/set_a_windowed_svm_common/test_predictions/"
            "svm_common_glm_windowed_24h_set_b_predictions.csv"
        ),
    )
    parser.add_argument(
        "--metrics-48h",
        type=Path,
        default=Path("artifacts/set_a_protocol/metrics/final_metrics.csv"),
    )
    parser.add_argument(
        "--metrics-two24h",
        type=Path,
        default=Path("artifacts/set_a_windowed_svm_common/metrics/final_metrics.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/set_a_windowed_svm_common/bootstrap_48h_vs_two24h_set_b"),
    )
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def event1_min_se_ppv(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> float:
    y_pred = (probability >= threshold).astype(int)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)
    ppv = precision_score(y_true, y_pred, zero_division=0)
    return float(min(sensitivity, ppv))


def physionet_event2(y_true: np.ndarray, probability: np.ndarray, record_ids: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    probability = np.asarray(probability, dtype=float).reshape(-1)
    record_ids = np.asarray(record_ids, dtype=int).reshape(-1)

    order = np.lexsort((record_ids, probability))
    y_sorted = y_true[order]
    p_sorted = probability[order]
    bin_size = len(y_sorted) // n_bins
    usable = bin_size * n_bins
    y_sorted = y_sorted[:usable]
    p_sorted = p_sorted[:usable]

    centroids: list[float] = []
    h_total = 0.0
    for group_idx in range(n_bins):
        start = group_idx * bin_size
        end = (group_idx + 1) * bin_size
        y_group = y_sorted[start:end]
        p_group = p_sorted[start:end]
        observed = float(np.sum(y_group))
        centroid = float(np.mean(p_group))
        expected = float(bin_size * centroid)
        h_part = (observed - expected) ** 2 / (bin_size * (centroid * (1.0 - centroid) + 0.001))
        h_total += h_part
        centroids.append(centroid)
    risk_range = centroids[-1] - centroids[0]
    return float(h_total / risk_range) if risk_range != 0 else float("inf")


def compute_metrics(y_true: np.ndarray, probability: np.ndarray, record_ids: np.ndarray, threshold: float) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true, probability))
        auprc = float(average_precision_score(y_true, probability))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier": float(brier_score_loss(y_true, probability)),
        "event1": event1_min_se_ppv(y_true, probability, threshold),
        "event2": physionet_event2(y_true, probability, record_ids),
    }


def load_threshold(metrics_path: Path, model: str, test_set: str = "B") -> float:
    metrics = pd.read_csv(metrics_path)
    row = metrics[(metrics["model"].eq(model)) & (metrics["test_set"].eq(test_set))]
    if row.empty:
        raise ValueError(f"Cannot find threshold for model={model!r}, test_set={test_set!r} in {metrics_path}")
    return float(row.iloc[0]["threshold"])


def load_aligned_predictions(path_48h: Path, path_two24h: Path) -> pd.DataFrame:
    pred_48h = pd.read_csv(path_48h).rename(columns={"probability": "probability_48h"})
    pred_two24h = pd.read_csv(path_two24h).rename(columns={"probability": "probability_two24h"})
    merged = pred_48h.merge(
        pred_two24h,
        on=["RecordID", "In-hospital_death"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(pred_48h) or len(merged) != len(pred_two24h):
        raise AssertionError("Prediction files do not contain identical RecordID/y_true rows.")
    return merged.sort_values("RecordID").reset_index(drop=True)


def summarize_bootstrap(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in samples.columns:
        values = samples[column].to_numpy(dtype=float)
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


def make_report(
    output_path: Path,
    full_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    n_bootstrap: int,
    threshold_48h: float,
    threshold_two24h: float,
) -> None:
    lines = [
        "# Paired bootstrap: 48h vs two 24h windows SVM+GLM on set_B",
        "",
        "Сравниваются две версии common-space SVM+GLM, обученные и выбранные только на `set_A`.",
        "`set_B` используется как development-independent набор для решения, какую версию оставить основной.",
        "",
        f"- Bootstrap samples: `{n_bootstrap}`",
        "- Unit of resampling: `RecordID` from `set_B`",
        "- Bootstrap type: paired, both models evaluated on the same resampled patients",
        f"- Fixed threshold 48h: `{threshold_48h:.12f}`",
        f"- Fixed threshold two24h: `{threshold_two24h:.12f}`",
        "",
        "Положительная разница означает преимущество 48h-версии для всех строк:",
        "",
        "- `delta_auroc_48h_minus_two24h = AUROC_48h - AUROC_two24h`",
        "- `delta_auprc_48h_minus_two24h = AUPRC_48h - AUPRC_two24h`",
        "- `delta_brier_improvement_48h = Brier_two24h - Brier_48h`, так как меньше Brier лучше",
        "- `delta_event1_48h_minus_two24h = Event1_48h - Event1_two24h`",
        "- `delta_event2_improvement_48h = Event2_two24h - Event2_48h`, так как меньше Event2 лучше",
        "",
        "## Full set_B metrics",
        "",
        full_metrics.to_markdown(index=False),
        "",
        "## Bootstrap summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Если 95% CI для delta полностью выше 0, это поддерживает 48h-версию по данной метрике.",
        "Если CI пересекает 0, устойчивого преимущества по этой метрике не обнаружено.",
        "Если CI полностью ниже 0, это поддерживает two24h-версию по данной метрике.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    threshold_48h = load_threshold(args.metrics_48h, model="svm_common_glm", test_set="B")
    threshold_two24h = load_threshold(args.metrics_two24h, model="svm_common_glm_windowed_24h", test_set="B")
    data = load_aligned_predictions(args.pred_48h, args.pred_two24h)

    y = data["In-hospital_death"].to_numpy(dtype=int)
    record_ids = data["RecordID"].to_numpy(dtype=int)
    p48 = data["probability_48h"].to_numpy(dtype=float)
    p24 = data["probability_two24h"].to_numpy(dtype=float)

    metrics_48h = compute_metrics(y, p48, record_ids, threshold_48h)
    metrics_two24h = compute_metrics(y, p24, record_ids, threshold_two24h)
    full_metrics = pd.DataFrame(
        [
            {"model": "svm_common_glm_48h", **metrics_48h},
            {"model": "svm_common_glm_two24h", **metrics_two24h},
        ]
    )
    full_metrics.to_csv(args.output_dir / "full_set_b_metrics.csv", index=False)

    rng = np.random.default_rng(args.random_state)
    n = len(data)
    rows = []
    for iteration in range(args.n_bootstrap):
        indices = rng.integers(0, n, size=n)
        y_b = y[indices]
        record_ids_b = record_ids[indices]
        p48_b = p48[indices]
        p24_b = p24[indices]
        m48 = compute_metrics(y_b, p48_b, record_ids_b, threshold_48h)
        m24 = compute_metrics(y_b, p24_b, record_ids_b, threshold_two24h)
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
    samples.to_csv(args.output_dir / "bootstrap_samples.csv", index=False)
    summary = summarize_bootstrap(samples)
    summary.to_csv(args.output_dir / "bootstrap_summary.csv", index=False)

    run_config = {
        "pred_48h": str(args.pred_48h),
        "pred_two24h": str(args.pred_two24h),
        "metrics_48h": str(args.metrics_48h),
        "metrics_two24h": str(args.metrics_two24h),
        "n_bootstrap": args.n_bootstrap,
        "random_state": args.random_state,
        "n_set_b": int(n),
        "n_positive": int(y.sum()),
        "positive_rate": float(np.mean(y)),
        "threshold_48h": threshold_48h,
        "threshold_two24h": threshold_two24h,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    make_report(
        args.output_dir / "bootstrap_report.md",
        full_metrics=full_metrics,
        summary=summary,
        n_bootstrap=args.n_bootstrap,
        threshold_48h=threshold_48h,
        threshold_two24h=threshold_two24h,
    )

    print(json.dumps(run_config, ensure_ascii=False, indent=2))
    print(full_metrics.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
