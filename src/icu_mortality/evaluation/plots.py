from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..utils.io import ensure_directory


def save_probability_diagnostics(
    model_name: str,
    stage: str,
    curve_data: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    output_dir = ensure_directory(output_dir)
    figure_path = output_dir / f"{model_name}_{stage}_diagnostics.png"

    roc_df = curve_data["roc"]
    pr_df = curve_data["pr"]
    calibration_df = curve_data["calibration"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    stage_label = "dev" if stage == "dev" else "test"

    axes[0].plot(roc_df["fpr"], roc_df["tpr"], color="tab:blue")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[0].set_title(f"{model_name} {stage_label} ROC")
    axes[0].set_xlabel("Доля ложноположительных")
    axes[0].set_ylabel("Доля истинно положительных")

    axes[1].plot(pr_df["recall"], pr_df["precision"], color="tab:orange")
    if "random_auprc" in pr_df.columns and not pr_df.empty:
        baseline = float(pr_df["random_auprc"].iloc[0])
        axes[1].axhline(
            baseline,
            linestyle="--",
            color="grey",
            linewidth=1.2,
            label=f"Случайный классификатор = {baseline:.3f}",
        )
        axes[1].legend(loc="lower left", fontsize=8)
    axes[1].set_title(f"{model_name} {stage_label} PR")
    axes[1].set_xlabel("Полнота")
    axes[1].set_ylabel("Точность")

    axes[2].plot(
        calibration_df["predicted_probability"],
        calibration_df["observed_frequency"],
        marker="o",
        color="tab:green",
    )
    axes[2].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[2].set_title(f"{model_name} {stage_label} Калибровка")
    axes[2].set_xlabel("Предсказанная вероятность")
    axes[2].set_ylabel("Наблюдаемая частота")

    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
