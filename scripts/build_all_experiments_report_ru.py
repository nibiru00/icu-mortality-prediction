from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "docs" / "all_experiments_metrics_report_ru.md"


def read_csv(relative_path: str) -> pd.DataFrame | None:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_json(relative_path: str) -> dict | None:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def format_number(value: object, digits: int = 6) -> str:
    try:
        if pd.isna(value):
            return ""
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def markdown_table(
    df: pd.DataFrame | None,
    columns: list[str] | None = None,
    float_columns: list[str] | None = None,
) -> str:
    if df is None or df.empty:
        return "_Нет данных._"
    table = df.copy()
    if columns is not None:
        table = table[columns]
    for column in float_columns or []:
        if column in table.columns:
            table[column] = table[column].map(format_number)
    return table.to_markdown(index=False)


def main() -> None:
    lines: list[str] = [
        "# Отчёт по всем экспериментам и метрикам",
        "",
        f"Дата формирования: {date.today().isoformat()}.",
        "",
        "Этот файл сводит уже выполненные эксперименты проекта. Если явно не указано другое, используется основной протокол: `set_A + set_B` как development pool и `set_C` как финальный отложенный test set.",
        "",
        "Основные метрики:",
        "",
        "- `AUROC` — качество ранжирования пациентов по риску.",
        "- `AUPRC` — качество precision-recall при дисбалансе классов.",
        "- `random AUPRC` — оценка случайного классификатора, равная доле положительного класса.",
        "- `AUPRC lift` — отношение AUPRC модели к random AUPRC baseline.",
        "- `Brier` — качество вероятностного прогноза; меньше лучше.",
        "- `Event1` — challenge-style `min(sensitivity, PPV)` с порогом, выбранным только на development OOF-predictions.",
        "- `Event2` — реконструкция PhysioNet/CinC 2012 Event 2 score; меньше лучше.",
        "",
    ]

    add_main_experiment(lines)
    add_calibration(lines)
    add_set_a_protocol(lines)
    add_inner10_sensitivity(lines)
    add_windowed_svm(lines)
    add_ablations(lines)
    add_harmonized_classical(lines)
    add_sequence_models(lines)
    add_icu_distribution(lines)
    add_interpretability(lines)
    add_artifact_dirs(lines)
    add_limitations(lines)

    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT_PATH)


def add_main_experiment(lines: list[str]) -> None:
    main = read_csv("artifacts/metrics/final_metrics.csv")
    common = read_csv("artifacts/svm_common_space/metrics/final_metrics.csv")
    rows: list[dict[str, object]] = []

    for df in [main, common]:
        if df is None:
            continue
        for _, row in df.iterrows():
            rows.append(
                {
                    "модель": row["model"],
                    "train": "A+B",
                    "test": "C",
                    "AUROC": row["test_auroc"],
                    "AUPRC": row["test_auprc"],
                    "random AUPRC": row["test_random_auprc"],
                    "AUPRC lift": row["test_auprc_lift"],
                    "Brier": row["test_brier"],
                    "Event1": row["test_event1"],
                    "Event2": row["test_event2"],
                    "threshold": row["threshold"],
                }
            )

    report = pd.DataFrame(rows)
    lines.extend(
        [
            "## 1. Основной эксперимент: development A+B, final test C",
            "",
            "В этом блоке сравниваются Logistic Regression, CatBoost, article-style SVM+GLM и Common-space SVM+GLM.",
            "",
            markdown_table(
                report,
                float_columns=[
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
            ),
            "",
        ]
    )
    if not report.empty:
        best_auprc = report.sort_values("AUPRC", ascending=False).iloc[0]
        best_brier = report.sort_values("Brier", ascending=True).iloc[0]
        best_event1 = report.sort_values("Event1", ascending=False).iloc[0]
        best_event2 = report.sort_values("Event2", ascending=True).iloc[0]
        lines.extend(
            [
                "Краткие выводы:",
                "",
                f"- Лучшая AUPRC: `{best_auprc['модель']}` = `{float(best_auprc['AUPRC']):.6f}`.",
                f"- Лучший Brier: `{best_brier['модель']}` = `{float(best_brier['Brier']):.6f}`.",
                f"- Лучший Event1: `{best_event1['модель']}` = `{float(best_event1['Event1']):.6f}`.",
                f"- Лучший Event2: `{best_event2['модель']}` = `{float(best_event2['Event2']):.6f}`.",
                "",
            ]
        )


def add_calibration(lines: list[str]) -> None:
    rows: list[dict[str, object]] = []
    for model in ["logistic", "catboost", "svm_glm", "svm_common_glm"]:
        metrics = read_csv(f"artifacts/calibration/{model}/final_test_metrics_calibrated.csv")
        selected = load_json(f"artifacts/calibration/{model}/selected_calibration.json")
        if metrics is None or metrics.empty:
            continue
        row = metrics.iloc[0]
        rows.append(
            {
                "модель": model,
                "выбранная калибровка": selected.get("selected_method") if selected else row.get("calibration_method"),
                "selection metric": selected.get("selection_metric") if selected else row.get("selection_metric"),
                "Brier": row["brier"],
                "Log loss": row["log_loss"],
                "ECE": row["ece"],
                "AUROC": row["auroc"],
                "AUPRC": row["auprc"],
                "Event1": row["event1"],
                "Event2": row["event2"],
            }
        )
    report = pd.DataFrame(rows)
    lines.extend(
        [
            "## 2. Постобучающая калибровка вероятностей",
            "",
            "Калибровка выбиралась только по OOF-предсказаниям на `set_A + set_B`. `set_C` не использовался для выбора калибратора.",
            "",
            markdown_table(
                report,
                float_columns=["Brier", "Log loss", "ECE", "AUROC", "AUPRC", "Event1", "Event2"],
            ),
            "",
            "Артефакты калибровки лежат в `artifacts/calibration/`. Отдельные test calibration curves лежат в `artifacts/calibration/plots/individual_test/`.",
            "",
        ]
    )


def add_set_a_protocol(lines: list[str]) -> None:
    df = read_csv("artifacts/set_a_protocol/metrics/final_metrics.csv")
    if df is None:
        return
    report = df.rename(
        columns={
            "model": "модель",
            "train_selection_set": "train",
            "test_set": "test",
            "test_auroc": "AUROC",
            "test_auprc": "AUPRC",
            "test_random_auprc": "random AUPRC",
            "test_auprc_lift": "AUPRC lift",
            "test_brier": "Brier",
            "test_event1": "Event1",
            "test_event2": "Event2",
            "threshold": "threshold",
        }
    )
    lines.extend(
        [
            "## 3. Sensitivity experiment: обучение и выбор только на set_A",
            "",
            "В этом эксперименте все решения разработки принимаются только на `set_A`; `set_B` и `set_C` используются как независимые test-наборы.",
            "",
            markdown_table(
                report,
                columns=[
                    "модель",
                    "train",
                    "test",
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
                float_columns=[
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
            ),
            "",
        ]
    )


def add_inner10_sensitivity(lines: list[str]) -> None:
    df = read_csv("artifacts/sensitivity_svm_inner10/metrics/final_metrics.csv")
    if df is None:
        return
    report = df.rename(
        columns={
            "model": "модель",
            "test_auroc": "AUROC",
            "test_auprc": "AUPRC",
            "test_random_auprc": "random AUPRC",
            "test_auprc_lift": "AUPRC lift",
            "test_brier": "Brier",
            "test_event1": "Event1",
            "test_event2": "Event2",
            "threshold": "threshold",
        }
    )
    lines.extend(
        [
            "## 4. Sensitivity experiment: 10 внутренних fold для SVM meta-model",
            "",
            "Проверка чувствительности SVM+GLM к числу внутренних fold при генерации OOF-скоров для meta-model.",
            "",
            markdown_table(
                report,
                columns=[
                    "модель",
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
                float_columns=[
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
            ),
            "",
        ]
    )


def add_windowed_svm(lines: list[str]) -> None:
    df = read_csv("artifacts/set_a_windowed_svm_common/metrics/final_metrics.csv")
    if df is None:
        return
    report = df.rename(
        columns={
            "model": "модель",
            "train_selection_set": "train",
            "test_set": "test",
            "test_auroc": "AUROC",
            "test_auprc": "AUPRC",
            "test_random_auprc": "random AUPRC",
            "test_auprc_lift": "AUPRC lift",
            "test_brier": "Brier",
            "test_event1": "Event1",
            "test_event2": "Event2",
            "threshold": "threshold",
        }
    )
    lines.extend(
        [
            "## 5. Set_A-only Common-space SVM+GLM с двумя 24-часовыми окнами",
            "",
            "Динамические признаки считались отдельно для окон `0-24h` и `24-48h`; обучение и threshold selection выполнялись только на `set_A`.",
            "",
            markdown_table(
                report,
                columns=[
                    "модель",
                    "train",
                    "test",
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
                float_columns=[
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
            ),
            "",
        ]
    )


def add_ablations(lines: list[str]) -> None:
    df = read_csv("artifacts/ablations/metrics/final_metrics.csv")
    if df is None:
        return
    report = df.rename(
        columns={
            "experiment_name": "эксперимент",
            "model_name": "модель",
            "train_sets": "train",
            "test_set": "test",
            "removed_feature_groups": "удалённые группы",
            "auroc": "AUROC",
            "auprc": "AUPRC",
            "random_auprc": "random AUPRC",
            "auprc_lift": "AUPRC lift",
            "brier": "Brier",
            "event1": "Event1",
            "event2": "Event2",
            "selected_threshold": "threshold",
        }
    )
    main = report[(report["train"] == "A+B") & (report["test"] == "C")].copy()
    extra = report[~((report["train"] == "A+B") & (report["test"] == "C"))].copy()
    columns = [
        "эксперимент",
        "модель",
        "n_features",
        "удалённые группы",
        "train",
        "test",
        "AUROC",
        "AUPRC",
        "random AUPRC",
        "AUPRC lift",
        "Brier",
        "Event1",
        "Event2",
        "threshold",
    ]
    floats = [
        "AUROC",
        "AUPRC",
        "random AUPRC",
        "AUPRC lift",
        "Brier",
        "Event1",
        "Event2",
        "threshold",
    ]
    lines.extend(
        [
            "## 6. Ablation experiments на modified common feature space",
            "",
            "В ablation-ready feature space `MechVent` заменён на бинарный признак, а `Urine` представлен как `Urine_total_48h`, `Urine_total_24h`, `Urine_rate_per_hour`, `Urine_count`, `Urine_missing`.",
            "",
            markdown_table(main, columns=columns, float_columns=floats),
            "",
        ]
    )
    if not extra.empty:
        lines.extend(
            [
                "### Дополнительный ablation: set_A-only SVM без observation-process признаков",
                "",
                markdown_table(extra, columns=columns, float_columns=floats),
                "",
            ]
        )
    lines.extend(
        [
            "Краткие выводы по ablation:",
            "",
            "- Удаление `GCS_*` даёт самое заметное падение качества у всех моделей.",
            "- Удаление `*_count` и `*_missing` снижает качество умеренно, но не разрушает модели полностью.",
            "- Только observation-process признаки уже предиктивны выше random AUPRC baseline.",
            "- Даже после удаления `GCS`, `FiO2`, `MechVent`, `*_count`, `*_missing` value-based физиологические и лабораторные признаки сохраняют сигнал выше baseline.",
            "",
        ]
    )


def extract_classical_metrics(metrics: dict | None) -> dict[str, object] | None:
    if not metrics:
        return None
    return {
        "AUROC": metrics.get("auroc"),
        "AUPRC": metrics.get("auprc"),
        "random AUPRC": metrics.get("random_auprc"),
        "AUPRC lift": metrics.get("auprc_lift"),
        "Brier": metrics.get("brier_score"),
        "Event1": metrics.get("event1_score"),
        "Event2": metrics.get("event2_score"),
        "threshold": metrics.get("threshold"),
    }


def add_harmonized_classical(lines: list[str]) -> None:
    datasets = [
        ("physionet", "PhysioNet"),
        ("mimic", "MIMIC"),
        ("harmonized", "Harmonized"),
    ]
    models = [
        ("svm_common_glm", "SVM+GLM"),
        ("logistic", "LogReg"),
        ("catboost", "CatBoost"),
    ]
    rows: list[dict[str, object]] = []

    for dataset_key, dataset_label in datasets:
        for model_key, model_label in models:
            if dataset_key == "harmonized":
                path = f"artifacts/harmonized_classical/metrics/harmonized_{model_key}_test_metrics.json"
            else:
                path = (
                    "artifacts/harmonized_classical/metrics/"
                    f"harmonized_{model_key}_test_{dataset_key}_metrics.json"
                )
            metrics = extract_classical_metrics(load_json(path))
            if metrics is None:
                continue
            rows.append({"датасет": dataset_label, "модель": model_label, **metrics})

    report = pd.DataFrame(rows)
    lines.extend(
        [
            "## 7. Harmonized classical: метрики на трёх датасетах",
            "",
            "SVM+GLM соответствует `svm_common_glm`. Logistic Regression без Optuna, CatBoost — с Optuna.",
            "",
            markdown_table(
                report,
                columns=[
                    "датасет",
                    "модель",
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
                float_columns=[
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
            ),
            "",
        ]
    )


def extract_sequence_metrics(metrics: dict | None) -> dict[str, object] | None:
    if not metrics:
        return None
    test_metrics = metrics.get("test_metrics")
    if not isinstance(test_metrics, dict):
        return None
    return {
        "AUROC": test_metrics.get("auroc"),
        "AUPRC": test_metrics.get("auprc"),
        "random AUPRC": test_metrics.get("random_auprc"),
        "AUPRC lift": test_metrics.get("auprc_lift"),
        "Brier": test_metrics.get("brier"),
        "Event1": test_metrics.get("event1"),
        "Event2": test_metrics.get("event2"),
        "threshold": test_metrics.get("threshold"),
    }


def add_sequence_models(lines: list[str]) -> None:
    datasets = [
        ("physionet", "PhysioNet"),
        ("mimic", "MIMIC"),
        ("harmonized", "Harmonized"),
    ]
    models = [
        ("tcn", "TCN"),
        ("grud", "GRUD"),
    ]
    rows: list[dict[str, object]] = []

    for dataset_key, dataset_label in datasets:
        for model_key, model_label in models:
            path = f"artifacts/sequence_models/{dataset_key}/{model_key}/metrics.json"
            metrics = extract_sequence_metrics(load_json(path))
            if metrics is None:
                continue
            rows.append({"датасет": dataset_label, "модель": model_label, **metrics})

    report = pd.DataFrame(rows)
    lines.extend(
        [
            "## 8. Sequence models: метрики на трёх датасетах",
            "",
            "Метрики берутся из `artifacts/sequence_models/*/*/metrics.json` (поле `test_metrics`).",
            "",
            markdown_table(
                report,
                columns=[
                    "датасет",
                    "модель",
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
                float_columns=[
                    "AUROC",
                    "AUPRC",
                    "random AUPRC",
                    "AUPRC lift",
                    "Brier",
                    "Event1",
                    "Event2",
                    "threshold",
                ],
            ),
            "",
        ]
    )


def add_icu_distribution(lines: list[str]) -> None:
    df = read_csv("artifacts/metrics/icu_mortality_by_icutype_all_sets.csv")
    if df is None:
        return
    report = df.rename(
        columns={
            "ICU_label": "отделение",
            "n_patients": "пациентов",
            "n_survivors": "выжили",
            "n_deaths": "умерли",
            "mortality_rate_percent": "смертность, %",
        }
    )
    lines.extend(
        [
            "## 9. Распределение смертности по ICUType",
            "",
            markdown_table(
                report,
                columns=["ICUType", "отделение", "пациентов", "выжили", "умерли", "смертность, %"],
                float_columns=["смертность, %"],
            ),
            "",
        ]
    )


def add_interpretability(lines: list[str]) -> None:
    rows: list[dict[str, object]] = []
    for model in ["logistic", "catboost", "svm_glm", "svm_common_glm"]:
        diagnostics = load_json(f"artifacts/interpretability/{model}/diagnostics.json")
        if diagnostics is None:
            continue
        rows.append(
            {
                "модель": model,
                "групп": diagnostics.get("number_of_groups"),
                "признаков": diagnostics.get("number_of_features"),
                "background": diagnostics.get("background_size"),
                "explained": diagnostics.get("explained_size"),
                "max additivity error": diagnostics.get("max_additivity_error"),
                "mean additivity error": diagnostics.get("mean_additivity_error"),
            }
        )
    report = pd.DataFrame(rows)
    if report.empty:
        return
    lines.extend(
        [
            "## 10. Интерпретация: grouped KernelSHAP diagnostics",
            "",
            "SHAP объясняет итоговую вероятность `final_probability`. Background берётся из `set_A + set_B`, explained patients — из `set_C`.",
            "",
            markdown_table(report, float_columns=["max additivity error", "mean additivity error"]),
            "",
            "Global SHAP-графики лежат в `artifacts/interpretability/<model_name>/global_grouped_shap_top20.png`.",
            "",
        ]
    )


def add_artifact_dirs(lines: list[str]) -> None:
    lines.extend(
        [
            "## 11. Основные директории артефактов",
            "",
            "- `artifacts/metrics/` — метрики основного эксперимента и дополнительные dataset-level метрики.",
            "- `artifacts/models/` — модели основного эксперимента.",
            "- `artifacts/oof/` — OOF-predictions основного эксперимента.",
            "- `artifacts/test_predictions/` — predictions на `set_C` основного эксперимента.",
            "- `artifacts/svm_common_space/` — Common-space SVM+GLM experiment.",
            "- `artifacts/harmonized_classical/` — harmonized classical experiments.",
            "- `artifacts/calibration/` — post-hoc calibration artifacts.",
            "- `artifacts/interpretability/` — grouped SHAP artifacts.",
            "- `artifacts/set_a_protocol/` — set_A-only sensitivity experiment.",
            "- `artifacts/set_a_windowed_svm_common/` — two-window SVM sensitivity experiment.",
            "- `artifacts/ablations/` — ablation study artifacts.",
            "- `artifacts/sequence_models/` — метрики и артефакты sequence-моделей.",
            "",
        ]
    )


def add_limitations(lines: list[str]) -> None:
    lines.extend(
        [
            "## 12. Методологические ограничения",
            "",
            "- Результаты относятся к PhysioNet/CinC 2012 и пока не являются внешней клинической валидацией на другой ICU-популяции.",
            "- `Event2` является реконструкцией challenge-style метрики, поэтому его нужно трактовать осторожно.",
            "- Ablation показывает зависимость моделей от групп признаков, но не доказывает причинные эффекты.",
            "- SHAP объясняет поведение обученной модели, а не физиологический механизм смертности.",
            "- Некоторые признаки за первые 48 часов отражают не только состояние пациента, но и процесс мониторинга, интенсивность терапии или уже сформированную клиническую оценку.",
            "",
        ]
    )


if __name__ == "__main__":
    main()
