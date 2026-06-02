from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ExperimentConfig
from .features.common import get_common_model_columns
from .features.specs import get_svm_article_feature_names
from .utils.io import save_text


def write_notebook_audit(path: Path) -> None:
    content = """# Аудит старого notebook

## Переиспользовать с минимальным рефакторингом

- `process_all_files`: базовую идею итерации по файлам можно сохранить после переноса в детерминированный модуль с логированием и поддержкой кэша.
- `score1_min_se_ppv`: служебную метрику можно сохранить после переноса в отдельный модуль метрик.

## Переиспользовать после методологического исправления

- `process_file_`: идея patient-level агрегации полезна, но реализацию пришлось полностью переписать из-за порядка по времени, именования признаков, обработки пропусков и ошибки с `TroponinI/T`.
- `main_create_data`: общая идея объединения признаков с outcomes полезна, но потребовались новая cache-policy, поддержка `set_C` и исправленная работа с путями.
- `find_best_threshold_score1`: переиспользован только в leakage-safe схеме выбора threshold по OOF-предсказаниям на development data.
- `physionet2012_event2_score`: переиспользован только после переписывания под official challenge logic.

## Не переиспользовать

- `BoxCoxPerFeature`: исключён из нового основного pipeline, потому что не требуется статьёй, усложняет методологию и не показал явной пользы в ранних экспериментах.
- `AgeSexGroupMeanImputer`: исключён из нового основного pipeline, потому что стандартная imputation только по train-fold проще и легче обосновывается.
- Calibration-блоки из notebook: не переиспользуются, потому что там калибровка и выбор threshold выполнялись на данных, уже использованных in-sample.
- Протокол `train_test_split` вида `A -> B`: не переиспользуется, потому что новый протокол использует `A+B` как development и заблокированный `C` как final test.
- Ветка KNN-imputation на полном датасете, exploratory-код, дубли ячеек и вручную внесённые итоговые числа: не переиспользуются.

## Важные выводы

- В старом notebook использовались `TropI`/`TropT`, тогда как в raw dataset используются `TroponinI`/`TroponinT`. Из-за этого старые troponin-признаки фактически были полностью пропущены.
- В notebook смешивались exploratory evaluation и финальное отчётное представление результатов. В новой реализации preprocessing, CV, OOF-prediction, threshold selection и final test evaluation разделены явно.
"""
    save_text(path, content)


def write_assumptions_and_decisions(path: Path) -> None:
    content = """# Допущения и принятые решения

- `set_C` рассматривается как финальный заблокированный test set. Его метки могут локально существовать, но pipeline использует их только на этапе окончательной оценки.
- Общий tabular feature view используется совместно для Logistic Regression и CatBoost. Для SVM применён отдельный article-faithful feature view, потому что в статье нормализация сырых измерений выполняется до агрегации.
- Для common tabular feature view по умолчанию отключены простые slope-признаки. Для устойчивости и поддерживаемости были выбраны summary statistics, counts и missing indicators.
- Дополнительная post-hoc calibration по умолчанию не применяется. Вместо этого pipeline сохраняет вероятности и calibration diagnostics, чтобы анализ калибровки можно было добавить позже без лишнего leakage-sensitive этапа.
- В воспроизведении SVM-статьи есть неоднозначность: в статье сказано, что финальный дизайн использовал 4 descriptors и 30 time-series variables, но явное описание обработки переменных даёт больше признаков после объединения invasive/non-invasive blood pressure и добавления `CumUrine`. Реализация следует явной логике преобразования и отдельно документирует это расхождение.
- В article-style SVM reproduction сырые выходы трактуются как значения `NuSVC.decision_function`, которые затем сортируются и подаются в probit GLM.
- Идея выбора threshold из статьи сохранена только концептуально. В новой реализации threshold выбирается по OOF-predictions на development data, а не по in-sample training predictions.
"""
    save_text(path, content)


def write_leakage_audit(path: Path) -> None:
    content = """# Аудит утечек

## Основные риски leakage

- Прямо target-related столбцы: `SAPS-I`, `SOFA`, `Length_of_stay`, `Survival`.
- Fit preprocessing на всём development set до cross-validation.
- Выбор threshold на `set_C`.
- Калибровка или обучение meta-model на in-sample выходах базовых моделей.
- Early stopping с использованием validation data вне текущего train-fold.

## Как текущая реализация избегает утечек

- Все target-related столбцы сохраняются только как metadata и исключаются из model inputs.
- Preprocessing для Logistic Regression находится внутри estimator и обучается отдельно внутри каждого CV-fold.
- Early stopping у CatBoost, когда он используется, берёт внутренний validation split только из текущего train-fold.
- Выбор threshold основан на OOF probabilities на `A+B`.
- `set_C` не используется для preprocessing, hyperparameter selection, threshold selection, calibration и выбора модели.

## SVM-specific проверки на утечки

- Article-style variable normalization обучается только на текущих training records.
- Probit GLM не обучается на in-sample выходах SVM. Он обучается на inner OOF base-model outputs, полученных только внутри training data.
- Финальные test-predictions на `set_C` используют ансамбль базовых SVM, переобученный на всём development pool после фиксации всех решений.
"""
    save_text(path, content)


def write_feature_summary(path: Path, common_df: pd.DataFrame) -> None:
    common_columns = get_common_model_columns(common_df)
    article_feature_names = get_svm_article_feature_names()
    content = f"""# Сводка по признакам

## Общий tabular view

- Общее число model-input features для Logistic Regression и CatBoost: `{len(common_columns)}`.
- Статические descriptors: `Age`, `Gender`, `Height`, `ICUType`, `Weight_admission`, а также missing indicators для этих признаков.
- Для каждой time-series variable за первые 48 часов pipeline вычисляет: `median`, `first`, `last`, `mean`, `min`, `max`, `std`, `count` и missing indicator.
- Простые slope-features намеренно исключены из конфигурации по умолчанию, чтобы итоговый набор признаков был устойчивее и проще для методологического обоснования.

## Article-style SVM view

- Общее число SVM article-view features: `{len(article_feature_names)}`.
- Descriptors, используемые paper-inspired pipeline: нормализованные `Age`, `Gender`, `Height` и one-hot `ICUType`.
- Логика time-series: два 24-hour windows, для каждого окна вычисляются `min`, `mean`, `max` после article-style нормализации, обученной только на train-fold.
- Специальная обработка: invasive и non-invasive blood pressure объединяются, `MechVent` исключён для соответствия тексту статьи, `CumUrine` добавлен.

## Потенциально чувствительные или спорные признаки

- Troponin variables разрежены и требуют ручной sanity-check, потому что в старом notebook была ошибка в именовании.
- `Weight` в common view представлен и как admission descriptor (`Weight_admission`), и как динамический time-series блок (`Weight_ts_*`).
- В статье указаны `30` time-series variables, но явные правила преобразования дают больший набор. Это зафиксировано как неоднозначность статьи, а не скрытое принудительное упрощение.
"""
    save_text(path, content)


def write_experiment_summary(
    path: Path,
    config: ExperimentConfig,
    results_df: pd.DataFrame | None = None,
) -> None:
    metrics_block = ""
    if results_df is not None and not results_df.empty:
        metrics_block = "\n## Сохранённые результаты\n\n" + results_df.to_markdown(index=False) + "\n"
    content = f"""# Сводка по эксперименту

## Протокол

- Пул разработки: `set_A + set_B`.
- Финальный заблокированный тестовый набор: `set_C`.
- Кросс-валидация на development stage: `{config.cv.n_splits}` стратифицированных folds с `random_state={config.cv.random_state}`.
- Выбор threshold: только по OOF-predictions на development stage.
- Финальный шаг: refit на всём development pool и затем однократная оценка на `set_C`.

## Основные метрики

- AUROC
- AUPRC
- Р‘Р°Р·РѕРІР°СЏ РѕС†РµРЅРєР° РґР»СЏ СЃР»СѓС‡Р°Р№РЅРѕРіРѕ РєР»Р°СЃСЃРёС„РёРєР°С‚РѕСЂР° РїРѕ AUPRC: РґРѕР»СЏ РїРѕР·РёС‚РёРІРЅРѕРіРѕ РєР»Р°СЃСЃР° (`positive_rate`)
- Brier score
- Official-style метрика Event 1 `min(sensitivity, PPV)` с threshold, зафиксированным по development data
- Official-style нормированный Hosmer-Lemeshow score для Event 2

## Сохраняемые артефакты

- Обработанные таблицы в `artifacts/processed`
- OOF-predictions в `artifacts/oof`
- Финальные предсказания для `set_C` в `artifacts/test_predictions`
- Обученные модели в `artifacts/models`
- Таблицы метрик в `artifacts/metrics`
- Диагностические графики вероятностей в `artifacts/figures`
{metrics_block}
"""
    save_text(path, content)
