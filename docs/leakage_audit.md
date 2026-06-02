# Аудит утечек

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
