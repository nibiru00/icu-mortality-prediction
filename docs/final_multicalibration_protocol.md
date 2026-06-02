# Финальный протокол калибровки

Дата запуска: 2026-05-14.

## Модели

Калибровка запущена для 15 model/dataset combinations:

- Logistic Regression: PhysioNet, MIMIC, Harmonized.
- CatBoost: PhysioNet, MIMIC, Harmonized.
- Common-space SVM+GLM: PhysioNet, MIMIC, Harmonized.
- TCN: PhysioNet, MIMIC, Harmonized.
- GRU-D: PhysioNet, MIMIC, Harmonized.

Единый входной каталог prediction-файлов:

`artifacts/final_calibration_inputs_all_models/`

## Методы

Сравнивались:

- `none`
- `platt`
- `beta`
- `isotonic`

Для Platt использован вход `logit(probability)`.

## Протокол без leakage

- Калибратор выбирается только по development OOF predictions.
- Для каждого метода calibrated OOF probabilities строятся cross-fitted:
  - `StratifiedGroupKFold`
  - `group = Source + subject_id`
  - стратификация сначала `target + Source + ICUType`, при необходимости fallback.
- Final calibrator обучается на всех development OOF predictions.
- Test predictions используются только после выбора метода.

## Правило выбора

Для каждого метода кроме `none` считается paired grouped bootstrap относительно raw predictions:

`delta_brier = Brier(none) - Brier(method)`

Метод допускается к выбору, если:

1. 95% bootstrap CI для `delta_brier` полностью выше 0.
2. `AUPRC(method) - AUPRC(none) >= -0.001`.

Если допущенных методов нет, выбирается `none`.

Если допущенных методов несколько:

1. Берётся метод с максимальным средним `delta_brier`.
2. Если более простой метод хуже меньше чем на `0.0005`, выбирается более простой метод.

Порядок простоты:

`none < platt < beta < isotonic`

## Сохранённые артефакты

Результаты:

`artifacts/final_multicalibration_n500/`

Для каждой модели сохранены:

- `candidate_metrics.csv`
- `bootstrap_samples.csv`
- `bootstrap_summary.csv`
- `selection_table.csv`
- `selected_calibration.json`
- `selected_calibrator.joblib`
- `calibrator_none.joblib`
- `calibrator_platt.joblib`
- `calibrator_beta.joblib`
- `calibrator_isotonic.joblib`
- `development_predictions_all_methods.csv`
- `test_predictions_all_methods.csv`
- calibration curve CSV/PNG для каждого метода
- общий график calibration curves для development и test

Сводная таблица:

`artifacts/final_multicalibration_n500/summary.csv`

