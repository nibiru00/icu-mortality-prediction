# Финальный выбор калибратора по Event2

Дата: 2026-05-14.

Переобучение моделей и калибраторов не выполнялось.
Использованы уже сохранённые cross-fitted calibrated OOF predictions и bootstrap summaries из:

`artifacts/final_multicalibration_n500/`

Новый выбор выполнен скриптом:

`scripts/reselect_calibration_by_event2.py`

Результаты сохранены в:

`artifacts/final_multicalibration_event2_selection_n500/`

## Критерий

Для каждого метода `M` из `platt`, `beta`, `isotonic`:

`delta_Event2 = Event2(none) - Event2(M)`

Метод допускается к выбору, если:

1. 95% paired grouped bootstrap CI для `delta_Event2` полностью выше 0.
2. `AUPRC(M) - AUPRC(none) >= -0.001`.

Если допустимых методов нет, выбирается `none`.

Если допустимых методов несколько, выбирается метод с максимальным средним `delta_Event2`.

## Итог

По новому критерию:

- `none`: 10 моделей;
- `platt`: 3 модели;
- `beta`: 2 модели;
- `isotonic`: 0 моделей.

Выбраны не-raw версии:

- `harmonized_catboost` -> `beta`
- `harmonized_logistic` -> `beta`
- `mimic_catboost` -> `platt`
- `physionet_catboost` -> `platt`
- `physionet_grud` -> `platt`

Сводка:

`artifacts/final_multicalibration_event2_selection_n500/summary.csv`

