# Сводка по признакам

## Общий tabular view

- Общее число model-input features для Logistic Regression и CatBoost: `343`.
- Статические descriptors: `Age`, `Gender`, `Height`, `ICUType`, `Weight_admission`, а также missing indicators для этих признаков.
- Для каждой time-series variable за первые 48 часов pipeline вычисляет: `median`, `first`, `last`, `mean`, `min`, `max`, `std`, `count` и missing indicator.
- Простые slope-features намеренно исключены из конфигурации по умолчанию, чтобы итоговый набор признаков был устойчивее и проще для методологического обоснования.

## Article-style SVM view

- Общее число SVM article-view features: `211`.
- Descriptors, используемые paper-inspired pipeline: нормализованные `Age`, `Gender`, `Height` и one-hot `ICUType`.
- Логика time-series: два 24-hour windows, для каждого окна вычисляются `min`, `mean`, `max` после article-style нормализации, обученной только на train-fold.
- Специальная обработка: invasive и non-invasive blood pressure объединяются, `MechVent` исключён для соответствия тексту статьи, `CumUrine` добавлен.

## Потенциально чувствительные или спорные признаки

- Troponin variables разрежены и требуют ручной sanity-check, потому что в старом notebook была ошибка в именовании.
- `Weight` в common view представлен и как admission descriptor (`Weight_admission`), и как динамический time-series блок (`Weight_ts_*`).
- В статье указаны `30` time-series variables, но явные правила преобразования дают больший набор. Это зафиксировано как неоднозначность статьи, а не скрытое принудительное упрощение.
