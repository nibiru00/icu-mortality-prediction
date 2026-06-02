# Допущения и принятые решения

- `set_C` рассматривается как финальный заблокированный test set. Его метки могут локально существовать, но pipeline использует их только на этапе окончательной оценки.
- Общий tabular feature view используется совместно для Logistic Regression и CatBoost. Для SVM применён отдельный article-faithful feature view, потому что в статье нормализация сырых измерений выполняется до агрегации.
- Для common tabular feature view по умолчанию отключены простые slope-признаки. Для устойчивости и поддерживаемости были выбраны summary statistics, counts и missing indicators.
- Дополнительная post-hoc calibration по умолчанию не применяется. Вместо этого pipeline сохраняет вероятности и calibration diagnostics, чтобы анализ калибровки можно было добавить позже без лишнего leakage-sensitive этапа.
- В воспроизведении SVM-статьи есть неоднозначность: в статье сказано, что финальный дизайн использовал 4 descriptors и 30 time-series variables, но явное описание обработки переменных даёт больше признаков после объединения invasive/non-invasive blood pressure и добавления `CumUrine`. Реализация следует явной логике преобразования и отдельно документирует это расхождение.
- В article-style SVM reproduction сырые выходы трактуются как значения `NuSVC.decision_function`, которые затем сортируются и подаются в probit GLM.
- Идея выбора threshold из статьи сохранена только концептуально. В новой реализации threshold выбирается по OOF-predictions на development data, а не по in-sample training predictions.
