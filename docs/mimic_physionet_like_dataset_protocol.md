# Протокол построения MIMIC-IV PhysioNet/CinC 2012-like dataset

## Цель

Создать long-format датасет MIMIC-IV, приближенный к постановке PhysioNet/CinC Challenge 2012: прогноз внутрибольничной летальности по данным первых 48 часов после поступления в ICU.

## Единица наблюдения

Одна запись соответствует одной госпитализации `hadm_id`. Для каждой госпитализации берется первый ICU stay. `RecordID = hadm_id`, нулевое время `time zero = intime` первого ICU stay.

## Когорта

- Взрослые пациенты: `age >= 16`.
- Только первый ICU stay внутри `hadm_id`.
- Основная когорта: длительность первого ICU stay `>= 48` часов.
- Целевой признак: `admissions.hospital_expire_flag`.
- Используются только утвержденные отделения: CCU, CVICU/CSRU-like, MICU, SICU/TSICU.
- Neuro ICU, PACU, mixed/intermediate/stepdown units исключены из основной когорты.

Итоговые размеры:

- `hadm_id`: 29651
- `subject_id`: 25551
- deaths: 4043
- mortality rate: 0.1364

## Временное окно

Для динамических переменных используются события:

`charttime/starttime >= intime` и `charttime/starttime < intime + 48h`.

Для `Height` и admission `Weight` разрешено окно `intime - 6h` до `intime + 48h`, потому что это статические/почти статические дескрипторы пациента, которые часто фиксируются около момента поступления.

## Основные правила маппинга

- Не используются будущие данные после первых 48 часов.
- Не используются target-derived, APACHE-derived, SOFA/SAPS-like и score-derived признаки.
- Для лабораторных признаков не смешиваются кровь/сыворотка с мочой, CSF, pleural/body fluid/stool.
- Инвазивное и неинвазивное артериальное давление хранятся отдельно.
- `RespRate` означает дыхательную частоту пациента, а не ventilator set rate.
- `MechVent` означает любую механическую дыхательную поддержку, включая invasive и non-invasive ventilation.
- `Standby` и `Ambient` не считаются самостоятельным доказательством активной вентиляции.
- `Urine` берется только из outputevents urine output itemids.
- `TroponinI` не создается в harmonized MIMIC common space из-за отсутствия пригодного покрытия в выбранной когорте.

## Выходные файлы

- `artifacts/mimic/processed/mimic_physionet_like_cohort.parquet`
- `artifacts/mimic/processed/mimic_timeseries_long.parquet`
- `artifacts/mimic/processed/mimic_static_features.parquet`
- `artifacts/mimic/processed/mimic_variable_coverage.csv`
- `artifacts/mimic/processed/mimic_mapping_used.json`
- `artifacts/mimic/processed/audit/mimic_itemid_event_counts.csv`
- `artifacts/mimic/processed/audit/mimic_dropped_itemids.csv`
- `artifacts/mimic/processed/audit/mimic_duplicate_source_overlap.csv`
- `artifacts/mimic/processed/audit/mimic_filter_audit_before_after.csv`
- `artifacts/mimic/processed/audit/mimic_outlier_warnings_post_filter.csv`

## Покрытие переменных

| variable | n_events | n_patients | patient_coverage |
|---|---:|---:|---:|
| BUN | 122664 | 29622 | 0.999 |
| HR | 1614342 | 29605 | 0.998 |
| SpO2 | 1583975 | 29603 | 0.998 |
| GCS | 398770 | 29597 | 0.998 |
| RespRate | 1601091 | 29597 | 0.998 |
| HCT | 137291 | 29574 | 0.997 |
| Platelets | 119865 | 29573 | 0.997 |
| Na | 126521 | 29572 | 0.997 |
| WBC | 117457 | 29572 | 0.997 |
| Creatinine | 122699 | 29571 | 0.997 |
| HCO3 | 121588 | 29571 | 0.997 |
| K | 129733 | 29571 | 0.997 |
| Glucose | 116554 | 29558 | 0.997 |
| Mg | 117248 | 29546 | 0.996 |
| Weight | 107401 | 29534 | 0.996 |
| Temp | 463616 | 28967 | 0.977 |
| Urine | 897307 | 28878 | 0.974 |
| NIMAP | 944085 | 27736 | 0.935 |
| NISysABP | 944076 | 27735 | 0.935 |
| NIDiasABP | 943749 | 27726 | 0.935 |
| pH | 155141 | 23342 | 0.787 |
| PaO2 | 144751 | 22768 | 0.768 |
| PaCO2 | 144608 | 22765 | 0.768 |
| Lactate | 102998 | 22111 | 0.746 |
| FiO2 | 218608 | 20560 | 0.693 |
| Height | 38717 | 19372 | 0.653 |
| MechVent | 186434 | 18131 | 0.611 |
| Bilirubin | 36801 | 16588 | 0.559 |
| AST | 36192 | 16555 | 0.558 |
| ALT | 36104 | 16411 | 0.553 |
| ALP | 35794 | 16365 | 0.552 |
| MAP | 681336 | 15669 | 0.528 |
| DiasABP | 681864 | 15631 | 0.527 |
| SysABP | 682001 | 15627 | 0.527 |
| SaO2 | 58527 | 12969 | 0.437 |
| Albumin | 19113 | 11744 | 0.396 |
| TroponinT | 24494 | 10803 | 0.364 |
| Cholesterol | 1783 | 1712 | 0.058 |

## Ограничения

Этот датасет является harmonized PhysioNet-like представлением, а не точной копией исходного PhysioNet 2012. Некоторые переменные в MIMIC-IV имеют другую практику измерения, другие itemid и другие источники. Поэтому маппинг сохраняет `source_table`, `source_itemid`, `source_label`, `source_value` и `source_unit` для последующего аудита.

Percentile-based фильтры по значениям не применяются на уровне dataset construction, если они требуют знания train/development split. Их нужно fit-ить позже только на обучающей части конкретного эксперимента.

Отдельно сохранён файл `mimic_outlier_warnings_post_filter.csv`: он не означает автоматическое удаление строк, а подсвечивает значения, которые нужно проверить перед построением агрегированных признаков или sequence-моделей.
