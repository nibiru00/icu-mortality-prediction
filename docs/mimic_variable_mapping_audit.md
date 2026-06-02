# MIMIC -> PhysioNet variable mapping audit

Этот отчёт проверяет candidate mapping MIMIC `itemid` к PhysioNet-like переменным.
Цель отчёта - не построить финальный датасет, а зафиксировать, какие `itemid` выбраны, какие альтернативы найдены в словарях, каковы единицы, покрытие и распределения значений.

## Cohort для аудита

- Единица наблюдения: `hadm_id`, первый ICU stay внутри госпитализации.
- Фильтр отделений: `CCU`, `CVICU`, `MICU`, `SICU`, `TSICU`.
- Фильтр длительности: первый ICU stay `>=48h`.
- Размер cohort: `29651` госпитализаций.
- In-hospital deaths: `4043` (13.64%).

## Основные артефакты

- Config mapping: `configs/mimic_variable_mapping.json`
- Selected mapping items: `artifacts/mimic/mapping_audit/selected_mapping_items.csv`
- Dictionary candidates: `artifacts/mimic/mapping_audit/dictionary_candidates.csv`
- Item statistics: `artifacts/mimic/mapping_audit/selected_itemid_48h_stats.csv`
- Variable coverage summary: `artifacts/mimic/mapping_audit/variable_coverage_summary.csv`

## Переменные с broad/sensitive источниками

| canonical_variable   |   n_selected_itemids |   n_broad_itemids |   max_itemid_coverage_percent |
|:---------------------|---------------------:|------------------:|------------------------------:|
| ALP                  |                    2 |                 1 |                        55.192 |
| ALT                  |                    2 |                 1 |                        55.88  |
| AST                  |                    2 |                 1 |                        55.853 |
| Albumin              |                    2 |                 1 |                        39.459 |
| BUN                  |                    2 |                 1 |                        99.73  |
| Bilirubin            |                    2 |                 1 |                        55.759 |
| Creatinine           |                    2 |                 1 |                        99.734 |
| Glucose              |                    4 |                 2 |                        99.686 |
| HCO3                 |                    2 |                 1 |                        99.73  |
| HCT                  |                    3 |                 2 |                        99.74  |
| K                    |                    4 |                 2 |                        99.73  |
| MechVent             |                    4 |                 3 |                        60.382 |
| Na                   |                    4 |                 2 |                        99.737 |
| TroponinT            |                    2 |                 1 |                        36.414 |
| Urine                |                   15 |                 5 |                        83.083 |
| WBC                  |                    3 |                 2 |                        99.737 |

## Переменные с низким покрытием выбранных itemid

Низкое покрытие не означает ошибку mapping: часть лабораторных показателей действительно редкая. Но такие переменные нужно отдельно учитывать при интерпретации missingness.

| canonical_variable   |   n_selected_itemids |   max_itemid_coverage_percent |   strict_events |   broad_events |
|:---------------------|---------------------:|------------------------------:|----------------:|---------------:|
| TroponinI            |                    2 |                             0 |               0 |              0 |

## Кандидаты, найденные словарём и требующие ручного просмотра

Это места, где synonym search нашёл потенциальные `itemid`, но они не включены в текущий mapping и не были автоматически отброшены как score/alarm/descriptor.

| canonical_variable   | dictionary     |   itemid | label                           | category                    | unitname   | linksto     |
|:---------------------|:---------------|---------:|:--------------------------------|:----------------------------|:-----------|:------------|
| ALP                  | lab_dictionary |    51241 | Leukocyte Alkaline Phosphatase  | Hematology                  | nan        | nan         |
| Albumin              | icu_dictionary |   220861 | Albumin (Human) 20%             | Fluids - Other (Not In Use) | mL         | inputevents |
| Albumin              | icu_dictionary |   220862 | Albumin 25%                     | Blood Products/Colloids     | mL         | inputevents |
| Albumin              | icu_dictionary |   220863 | Albumin (Human) 4%              | Fluids - Other (Not In Use) | mL         | inputevents |
| Albumin              | icu_dictionary |   220864 | Albumin 5%                      | Blood Products/Colloids     | mL         | inputevents |
| Albumin              | icu_dictionary |   227456 | Albumin                         | Labs                        | nan        | chartevents |
| Albumin              | lab_dictionary |    50835 | Albumin, Ascites                | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51019 | Albumin, Joint Fluid            | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51025 | Albumin, Body Fluid             | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51046 | Albumin, Pleural                | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51069 | Albumin, Urine                  | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51070 | Albumin/Creatinine, Urine       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51775 | (Albumin)                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51776 | <Albumin>                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51777 | Albumin, CSF                    | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51807 | (Albumin)                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51836 | <Albumin>                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51897 | Surfactant/Albumin              | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51910 | (Albumin)                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51926 | (Albumin)                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    51927 | Albumin, Stool                  | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    52022 | Albumin, Blood                  | Blood Gas                   | nan        | nan         |
| Albumin              | lab_dictionary |    52703 | Albumin, Urine                  | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    53116 | (Albumin)                       | Chemistry                   | nan        | nan         |
| Albumin              | lab_dictionary |    53138 | (Albumin)                       | Chemistry                   | nan        | nan         |
| BUN                  | icu_dictionary |   225624 | BUN                             | Labs                        | nan        | chartevents |
| BUN                  | lab_dictionary |    50851 | Urea Nitrogen, Ascites          | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51045 | Urea Nitrogen, Body Fluid       | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51104 | Urea Nitrogen, Urine            | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51804 | Urea Nitrogen, CSF              | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51825 | Urea Nitrogen, Joint Fluid      | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51842 | Bun                             | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51922 | Urea Nitrogen, Pleural          | Chemistry                   | nan        | nan         |
| BUN                  | lab_dictionary |    51951 | Urea Nitrogen, Stool            | Chemistry                   | nan        | nan         |
| Bilirubin            | icu_dictionary |   225651 | Direct Bilirubin                | Labs                        | nan        | chartevents |
| Bilirubin            | icu_dictionary |   225690 | Total Bilirubin                 | Labs                        | nan        | chartevents |
| Bilirubin            | lab_dictionary |    50838 | Bilirubin, Total, Ascites       | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    50883 | Bilirubin, Direct               | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    50884 | Bilirubin, Indirect             | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51028 | Bilirubin, Total, Body Fluid    | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51049 | Bilirubin, Total, Pleural       | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51464 | Bilirubin                       | Hematology                  | nan        | nan         |
| Bilirubin            | lab_dictionary |    51465 | Bilirubin Crystals              | Hematology                  | nan        | nan         |
| Bilirubin            | lab_dictionary |    51568 | Bilirubin, Neonatal             | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51569 | Bilirubin, Neonatal, Direct     | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51570 | Bilirubin, Neonatal, Indirect   | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51783 | Bilirubin, Total, CSF           | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51812 | Bilirubin, Total, Joint Fluid   | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51932 | Bilirubin, Total, Stool         | Chemistry                   | nan        | nan         |
| Bilirubin            | lab_dictionary |    51966 | Bilirubin                       | Chemistry                   | nan        | nan         |
| Cholesterol          | icu_dictionary |   220603 | Cholesterol                     | Labs                        | nan        | chartevents |
| Cholesterol          | lab_dictionary |    50840 | Cholesterol, Ascites            | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    50903 | Cholesterol Ratio (Total/HDL)   | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    50904 | Cholesterol, HDL                | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    50905 | Cholesterol, LDL, Calculated    | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    50906 | Cholesterol, LDL, Measured      | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    51031 | Cholesterol, Body Fluid         | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    51051 | Cholesterol, Pleural            | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    51472 | Cholesterol Crystals            | Hematology                  | nan        | nan         |
| Cholesterol          | lab_dictionary |    51785 | Cholesterol, CSF                | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    51814 | Cholesterol, Joint Fluid        | Chemistry                   | nan        | nan         |
| Cholesterol          | lab_dictionary |    51935 | Cholesterol, Stool              | Chemistry                   | nan        | nan         |
| Creatinine           | icu_dictionary |   220615 | Creatinine (serum)              | Labs                        | nan        | chartevents |
| Creatinine           | icu_dictionary |   229761 | Creatinine (whole blood)        | Labs                        | nan        | chartevents |
| Creatinine           | lab_dictionary |    50841 | Creatinine, Ascites             | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51021 | Creatinine, Joint Fluid         | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51032 | Creatinine, Body Fluid          | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51052 | Creatinine, Pleural             | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51067 | 24 hr Creatinine                | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51070 | Albumin/Creatinine, Urine       | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51073 | Amylase/Creatinine Ratio, Urine | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51080 | Creatinine Clearance            | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51081 | Creatinine, Serum               | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51082 | Creatinine, Urine               | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51099 | Protein/Creatinine Ratio        | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51106 | Urine Creatinine                | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51787 | Creatinine, CSF                 | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51937 | Creatinine, Stool               | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51963 | Amylase/Creatinine Clearance    | Chemistry                   | nan        | nan         |
| Creatinine           | lab_dictionary |    51977 | Creatinine, Blood               | Chemistry                   | nan        | nan         |

Показаны первые 80 из 456 кандидатов; полный список в CSV.

## Как читать `selected_itemid_48h_stats.csv`

- `n_events` - число событий выбранного `itemid` в первые 48 часов.
- `n_hadm_covered` - число госпитализаций cohort, где этот `itemid` встретился хотя бы один раз.
- `coverage_percent` - покрытие cohort этим `itemid`.
- `observed_unit` - фактическая единица из event table.
- `min/p01/median/p99/max` - грубый sanity-check распределения.

## Методологическое решение

Синонимы используются только для поиска кандидатов. Финальный pipeline должен использовать фиксированный `configs/mimic_variable_mapping.json`. Перед extractor шагом нужно вручную просмотреть строки `candidate_review_needed` и принять решение: `include_strict`, `include_broad` или `exclude_with_reason`.
