# Ablation Results Summary

## Цель

Ablation study оценивает, насколько модели зависят от групп признаков, которые могут отражать не только физиологическое состояние пациента, но и процесс наблюдения, клиническую оценку и интенсивность терапии.

## Группы признаков

- Физиологические и лабораторные значения: агрегаты vitals/labs за первые 48 часов.
- Клиническая оценка: `GCS_*` признаки, отражающие уровень сознания.
- Интенсивность терапии: `FiO2_*` и бинарный `MechVent`.
- Процесс наблюдения: признаки `*_count` и `*_missing`, отражающие частоту/наличие измерений.

В ablation-ready common feature space `MechVent` заменен на бинарный признак, а `Urine` представлен как `Urine_total_48h`, `Urine_total_24h`, `Urine_rate_per_hour`, `Urine_count`, `Urine_missing`.

## Финальные метрики на set_C

| experiment_name               | model_name     |   n_features |    auroc |    auprc |   random_auprc |    brier |   event1 |     event2 |
|:------------------------------|:---------------|-------------:|---------:|---------:|---------------:|---------:|---------:|-----------:|
| full_common                   | logistic       |          331 | 0.874203 | 0.557925 |        0.14625 | 0.089162 | 0.532231 |   36.9698  |
| full_common                   | catboost       |          331 | 0.874734 | 0.559101 |        0.14625 | 0.131837 | 0.526917 | 1124.72    |
| full_common                   | svm_common_glm |          331 | 0.876405 | 0.566059 |        0.14625 | 0.088008 | 0.545145 |    6.24126 |
| no_observation_process        | logistic       |          254 | 0.861461 | 0.541608 |        0.14625 | 0.091586 | 0.515966 |   37.8593  |
| no_observation_process        | catboost       |          254 | 0.870973 | 0.551632 |        0.14625 | 0.134337 | 0.523654 | 1169.8     |
| no_observation_process        | svm_common_glm |          254 | 0.871392 | 0.55696  |        0.14625 | 0.089089 | 0.528271 |    7.47165 |
| no_gcs                        | logistic       |          322 | 0.838503 | 0.48785  |        0.14625 | 0.097427 | 0.463248 |   32.076   |
| no_gcs                        | catboost       |          322 | 0.845305 | 0.489727 |        0.14625 | 0.14765  | 0.48254  | 1368.5     |
| no_gcs                        | svm_common_glm |          322 | 0.852348 | 0.51028  |        0.14625 | 0.0947   | 0.476923 |   29.2488  |
| no_gcs_no_observation_process | logistic       |          247 | 0.819193 | 0.469889 |        0.14625 | 0.099769 | 0.460396 |   18.6542  |
| no_gcs_no_observation_process | catboost       |          247 | 0.841743 | 0.489228 |        0.14625 | 0.145975 | 0.48414  | 1309.98    |
| no_gcs_no_observation_process | svm_common_glm |          247 | 0.841295 | 0.500557 |        0.14625 | 0.096294 | 0.477848 |   26.8718  |
| no_treatment_intensity        | logistic       |          321 | 0.871533 | 0.554195 |        0.14625 | 0.0898   | 0.527183 |   44.6361  |
| no_treatment_intensity        | catboost       |          321 | 0.870936 | 0.557651 |        0.14625 | 0.136366 | 0.51876  | 1221.29    |
| no_treatment_intensity        | svm_common_glm |          321 | 0.876559 | 0.561153 |        0.14625 | 0.088467 | 0.542088 |   19.559   |
| no_clinically_mediated        | logistic       |          239 | 0.812921 | 0.457428 |        0.14625 | 0.101173 | 0.462437 |   21.4034  |
| no_clinically_mediated        | catboost       |          239 | 0.841855 | 0.488208 |        0.14625 | 0.145838 | 0.481481 | 1308.04    |
| no_clinically_mediated        | svm_common_glm |          239 | 0.835822 | 0.486949 |        0.14625 | 0.097598 | 0.456964 |   20.6927  |
| only_observation_process      | logistic       |           77 | 0.734291 | 0.311074 |        0.14625 | 0.113955 | 0.341216 |   45.017   |
| only_observation_process      | catboost       |           77 | 0.774758 | 0.363464 |        0.14625 | 0.18276  | 0.37931  | 2058.85    |
| only_observation_process      | svm_common_glm |           77 | 0.754557 | 0.32302  |        0.14625 | 0.112305 | 0.34359  |   49.3265  |
| only_gcs                      | logistic       |            9 | 0.790635 | 0.393931 |        0.14625 | 0.105336 | 0.418803 |   82.3041  |
| only_gcs                      | catboost       |            9 | 0.794345 | 0.41776  |        0.14625 | 0.180944 | 0.415385 | 1887.42    |
| only_gcs                      | svm_common_glm |            9 | 0.672321 | 0.230403 |        0.14625 | 0.119898 | 0.221408 |   97.5538  |
| only_values_no_process        | logistic       |          254 | 0.861461 | 0.541608 |        0.14625 | 0.091586 | 0.515966 |   37.8593  |
| only_values_no_process        | catboost       |          254 | 0.870973 | 0.551632 |        0.14625 | 0.134337 | 0.523654 | 1169.8     |
| only_values_no_process        | svm_common_glm |          254 | 0.871392 | 0.55696  |        0.14625 | 0.089089 | 0.528271 |    7.47165 |

## Краткая интерпретация

- `catboost` full_common: AUROC=0.875, AUPRC=0.559. Без observation-process AUPRC=0.552. Без GCS AUPRC=0.490. Без GCS/FiO2/MechVent/count/missing AUPRC=0.488. Только observation-process AUPRC=0.363.
- `logistic` full_common: AUROC=0.874, AUPRC=0.558. Без observation-process AUPRC=0.542. Без GCS AUPRC=0.488. Без GCS/FiO2/MechVent/count/missing AUPRC=0.457. Только observation-process AUPRC=0.311.
- `svm_common_glm` full_common: AUROC=0.876, AUPRC=0.566. Без observation-process AUPRC=0.557. Без GCS AUPRC=0.510. Без GCS/FiO2/MechVent/count/missing AUPRC=0.487. Только observation-process AUPRC=0.323.

## Ограничения

Некоторые признаки доступны в первые 48 часов и формально корректны для прогнозирования, но частично отражают клиническую практику, интенсивность мониторинга или уже сформированную клиническую оценку. Поэтому их важность не следует интерпретировать как обнаружение новых физиологических механизмов.
