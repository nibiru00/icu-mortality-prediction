# Эксперименты по выбору временного окна для common-space SVM+GLM

Цель этих экспериментов - проверить гипотезу, стоит ли вместо единой 48-часовой агрегации использовать два отдельных окна `0-24h` и `24-48h` для common-space SVM+GLM.

Сравнивались две версии:

- `48h`: стандартное common feature space, агрегаты по первым 48 часам.
- `two24h`: те же типы агрегатов, но отдельно для окон `0-24h` и `24-48h`.

Во всех bootstrap-сравнениях использовался paired bootstrap: обе модели сравнивались на одних и тех же пациентах/госпитализациях. Положительное значение delta означает преимущество 48h-версии:

- `AUROC_48h - AUROC_two24h`;
- `AUPRC_48h - AUPRC_two24h`;
- `Brier_two24h - Brier_48h`, так как меньше Brier лучше;
- `Event1_48h - Event1_two24h`;
- `Event2_two24h - Event2_48h`, так как меньше Event2 лучше.

## Краткий вывод

Двухоконное представление не дало устойчивого преимущества. На основной PhysioNet development-проверке `A+B OOF` 48h-версия была лучше по всем point estimates и статистически устойчиво лучше по AUROC. На MIMIC two24h также не показала устойчивого выигрыша: все bootstrap CI пересекали 0, при этом число признаков почти удваивалось. Поэтому в основной pipeline целесообразно оставить более простую и устойчивую 48h-агрегацию, а two24h рассматривать как sensitivity experiment.

## 1. Set_A -> Set_B bootstrap

Первичная проверка: модель обучалась и threshold выбирался только на `set_A`, сравнение проводилось на `set_B`.

- Данные: `PhysioNet set_B`
- Протокол: `set_A-only training/threshold; paired bootstrap on set_B`
- Метрики: `artifacts/set_a_windowed_svm_common/bootstrap_48h_vs_two24h_set_b/full_set_b_metrics.csv`
- Bootstrap: `artifacts/set_a_windowed_svm_common/bootstrap_48h_vs_two24h_set_b/bootstrap_summary.csv`
- Подробный отчет: `artifacts/set_a_windowed_svm_common/bootstrap_48h_vs_two24h_set_b/bootstrap_report.md`

### Метрики

| model | AUROC | AUPRC | Brier | Event1 | Event2 |
|---|---:|---:|---:|---:|---:|
| `svm_common_glm_48h` | 0.8618 | 0.5257 | 0.0896 | 0.5033 | 17.9057 |
| `svm_common_glm_two24h` | 0.8601 | 0.5228 | 0.0897 | 0.4984 | 12.0371 |

### Bootstrap

| delta | mean | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| AUROC: 48h - two24h | 0.0017 | [-0.0041; 0.0076] | 0.7214 |
| AUPRC: 48h - two24h | 0.0031 | [-0.0163; 0.0234] | 0.6240 |
| Brier improvement 48h | 0.0001 | [-0.0016; 0.0018] | 0.5430 |
| Event1: 48h - two24h | 0.0046 | [-0.0192; 0.0282] | 0.6544 |
| Event2 improvement 48h | -2.1767 | [-33.0329; 27.6983] | 0.4348 |

## 2. PhysioNet A+B OOF bootstrap

Основная development-проверка гипотезы: обе версии сравниваются на OOF-предсказаниях `set_A + set_B` с одинаковыми folds; `set_C` не используется.

- Данные: `PhysioNet set_A + set_B OOF`
- Протокол: `shared 5-fold OOF on A+B; paired bootstrap on OOF predictions`
- Метрики: `artifacts/svm_common_window_oof_comparison/metrics/oof_metrics.csv`
- Bootstrap: `artifacts/svm_common_window_oof_comparison/bootstrap/bootstrap_summary.csv`
- Подробный отчет: `artifacts/svm_common_window_oof_comparison/docs/svm_common_window_oof_comparison.md`

### Метрики

| model | data | n_features | AUROC | AUPRC | random AUPRC | AUPRC lift | Brier | Event1 | Event2 | threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `svm_common_glm_48h` | A+B | 343 | 0.8656 | 0.5406 | 0.1403 | 3.8543 | 0.0875 | 0.5232 | 12.8645 | 0.3397 |
| `svm_common_glm_two24h` | A+B | 676 | 0.8614 | 0.5366 | 0.1403 | 3.8262 | 0.0879 | 0.5214 | 18.3151 | 0.3291 |

### Bootstrap

| delta | mean | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| AUROC: 48h - two24h | 0.0042 | [0.0003; 0.0081] | 0.9834 |
| AUPRC: 48h - two24h | 0.0040 | [-0.0082; 0.0158] | 0.7416 |
| Brier improvement 48h | 0.0004 | [-0.0006; 0.0015] | 0.7930 |
| Event1: 48h - two24h | 0.0025 | [-0.0153; 0.0200] | 0.6000 |
| Event2 improvement 48h | 6.5296 | [-23.5803; 40.4982] | 0.6614 |

## 3. MIMIC OOF robustness check

Проверка переносимости вывода на MIMIC-derived PhysioNet-like dataset; MIMIC test не используется.

- Данные: `MIMIC train+val OOF`
- Протокол: `shared 5-fold StratifiedGroupKFold OOF by subject_id; paired bootstrap on OOF predictions`
- Метрики: `artifacts/mimic_svm_common_window_oof_comparison/metrics/oof_metrics.csv`
- Bootstrap: `artifacts/mimic_svm_common_window_oof_comparison/bootstrap/bootstrap_summary.csv`
- Подробный отчет: `artifacts/mimic_svm_common_window_oof_comparison/docs/mimic_svm_common_window_oof_comparison.md`

### Метрики

| model | data | n_features | AUROC | AUPRC | random AUPRC | AUPRC lift | Brier | Event1 | Event2 | threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mimic_svm_common_glm_48h` | train+val | 334 | 0.8786 | 0.5686 | 0.1365 | 4.1662 | 0.0822 | 0.5433 | 8.2865 | 0.3396 |
| `mimic_svm_common_glm_two24h` | train+val | 658 | 0.8790 | 0.5660 | 0.1365 | 4.1472 | 0.0823 | 0.5426 | 11.5064 | 0.3407 |

### Bootstrap

| delta | mean | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| AUROC: 48h - two24h | -0.0004 | [-0.0021; 0.0012] | 0.3080 |
| AUPRC: 48h - two24h | 0.0026 | [-0.0033; 0.0085] | 0.8018 |
| Brier improvement 48h | 0.0001 | [-0.0004; 0.0006] | 0.6200 |
| Event1: 48h - two24h | 0.0005 | [-0.0086; 0.0102] | 0.5330 |
| Event2 improvement 48h | 0.8054 | [-26.5645; 28.3266] | 0.5300 |

## Интерпретация для диплома

На `set_B` различия между 48h и two24h были малы и статистически неустойчивы: CI всех delta пересекали 0. Это не давало основания усложнять модель.

На более сильной проверке `set_A + set_B` через OOF-предсказания и одинаковые folds 48h-версия показала лучшие point estimates по AUROC, AUPRC, Brier, Event1 и Event2. Преимущество по AUROC было статистически устойчивым: 95% CI для `AUROC_48h - AUROC_two24h` полностью выше 0.

На MIMIC robustness check двухоконная версия также не дала устойчивого преимущества: AUROC point estimate был минимально выше у two24h, но AUPRC, Brier, Event1 и Event2 были лучше у 48h, а все доверительные интервалы пересекали 0.

Итоговое решение: использовать 48h common-space SVM+GLM как основной вариант. Это решение основано не на `set_C`, а на development-only и robustness analyses. Two24h сохраняется как проверенный sensitivity experiment.
