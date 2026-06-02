# ????????????? ???????? ??????????: PhysioNet vs MIMIC

Coverage ???????? ???? ???????? cohort, ? ??????? ?????????? ??????????? ???? ?? ???? ??? ? ???? ??????????.

- PhysioNet cohort: `12000` ?????????, sets A+B+C.
- MIMIC cohort: `29651` ??????????????, approved PhysioNet-like units, adult, first ICU stay >=48h.
- ??? MIMIC ???????????? union coverage ?? ????????? itemid ??????????: ??????? ????????? ????????, ???? ?????? ???? ?? ???? ????????? ???????? ?????? canonical variable.

## ?????? ???????

| canonical_variable   | physionet_coverage_percent   | mimic_union_coverage_percent   | physionet_minus_mimic_coverage_pp   | has_broad_or_sensitive_sources   |
|:---------------------|:-----------------------------|:-------------------------------|:------------------------------------|:---------------------------------|
| ALP                  | 42.5                         | 55.2                           | -12.7                               | yes                              |
| ALT                  | 43.4                         | 55.4                           | -11.9                               | yes                              |
| AST                  | 43.5                         | 55.8                           | -12.4                               | yes                              |
| Age                  | 100.0                        | 100.0                          | 0.0                                 | no                               |
| Albumin              | 40.6                         | 39.4                           | 1.1                                 | yes                              |
| BUN                  | 98.5                         | 99.7                           | -1.2                                | yes                              |
| Bilirubin            | 43.5                         | 55.5                           | -12.0                               | yes                              |
| Cholesterol          | 7.9                          | 5.8                            | 2.1                                 | no                               |
| Creatinine           | 98.5                         | 99.7                           | -1.3                                | yes                              |
| DiasABP              | 70.2                         | 52.7                           | 17.5                                | no                               |
| FiO2                 | 67.6                         | 69.4                           | -1.8                                | no                               |
| GCS                  | 98.5                         | 99.8                           | -1.4                                | no                               |
| Gender               | 99.9                         | 100.0                          | -0.1                                | no                               |
| Glucose              | 97.5                         | 99.7                           | -2.2                                | yes                              |
| HCO3                 | 98.3                         | 99.7                           | -1.5                                | yes                              |
| HCT                  | 98.4                         | 99.7                           | -1.3                                | yes                              |
| HR                   | 98.5                         | 99.8                           | -1.4                                | no                               |
| Height               | 52.3                         | 65.6                           | -13.3                               | no                               |
| ICUType              | 100.0                        | 100.0                          | 0.0                                 | no                               |
| K                    | 97.9                         | 99.7                           | -1.8                                | yes                              |
| Lactate              | 54.8                         | 74.6                           | -19.8                               | no                               |
| MAP                  | 70.1                         | 53.1                           | 16.9                                | no                               |
| MechVent             | 63.2                         | 60.9                           | 2.3                                 | yes                              |
| Mg                   | 97.6                         | 99.6                           | -2.1                                | no                               |
| NIDiasABP            | 87.2                         | 93.5                           | -6.3                                | no                               |
| NIMAP                | 87.2                         | 93.5                           | -6.3                                | no                               |
| NISysABP             | 87.6                         | 93.5                           | -5.9                                | no                               |
| Na                   | 98.2                         | 99.7                           | -1.5                                | yes                              |
| PaCO2                | 75.5                         | 76.8                           | -1.3                                | no                               |
| PaO2                 | 75.4                         | 76.8                           | -1.3                                | no                               |
| Platelets            | 98.4                         | 99.7                           | -1.4                                | no                               |
| RespRate             | 27.7                         | 99.8                           | -72.1                               | no                               |
| SaO2                 | 44.7                         | 43.7                           | 1.0                                 | no                               |
| SpO2                 |                              | 99.8                           |                                     | no                               |
| SysABP               | 70.2                         | 52.7                           | 17.5                                | no                               |
| Temp                 | 98.5                         | 97.7                           | 0.7                                 | no                               |
| TroponinI            | 4.7                          |                                |                                     | no                               |
| TroponinT            | 22.0                         | 36.4                           | -14.5                               | yes                              |
| Urine                | 97.4                         | 97.4                           | -0.0                                | yes                              |
| WBC                  | 98.2                         | 99.7                           | -1.5                                | yes                              |
| Weight               | 92.4                         | 90.3                           | 2.0                                 | no                               |
| pH                   | 75.9                         | 78.7                           | -2.8                                | no                               |

## ?????????? ? ?????? MIMIC coverage (<10%)

| canonical_variable   |   physionet_coverage_percent |   mimic_union_coverage_percent |
|:---------------------|-----------------------------:|-------------------------------:|
| Cholesterol          |                      7.9     |                        5.77384 |
| TroponinI            |                      4.70833 |                      nan       |

## ??????? ??????????? ???????? (>=30 percentage points)

| canonical_variable   |   physionet_coverage_percent |   mimic_union_coverage_percent |   physionet_minus_mimic_coverage_pp |
|:---------------------|-----------------------------:|-------------------------------:|------------------------------------:|
| RespRate             |                      27.7333 |                        99.8179 |                            -72.0845 |

## ???????????????? ?????????

???????? ???????? ?? ?????? ???????? ?????? mapping. ??? ????? ???????? ???????? clinical practice, ??????? ???????????? ??????????, ??????????? static descriptors ? ???????? ????? PhysioNet raw extraction ? MIMIC chart/lab systems.