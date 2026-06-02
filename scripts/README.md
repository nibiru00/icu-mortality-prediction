# Scripts

В этой папке находятся воспроизводимые entrypoints и вспомогательные скрипты проекта. Основной `README.md` описывает только официальный путь воспроизведения результатов диплома; не каждый скрипт в этой папке является обязательной частью основного запуска.

## Official reproducibility entrypoints

Core pipeline:

- `run_experiment.py`
- `build_mimic_physionet_like_dataset.py`
- `run_harmonized_classical_experiments.py`

Sequence models:

- `prepare_sequence_dataset.py`
- `train_sequence_model.py`
- `run_sequence_oof_predictions.py`

Calibration:

- `run_final_multicalibration.py`
- `reselect_calibration_by_event2.py`

Interpretability:

- `run_interpretability.py`
- `build_mimic_catboost_values_process_shap.py`

Thesis experiments:

- `run_ablation_experiments.py`
- `run_set_a_protocol.py`
- `run_set_a_svm_no_cv_experiment.py`
- `run_svm_common_window_oof_comparison.py`
- `run_mimic_svm_common_window_oof_comparison.py`
- `bootstrap_compare_set_a_svm_windows.py`

Data and mapping audits:

- `audit_mimic_chartevents.py`
- `run_mimic_eda.py`
- `run_mimic_variable_mapping_audit.py`
- `run_mimic_missing_hadm_lab_linkage_audit.py`
- `run_physionet_feature_coverage.py`
- `analyze_mimic_suspicious_values.py`
- `analyze_physionet_vs_mimic_ranges.py`

## Supplementary scripts

Некоторые скрипты используются для подготовки дополнительных отчётов или вспомогательных проверок. Они могут быть полезны для аудита, но не являются главным путём запуска экспериментов.

## Local-only / legacy scripts

Скрипты для одноразовых графиков презентации, старых схем калибровки и устаревшего тюнинга исключаются через `.gitignore`, если они не нужны для воспроизведения результатов диплома.
