# Воспроизведение экспериментов

Документ описывает порядок запуска основных результатов диплома. Он предполагает, что исходные данные уже скачаны и разложены согласно [README_DATA.md](README_DATA.md).

## 1. Окружение

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Для sequence-моделей:

```bash
pip install -r requirements_sequence.txt
```

## 2. Локальный конфиг

```bash
copy configs\default.example.json configs\default.local.json
```

Затем отредактируйте:

```json
"raw_data_root": "data/physionet2012"
```

## 3. PhysioNet 2012

Подготовка long-format и common feature space:

```bash
python scripts/run_experiment.py --config configs/default.local.json --prepare-only
```

Основной запуск:

```bash
python scripts/run_experiment.py --config configs/default.local.json
```

Ожидаемые выходы:

```text
artifacts/processed/
artifacts/oof/
artifacts/test_predictions/
artifacts/models/
artifacts/metrics/
```

## 4. MIMIC-IV PhysioNet-like dataset

Проверка/подготовка `chartevents`:

```bash
python scripts/audit_mimic_chartevents.py --input MIMIC\icu\chartevents.csv.gz --parquet data\mimic\processed\chartevents.parquet
```

Построение MIMIC PhysioNet-like датасета:

```bash
python scripts/build_mimic_physionet_like_dataset.py --mimic-dir MIMIC
```

Ожидаемые выходы:

```text
artifacts/mimic/processed/mimic_physionet_like_cohort.parquet
artifacts/mimic/processed/mimic_timeseries_long.parquet
artifacts/mimic/processed/mimic_static_features.parquet
artifacts/mimic/processed/mimic_variable_coverage.csv
docs/mimic_physionet_like_dataset_protocol.md
```

## 5. Harmonized classical experiments

```bash
python scripts/run_harmonized_classical_experiments.py --config configs/default.local.json
```

Этап обучает и оценивает классические модели на:

- PhysioNet;
- MIMIC-IV;
- Harmonized.

Ожидаемые выходы:

```text
artifacts/harmonized_classical/processed/
artifacts/harmonized_classical/splits/
artifacts/harmonized_classical/models/
artifacts/harmonized_classical/metrics/
```

## 6. Sequence dataset

```bash
python scripts/prepare_sequence_dataset.py
```

Ожидаемые выходы:

```text
artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz
artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv
artifacts/sequences/harmonized_48h_1h_last/metadata.json
```

## 7. Sequence-модели

TCN:

```bash
python scripts/train_sequence_model.py --model tcn --device cuda
```

GRU-D:

```bash
python scripts/train_sequence_model.py --model grud --device cuda
```

OOF predictions:

```bash
python scripts/run_sequence_oof_predictions.py --device cuda
```

Если GPU недоступен, можно использовать `--device cpu`, но время обучения существенно увеличится.

## 8. Финальная калибровка

Сначала считаются calibrated predictions для всех методов и bootstrap-сравнения:

```bash
python scripts/run_final_multicalibration.py --n-bootstrap 500 --output-dir artifacts/final_multicalibration_n500
```

Затем применяется финальное правило выбора по Event2 при контроле падения AUPRC:

```bash
python scripts/reselect_calibration_by_event2.py --source-dir artifacts/final_multicalibration_n500 --output-dir artifacts/final_multicalibration_event2_selection_n500
```

Перед запуском должны существовать OOF/test predictions для моделей, которые будут калиброваться.

Ожидаемые выходы:

```text
artifacts/final_multicalibration_n500/
artifacts/final_multicalibration_event2_selection_n500/
```

## 9. Интерпретируемость

Grouped SHAP:

```bash
python scripts/run_interpretability.py --model-name catboost --background-size 200 --explained-size 200 --nsamples 128
```

Values/process SHAP audit:

```bash
python scripts/build_mimic_catboost_values_process_shap.py
```

Ожидаемые выходы:

```text
artifacts/interpretability/
artifacts/interpretability_values_process/
```

## 10. Дополнительные эксперименты из диплома

Ablation study:

```bash
python scripts/run_ablation_experiments.py
```

Set_A-only protocol:

```bash
python scripts/run_set_a_protocol.py
```

SVM-GLM без cross-fitted meta-level для исторического сравнения:

```bash
python scripts/run_set_a_svm_no_cv_experiment.py
```

Сравнение 48 часов и двух окон по 24 часа на PhysioNet:

```bash
python scripts/run_svm_common_window_oof_comparison.py
```

Сравнение 48 часов и двух окон по 24 часа на MIMIC:

```bash
python scripts/run_mimic_svm_common_window_oof_comparison.py
```

## 11. Проверка кода

Минимальная проверка синтаксиса:

```bash
python -m compileall src scripts
```

Проверка интерфейсов ключевых скриптов:

```bash
python scripts/run_experiment.py --help
python scripts/build_mimic_physionet_like_dataset.py --help
python scripts/run_harmonized_classical_experiments.py --help
python scripts/prepare_sequence_dataset.py --help
python scripts/train_sequence_model.py --help
python scripts/run_final_multicalibration.py --help
python scripts/reselect_calibration_by_event2.py --help
```

## 12. Методологические условия

- Test не используется для подбора гиперпараметров, выбора порога, калибровки или выбора модели.
- Preprocessing обучается только на train folds.
- Meta-level SVM-GLM обучается на OOF SVM scores.
- Калибратор выбирается только по development predictions.
- MIMIC split выполняется group-aware по пациенту.
- Harmonized test включает PhysioNet `set_C` и MIMIC test.
