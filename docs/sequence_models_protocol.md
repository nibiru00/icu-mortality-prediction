# Эксперимент с последовательностными моделями TCN и GRU-D

## Цель

Проверить, даёт ли неагрегированное последовательностное представление первых 48 часов ICU преимущество по сравнению с классическими tabular-моделями на агрегированных признаках.

Сравнение нужно интерпретировать аккуратно: здесь меняется не только модель, но и представление данных.

## Split

Используется уже созданный harmonized split:

- `PhysioNet`: `set_C` входит в test.
- `MIMIC`: patient-level split по `subject_id`.
- `harmonized`: test = `PhysioNet set_C + MIMIC test`.

Файл split:

```text
artifacts/harmonized_classical/splits/harmonized_split.csv
```

## Подготовка sequence dataset

Скрипт:

```text
scripts/prepare_sequence_dataset.py
```

Выход:

```text
artifacts/sequences/harmonized_48h_1h_last/
    sequence_dataset.npz
    sequence_index.csv
    metadata.json
    dynamic_train_statistics.csv
```

Формат массивов:

- `x`: `(n_patients, 48, n_features)` заполненные и нормализованные значения.
- `mask`: `(n_patients, 48, n_features)` индикатор того, что признак был реально измерен в данный час.
- `delta`: `(n_patients, 48, n_features)` сколько часов прошло с последнего измерения.
- `y`: целевая переменная `In-hospital_death`.
- `split`: `train`, `val`, `test`.

Правила подготовки:

- частота дискретизации: 1 час;
- окно: первые 48 часов ICU;
- если в одном часу несколько измерений, берётся последнее;
- пропуски заполняются forward-fill внутри пациента и признака;
- если предыдущего измерения не было, используется train-only mean;
- нормализация считается только по train;
- test не используется для imputation/statistics/model selection.

Команда локальной подготовки:

```powershell
.\venv\Scripts\python.exe scripts\prepare_sequence_dataset.py --compress
```

Практически лучше готовить dataset локально, а в DataSphere переносить уже папку:

```text
artifacts/sequences/harmonized_48h_1h_last/
```

## Обучение в DataSphere

Установить зависимости:

```bash
pip install -r requirements_sequence.txt
```

Если PyTorch уже есть в образе DataSphere, можно не переустанавливать `torch`.

Обучение TCN:

```bash
python scripts/train_sequence_model.py \
  --model tcn \
  --data-path artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz \
  --index-path artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv \
  --metadata-path artifacts/sequences/harmonized_48h_1h_last/metadata.json \
  --output-dir artifacts/sequence_models \
  --epochs 80 \
  --batch-size 256 \
  --lr 0.001 \
  --tcn-channels 96 \
  --tcn-blocks 5 \
  --dropout 0.2 \
  --live-plot
```

Обучение GRU-D:

```bash
python scripts/train_sequence_model.py \
  --model grud \
  --data-path artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz \
  --index-path artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv \
  --metadata-path artifacts/sequences/harmonized_48h_1h_last/metadata.json \
  --output-dir artifacts/sequence_models \
  --epochs 80 \
  --batch-size 256 \
  --lr 0.001 \
  --hidden-size 96 \
  --dropout 0.2 \
  --live-plot
```

Если нужно видеть график прямо во время обучения в notebook/DataSphere, лучше запускать не через терминал, а из notebook-клетки:

```python
%run scripts/train_sequence_model.py \
  --model tcn \
  --data-path artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz \
  --index-path artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv \
  --metadata-path artifacts/sequences/harmonized_48h_1h_last/metadata.json \
  --output-dir artifacts/sequence_models \
  --epochs 80 \
  --batch-size 256 \
  --lr 0.001 \
  --live-plot
```

В terminal/shell-режиме inline-график обычно не отображается, но файл обновляется после каждой эпохи:

```text
artifacts/sequence_models/<model_name>/training_curves_live.png
```

## Выходы обучения

Для каждой модели создаётся папка:

```text
artifacts/sequence_models/tcn/
artifacts/sequence_models/grud/
```

Внутри:

- `config.json` — параметры запуска;
- `best_model.pt` — лучшая модель по validation AUPRC;
- `history.csv` — история обучения;
- `training_curves.png` — графики loss, AUROC/AUPRC, Brier;
- `val_predictions.csv` — вероятности на validation;
- `test_predictions.csv` — вероятности на test;
- `metrics.json` — validation/test metrics.

## Метрики

Считаются:

- AUROC;
- AUPRC;
- random AUPRC baseline;
- AUPRC lift;
- Brier score;
- log loss;
- threshold-dependent metrics.

Порог выбирается только на validation по максимуму `min(sensitivity, PPV)` и затем применяется к test.

## Важные ограничения

- Это первый простой DL baseline, а не полный hyperparameter search.
- TCN по умолчанию получает `values + mask + delta`, чтобы не проигрывать GRU-D только из-за отсутствия информации о пропусках.
- GRU-D реализован как практичная приближённая версия: он использует заполненные значения, observation mask и time-since-last-observed.
- Если TCN/GRU-D не обгонят CatBoost, это методологически нормальный результат: сильные tabular-модели часто конкурентны на ICU mortality prediction.
