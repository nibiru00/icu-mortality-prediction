# Прогнозирование внутрибольничной смертности пациентов ОИТ

Репозиторий содержит воспроизводимый исследовательский pipeline для прогнозирования внутрибольничной смертности пациентов отделений интенсивной терапии по клиническим временным рядам первых 48 часов наблюдения.

Модель рассматривается, как инструмент поддержки принятия решений и риск-стратификации.

## Научная постановка

Задача формулируется как бинарная классификация:

- объект: госпитализация или запись пациента ОИТ;
- вход: клинические временные ряды и статические признаки, доступные за первые 48 часов;
- целевая переменная: внутрибольничная смерть (`In-hospital_death` / `hospital_expire_flag`);
- выход модели: вероятность внутрибольничной смерти.

Основные метрики:

- `AUROC`: качество ранжирования пациентов по риску;
- `AUPRC`: качество выделения положительного класса при дисбалансе;
- `Event1`: challenge-метрика, связанная с выбранным порогом;
- `Event2`: challenge-метрика, ориентированная на качество вероятностной оценки.

Калибровка вероятностей выделена в отдельный post-hoc этап, потому что для клинической риск-оценки важна не только сортировка пациентов, но и интерпретируемость самой вероятности.

## Данные

В работе используются три представления данных:

- `PhysioNet/CinC Challenge 2012`: исходный открытый benchmark с `set_A`, `set_B`, `set_C`;
- `MIMIC-IV PhysioNet-like`: датасет, построенный из MIMIC-IV в постановке первых 48 часов ОИТ;
- `Harmonized`: объединённое согласованное пространство `PhysioNet + MIMIC-IV`.

Данные не входят в репозиторий:

- MIMIC-IV требует credentialed access;
- raw PhysioNet и raw MIMIC не публикуются;
- тяжёлые артефакты (`parquet`, модели, предсказания, графики экспериментов) генерируются локально в `artifacts/`.

Подробная инструкция по размещению данных находится в [README_DATA.md](README_DATA.md).

Ожидаемая локальная структура:

```text
data/
  physionet2012/
    set-a/
    set-b/
    set-c/
    Outcomes-a.txt
    Outcomes-b.txt
    Outcomes-c.txt
MIMIC/
  hosp/
  icu/
artifacts/
```

## Установка окружения

Классический pipeline можно запускать на CPU:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Для sequence-моделей (`TCN`, `GRU-D`) нужно установить дополнительные зависимости. Необходимо использовать отдельное окружение:

```bash
pip install -r requirements_sequence.txt
```

Практические требования:

- классические модели и обработка PhysioNet работают на CPU;
- `TCN` и `GRU-D` желательно запускать на GPU;
- эксперименты с MIMIC-IV требуют локальных файлов MIMIC-IV, DuckDB/PyArrow и достаточного объёма диска.

## Структура проекта

```text
src/icu_mortality/        # библиотечный код: данные, признаки, модели, метрики
scripts/                  # воспроизводимые entrypoints и вспомогательные скрипты
configs/                  # конфиги экспериментов
docs/                     # методологические отчёты и протоколы
artifacts/                # генерируемые результаты, не публикуются по умолчанию
Spbu_presentation_template_main/  # материалы презентации
```

Основные команды для воспроизведения результатов описаны ниже. Остальные скрипты в `scripts/` являются вспомогательными, диагностическими или историческими; они не считаются равнозначными основному pipeline.

## Основной PhysioNet pipeline

Перед запуском укажите путь к PhysioNet в конфиге:

```bash
copy configs\default.example.json configs\default.local.json
```

Затем отредактируйте `paths.raw_data_root` в `configs/default.local.json`.


Запустить основной PhysioNet pipeline:

```bash
python scripts/run_experiment.py --config configs/default.local.json
```


Запуск выбранных моделей:

```bash
python scripts/run_experiment.py --config configs/default.local.json --models logistic catboost svm_common_glm
```

Методологический протокол:

- `set_A + set_B`: development pool;
- `set_C`: финальный test;
- preprocessing обучается только внутри train folds;
- пороги и meta-level предсказания выбираются по OOF predictions development pool;
- `set_C` не используется для подбора гиперпараметров, порогов, калибровки или выбора модели.

## MIMIC-IV PhysioNet-like dataset

Скрипт строит long-format временные ряды MIMIC-IV в постановке, близкой к PhysioNet 2012:

- единица наблюдения: `hadm_id`;
- используется первый ICU stay внутри госпитализации;
- окно наблюдения: первые 48 часов от `intime`;
- включаются взрослые пациенты;
- используются заранее утверждённые ICU units, сопоставимые с постановкой PhysioNet.

Команда:

```bash
python scripts/build_mimic_physionet_like_dataset.py --mimic-dir MIMIC
```

Для больших таблиц MIMIC, особенно `chartevents.csv.gz`, предварительно используется parquet-представление:

```bash
python scripts/audit_mimic_chartevents.py --input MIMIC\icu\chartevents.csv.gz --parquet data\mimic\processed\chartevents.parquet
```

Основные выходы создаются в `artifacts/mimic/processed/`.

## Harmonized classical experiments

Этот этап обучает и оценивает классические модели на `PhysioNet`, `MIMIC-IV` и `Harmonized`:

```bash
python scripts/run_harmonized_classical_experiments.py --config configs/default.local.json
```

Модели:

- Logistic Regression;
- CatBoost;
- Common-space SVM-GLM;
- при необходимости Article-style SVM-GLM для PhysioNet.

Для MIMIC-IV split должен быть group-aware по пациенту (`subject_id`), чтобы госпитализации одного пациента не попадали одновременно в разные части выборки.

## Sequence models

Подготовка sequence dataset:

```bash
python scripts/prepare_sequence_dataset.py
```

Обучение TCN:

```bash
python scripts/train_sequence_model.py --model tcn --device cuda
```

Обучение GRU-D:

```bash
python scripts/train_sequence_model.py --model grud --device cuda
```

Получение OOF predictions:

```bash
python scripts/run_sequence_oof_predictions.py --device cuda
```

Особенности sequence-представления:

- частота дискретизации: 1 час;
- если в одном часовом бине несколько измерений, используется last observed value;
- пропуски заполняются `last observation carried forward`, затем статистикой train-выборки;
- в модель подаются значения, маски наблюдений и признаки времени с момента последнего измерения.

## Калибровка вероятностей

Калибровка является post-hoc слоем над уже сохранёнными OOF/test predictions. Test не используется для выбора метода калибровки.

Сравниваемые методы:

- `none`;
- `Platt`;
- `Beta`;
- `isotonic`.

Финальный протокол состоит из двух шагов. Сначала считаются cross-fitted predictions для всех методов, bootstrap-сравнения и графики:

```bash
python scripts/run_final_multicalibration.py --n-bootstrap 500 --output-dir artifacts/final_multicalibration_n500
```

Затем применяется финальное правило выбора калибратора по Event2 при контроле падения AUPRC:

```bash
python scripts/reselect_calibration_by_event2.py --source-dir artifacts/final_multicalibration_n500 --output-dir artifacts/final_multicalibration_event2_selection_n500
```

Скрипты сохраняют:

- cross-fitted calibrated OOF predictions;
- выбранный калибратор;
- calibrated test predictions;
- bootstrap-сравнения;
- calibration curves.

## Интерпретируемость

Интерпретация объясняет финальную вероятность смерти, а не raw score модели.

Основной подход:

- grouped Kernel SHAP;
- background берётся из development data;
- explained patients берутся из test;
- признаки группируются по клиническим переменным;
- отдельно проводится values/process audit для разделения содержательных значений и признаков процесса наблюдения (`*_count`, `*_missing`).

Пример запуска:

```bash
python scripts/run_interpretability.py --model-name catboost --background-size 200 --explained-size 200 --nsamples 128
```

Values/process SHAP audit для финальной MIMIC CatBoost модели:

```bash
python scripts/build_mimic_catboost_values_process_shap.py
```

## Дополнительные эксперименты из диплома

Эти скрипты не являются основным запуском, но используются для воспроизведения отдельных результатов диплома:

```bash
python scripts/run_ablation_experiments.py
python scripts/run_set_a_protocol.py
python scripts/run_set_a_svm_no_cv_experiment.py
python scripts/run_svm_common_window_oof_comparison.py
python scripts/run_mimic_svm_common_window_oof_comparison.py
```

Назначение:

- ablation study по группам признаков;
- сравнение Article-style и Common-space SVM-GLM;
- set_A-only протокол;
- SVM-GLM без cross-fitted meta-level для исторического сравнения;
- сравнение 48-часового окна и двух 24-часовых окон.

## Artifacts

После запуска создаются:

- processed data;
- списки признаков;
- обученные модели;
- OOF predictions;
- test predictions;
- таблицы метрик;
- calibration curves;
- SHAP tables and figures;
- markdown reports.

По умолчанию всё это сохраняется в `artifacts/` и не включается в GitHub.

## Воспроизведение результатов диплома

Полный порядок запуска вынесен в [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

Кратко:

1. Скачать и разложить PhysioNet 2012.
2. Скачать и разложить MIMIC-IV.
3. Построить MIMIC PhysioNet-like dataset.
4. Построить harmonized feature space.
5. Запустить classical experiments.
6. Подготовить sequence dataset.
7. Обучить `TCN` и `GRU-D`.
8. Получить OOF predictions для sequence-моделей.
9. Запустить post-hoc calibration.
10. Запустить SHAP-интерпретацию.
11. Собрать отчёты и графики.

## Методологические замечания

- Test не используется для выбора гиперпараметров, порогов, калибровки или модели.
- Preprocessing fit выполняется только внутри train folds.
- OOF predictions используются для threshold selection, calibration selection и meta-level обучения.
- MIMIC split должен быть group-aware по пациенту.
- Harmonized test включает PhysioNet `set_C` и MIMIC test.

## Ограничения

- Используются ретроспективные данные.
- Постановка фиксирована на первых 48 часах пребывания в ОИТ.
- MIMIC-IV PhysioNet-like cohort не является полной клинической копией PhysioNet 2012.
- MIMIC-IV не может распространяться вместе с репозиторием.
- Переносимость результатов на другие клиники требует внешней валидации.


