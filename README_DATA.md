# Данные

Этот репозиторий не содержит исходные клинические данные и тяжёлые промежуточные артефакты.

## PhysioNet/CinC Challenge 2012

Источник: PhysioNet/CinC Challenge 2012.

Ожидаемая структура:

```text
data/physionet2012/
  set-a/
    <RecordID>.txt
  set-b/
    <RecordID>.txt
  set-c/
    <RecordID>.txt
  Outcomes-a.txt
  Outcomes-b.txt
  Outcomes-c.txt
```

В `configs/default.local.json` нужно указать:

```json
{
  "paths": {
    "raw_data_root": "data/physionet2012"
  }
}
```

Локальный `configs/default.json` может содержать абсолютный путь автора и не должен рассматриваться как переносимый конфиг. Для нового запуска используйте `configs/default.example.json`.

## MIMIC-IV

MIMIC-IV требует credentialed access и не распространяется вместе с проектом.

Ожидаемая структура:

```text
MIMIC/
  hosp/
    admissions.csv.gz
    patients.csv.gz
    d_labitems.csv.gz
    labevents.csv.gz
  icu/
    icustays.csv.gz
    d_items.csv.gz
    chartevents.csv.gz
    outputevents.csv.gz
    procedureevents.csv.gz
```

Для ускорения работы с большой таблицей `chartevents.csv.gz` используется parquet-представление:

```text
data/mimic/processed/chartevents.parquet
```

Его можно подготовить/проверить локально перед построением MIMIC PhysioNet-like датасета:

```bash
python scripts/audit_mimic_chartevents.py --input MIMIC\icu\chartevents.csv.gz --parquet data\mimic\processed\chartevents.parquet
```

## Почему данные не входят в GitHub

- MIMIC-IV имеет ограничения доступа и лицензионные условия.
- Raw PhysioNet и MIMIC занимают значительный объём.
- `artifacts/` содержит модели, parquet/npz, предсказания и графики, которые воспроизводятся локально.
- Публикация generated artifacts может случайно раскрыть чувствительные или закрытые данные.

## Основные генерируемые данные

После запуска pipeline создаются:

```text
artifacts/processed/
artifacts/mimic/processed/
artifacts/harmonized_classical/
artifacts/sequences/
artifacts/sequence_models/
artifacts/sequence_oof/
artifacts/final_multicalibration_n500/
artifacts/interpretability/
```

Эти директории по умолчанию исключены из Git.
