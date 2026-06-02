from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PHYSIONET_LONG = PROJECT_ROOT / "artifacts" / "processed" / "long_measurements.parquet"
DEFAULT_MIMIC_LONG = PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_timeseries_long.parquet"
DEFAULT_MIMIC_STATIC = PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_static_features.parquet"
DEFAULT_MAPPING_CONFIG = PROJECT_ROOT / "configs" / "mimic_physionet_like_mapping_final.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "physionet_range_audit"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "physionet_vs_mimic_range_audit.md"


CATEGORICAL_VARIABLES = {"Gender", "ICUType"}
EXCLUDED_PHYSIONET_PARAMETERS = {"RecordID"}


RANGE_RATIONALE_BY_VARIABLE = {
    "Height": "Широкий диапазон правдоподобного роста взрослого пациента после приведения к сантиметрам.",
    "Weight": "Широкий диапазон правдоподобного веса взрослого пациента после приведения к килограммам.",
    "HR": "Широкий мониторный диапазон ЧСС; верхняя граница удаляет явные ошибки ввода.",
    "RespRate": "Пациентская частота дыхания; диапазон удаляет заведомо невозможные экстремумы.",
    "SpO2": "Пульсоксиметрическая сатурация в процентах; MIMIC-only переменная в текущем harmonized setup.",
    "Temp": "Правдоподобная температура тела после приведения Fahrenheit к Celsius.",
    "SysABP": "Широкий физиологический диапазон инвазивного систолического давления.",
    "DiasABP": "Широкий физиологический диапазон инвазивного диастолического давления.",
    "MAP": "Широкий физиологический диапазон инвазивного среднего артериального давления.",
    "NISysABP": "Широкий физиологический диапазон неинвазивного систолического давления.",
    "NIDiasABP": "Широкий физиологический диапазон неинвазивного диастолического давления.",
    "NIMAP": "Широкий физиологический диапазон неинвазивного среднего артериального давления.",
    "FiO2": "Доля кислорода после приведения процентов 21-100 к 0.21-1.0.",
    "Albumin": "Albumin крови/сыворотки; неотрицательный широкий лабораторный диапазон.",
    "ALP": "Неотрицательный широкий лабораторный диапазон, сохраняющий тяжёлые патологические значения.",
    "ALT": "Неотрицательный широкий лабораторный диапазон, сохраняющий тяжёлые патологические значения.",
    "AST": "Неотрицательный широкий лабораторный диапазон, сохраняющий тяжёлые патологические значения.",
    "Bilirubin": "Total bilirubin крови; неотрицательный широкий диапазон.",
    "BUN": "Urea nitrogen крови; неотрицательный широкий диапазон.",
    "Cholesterol": "Cholesterol крови; неотрицательный широкий диапазон.",
    "Creatinine": "Creatinine крови/сыворотки; неотрицательный широкий диапазон.",
    "Glucose": "Glucose крови/сыворотки; диапазон удаляет невозможные около-нулевые ошибки и сохраняет тяжёлую гипергликемию.",
    "HCO3": "Bicarbonate крови; неотрицательный широкий физиологический диапазон.",
    "HCT": "Hematocrit крови; широкий физиологический диапазон в процентах.",
    "K": "Potassium крови; широкий физиологический диапазон.",
    "Lactate": "Lactate крови; широкий неотрицательный диапазон.",
    "Mg": "Magnesium после приведения mg/dL к mmol/L; широкий неотрицательный диапазон.",
    "Na": "Sodium крови; широкий физиологический диапазон.",
    "PaCO2": "Артериальный CO2 из blood gas; широкий неотрицательный диапазон.",
    "PaO2": "Артериальный O2 из blood gas; широкий неотрицательный диапазон.",
    "pH": "Кислотность крови; широкий физиологически возможный диапазон.",
    "Platelets": "Platelets крови; неотрицательный широкий диапазон.",
    "SaO2": "Сатурация из blood gas в процентах; физический диапазон 0-100%.",
    "TroponinT": "Troponin T крови; неотрицательный широкий диапазон.",
    "WBC": "White blood cell count; неотрицательный широкий диапазон.",
    "Urine": "Urine output volume; на MIMIC этапе применялось только правило value >= 0.",
    "GCS": "GCS должен находиться в диапазоне 3-15.",
    "MechVent": "Бинарный признак механической вентиляции.",
    "Age": "Возраст взрослого пациента; для MIMIC cohort применялся фильтр age >= 16.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit PhysioNet value ranges and compare them with MIMIC post-filter ranges."
    )
    parser.add_argument("--physionet-long", type=Path, default=DEFAULT_PHYSIONET_LONG)
    parser.add_argument("--mimic-long", type=Path, default=DEFAULT_MIMIC_LONG)
    parser.add_argument("--mimic-static", type=Path, default=DEFAULT_MIMIC_STATIC)
    parser.add_argument("--mapping-config", type=Path, default=DEFAULT_MAPPING_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--examples-per-variable", type=int, default=25)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def q(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def connect(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={int(threads)}")
    con.execute("PRAGMA preserve_insertion_order=false")
    return con


def load_mapping(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_manual_range_table(mapping: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for section in ("char_numeric", "lab_numeric"):
        for row in mapping.get(section, []):
            rows.append(
                {
                    "variable": row["variable"],
                    "source_table": row["source_table"],
                    "source_itemid": int(row["itemid"]),
                    "target_unit": row.get("target_unit"),
                    "conversion": row.get("conversion"),
                    "min_value": row.get("min_value"),
                    "max_value": row.get("max_value"),
                    "max_exclusive": bool(row.get("max_exclusive")),
                    "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE.get(row["variable"], ""),
                }
            )

    rows.extend(
        [
            {
                "variable": "Urine",
                "source_table": "outputevents",
                "source_itemid": None,
                "target_unit": "mL",
                "conversion": "identity",
                "min_value": 0.0,
                "max_value": None,
                "max_exclusive": False,
                "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["Urine"],
            },
            {
                "variable": "GCS",
                "source_table": "reconstructed/physionet",
                "source_itemid": None,
                "target_unit": "points",
                "conversion": "identity",
                "min_value": 3.0,
                "max_value": 15.0,
                "max_exclusive": False,
                "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["GCS"],
            },
            {
                "variable": "MechVent",
                "source_table": "binary",
                "source_itemid": None,
                "target_unit": "binary",
                "conversion": "identity",
                "min_value": 0.0,
                "max_value": 1.0,
                "max_exclusive": False,
                "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["MechVent"],
            },
            {
                "variable": "Age",
                "source_table": "static",
                "source_itemid": None,
                "target_unit": "years",
                "conversion": "identity",
                "min_value": 16.0,
                "max_value": None,
                "max_exclusive": False,
                "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["Age"],
            },
        ]
    )
    table = pd.DataFrame(rows)
    grouped = (
        table.groupby("variable", as_index=False)
        .agg(
            min_value=("min_value", "min"),
            max_value=("max_value", "max"),
            max_exclusive=("max_exclusive", "max"),
            target_units=("target_unit", lambda s: "; ".join(sorted(set(map(str, s.dropna()))))),
            conversions=("conversion", lambda s: "; ".join(sorted(set(map(str, s.dropna()))))),
            manual_rule_rationale=("manual_rule_rationale", "first"),
        )
        .sort_values("variable")
    )
    grouped["allowed_condition"] = grouped.apply(format_allowed_condition, axis=1)
    return grouped


def format_allowed_condition(row: pd.Series) -> str:
    min_value = row.get("min_value")
    max_value = row.get("max_value")
    parts = []
    if pd.notna(min_value):
        parts.append(f"value >= {min_value:g}")
    if pd.notna(max_value):
        op = "<" if bool(row.get("max_exclusive")) else "<="
        parts.append(f"value {op} {max_value:g}")
    return " and ".join(parts) if parts else "no numeric range"


def create_source_views(
    con: duckdb.DuckDBPyConnection,
    physionet_long: Path,
    mimic_long: Path,
    mimic_static: Path,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW physionet_values AS
        SELECT
            CAST(Set AS VARCHAR) AS dataset_split,
            CAST(RecordID AS VARCHAR) AS record_id,
            CAST(Parameter AS VARCHAR) AS variable,
            CAST(Value AS DOUBLE) AS value,
            CAST(TimeHours AS DOUBLE) AS time_hours
        FROM read_parquet('{q(physionet_long)}')
        WHERE Parameter NOT IN ({",".join("'" + p + "'" for p in sorted(EXCLUDED_PHYSIONET_PARAMETERS))})
          AND Value IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW mimic_values AS
        SELECT
            'MIMIC' AS dataset_split,
            CAST(RecordID AS VARCHAR) AS record_id,
            CAST(variable AS VARCHAR) AS variable,
            CAST(value AS DOUBLE) AS value,
            CAST(time_hours AS DOUBLE) AS time_hours
        FROM read_parquet('{q(mimic_long)}')
        WHERE value IS NOT NULL

        UNION ALL

        SELECT
            'MIMIC' AS dataset_split,
            CAST(RecordID AS VARCHAR) AS record_id,
            'Age' AS variable,
            CAST(Age AS DOUBLE) AS value,
            0.0 AS time_hours
        FROM read_parquet('{q(mimic_static)}')
        WHERE Age IS NOT NULL
        """
    )


def compute_distribution(con: duckdb.DuckDBPyConnection, view_name: str, source_name: str) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT
            '{source_name}' AS source,
            variable,
            COUNT(*) AS n_events,
            COUNT(DISTINCT record_id) AS n_patients,
            MIN(value) AS min_value,
            approx_quantile(value, 0.001) AS p001,
            approx_quantile(value, 0.01) AS p01,
            approx_quantile(value, 0.05) AS p05,
            approx_quantile(value, 0.50) AS median,
            approx_quantile(value, 0.95) AS p95,
            approx_quantile(value, 0.99) AS p99,
            approx_quantile(value, 0.999) AS p999,
            MAX(value) AS max_value,
            SUM(CASE WHEN value = 0 THEN 1 ELSE 0 END) AS n_zero,
            SUM(CASE WHEN value < 0 THEN 1 ELSE 0 END) AS n_negative
        FROM {view_name}
        WHERE variable NOT IN ({",".join("'" + p + "'" for p in sorted(CATEGORICAL_VARIABLES))})
        GROUP BY variable
        ORDER BY variable
        """
    ).df()


def compute_categorical_distribution(con: duckdb.DuckDBPyConnection, view_name: str, source_name: str) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT
            '{source_name}' AS source,
            variable,
            CAST(value AS VARCHAR) AS category_value,
            COUNT(*) AS n_events,
            COUNT(DISTINCT record_id) AS n_patients
        FROM {view_name}
        WHERE variable IN ({",".join("'" + p + "'" for p in sorted(CATEGORICAL_VARIABLES))})
        GROUP BY variable, category_value
        ORDER BY variable, category_value
        """
    ).df()


def compute_outside_manual_ranges(
    con: duckdb.DuckDBPyConnection,
    manual_ranges: pd.DataFrame,
) -> pd.DataFrame:
    con.register("manual_ranges_df", manual_ranges)
    result = con.execute(
        """
        WITH ranges AS (
            SELECT
                variable,
                CAST(min_value AS DOUBLE) AS min_value,
                CAST(max_value AS DOUBLE) AS max_value,
                CAST(max_exclusive AS BOOLEAN) AS max_exclusive
            FROM manual_ranges_df
        ),
        flagged AS (
            SELECT
                p.variable,
                p.record_id,
                p.value,
                p.time_hours,
                r.min_value,
                r.max_value,
                r.max_exclusive,
                CASE WHEN r.min_value IS NOT NULL AND p.value < r.min_value THEN TRUE ELSE FALSE END AS below_min,
                CASE
                    WHEN r.max_value IS NULL THEN FALSE
                    WHEN r.max_exclusive AND p.value >= r.max_value THEN TRUE
                    WHEN NOT r.max_exclusive AND p.value > r.max_value THEN TRUE
                    ELSE FALSE
                END AS above_max
            FROM physionet_values p
            JOIN ranges r USING (variable)
            WHERE p.variable NOT IN ('Gender', 'ICUType')
        )
        SELECT
            variable,
            COUNT(*) AS n_events_with_range,
            COUNT(DISTINCT record_id) AS n_patients_with_range,
            SUM(CASE WHEN below_min THEN 1 ELSE 0 END) AS n_below_min,
            COUNT(DISTINCT CASE WHEN below_min THEN record_id END) AS n_patients_below_min,
            SUM(CASE WHEN above_max THEN 1 ELSE 0 END) AS n_above_max,
            COUNT(DISTINCT CASE WHEN above_max THEN record_id END) AS n_patients_above_max,
            SUM(CASE WHEN below_min OR above_max THEN 1 ELSE 0 END) AS n_outside,
            COUNT(DISTINCT CASE WHEN below_min OR above_max THEN record_id END) AS n_patients_outside,
            SUM(CASE WHEN below_min OR above_max THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS outside_event_rate,
            MIN(CASE WHEN below_min OR above_max THEN value ELSE NULL END) AS min_outside_value,
            MAX(CASE WHEN below_min OR above_max THEN value ELSE NULL END) AS max_outside_value
        FROM flagged
        GROUP BY variable
        ORDER BY n_outside DESC, variable
        """
    ).df()
    con.unregister("manual_ranges_df")
    return result


def compute_outside_examples(
    con: duckdb.DuckDBPyConnection,
    manual_ranges: pd.DataFrame,
    examples_per_variable: int,
) -> pd.DataFrame:
    con.register("manual_ranges_df", manual_ranges)
    result = con.execute(
        f"""
        WITH ranges AS (
            SELECT
                variable,
                CAST(min_value AS DOUBLE) AS min_value,
                CAST(max_value AS DOUBLE) AS max_value,
                CAST(max_exclusive AS BOOLEAN) AS max_exclusive
            FROM manual_ranges_df
        ),
        flagged AS (
            SELECT
                p.dataset_split,
                p.record_id,
                p.variable,
                p.value,
                p.time_hours,
                r.min_value,
                r.max_value,
                r.max_exclusive,
                CASE WHEN r.min_value IS NOT NULL AND p.value < r.min_value THEN TRUE ELSE FALSE END AS below_min,
                CASE
                    WHEN r.max_value IS NULL THEN FALSE
                    WHEN r.max_exclusive AND p.value >= r.max_value THEN TRUE
                    WHEN NOT r.max_exclusive AND p.value > r.max_value THEN TRUE
                    ELSE FALSE
                END AS above_max
            FROM physionet_values p
            JOIN ranges r USING (variable)
            WHERE p.variable NOT IN ('Gender', 'ICUType')
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY variable
                    ORDER BY
                        CASE WHEN below_min THEN ABS(value - min_value)
                             WHEN above_max THEN ABS(value - max_value)
                             ELSE 0 END DESC,
                        record_id
                ) AS rn
            FROM flagged
            WHERE below_min OR above_max
        )
        SELECT
            dataset_split,
            record_id,
            variable,
            value,
            time_hours,
            min_value,
            max_value,
            max_exclusive,
            below_min,
            above_max
        FROM ranked
        WHERE rn <= {int(examples_per_variable)}
        ORDER BY variable, rn
        """
    ).df()
    con.unregister("manual_ranges_df")
    return result


def compare_distributions(physio: pd.DataFrame, mimic: pd.DataFrame, manual_ranges: pd.DataFrame) -> pd.DataFrame:
    p = physio.add_prefix("physionet_").rename(columns={"physionet_variable": "variable"})
    m = mimic.add_prefix("mimic_").rename(columns={"mimic_variable": "variable"})
    merged = p.merge(m, on="variable", how="outer")
    merged = merged.merge(
        manual_ranges[["variable", "allowed_condition", "min_value", "max_value", "max_exclusive"]],
        on="variable",
        how="left",
    )
    for column in [
        "physionet_median",
        "mimic_median",
        "physionet_p01",
        "mimic_p01",
        "physionet_p99",
        "mimic_p99",
        "physionet_min_value",
        "mimic_min_value",
        "physionet_max_value",
        "mimic_max_value",
    ]:
        if column not in merged.columns:
            merged[column] = pd.NA
    merged["median_diff_physionet_minus_mimic"] = merged["physionet_median"] - merged["mimic_median"]
    merged["p01_diff_physionet_minus_mimic"] = merged["physionet_p01"] - merged["mimic_p01"]
    merged["p99_diff_physionet_minus_mimic"] = merged["physionet_p99"] - merged["mimic_p99"]
    merged["physionet_min_below_mimic_min"] = merged["physionet_min_value"] < merged["mimic_min_value"]
    merged["physionet_max_above_mimic_max"] = merged["physionet_max_value"] > merged["mimic_max_value"]
    merged["availability"] = "both"
    merged.loc[merged["physionet_n_events"].isna(), "availability"] = "mimic_only"
    merged.loc[merged["mimic_n_events"].isna(), "availability"] = "physionet_only"
    return merged.sort_values(["availability", "variable"])


def compute_suspicious_physionet_rules(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    rules = [
        ("HR_zero", "variable = 'HR' AND value = 0", "ЧСС равна 0."),
        ("RespRate_zero", "variable = 'RespRate' AND value = 0", "Частота дыхания равна 0."),
        ("Urine_negative", "variable = 'Urine' AND value < 0", "Urine output меньше 0."),
        ("Urine_gt_5000", "variable = 'Urine' AND value > 5000", "Разовый Urine output больше 5000."),
        ("MechVent_not_binary", "variable = 'MechVent' AND value NOT IN (0, 1)", "MechVent не равен 0/1."),
        ("GCS_outside_3_15", "variable = 'GCS' AND (value < 3 OR value > 15)", "GCS вне диапазона 3-15."),
    ]
    rows = []
    for rule_id, condition, description in rules:
        row = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_events,
                COUNT(DISTINCT record_id) AS n_patients,
                MIN(value) AS min_value,
                approx_quantile(value, 0.50) AS median_value,
                MAX(value) AS max_value
            FROM physionet_values
            WHERE {condition}
            """
        ).fetchone()
        rows.append(
            {
                "rule_id": rule_id,
                "description": description,
                "condition": condition,
                "n_events": int(row[0] or 0),
                "n_patients": int(row[1] or 0),
                "min_value": row[2],
                "median_value": row[3],
                "max_value": row[4],
            }
        )
    return pd.DataFrame(rows)


def format_markdown_table(df: pd.DataFrame, max_rows: int | None = None, float_digits: int = 4) -> str:
    display = df.copy()
    if max_rows is not None:
        display = display.head(max_rows)
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.{float_digits}f}")
    return display.to_markdown(index=False)


def write_report(
    report_path: Path,
    output_dir: Path,
    physio_distribution: pd.DataFrame,
    mimic_distribution: pd.DataFrame,
    comparison: pd.DataFrame,
    outside_ranges: pd.DataFrame,
    suspicious_rules: pd.DataFrame,
    categorical_distribution: pd.DataFrame,
    manual_ranges: pd.DataFrame,
) -> None:
    n_physio_variables = physio_distribution["variable"].nunique()
    n_mimic_variables = mimic_distribution["variable"].nunique()
    both = comparison[comparison["availability"] == "both"].copy()
    physio_only = comparison[comparison["availability"] == "physionet_only"].copy()
    mimic_only = comparison[comparison["availability"] == "mimic_only"].copy()
    outside_nonzero = outside_ranges[outside_ranges["n_outside"] > 0].copy()
    suspicious_nonzero = suspicious_rules[suspicious_rules["n_events"] > 0].copy()

    both["abs_p99_diff"] = both["p99_diff_physionet_minus_mimic"].abs()
    both["abs_median_diff"] = both["median_diff_physionet_minus_mimic"].abs()

    lines = [
        "# Аудит диапазонов значений PhysioNet 2012 и сравнение с MIMIC-IV",
        "",
        "## Цель",
        "",
        "Проверить, есть ли в PhysioNet 2012 значения, которые выглядели бы как выбросы относительно тех же широких sanity-range правил, которые использовались при построении MIMIC PhysioNet-like датасета, и оценить сопоставимость диапазонов значений между источниками.",
        "",
        "Этот анализ не меняет исходный PhysioNet dataset и не вводит дополнительную фильтрацию в основной pipeline.",
        "",
        "## Краткий вывод",
        "",
        f"- В PhysioNet найдено `{n_physio_variables}` числовых переменных без учёта категориальных `Gender` и `ICUType`.",
        f"- В MIMIC value pool найдено `{n_mimic_variables}` числовых переменных.",
        f"- Общих числовых переменных для сравнения: `{len(both)}`.",
        f"- PhysioNet-only переменные: `{', '.join(physio_only['variable'].astype(str)) if not physio_only.empty else 'нет'}`.",
        f"- MIMIC-only переменные: `{', '.join(mimic_only['variable'].astype(str)) if not mimic_only.empty else 'нет'}`.",
        f"- Переменных PhysioNet с хотя бы одним значением вне MIMIC sanity-range: `{outside_nonzero['variable'].nunique()}`.",
        "",
        "Важно: значение вне MIMIC sanity-range не доказывает ошибку в PhysioNet. Это показывает, что при буквальном применении тех же правил часть PhysioNet-значений была бы отброшена, поэтому автоматическое выравнивание фильтрации между источниками требует осторожности.",
        "",
        "## Ручные диапазоны, использованные как reference",
        "",
        "Диапазоны ниже были заданы для MIMIC extraction как широкие физиологические правила. В этом отчёте они используются только как reference для анализа PhysioNet.",
        "",
        format_markdown_table(
            manual_ranges[
                [
                    "variable",
                    "allowed_condition",
                    "target_units",
                    "conversions",
                    "manual_rule_rationale",
                ]
            ],
            max_rows=None,
            float_digits=4,
        ),
        "",
        "## PhysioNet значения вне MIMIC sanity-ranges",
        "",
    ]
    if outside_nonzero.empty:
        lines.append("Значений вне reference sanity-ranges не найдено.")
    else:
        lines.append(
            format_markdown_table(
                outside_nonzero[
                    [
                        "variable",
                        "n_events_with_range",
                        "n_outside",
                        "outside_event_rate",
                        "n_below_min",
                        "n_above_max",
                        "min_outside_value",
                        "max_outside_value",
                    ]
                ],
                float_digits=6,
            )
        )

    lines.extend(
        [
            "",
            "### Интерпретация основных находок",
            "",
            "- Для артериального давления (`SysABP`, `DiasABP`, `MAP`, `NISysABP`, `NIDiasABP`, `NIMAP`) основная масса выходов за диапазон связана с нулевыми или около-нулевыми значениями. Это больше похоже на техническую регистрацию/кодирование отсутствующего измерения, чем на физиологически осмысленное давление.",
            "- Для `Temp` найдены значения ниже 25 °C, включая отрицательные значения. Такие наблюдения наиболее вероятно являются ошибками единиц измерения или ввода.",
            "- Для `Height` и `Weight` встречаются значения, похожие на ошибки единиц: например, рост около 1.8 может быть записью в метрах, а экстремально высокий рост/вес выглядит как ошибка кодирования или единиц.",
            "- Для `pH` встречаются значения 0 и значения порядка сотен, например 735. Это типичный признак неверного масштаба записи, например 7.35, записанное как 735.",
            "- Для `AST`, `ALT`, `Glucose`, `K`, `Mg`, `Platelets`, `WBC` часть значений выше MIMIC reference range может быть как ошибкой, так и редким тяжёлым клиническим состоянием. Эти значения не следует автоматически удалять без отдельного решения.",
            "- Для `Urine` большие разовые значения встречаются и в PhysioNet, и в MIMIC. Они могут отражать накопленный объём за длительный интервал, а не обязательно мгновенное измерение.",
            "- Для `GCS` и `MechVent` специальных нарушений не найдено: GCS находится в диапазоне 3-15, а MechVent бинарен.",
        ]
    )

    lines.extend(
        [
            "",
            "## Специальные подозрительные правила для PhysioNet",
            "",
        ]
    )
    if suspicious_nonzero.empty:
        lines.append("По специальным правилам подозрительные значения не найдены.")
    else:
        lines.append(format_markdown_table(suspicious_nonzero, float_digits=4))

    lines.extend(
        [
            "",
            "## Сравнение распределений PhysioNet и MIMIC",
            "",
            "Ниже показаны переменные с наибольшими различиями по 99-му перцентилю. Это не обязательно выбросы: различия могут отражать отличие когорты, клинической практики, источников измерений и способа регистрации.",
            "",
            format_markdown_table(
                both.sort_values("abs_p99_diff", ascending=False)[
                    [
                        "variable",
                        "physionet_n_events",
                        "mimic_n_events",
                        "physionet_min_value",
                        "mimic_min_value",
                        "physionet_median",
                        "mimic_median",
                        "physionet_p99",
                        "mimic_p99",
                        "p99_diff_physionet_minus_mimic",
                        "physionet_max_value",
                        "mimic_max_value",
                    ]
                ],
                max_rows=25,
                float_digits=4,
            ),
            "",
            "## Категориальные признаки",
            "",
            "Для `Gender` и `ICUType` диапазон значений не является клиническим outlier-range. Для них сохранено распределение категорий.",
            "",
            format_markdown_table(categorical_distribution, max_rows=30, float_digits=4),
            "",
            "## Методологическое решение",
            "",
            "Для PhysioNet 2012 отдельная фильтрация выбросов в основном pipeline не применялась, потому что это готовый challenge-dataset. Этот audit показывает, что такое решение нужно формулировать не как `выбросов нет`, а как `дополнительная фильтрация не вводилась, чтобы не менять исходную challenge-постановку`.",
            "",
            "Для MIMIC-IV широкие sanity-range правила были нужны из-за extraction из разных таблиц, itemid mapping, разных единиц измерения и явных ошибок документации. Для PhysioNet эти правила использовались здесь только как диагностический reference.",
            "",
            "## Сохранённые артефакты",
            "",
            f"- `{(output_dir / 'physionet_distribution_by_variable.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_distribution_by_variable.csv').as_posix()}`",
            f"- `{(output_dir / 'physionet_vs_mimic_range_comparison.csv').as_posix()}`",
            f"- `{(output_dir / 'physionet_outside_mimic_manual_ranges.csv').as_posix()}`",
            f"- `{(output_dir / 'physionet_outside_range_examples.csv').as_posix()}`",
            f"- `{(output_dir / 'physionet_suspicious_rule_summary.csv').as_posix()}`",
            f"- `{(output_dir / 'categorical_distribution_physionet_mimic.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_manual_ranges_used_as_reference.csv').as_posix()}`",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mapping = load_mapping(args.mapping_config)
    manual_ranges = build_manual_range_table(mapping)

    con = connect(args.threads)
    create_source_views(con, args.physionet_long, args.mimic_long, args.mimic_static)

    physio_distribution = compute_distribution(con, "physionet_values", "physionet")
    mimic_distribution = compute_distribution(con, "mimic_values", "mimic")
    physio_cat = compute_categorical_distribution(con, "physionet_values", "physionet")
    mimic_cat = compute_categorical_distribution(con, "mimic_values", "mimic")
    categorical_distribution = pd.concat([physio_cat, mimic_cat], ignore_index=True)
    outside_ranges = compute_outside_manual_ranges(con, manual_ranges)
    outside_examples = compute_outside_examples(con, manual_ranges, args.examples_per_variable)
    suspicious_rules = compute_suspicious_physionet_rules(con)
    comparison = compare_distributions(physio_distribution, mimic_distribution, manual_ranges)

    manual_ranges.to_csv(args.output_dir / "mimic_manual_ranges_used_as_reference.csv", index=False)
    physio_distribution.to_csv(args.output_dir / "physionet_distribution_by_variable.csv", index=False)
    mimic_distribution.to_csv(args.output_dir / "mimic_distribution_by_variable.csv", index=False)
    comparison.to_csv(args.output_dir / "physionet_vs_mimic_range_comparison.csv", index=False)
    outside_ranges.to_csv(args.output_dir / "physionet_outside_mimic_manual_ranges.csv", index=False)
    outside_examples.to_csv(args.output_dir / "physionet_outside_range_examples.csv", index=False)
    suspicious_rules.to_csv(args.output_dir / "physionet_suspicious_rule_summary.csv", index=False)
    categorical_distribution.to_csv(args.output_dir / "categorical_distribution_physionet_mimic.csv", index=False)

    write_report(
        report_path=args.report_path,
        output_dir=args.output_dir,
        physio_distribution=physio_distribution,
        mimic_distribution=mimic_distribution,
        comparison=comparison,
        outside_ranges=outside_ranges,
        suspicious_rules=suspicious_rules,
        categorical_distribution=categorical_distribution,
        manual_ranges=manual_ranges,
    )

    print(f"Saved PhysioNet range audit to: {args.output_dir}")
    print(f"Saved Russian report to: {args.report_path}")


if __name__ == "__main__":
    main()
