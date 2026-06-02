from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MAPPING_CONFIG = PROJECT_ROOT / "configs" / "mimic_physionet_like_mapping_final.json"
DEFAULT_LONG_PATH = PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "mimic_timeseries_long.parquet"
DEFAULT_FILTER_AUDIT_PATH = (
    PROJECT_ROOT / "artifacts" / "mimic" / "processed" / "audit" / "mimic_filter_audit_before_after.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "mimic" / "suspicious_values"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "mimic_suspicious_values_report.md"


RANGE_RATIONALE_BY_VARIABLE = {
    "Height": "Широкий диапазон правдоподобного роста взрослого пациента после приведения к сантиметрам; нужен для удаления ошибок единиц и ввода.",
    "Weight": "Широкий диапазон правдоподобного веса взрослого пациента после приведения к килограммам; не является percentile-фильтром.",
    "HR": "Широкий мониторный диапазон ЧСС; верхняя граница удаляет явные ошибки ввода, нулевые значения дополнительно вынесены в audit.",
    "RespRate": "Пациентская частота дыхания, не ventilator set rate; диапазон удаляет заведомо невозможные экстремумы.",
    "SpO2": "Пульсоксиметрическая сатурация в процентах; допустимый физический диапазон 0-100%, нули дополнительно вынесены в audit.",
    "Temp": "Правдоподобная температура тела после приведения Fahrenheit к Celsius.",
    "SysABP": "Широкий физиологический диапазон инвазивного систолического давления.",
    "DiasABP": "Широкий физиологический диапазон инвазивного диастолического давления.",
    "MAP": "Широкий физиологический диапазон инвазивного среднего артериального давления.",
    "NISysABP": "Широкий физиологический диапазон неинвазивного систолического давления.",
    "NIDiasABP": "Широкий физиологический диапазон неинвазивного диастолического давления.",
    "NIMAP": "Широкий физиологический диапазон неинвазивного среднего артериального давления.",
    "FiO2": "Доля кислорода после приведения процентов 21-100 к 0.21-1.0; значения вне физического диапазона удалялись.",
    "Albumin": "Немочевой/нежидкостный albumin крови/сыворотки; неотрицательный широкий лабораторный диапазон.",
    "ALP": "Неотрицательный широкий лабораторный диапазон, сохраняющий тяжёлые патологические значения.",
    "ALT": "Неотрицательный широкий лабораторный диапазон, сохраняющий тяжёлые патологические значения.",
    "AST": "Неотрицательный широкий лабораторный диапазон, сохраняющий тяжёлые патологические значения.",
    "Bilirubin": "Total bilirubin крови; неотрицательный широкий диапазон, верхняя граница исключает явные ошибки.",
    "BUN": "Urea nitrogen крови; неотрицательный широкий диапазон, не смешивается с urine/body fluid источниками.",
    "Cholesterol": "Cholesterol крови; неотрицательный широкий диапазон.",
    "Creatinine": "Creatinine крови/сыворотки; неотрицательный широкий диапазон.",
    "Glucose": "Glucose крови/сыворотки; нижняя граница удаляет невозможные около-нулевые ошибки, верхняя сохраняет тяжёлую гипергликемию.",
    "HCO3": "Bicarbonate крови; неотрицательный широкий физиологический диапазон.",
    "HCT": "Hematocrit крови; широкий физиологический диапазон в процентах.",
    "K": "Potassium крови; широкий физиологический диапазон, удаляющий ошибки единиц/ввода.",
    "Lactate": "Lactate крови; широкий неотрицательный диапазон, сохраняющий тяжёлую гиперлактатемию.",
    "Mg": "Magnesium после приведения mg/dL к mmol/L; широкий неотрицательный диапазон.",
    "Na": "Sodium крови; широкий физиологический диапазон.",
    "PaCO2": "Артериальный CO2 из blood gas; широкий неотрицательный диапазон.",
    "PaO2": "Артериальный O2 из blood gas; широкий неотрицательный диапазон.",
    "pH": "Кислотность крови; широкий физиологически возможный диапазон.",
    "Platelets": "Platelets крови; неотрицательный широкий диапазон.",
    "SaO2": "Сатурация из blood gas в процентах; физический диапазон 0-100%.",
    "TroponinT": "Troponin T крови; неотрицательный широкий диапазон, верхняя граница исключает явные ошибки.",
    "WBC": "White blood cell count; неотрицательный широкий диапазон.",
    "Urine": "Для urine output применялось только правило value >= 0; очень большие разовые объёмы не удалялись автоматически, а выносились в audit.",
    "GCS": "GCS реконструировался из Eye+Verbal+Motor только при наличии всех трёх компонент на одном charttime и сумме 3-15.",
    "MechVent": "Бинарное событие механической вентиляции; Standby и Ambient не считались самостоятельным доказательством активной поддержки.",
}


SUSPICIOUS_RULES = [
    {
        "rule_id": "HR_zero",
        "description": "ЧСС равна 0 после sanity-фильтрации.",
        "condition": "variable = 'HR' AND value = 0",
        "interpretation": "Может отражать артефакт мониторинга, паузу записи, ошибку ввода или клинически экстремальную ситуацию; не удалялось автоматически.",
    },
    {
        "rule_id": "RespRate_zero",
        "description": "Частота дыхания равна 0 после sanity-фильтрации.",
        "condition": "variable = 'RespRate' AND value = 0",
        "interpretation": "Может отражать апноэ, вентиляцию, артефакт или способ регистрации; вынесено в audit.",
    },
    {
        "rule_id": "SpO2_zero",
        "description": "SpO2 равна 0 после sanity-фильтрации.",
        "condition": "variable = 'SpO2' AND value = 0",
        "interpretation": "Вероятнее всего технический/регистрационный артефакт; MIMIC-only переменная и не входит в harmonized model input.",
    },
    {
        "rule_id": "Urine_gt_5000_ml_single_event",
        "description": "Разовый urine output event больше 5000 мл.",
        "condition": "variable = 'Urine' AND value > 5000",
        "interpretation": "Может отражать накопленный интервал outputevents или ошибку документации; не удалялось автоматически.",
    },
    {
        "rule_id": "Urine_gt_10000_ml_single_event",
        "description": "Разовый urine output event больше 10000 мл.",
        "condition": "variable = 'Urine' AND value > 10000",
        "interpretation": "Особенно подозрительные большие значения; нужны для ручного просмотра.",
    },
    {
        "rule_id": "Boundary_min_hit",
        "description": "Значение ровно на нижней границе разрешённого диапазона.",
        "condition": None,
        "interpretation": "Не обязательно ошибка, но концентрация на границе может указывать на клиппинг, дефолт или особенности регистрации.",
    },
    {
        "rule_id": "Boundary_max_hit",
        "description": "Значение ровно на верхней границе разрешённого диапазона.",
        "condition": None,
        "interpretation": "Не обязательно ошибка, но концентрация на границе может указывать на клиппинг, дефолт или особенности регистрации.",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze suspicious post-filter MIMIC values and document manual range rules."
    )
    parser.add_argument("--mapping-config", type=Path, default=DEFAULT_MAPPING_CONFIG)
    parser.add_argument("--long-path", type=Path, default=DEFAULT_LONG_PATH)
    parser.add_argument("--filter-audit-path", type=Path, default=DEFAULT_FILTER_AUDIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--examples-per-rule", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def q(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def load_mapping(mapping_config: Path) -> dict[str, Any]:
    return json.loads(mapping_config.read_text(encoding="utf-8"))


def build_range_table(mapping: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for section in ("char_numeric", "lab_numeric"):
        for row in mapping.get(section, []):
            max_symbol = "<" if row.get("max_exclusive") else "<="
            min_value = row.get("min_value")
            max_value = row.get("max_value")
            rows.append(
                {
                    "variable": row["variable"],
                    "source_table": row["source_table"],
                    "source_itemid": int(row["itemid"]),
                    "mapping_level": row.get("mapping_level"),
                    "target_unit": row.get("target_unit"),
                    "conversion": row.get("conversion"),
                    "min_value": min_value,
                    "max_value": max_value,
                    "max_exclusive": bool(row.get("max_exclusive")),
                    "allowed_condition": f"{min_value} <= value {max_symbol} {max_value}",
                    "source_preference": row.get("source_preference"),
                    "note": row.get("note", ""),
                    "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE.get(row["variable"], ""),
                }
            )

    rows.append(
        {
            "variable": "Urine",
            "source_table": "outputevents",
            "source_itemid": None,
            "mapping_level": "main",
            "target_unit": "mL",
            "conversion": "identity",
            "min_value": 0.0,
            "max_value": None,
            "max_exclusive": False,
            "allowed_condition": "value >= 0",
            "source_preference": 1,
            "note": "All accepted urine output itemids share the same non-negative rule.",
            "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["Urine"],
        }
    )
    rows.append(
        {
            "variable": "GCS",
            "source_table": "chartevents",
            "source_itemid": None,
            "mapping_level": "reconstructed",
            "target_unit": "points",
            "conversion": "sum Eye+Verbal+Motor",
            "min_value": 3.0,
            "max_value": 15.0,
            "max_exclusive": False,
            "allowed_condition": "all 3 components at same charttime and 3 <= sum <= 15",
            "source_preference": 1,
            "note": "Reconstructed total GCS.",
            "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["GCS"],
        }
    )
    rows.append(
        {
            "variable": "MechVent",
            "source_table": "chartevents/procedureevents",
            "source_itemid": None,
            "mapping_level": "main",
            "target_unit": "binary",
            "conversion": "positive event -> 1",
            "min_value": 1.0,
            "max_value": 1.0,
            "max_exclusive": False,
            "allowed_condition": "active ventilation evidence; exclude Standby/Ambient as standalone chart evidence",
            "source_preference": 1,
            "note": "Binary treatment/support event.",
            "manual_rule_rationale": RANGE_RATIONALE_BY_VARIABLE["MechVent"],
        }
    )
    return pd.DataFrame(rows).sort_values(["variable", "source_table", "source_itemid"], na_position="last")


def summarize_variable_ranges(range_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variable, group in range_table.groupby("variable", sort=True):
        itemids = [
            str(int(value))
            for value in group["source_itemid"].dropna().drop_duplicates().tolist()
        ]
        rows.append(
            {
                "variable": variable,
                "allowed_conditions": "; ".join(group["allowed_condition"].dropna().drop_duplicates().astype(str)),
                "target_units": "; ".join(group["target_unit"].dropna().drop_duplicates().astype(str)),
                "conversions": "; ".join(group["conversion"].dropna().drop_duplicates().astype(str)),
                "source_itemids": ", ".join(itemids) if itemids else "",
                "manual_rule_rationale": group["manual_rule_rationale"].dropna().iloc[0]
                if group["manual_rule_rationale"].notna().any()
                else "",
            }
        )
    return pd.DataFrame(rows)


def read_filter_audit(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    audit = pd.read_csv(path)
    audit["n_raw_window_nonnull"] = pd.to_numeric(audit["n_raw_window_nonnull"], errors="coerce").fillna(0)
    audit["n_after_sanity_filter"] = pd.to_numeric(audit["n_after_sanity_filter"], errors="coerce").fillna(0)
    audit["n_dropped_by_sanity_filter"] = pd.to_numeric(audit["n_dropped_by_sanity_filter"], errors="coerce").fillna(0)
    audit["drop_rate"] = audit["n_dropped_by_sanity_filter"] / audit["n_raw_window_nonnull"].where(
        audit["n_raw_window_nonnull"] > 0
    )
    by_variable = (
        audit.groupby("variable", as_index=False)[
            ["n_raw_window_nonnull", "n_after_sanity_filter", "n_dropped_by_sanity_filter"]
        ]
        .sum()
        .sort_values("n_dropped_by_sanity_filter", ascending=False)
    )
    by_variable["drop_rate"] = by_variable["n_dropped_by_sanity_filter"] / by_variable[
        "n_raw_window_nonnull"
    ].where(by_variable["n_raw_window_nonnull"] > 0)
    return audit.sort_values(["variable", "source_table", "source_itemid"]), by_variable


def create_duckdb_connection(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={int(threads)}")
    con.execute("PRAGMA preserve_insertion_order=false")
    return con


def compute_post_filter_distribution(con: duckdb.DuckDBPyConnection, long_path: Path) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT
            variable,
            source_table,
            source_itemid,
            any_value(source_label) AS source_label,
            COUNT(*) AS n_events,
            COUNT(DISTINCT RecordID) AS n_patients,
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
        FROM read_parquet('{q(long_path)}')
        GROUP BY variable, source_table, source_itemid
        ORDER BY variable, source_table, source_itemid
        """
    ).df()


def compute_rule_summary(
    con: duckdb.DuckDBPyConnection,
    long_path: Path,
    range_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for rule in SUSPICIOUS_RULES:
        if rule["condition"] is None:
            continue
        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_events,
                COUNT(DISTINCT RecordID) AS n_patients,
                MIN(value) AS min_value,
                approx_quantile(value, 0.50) AS median_value,
                MAX(value) AS max_value
            FROM read_parquet('{q(long_path)}')
            WHERE {rule['condition']}
            """
        ).fetchone()
        rows.append(
            {
                "rule_id": rule["rule_id"],
                "description": rule["description"],
                "condition": rule["condition"],
                "n_events": int(stats[0] or 0),
                "n_patients": int(stats[1] or 0),
                "min_value": stats[2],
                "median_value": stats[3],
                "max_value": stats[4],
                "interpretation": rule["interpretation"],
            }
        )

    boundary_rows = []
    numeric_ranges = range_table[
        range_table["source_itemid"].notna()
        & range_table["min_value"].notna()
        & range_table["max_value"].notna()
    ].copy()
    con.register("range_rules_df", numeric_ranges)
    boundary = con.execute(
        f"""
        WITH rules AS (
            SELECT
                variable,
                CAST(source_itemid AS BIGINT) AS source_itemid,
                CAST(min_value AS DOUBLE) AS min_value,
                CAST(max_value AS DOUBLE) AS max_value,
                CAST(max_exclusive AS BOOLEAN) AS max_exclusive
            FROM range_rules_df
        ),
        events AS (
            SELECT variable, source_itemid, value, RecordID
            FROM read_parquet('{q(long_path)}')
            WHERE source_itemid IS NOT NULL
        )
        SELECT
            e.variable,
            e.source_itemid,
            SUM(CASE WHEN e.value = r.min_value THEN 1 ELSE 0 END) AS n_min_boundary_events,
            COUNT(DISTINCT CASE WHEN e.value = r.min_value THEN e.RecordID END) AS n_min_boundary_patients,
            SUM(CASE WHEN e.value = r.max_value THEN 1 ELSE 0 END) AS n_max_boundary_events,
            COUNT(DISTINCT CASE WHEN e.value = r.max_value THEN e.RecordID END) AS n_max_boundary_patients,
            COUNT(*) AS n_events
        FROM events e
        JOIN rules r
          ON e.variable = r.variable
         AND e.source_itemid = r.source_itemid
        GROUP BY e.variable, e.source_itemid
        HAVING n_min_boundary_events > 0 OR n_max_boundary_events > 0
        ORDER BY (n_min_boundary_events + n_max_boundary_events) DESC, e.variable, e.source_itemid
        """
    ).df()
    con.unregister("range_rules_df")
    for _, row in boundary.iterrows():
        if row["n_min_boundary_events"] > 0:
            boundary_rows.append(
                {
                    "rule_id": "Boundary_min_hit",
                    "description": "Значение ровно на нижней границе разрешённого диапазона.",
                    "condition": f"variable = '{row['variable']}' AND source_itemid = {int(row['source_itemid'])} AND value = min_allowed",
                    "n_events": int(row["n_min_boundary_events"]),
                    "n_patients": int(row["n_min_boundary_patients"]),
                    "min_value": None,
                    "median_value": None,
                    "max_value": None,
                    "interpretation": "Не обязательно ошибка; строка нужна для ручной проверки концентрации на границе диапазона.",
                    "variable": row["variable"],
                    "source_itemid": int(row["source_itemid"]),
                    "boundary_kind": "min",
                    "boundary_event_rate": float(row["n_min_boundary_events"] / row["n_events"]),
                }
            )
        if row["n_max_boundary_events"] > 0:
            boundary_rows.append(
                {
                    "rule_id": "Boundary_max_hit",
                    "description": "Значение ровно на верхней границе разрешённого диапазона.",
                    "condition": f"variable = '{row['variable']}' AND source_itemid = {int(row['source_itemid'])} AND value = max_allowed",
                    "n_events": int(row["n_max_boundary_events"]),
                    "n_patients": int(row["n_max_boundary_patients"]),
                    "min_value": None,
                    "median_value": None,
                    "max_value": None,
                    "interpretation": "Не обязательно ошибка; строка нужна для ручной проверки концентрации на границе диапазона.",
                    "variable": row["variable"],
                    "source_itemid": int(row["source_itemid"]),
                    "boundary_kind": "max",
                    "boundary_event_rate": float(row["n_max_boundary_events"] / row["n_events"]),
                }
            )
    return pd.DataFrame(rows + boundary_rows)


def compute_suspicious_examples(
    con: duckdb.DuckDBPyConnection,
    long_path: Path,
    examples_per_rule: int,
) -> pd.DataFrame:
    frames = []
    for rule in SUSPICIOUS_RULES:
        if rule["condition"] is None:
            continue
        order_clause = "value DESC" if "Urine" in rule["rule_id"] else "RecordID, charttime"
        frame = con.execute(
            f"""
            SELECT
                '{rule['rule_id']}' AS rule_id,
                RecordID,
                subject_id,
                hadm_id,
                stay_id,
                charttime,
                time_hours,
                variable,
                value,
                source_table,
                source_itemid,
                source_label,
                source_value,
                source_unit,
                mapping_level
            FROM read_parquet('{q(long_path)}')
            WHERE {rule['condition']}
            ORDER BY {order_clause}
            LIMIT {int(examples_per_rule)}
            """
        ).df()
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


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
    range_summary: pd.DataFrame,
    range_table: pd.DataFrame,
    filter_by_variable: pd.DataFrame,
    filter_by_itemid: pd.DataFrame,
    post_distribution: pd.DataFrame,
    rule_summary: pd.DataFrame,
    examples: pd.DataFrame,
) -> None:
    top_drops = filter_by_variable[filter_by_variable["n_dropped_by_sanity_filter"] > 0].copy()
    top_rules = rule_summary[rule_summary["n_events"].fillna(0) > 0].copy()
    top_boundary = top_rules[top_rules["rule_id"].isin(["Boundary_min_hit", "Boundary_max_hit"])].copy()
    top_named_rules = top_rules[~top_rules["rule_id"].isin(["Boundary_min_hit", "Boundary_max_hit"])].copy()

    total_candidate_raw = float(filter_by_variable["n_raw_window_nonnull"].sum())
    total_candidate_dropped = float(filter_by_variable["n_dropped_by_sanity_filter"].sum())
    total_candidate_after = float(filter_by_variable["n_after_sanity_filter"].sum())
    candidate_drop_rate = total_candidate_dropped / total_candidate_raw if total_candidate_raw else 0.0
    total_long_events = int(post_distribution["n_events"].sum())

    lines = [
        "# Анализ подозрительных значений MIMIC-IV",
        "",
        "## Цель",
        "",
        "Этот отчёт фиксирует, какие правила использовались для удаления заведомо невозможных значений при построении MIMIC PhysioNet-like датасета, и какие потенциально спорные значения остались после этой фильтрации.",
        "",
        "Важно: отчёт не меняет основной датасет и не удаляет дополнительные строки. Он является audit/sensitivity артефактом для ручного контроля качества данных.",
        "",
        "## Основной вывод",
        "",
        f"- По itemid-level audit до sanity-фильтрации было `{total_candidate_raw:,.0f}` непустых candidate-событий в выбранных источниках и 48-часовом окне.",
        f"- Из них `{total_candidate_after:,.0f}` candidate-событий прошли заранее заданные фильтры.",
        f"- Было отброшено `{total_candidate_dropped:,.0f}` candidate-событий, то есть `{candidate_drop_rate:.4%}` от проверенных непустых candidate-событий.",
        f"- Финальная post-filter long-format таблица после объединения источников, специальных событий и дедупликации содержит `{total_long_events:,.0f}` строк.",
        "- Поэтому itemid-level counts из filter audit не обязаны совпадать один-в-один с итоговым числом строк в `mimic_timeseries_long.parquet`.",
        "- Percentile-based фильтры на всём MIMIC-датасете не применялись, чтобы не использовать информацию из будущих train/test split.",
        "",
        "## Как читать результат",
        "",
        "- `mimic_manual_allowed_ranges_by_itemid.csv` содержит все ручные диапазоны на уровне itemid.",
        "- `mimic_manual_allowed_ranges_by_variable.csv` содержит компактное описание правил на уровне канонической переменной.",
        "- `mimic_filter_drop_summary_by_variable.csv` показывает, сколько строк удалили sanity-фильтры.",
        "- `mimic_post_filter_distribution_by_variable_itemid.csv` показывает распределения уже после фильтрации.",
        "- `mimic_suspicious_rule_summary.csv` показывает подозрительные паттерны, оставшиеся после фильтрации.",
        "- `mimic_suspicious_examples.csv` содержит примеры строк для ручного просмотра.",
        "",
        "## Ручные правила допустимых диапазонов",
        "",
        "Диапазоны задавались заранее как широкие физиологические sanity-ranges. Они нужны для удаления очевидных ошибок единиц измерения, кодирования и ввода, а не для агрессивного удаления редких тяжёлых клинических случаев.",
        "",
        format_markdown_table(
            range_summary[
                [
                    "variable",
                    "allowed_conditions",
                    "target_units",
                    "conversions",
                    "manual_rule_rationale",
                ]
            ],
            float_digits=3,
        ),
        "",
        "## Сколько значений удалили sanity-фильтры",
        "",
        "Ниже показаны переменные, для которых хотя бы одно значение было отброшено из-за выхода за разрешённый диапазон или из-за специального правила, например исключения `Standby`/`Ambient` для вентиляции.",
        "",
    ]
    if top_drops.empty:
        lines.append("Sanity-фильтры не удалили ни одного значения.")
    else:
        lines.append(
            format_markdown_table(
                top_drops[
                    [
                        "variable",
                        "n_raw_window_nonnull",
                        "n_after_sanity_filter",
                        "n_dropped_by_sanity_filter",
                        "drop_rate",
                    ]
                ],
                max_rows=40,
                float_digits=6,
            )
        )

    lines.extend(
        [
            "",
            "## Подозрительные значения после фильтрации",
            "",
            "Эти значения не были автоматически удалены, потому что они либо находятся внутри заранее заданного допустимого диапазона, либо требуют клинической/документационной интерпретации.",
            "",
        ]
    )
    if top_named_rules.empty:
        lines.append("Именованные подозрительные правила не нашли строк.")
    else:
        lines.append(
            format_markdown_table(
                top_named_rules[
                    [
                        "rule_id",
                        "description",
                        "n_events",
                        "n_patients",
                        "min_value",
                        "median_value",
                        "max_value",
                        "interpretation",
                    ]
                ],
                float_digits=4,
            )
        )

    lines.extend(
        [
            "",
            "## Попадания ровно на границы диапазонов",
            "",
            "Попадание на границу не означает ошибку само по себе. Однако такие значения полезно видеть, потому что концентрация на границе может указывать на клиппинг или особенности регистрации.",
            "",
        ]
    )
    if top_boundary.empty:
        lines.append("Попаданий ровно на границы диапазонов не найдено.")
    else:
        boundary_cols = [
            "rule_id",
            "variable",
            "source_itemid",
            "boundary_kind",
            "n_events",
            "n_patients",
            "boundary_event_rate",
        ]
        lines.append(format_markdown_table(top_boundary[boundary_cols], max_rows=50, float_digits=6))

    lines.extend(
        [
            "",
            "## Распределения после фильтрации",
            "",
            "Ниже приведены первые строки таблицы распределений. Полная версия сохранена в CSV.",
            "",
            format_markdown_table(
                post_distribution[
                    [
                        "variable",
                        "source_table",
                        "source_itemid",
                        "n_events",
                        "n_patients",
                        "min_value",
                        "p01",
                        "median",
                        "p99",
                        "max_value",
                        "n_zero",
                    ]
                ].sort_values(["variable", "source_table", "source_itemid"]),
                max_rows=60,
                float_digits=4,
            ),
            "",
            "## Примеры подозрительных строк",
            "",
        ]
    )
    if examples.empty:
        lines.append("Примеры не найдены.")
    else:
        lines.append(
            format_markdown_table(
                examples[
                    [
                        "rule_id",
                        "RecordID",
                        "charttime",
                        "time_hours",
                        "variable",
                        "value",
                        "source_table",
                        "source_itemid",
                        "source_label",
                    ]
                ],
                max_rows=80,
                float_digits=4,
            )
        )

    lines.extend(
        [
            "",
            "## Методологическое решение",
            "",
            "В основном датасете были удалены только значения, нарушающие заранее заданные ручные sanity-ranges. Более гибкие data-driven правила, например percentile-based trimming, не применялись на этапе dataset construction, потому что такие пороги должны подбираться только внутри train/development части конкретного эксперимента.",
            "",
            "Оставшиеся подозрительные значения сохранены в данных и вынесены в audit. Это консервативная стратегия: она снижает риск удалить клинически реальные экстремальные состояния или внести скрытую зависимость от будущего test split.",
            "",
            "## Сохранённые артефакты",
            "",
            f"- `{(output_dir / 'mimic_manual_allowed_ranges_by_itemid.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_manual_allowed_ranges_by_variable.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_filter_drop_summary_by_itemid.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_filter_drop_summary_by_variable.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_post_filter_distribution_by_variable_itemid.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_suspicious_rule_summary.csv').as_posix()}`",
            f"- `{(output_dir / 'mimic_suspicious_examples.csv').as_posix()}`",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mapping = load_mapping(args.mapping_config)
    range_table = build_range_table(mapping)
    range_summary = summarize_variable_ranges(range_table)
    filter_by_itemid, filter_by_variable = read_filter_audit(args.filter_audit_path)

    con = create_duckdb_connection(args.threads)
    post_distribution = compute_post_filter_distribution(con, args.long_path)
    rule_summary = compute_rule_summary(con, args.long_path, range_table)
    examples = compute_suspicious_examples(con, args.long_path, args.examples_per_rule)

    range_table.to_csv(args.output_dir / "mimic_manual_allowed_ranges_by_itemid.csv", index=False)
    range_summary.to_csv(args.output_dir / "mimic_manual_allowed_ranges_by_variable.csv", index=False)
    filter_by_itemid.to_csv(args.output_dir / "mimic_filter_drop_summary_by_itemid.csv", index=False)
    filter_by_variable.to_csv(args.output_dir / "mimic_filter_drop_summary_by_variable.csv", index=False)
    post_distribution.to_csv(args.output_dir / "mimic_post_filter_distribution_by_variable_itemid.csv", index=False)
    rule_summary.to_csv(args.output_dir / "mimic_suspicious_rule_summary.csv", index=False)
    examples.to_csv(args.output_dir / "mimic_suspicious_examples.csv", index=False)

    write_report(
        report_path=args.report_path,
        output_dir=args.output_dir,
        range_summary=range_summary,
        range_table=range_table,
        filter_by_variable=filter_by_variable,
        filter_by_itemid=filter_by_itemid,
        post_distribution=post_distribution,
        rule_summary=rule_summary,
        examples=examples,
    )
    print(f"Saved suspicious value audit to: {args.output_dir}")
    print(f"Saved Russian report to: {args.report_path}")


if __name__ == "__main__":
    main()
