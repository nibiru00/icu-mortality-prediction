from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "mimic" / "mapping_audit"
SELECTED_MAPPING_PATH = OUTPUT_DIR / "selected_mapping_items.csv"
COHORT_PATH = OUTPUT_DIR / "mimic_physionet_like_mapping_cohort.parquet"
REPORT_PATH = PROJECT_ROOT / "docs" / "mimic_missing_hadm_lab_linkage_audit.md"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    selected = pd.read_csv(SELECTED_MAPPING_PATH)
    lab_map = selected[(selected["source_table"] == "labevents") & selected["itemid"].notna()].copy()
    lab_map["itemid"] = lab_map["itemid"].astype(int)
    lab_map = lab_map[["canonical_variable", "itemid", "mapping_level", "label"]].drop_duplicates()

    con = duckdb.connect()
    con.register("lab_map", lab_map)

    linkage_summary = run_linkage_summary(con)
    subject_ambiguity = run_subject_ambiguity_summary(con)
    variable_table = linkage_summary.merge(subject_ambiguity, on="canonical_variable", how="outer").fillna(0)
    variable_table = variable_table.sort_values(
        ["incremental_hadm_from_safe_missing_hadm", "safe_missing_hadm_first48"],
        ascending=False,
    )

    linkage_summary_path = OUTPUT_DIR / "missing_hadm_lab_linkage_summary_by_variable.csv"
    subject_ambiguity_path = OUTPUT_DIR / "missing_hadm_lab_subject_ambiguity_by_variable.csv"
    variable_table_path = OUTPUT_DIR / "missing_hadm_lab_linkage_decision_table.csv"
    linkage_summary.to_csv(linkage_summary_path, index=False)
    subject_ambiguity.to_csv(subject_ambiguity_path, index=False)
    variable_table.to_csv(variable_table_path, index=False)

    write_report(
        variable_table=variable_table,
        linkage_summary_path=linkage_summary_path,
        subject_ambiguity_path=subject_ambiguity_path,
        variable_table_path=variable_table_path,
    )

    print(f"linkage summary: {linkage_summary_path}")
    print(f"subject ambiguity: {subject_ambiguity_path}")
    print(f"decision table: {variable_table_path}")
    print(f"report: {REPORT_PATH}")
    print(variable_table.to_string(index=False))


def run_linkage_summary(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    query = f"""
    WITH cohort AS (
        SELECT subject_id, hadm_id, intime
        FROM '{COHORT_PATH.as_posix()}'
    ),
    cohort_size AS (
        SELECT COUNT(*) AS n FROM cohort
    ),
    direct_pairs AS (
        SELECT DISTINCT
            m.canonical_variable,
            c.hadm_id
        FROM read_csv_auto('MIMIC/hosp/labevents.csv.gz') e
        JOIN lab_map m ON e.itemid = m.itemid
        JOIN cohort c ON e.hadm_id = c.hadm_id
        WHERE e.valuenum IS NOT NULL
          AND e.charttime >= c.intime
          AND e.charttime < c.intime + INTERVAL 48 HOUR
    ),
    safe_missing_pairs AS (
        SELECT DISTINCT
            m.canonical_variable,
            c.hadm_id
        FROM read_csv_auto('MIMIC/hosp/labevents.csv.gz') e
        JOIN lab_map m ON e.itemid = m.itemid
        JOIN cohort c ON e.subject_id = c.subject_id
        WHERE e.hadm_id IS NULL
          AND e.valuenum IS NOT NULL
          AND e.charttime >= c.intime
          AND e.charttime < c.intime + INTERVAL 48 HOUR
    ),
    incremental_pairs AS (
        SELECT smp.canonical_variable, smp.hadm_id
        FROM safe_missing_pairs smp
        ANTI JOIN direct_pairs dp
          ON smp.canonical_variable = dp.canonical_variable
         AND smp.hadm_id = dp.hadm_id
    ),
    direct_summary AS (
        SELECT canonical_variable, COUNT(DISTINCT hadm_id) AS direct_hadm_first48
        FROM direct_pairs
        GROUP BY canonical_variable
    ),
    safe_missing_summary AS (
        SELECT canonical_variable, COUNT(DISTINCT hadm_id) AS safe_missing_hadm_first48
        FROM safe_missing_pairs
        GROUP BY canonical_variable
    ),
    incremental_summary AS (
        SELECT canonical_variable, COUNT(DISTINCT hadm_id) AS incremental_hadm_from_safe_missing_hadm
        FROM incremental_pairs
        GROUP BY canonical_variable
    ),
    variables AS (
        SELECT DISTINCT canonical_variable FROM lab_map
    )
    SELECT
        v.canonical_variable,
        COALESCE(ds.direct_hadm_first48, 0) AS direct_hadm_first48,
        COALESCE(sms.safe_missing_hadm_first48, 0) AS safe_missing_hadm_first48,
        COALESCE(incs.incremental_hadm_from_safe_missing_hadm, 0) AS incremental_hadm_from_safe_missing_hadm,
        COALESCE(ds.direct_hadm_first48, 0) * 100.0 / (SELECT n FROM cohort_size) AS direct_coverage_percent,
        (COALESCE(ds.direct_hadm_first48, 0) + COALESCE(incs.incremental_hadm_from_safe_missing_hadm, 0)) * 100.0 / (SELECT n FROM cohort_size) AS coverage_with_safe_missing_percent,
        COALESCE(incs.incremental_hadm_from_safe_missing_hadm, 0) * 100.0 / (SELECT n FROM cohort_size) AS incremental_coverage_pp
    FROM variables v
    LEFT JOIN direct_summary ds ON v.canonical_variable = ds.canonical_variable
    LEFT JOIN safe_missing_summary sms ON v.canonical_variable = sms.canonical_variable
    LEFT JOIN incremental_summary incs ON v.canonical_variable = incs.canonical_variable
    ORDER BY incremental_hadm_from_safe_missing_hadm DESC, safe_missing_hadm_first48 DESC
    """
    return con.sql(query).df()


def run_subject_ambiguity_summary(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    query = """
    WITH admissions AS (
        SELECT subject_id, hadm_id
        FROM read_csv_auto('MIMIC/hosp/admissions.csv.gz')
    ),
    icu AS (
        SELECT subject_id, hadm_id, stay_id
        FROM read_csv_auto('MIMIC/icu/icustays (1).csv.gz')
    ),
    cohort_subjects AS (
        SELECT DISTINCT subject_id
        FROM 'artifacts/mimic/mapping_audit/mimic_physionet_like_mapping_cohort.parquet'
    ),
    subject_counts AS (
        SELECT
            a.subject_id,
            COUNT(DISTINCT a.hadm_id) AS n_hadm_total,
            COUNT(DISTINCT i.stay_id) AS n_icu_stays_total,
            COUNT(DISTINCT i.hadm_id) AS n_hadm_with_icu
        FROM admissions a
        LEFT JOIN icu i
          ON a.subject_id = i.subject_id
         AND a.hadm_id = i.hadm_id
        GROUP BY a.subject_id
    ),
    missing_events AS (
        SELECT
            m.canonical_variable,
            e.subject_id,
            e.itemid
        FROM read_csv_auto('MIMIC/hosp/labevents.csv.gz') e
        JOIN lab_map m ON e.itemid = m.itemid
        WHERE e.hadm_id IS NULL
          AND e.valuenum IS NOT NULL
    )
    SELECT
        me.canonical_variable,
        COUNT(*) AS missing_hadm_numeric_rows_global,
        COUNT(DISTINCT me.subject_id) AS missing_hadm_subjects_global,
        COUNT(DISTINCT CASE WHEN cs.subject_id IS NOT NULL THEN me.subject_id END) AS missing_hadm_subjects_in_selected_cohort,
        COUNT(DISTINCT CASE WHEN sc.n_hadm_total = 1 AND sc.n_icu_stays_total = 1 THEN me.subject_id END) AS subjects_one_hadm_one_icu,
        SUM(CASE WHEN sc.n_hadm_total = 1 AND sc.n_icu_stays_total = 1 THEN 1 ELSE 0 END) AS rows_one_hadm_one_icu_subject_only,
        COUNT(DISTINCT CASE WHEN sc.n_icu_stays_total > 0 THEN me.subject_id END) AS subjects_with_any_icu,
        COUNT(DISTINCT CASE WHEN sc.n_icu_stays_total = 0 THEN me.subject_id END) AS subjects_with_no_icu,
        COUNT(DISTINCT CASE WHEN sc.subject_id IS NULL THEN me.subject_id END) AS subjects_not_in_admissions
    FROM missing_events me
    LEFT JOIN subject_counts sc ON me.subject_id = sc.subject_id
    LEFT JOIN cohort_subjects cs ON me.subject_id = cs.subject_id
    GROUP BY me.canonical_variable
    ORDER BY missing_hadm_numeric_rows_global DESC
    """
    return con.sql(query).df()


def write_report(
    variable_table: pd.DataFrame,
    linkage_summary_path: Path,
    subject_ambiguity_path: Path,
    variable_table_path: Path,
) -> None:
    display_cols = [
        "canonical_variable",
        "direct_hadm_first48",
        "safe_missing_hadm_first48",
        "incremental_hadm_from_safe_missing_hadm",
        "incremental_coverage_pp",
        "missing_hadm_subjects_in_selected_cohort",
        "subjects_one_hadm_one_icu",
    ]
    top_incremental = variable_table[variable_table["incremental_hadm_from_safe_missing_hadm"] > 0][display_cols]
    subject_only = variable_table[variable_table["subjects_one_hadm_one_icu"] > 0][
        ["canonical_variable", "subjects_one_hadm_one_icu", "rows_one_hadm_one_icu_subject_only", "incremental_hadm_from_safe_missing_hadm"]
    ]

    lines = [
        "# Audit лабораторных событий MIMIC без hadm_id",
        "",
        "Цель: проверить, можно ли безопасно использовать `labevents` без `hadm_id` для выбранных PhysioNet-like лабораторных переменных.",
        "",
        "## Правило безопасности",
        "",
        "Событие без `hadm_id` можно добавить в основной 48h ICU dataset только если оно однозначно попадает по `subject_id + charttime` в окно `intime <= charttime < intime + 48h` выбранного первого ICU stay.",
        "",
        "Сценарий `у пациента одна госпитализация и одна ICU` без попадания времени в окно считается недостаточным: такой анализ может быть outpatient, до госпитализации или после ICU.",
        "",
        "## Артефакты",
        "",
        f"- Decision table: `{variable_table_path.as_posix()}`",
        f"- Linkage summary: `{linkage_summary_path.as_posix()}`",
        f"- Subject ambiguity summary: `{subject_ambiguity_path.as_posix()}`",
        "",
        "## Переменные, где safe fallback даёт новые покрытые госпитализации",
        "",
    ]
    if top_incremental.empty:
        lines.append("Safe fallback `subject_id + charttime in first48` не добавляет новых покрытых госпитализаций.")
    else:
        lines.append(format_markdown(top_incremental))
    lines.extend(
        [
            "",
            "## Случаи one hadm + one ICU",
            "",
            "Эта таблица показывает, где есть пациенты с одной госпитализацией и одной ICU среди событий без `hadm_id`. Эти данные не следует добавлять без проверки времени.",
            "",
        ]
    )
    if subject_only.empty:
        lines.append("Нет таких случаев.")
    else:
        lines.append(format_markdown(subject_only))
    lines.extend(
        [
            "",
            "## Вывод",
            "",
            "Для основного pipeline рекомендуется использовать только direct `hadm_id` linkage и, при желании, отдельный sensitivity extractor с безопасным fallback `subject_id + charttime in first48`. Subject-only linkage без временного попадания в ICU window не использовать.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def format_markdown(df: pd.DataFrame) -> str:
    formatted = df.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(lambda value: f"{value:.4f}")
    return formatted.to_markdown(index=False)


if __name__ == "__main__":
    main()
