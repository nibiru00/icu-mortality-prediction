from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "MIMIC" / "chartevents.csv.gz"
DEFAULT_PARQUET = PROJECT_ROOT / "data" / "mimic" / "processed" / "chartevents.parquet"
DEFAULT_JSON = PROJECT_ROOT / "artifacts" / "mimic" / "chartevents_audit.json"
DEFAULT_MD = PROJECT_ROOT / "docs" / "mimic_chartevents_audit.md"

CHARTEVENTS_COLUMNS = {
    "subject_id": "BIGINT",
    "hadm_id": "BIGINT",
    "stay_id": "BIGINT",
    "caregiver_id": "BIGINT",
    "charttime": "TIMESTAMP",
    "storetime": "TIMESTAMP",
    "itemid": "BIGINT",
    "value": "VARCHAR",
    "valuenum": "DOUBLE",
    "valueuom": "VARCHAR",
    "warning": "BIGINT",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fully parse MIMIC chartevents.csv.gz with DuckDB, save Parquet, and write an audit report."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--json-report", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--md-report", type=Path, default=DEFAULT_MD)
    parser.add_argument("--force", action="store_true", help="Overwrite the Parquet file if it already exists.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--check-exact-duplicates",
        action="store_true",
        help="Run an expensive exact duplicate check over all columns.",
    )
    args = parser.parse_args()

    started = time.time()
    input_path = args.input.resolve()
    parquet_path = args.parquet.resolve()
    json_path = args.json_report.resolve()
    md_path = args.md_report.resolve()

    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if parquet_path.exists() and not args.force:
        raise FileExistsError(f"{parquet_path} already exists. Use --force to overwrite it.")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads TO {int(args.threads)}")

    read_expr = _chartevents_read_expr(input_path)
    print(f"Parsing and writing Parquet: {input_path}")
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM {read_expr}
        )
        TO '{_sql_path(parquet_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000);
        """
    )

    print(f"Auditing Parquet: {parquet_path}")
    report = _build_report(con, input_path, parquet_path, started, args.check_exact_duplicates)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown(report), encoding="utf-8")

    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")
    print(f"Elapsed seconds: {time.time() - started:.1f}")


def _chartevents_read_expr(path: Path) -> str:
    columns = ", ".join(f"'{name}': '{dtype}'" for name, dtype in CHARTEVENTS_COLUMNS.items())
    return (
        "read_csv("
        f"'{_sql_path(path)}', "
        "header = true, "
        f"columns = {{{columns}}}, "
        "compression = 'gzip', "
        "escape = '\"', "
        "timestampformat = '%Y-%m-%d %H:%M:%S', "
        "nullstr = ['']"
        ")"
    )


def _build_report(
    con: duckdb.DuckDBPyConnection,
    input_path: Path,
    parquet_path: Path,
    started: float,
    check_exact_duplicates: bool,
) -> dict[str, Any]:
    con.execute(f"CREATE OR REPLACE VIEW chartevents AS SELECT * FROM read_parquet('{_sql_path(parquet_path)}')")

    overview = con.execute(
        """
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT subject_id) AS n_subjects,
            COUNT(DISTINCT hadm_id) AS n_hadm,
            COUNT(DISTINCT stay_id) AS n_stays,
            COUNT(DISTINCT caregiver_id) AS n_caregivers,
            COUNT(DISTINCT itemid) AS n_itemids,
            MIN(charttime) AS min_charttime,
            MAX(charttime) AS max_charttime,
            MIN(storetime) AS min_storetime,
            MAX(storetime) AS max_storetime,
            MIN(itemid) AS min_itemid,
            MAX(itemid) AS max_itemid,
            MIN(valuenum) AS min_valuenum,
            MAX(valuenum) AS max_valuenum
        FROM chartevents
        """
    ).fetchone()
    overview_columns = [column[0] for column in con.description]
    overview_dict = dict(zip(overview_columns, overview, strict=True))

    null_counts = _single_row_query(
        con,
        """
        SELECT
            SUM(subject_id IS NULL)::BIGINT AS subject_id_nulls,
            SUM(hadm_id IS NULL)::BIGINT AS hadm_id_nulls,
            SUM(stay_id IS NULL)::BIGINT AS stay_id_nulls,
            SUM(caregiver_id IS NULL)::BIGINT AS caregiver_id_nulls,
            SUM(charttime IS NULL)::BIGINT AS charttime_nulls,
            SUM(storetime IS NULL)::BIGINT AS storetime_nulls,
            SUM(itemid IS NULL)::BIGINT AS itemid_nulls,
            SUM(value IS NULL)::BIGINT AS value_nulls,
            SUM(valuenum IS NULL)::BIGINT AS valuenum_nulls,
            SUM(valueuom IS NULL)::BIGINT AS valueuom_nulls,
            SUM(warning IS NULL)::BIGINT AS warning_nulls
        FROM chartevents
        """,
    )

    empty_string_counts = _single_row_query(
        con,
        """
        SELECT
            SUM(value = '')::BIGINT AS value_empty_strings,
            SUM(valueuom = '')::BIGINT AS valueuom_empty_strings
        FROM chartevents
        """,
    )

    warning_distribution = _rows_query(
        con,
        """
        SELECT warning, COUNT(*) AS rows
        FROM chartevents
        GROUP BY warning
        ORDER BY warning NULLS LAST
        """,
    )

    value_numeric_consistency = _single_row_query(
        con,
        """
        SELECT
            SUM(value IS NOT NULL AND valuenum IS NULL)::BIGINT AS non_null_value_without_valuenum,
            SUM(value IS NULL AND valuenum IS NOT NULL)::BIGINT AS null_value_with_valuenum,
            SUM(valuenum IS NOT NULL)::BIGINT AS rows_with_valuenum,
            SUM(valuenum IS NULL)::BIGINT AS rows_without_valuenum
        FROM chartevents
        """,
    )

    time_anomalies = _single_row_query(
        con,
        """
        SELECT
            SUM(storetime < charttime)::BIGINT AS storetime_before_charttime,
            SUM(charttime IS NULL)::BIGINT AS missing_charttime,
            SUM(storetime IS NULL)::BIGINT AS missing_storetime
        FROM chartevents
        """,
    )

    id_anomalies = _single_row_query(
        con,
        """
        SELECT
            SUM(subject_id <= 0)::BIGINT AS non_positive_subject_id,
            SUM(hadm_id <= 0)::BIGINT AS non_positive_hadm_id,
            SUM(stay_id <= 0)::BIGINT AS non_positive_stay_id,
            SUM(itemid <= 0)::BIGINT AS non_positive_itemid
        FROM chartevents
        """,
    )

    top_itemids = _rows_query(
        con,
        """
        SELECT itemid, COUNT(*) AS rows
        FROM chartevents
        GROUP BY itemid
        ORDER BY rows DESC
        LIMIT 25
        """,
    )

    top_units = _rows_query(
        con,
        """
        SELECT valueuom, COUNT(*) AS rows
        FROM chartevents
        GROUP BY valueuom
        ORDER BY rows DESC
        LIMIT 25
        """,
    )

    valuenum_extremes = _rows_query(
        con,
        """
        SELECT itemid, MIN(valuenum) AS min_valuenum, MAX(valuenum) AS max_valuenum, COUNT(*) AS rows_with_valuenum
        FROM chartevents
        WHERE valuenum IS NOT NULL
        GROUP BY itemid
        ORDER BY GREATEST(ABS(MIN(valuenum)), ABS(MAX(valuenum))) DESC
        LIMIT 25
        """,
    )

    duplicate_exact_rows: int | None = None
    if check_exact_duplicates:
        duplicate_exact_rows = con.execute(
            """
            SELECT SUM(rows_in_group - 1)::BIGINT AS duplicate_extra_rows
            FROM (
                SELECT
                    subject_id, hadm_id, stay_id, caregiver_id, charttime, storetime, itemid,
                    value, valuenum, valueuom, warning, COUNT(*) AS rows_in_group
                FROM chartevents
                GROUP BY ALL
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]

    return {
        "input": {
            "path": str(input_path),
            "compressed_bytes": input_path.stat().st_size,
        },
        "parquet": {
            "path": str(parquet_path),
            "bytes": parquet_path.stat().st_size,
        },
        "runtime": {
            "elapsed_seconds": round(time.time() - started, 3),
        },
        "overview": _json_safe(overview_dict),
        "null_counts": _json_safe(null_counts),
        "empty_string_counts": _json_safe(empty_string_counts),
        "warning_distribution": _json_safe(warning_distribution),
        "value_numeric_consistency": _json_safe(value_numeric_consistency),
        "time_anomalies": _json_safe(time_anomalies),
        "id_anomalies": _json_safe(id_anomalies),
        "duplicate_exact_rows": None if duplicate_exact_rows is None else int(duplicate_exact_rows or 0),
        "top_itemids": _json_safe(top_itemids),
        "top_units": _json_safe(top_units),
        "valuenum_extremes": _json_safe(valuenum_extremes),
    }


def _single_row_query(con: duckdb.DuckDBPyConnection, query: str) -> dict[str, Any]:
    row = con.execute(query).fetchone()
    columns = [column[0] for column in con.description]
    return dict(zip(columns, row, strict=True))


def _rows_query(con: duckdb.DuckDBPyConnection, query: str) -> list[dict[str, Any]]:
    result = con.execute(query).fetchall()
    columns = [column[0] for column in con.description]
    return [dict(zip(columns, row, strict=True)) for row in result]


def _format_markdown(report: dict[str, Any]) -> str:
    overview = report["overview"]
    null_counts = report["null_counts"]
    time_anomalies = report["time_anomalies"]
    id_anomalies = report["id_anomalies"]
    value_numeric = report["value_numeric_consistency"]

    lines = [
        "# MIMIC chartevents audit",
        "",
        "## Files",
        "",
        f"- Input gzip: `{report['input']['path']}`",
        f"- Input compressed size: `{report['input']['compressed_bytes']}` bytes",
        f"- Output parquet: `{report['parquet']['path']}`",
        f"- Output parquet size: `{report['parquet']['bytes']}` bytes",
        f"- Runtime: `{report['runtime']['elapsed_seconds']}` seconds",
        "",
        "## Overview",
        "",
        f"- Rows: `{overview['rows']}`",
        f"- Subjects: `{overview['n_subjects']}`",
        f"- Hospital admissions: `{overview['n_hadm']}`",
        f"- ICU stays: `{overview['n_stays']}`",
        f"- Item IDs: `{overview['n_itemids']}`",
        f"- Charttime range: `{overview['min_charttime']}` to `{overview['max_charttime']}`",
        f"- Storetime range: `{overview['min_storetime']}` to `{overview['max_storetime']}`",
        f"- Valuenum range: `{overview['min_valuenum']}` to `{overview['max_valuenum']}`",
        "",
        "## Null Counts",
        "",
        *_dict_bullets(null_counts),
        "",
        "## Basic Anomaly Checks",
        "",
        *_dict_bullets(time_anomalies),
        *_dict_bullets(id_anomalies),
        *_dict_bullets(value_numeric),
        f"- duplicate_exact_extra_rows: `{report['duplicate_exact_rows']}`",
        "",
        "## Warning Distribution",
        "",
        *_table(["warning", "rows"], report["warning_distribution"]),
        "",
        "## Top Item IDs",
        "",
        *_table(["itemid", "rows"], report["top_itemids"]),
        "",
        "## Top Units",
        "",
        *_table(["valueuom", "rows"], report["top_units"]),
        "",
        "## Largest Absolute Valuenum Ranges By Item ID",
        "",
        *_table(["itemid", "min_valuenum", "max_valuenum", "rows_with_valuenum"], report["valuenum_extremes"]),
        "",
    ]
    return "\n".join(lines)


def _dict_bullets(values: dict[str, Any]) -> list[str]:
    return [f"- {key}: `{value}`" for key, value in values.items()]


def _table(columns: list[str], rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No rows."]
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(str(row.get(column)) for column in columns) + " |")
    return output


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        return value.isoformat(sep=" ")
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _sql_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


if __name__ == "__main__":
    main()
