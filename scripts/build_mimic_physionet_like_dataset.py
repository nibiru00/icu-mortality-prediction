"""Build a MIMIC-IV PhysioNet/CinC 2012-like long-format dataset.

The script creates a cohort-level table, a long-format time-series table for
the first 48 hours after the first ICU stay in each hospital admission, a
static-feature table, variable coverage, and a Russian protocol document.

It intentionally builds a *dataset*, not a modeling split. Any train-only
percentile filters must be applied later inside a modeling protocol.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


LOGGER = logging.getLogger("build_mimic_physionet_like_dataset")


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class NumericMapping:
    variable: str
    source_table: str
    itemid: int
    mapping_level: str
    target_unit: str | None = None
    conversion: str = "identity"
    min_value: float | None = None
    max_value: float | None = None
    max_exclusive: bool = False
    source_preference: int = 2
    note: str = ""


APPROVED_ICU_MAP = {
    "Coronary Care Unit (CCU)": "CCU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU/CSRU-like",
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Surgical Intensive Care Unit (SICU)": "SICU/TSICU",
    "Trauma SICU (TSICU)": "SICU/TSICU",
}


SERVICE_OUTPUT_COLUMNS = [
    "RecordID",
    "subject_id",
    "hadm_id",
    "stay_id",
    "charttime",
    "time_hours",
    "variable",
    "value",
    "source_table",
    "source_itemid",
    "source_label",
    "source_value",
    "source_unit",
    "mapping_level",
    "source_preference",
]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def q(path: Path) -> str:
    """Return a SQL-safe path literal for DuckDB on Windows."""

    return str(path).replace("\\", "/").replace("'", "''")


def build_final_mapping() -> dict[str, Any]:
    """Accepted MIMIC-to-PhysioNet-like variable mapping.

    The mapping reflects the reviewer decisions documented during the local
    dictionary audit. It keeps strict blood/serum/hematology lab sources as the
    main path and only a small number of explicitly accepted charted duplicate
    fallbacks.
    """

    char_numeric = [
        NumericMapping("Height", "chartevents", 226730, "main", "cm", "identity", 100, 250, note="Height in cm"),
        NumericMapping("Height", "chartevents", 226707, "main", "cm", "inch_to_cm", 100, 250, note="Height in inches converted to cm"),
        NumericMapping("Weight", "chartevents", 226512, "main", "kg", "identity", 20, 300, note="Admission weight in kg"),
        NumericMapping("Weight", "chartevents", 226531, "main", "kg", "lb_to_kg", 20, 300, note="Admission weight in lb converted to kg"),
        NumericMapping("Weight", "chartevents", 224639, "main", "kg", "identity", 20, 300, note="Daily weight in kg"),
        NumericMapping("HR", "chartevents", 220045, "main", "bpm", "identity", 0, 300),
        NumericMapping("RespRate", "chartevents", 220210, "main", "insp/min", "identity", 0, 80),
        NumericMapping("SpO2", "chartevents", 220277, "main", "%", "identity", 0, 100),
        NumericMapping("Temp", "chartevents", 223762, "main", "degC", "identity", 25, 45),
        NumericMapping("Temp", "chartevents", 223761, "main", "degC", "fahrenheit_to_celsius", 25, 45),
        NumericMapping("SysABP", "chartevents", 220050, "main", "mmHg", "identity", 30, 300),
        NumericMapping("DiasABP", "chartevents", 220051, "main", "mmHg", "identity", 10, 200),
        NumericMapping("MAP", "chartevents", 220052, "main", "mmHg", "identity", 20, 250),
        NumericMapping("NISysABP", "chartevents", 220179, "main", "mmHg", "identity", 30, 300),
        NumericMapping("NIDiasABP", "chartevents", 220180, "main", "mmHg", "identity", 10, 200),
        NumericMapping("NIMAP", "chartevents", 220181, "main", "mmHg", "identity", 20, 250),
        NumericMapping("FiO2", "chartevents", 223835, "main", "fraction", "fio2_to_fraction", 0.21, 1.0),
        NumericMapping("Albumin", "chartevents", 227456, "fallback_duplicate", "g/dL", "identity", 0, 10, source_preference=2),
        NumericMapping("BUN", "chartevents", 225624, "fallback_duplicate", "mg/dL", "identity", 0, 300, source_preference=2),
        NumericMapping("Bilirubin", "chartevents", 225690, "fallback_duplicate", "mg/dL", "identity", 0, 100, True, source_preference=2),
        NumericMapping("TroponinT", "chartevents", 227429, "fallback_duplicate", "ng/mL", "identity", 0, 100, True, source_preference=2),
    ]

    lab_numeric = [
        NumericMapping("Albumin", "labevents", 50862, "main", "g/dL", "identity", 0, 10, source_preference=1),
        NumericMapping("ALP", "labevents", 50863, "main", "IU/L", "identity", 0, 5000, source_preference=1),
        NumericMapping("ALT", "labevents", 50861, "main", "IU/L", "identity", 0, 10000, source_preference=1),
        NumericMapping("AST", "labevents", 50878, "main", "IU/L", "identity", 0, 10000, source_preference=1),
        NumericMapping("Bilirubin", "labevents", 50885, "main", "mg/dL", "identity", 0, 100, True, source_preference=1),
        NumericMapping("BUN", "labevents", 51006, "main", "mg/dL", "identity", 0, 300, source_preference=1),
        NumericMapping("Cholesterol", "labevents", 50907, "main", "mg/dL", "identity", 0, 1000, source_preference=1),
        NumericMapping("Creatinine", "labevents", 50912, "main", "mg/dL", "identity", 0, 50, source_preference=1),
        NumericMapping("Glucose", "labevents", 50931, "main", "mg/dL", "identity", 10, 1000, source_preference=1),
        NumericMapping("HCO3", "labevents", 50882, "main", "mEq/L", "identity", 0, 80, source_preference=1),
        NumericMapping("HCT", "labevents", 51221, "main", "%", "identity", 5, 75, source_preference=1),
        NumericMapping("K", "labevents", 50971, "main", "mEq/L", "identity", 1.0, 15, source_preference=1),
        NumericMapping("Lactate", "labevents", 50813, "main", "mmol/L", "identity", 0, 50, source_preference=1),
        NumericMapping("Mg", "labevents", 50960, "main", "mmol/L", "mgdl_magnesium_to_mmol_l", 0, 10, source_preference=1),
        NumericMapping("Na", "labevents", 50983, "main", "mEq/L", "identity", 90, 190, source_preference=1),
        NumericMapping("PaCO2", "labevents", 50818, "main", "mmHg", "identity", 0, 250, source_preference=1),
        NumericMapping("PaO2", "labevents", 50821, "main", "mmHg", "identity", 0, 800, source_preference=1),
        NumericMapping("pH", "labevents", 50820, "main", "pH", "identity", 6.5, 8.0, source_preference=1),
        NumericMapping("Platelets", "labevents", 51265, "main", "K/uL", "identity", 0, 2000, source_preference=1),
        NumericMapping("SaO2", "labevents", 50817, "main", "%", "identity", 0, 100, source_preference=1),
        NumericMapping("TroponinT", "labevents", 51003, "main", "ng/mL", "identity", 0, 100, True, source_preference=1),
        NumericMapping("WBC", "labevents", 51301, "main", "K/uL", "identity", 0, 500, source_preference=1),
    ]

    mapping = {
        "cohort": {
            "unit_of_observation": "hadm_id",
            "record_id": "hadm_id",
            "time_zero": "intime of first ICU stay within hadm_id",
            "adult_age_min": 16,
            "min_first_icu_los_hours": 48,
            "approved_icu_units": APPROVED_ICU_MAP,
            "target": "admissions.hospital_expire_flag",
        },
        "char_numeric": [asdict(m) for m in char_numeric],
        "lab_numeric": [asdict(m) for m in lab_numeric],
        "gcs": {
            "variable": "GCS",
            "components": {
                "eye": 220739,
                "verbal": 223900,
                "motor": 223901,
            },
            "rule": "sum Eye+Verbal+Motor at the same charttime if all three components are present",
        },
        "mechvent": {
            "definition": "Any mechanical respiratory support, invasive or non-invasive",
            "procedureevents_itemids": [225792, 225794],
            "chartevents_itemids": [223848, 223849, 229314],
            "excluded_standalone_values": ["Standby", "Ambient"],
        },
        "urine_outputevents_itemids": [
            226559,
            226560,
            226561,
            226563,
            226564,
            226565,
            226567,
            226584,
            226627,
            226631,
        ],
        "excluded_harmonized_variables": {
            "TroponinI": "Unavailable in selected MIMIC common space with usable direct hadm_id coverage; kept only for PhysioNet-only analysis.",
        },
        "explicitly_excluded_itemids": {
            "Albumin": [53085, 52022, 220861, 220862, 220863, 220864],
            "BUN": [52647],
            "Urine": [226566, 227489, 226557, 226558, 226713],
            "RespRate": "ventilator set/total/spontaneous rates",
            "FiO2": [50816],
            "BP": "manual left/right BP, IABP-assisted MAP, BP alarms, APACHE-derived fields",
            "TroponinI": [51002, 52642],
        },
    }
    return mapping


def write_mapping_table(con: duckdb.DuckDBPyConnection, rows: list[dict[str, Any]], table_name: str) -> None:
    df = pd.DataFrame(rows)
    con.register(f"{table_name}_df", df)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {table_name} AS SELECT * FROM {table_name}_df")
    con.unregister(f"{table_name}_df")


def create_or_load_cohort(
    con: duckdb.DuckDBPyConnection,
    mimic_dir: Path,
    audit_cohort_path: Path,
    cohort_out_path: Path,
    cohort_stays_out_path: Path,
    cohort_mode: str,
    max_stitch_gap_hours: float | None,
) -> pd.DataFrame:
    """Create cohort from local MIMIC tables or reuse the prior audited cohort."""

    admissions_path = mimic_dir / "hosp" / "admissions.csv.gz"
    patients_path = mimic_dir / "hosp" / "patients.csv.gz"
    icustays_path = mimic_dir / "icu" / "icustays (1).csv.gz"

    if cohort_mode == "strict" and audit_cohort_path.exists():
        LOGGER.info("Loading audited cohort: %s", audit_cohort_path)
        cohort = pd.read_parquet(audit_cohort_path)
        cohort["cohort_mode"] = "strict"
        cohort["is_stitched_extra"] = False
        cohort["n_icu_stays_hadm"] = pd.NA
        cohort["total_icu_los_hours"] = cohort.get("icu_los_hours", pd.NA)
        cohort["next_icu_gap_hours"] = pd.NA
        cohort_stays = cohort[
            ["RecordID", "subject_id", "hadm_id", "stay_id", "intime", "outtime"]
        ].copy()
        cohort_stays["first_icu_intime"] = cohort_stays["intime"]
        cohort_stays["stay_intime"] = cohort_stays["intime"]
        cohort_stays["stay_outtime"] = cohort_stays["outtime"]
        cohort_stays["source_first_careunit"] = cohort.get("first_careunit", pd.NA)
        cohort_stays["source_last_careunit"] = cohort.get("last_careunit", cohort_stays["source_first_careunit"])
        cohort_stays["source_approved_icutype"] = cohort.get("approved_icutype", pd.NA)
        cohort_stays = cohort_stays[
            [
                "RecordID",
                "subject_id",
                "hadm_id",
                "stay_id",
                "first_icu_intime",
                "stay_intime",
                "stay_outtime",
                "source_first_careunit",
                "source_last_careunit",
                "source_approved_icutype",
            ]
        ].copy()
    else:
        LOGGER.info("Rebuilding cohort from MIMIC admissions/patients/icustays; mode=%s", cohort_mode)
        admissions = pd.read_csv(admissions_path, compression="gzip")
        patients = pd.read_csv(patients_path, compression="gzip")
        icustays = pd.read_csv(icustays_path, compression="gzip")

        admissions["admittime"] = pd.to_datetime(admissions["admittime"])
        admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
        admissions["deathtime"] = pd.to_datetime(admissions["deathtime"])
        icustays["intime"] = pd.to_datetime(icustays["intime"])
        icustays["outtime"] = pd.to_datetime(icustays["outtime"])

        cohort = icustays.merge(
            admissions[
                [
                    "subject_id",
                    "hadm_id",
                    "admittime",
                    "dischtime",
                    "deathtime",
                    "hospital_expire_flag",
                    "race",
                ]
            ],
            on=["subject_id", "hadm_id"],
            how="inner",
        ).merge(
            patients[["subject_id", "gender", "anchor_age", "anchor_year"]],
            on="subject_id",
            how="inner",
        )
        cohort["admission_age"] = cohort["anchor_age"] + (
            cohort["admittime"].dt.year - cohort["anchor_year"]
        )
        cohort["icu_los_hours"] = (
            cohort["outtime"] - cohort["intime"]
        ).dt.total_seconds() / 3600.0
        cohort = cohort.sort_values(["hadm_id", "intime", "stay_id"]).copy()
        cohort["icu_stay_order_in_hadm"] = cohort.groupby("hadm_id").cumcount() + 1
        cohort["n_icu_stays_hadm"] = cohort.groupby("hadm_id")["stay_id"].transform("nunique")
        cohort["total_icu_los_hours"] = cohort.groupby("hadm_id")["icu_los_hours"].transform("sum")
        cohort["approved_icutype"] = cohort["first_careunit"].map(APPROVED_ICU_MAP)

        first_stays = cohort[
            (cohort["icu_stay_order_in_hadm"] == 1)
            & (cohort["admission_age"] >= 16)
            & cohort["approved_icutype"].notna()
        ].copy()
        second_stays = cohort[cohort["icu_stay_order_in_hadm"] == 2][
            ["hadm_id", "intime", "outtime", "stay_id", "first_careunit"]
        ].rename(
            columns={
                "intime": "next_icu_intime",
                "outtime": "next_icu_outtime",
                "stay_id": "next_icu_stay_id",
                "first_careunit": "next_icu_first_careunit",
            }
        )
        first_stays = first_stays.merge(second_stays, on="hadm_id", how="left")
        first_stays["next_icu_gap_hours"] = (
            first_stays["next_icu_intime"] - first_stays["outtime"]
        ).dt.total_seconds() / 3600.0

        strict_mask = first_stays["icu_los_hours"] >= 48
        stitched_extra_mask = (
            (first_stays["icu_los_hours"] < 48)
            & first_stays["next_icu_stay_id"].notna()
            & (first_stays["total_icu_los_hours"] >= 48)
        )
        if max_stitch_gap_hours is not None:
            stitched_extra_mask &= first_stays["next_icu_gap_hours"] <= max_stitch_gap_hours

        if cohort_mode == "strict":
            cohort = first_stays[strict_mask].copy()
            cohort["cohort_mode"] = "strict"
            cohort["is_stitched_extra"] = False
        elif cohort_mode == "stitched_extra":
            cohort = first_stays[stitched_extra_mask].copy()
            cohort["cohort_mode"] = "stitched_extra"
            cohort["is_stitched_extra"] = True
        elif cohort_mode == "stitched_combined":
            strict_part = first_stays[strict_mask].copy()
            strict_part["cohort_mode"] = "stitched_combined"
            strict_part["is_stitched_extra"] = False
            extra_part = first_stays[stitched_extra_mask].copy()
            extra_part["cohort_mode"] = "stitched_combined"
            extra_part["is_stitched_extra"] = True
            cohort = pd.concat([strict_part, extra_part], ignore_index=True)
        else:
            raise ValueError(f"Unknown cohort_mode: {cohort_mode}")

        cohort["RecordID"] = cohort["hadm_id"]

        all_stays = cohort.merge(
            cohort[["hadm_id", "RecordID", "intime"]].rename(columns={"intime": "first_icu_intime"}),
            on=["hadm_id", "RecordID"],
            how="left",
            suffixes=("", "_cohort"),
        )
        selected_hadm = set(cohort["hadm_id"])
        all_stays = (
            icustays[icustays["hadm_id"].isin(selected_hadm)]
            .merge(
                cohort[["RecordID", "subject_id", "hadm_id", "intime"]].rename(
                    columns={"intime": "first_icu_intime"}
                ),
                on=["subject_id", "hadm_id"],
                how="inner",
            )
            .copy()
        )
        all_stays["intime"] = pd.to_datetime(all_stays["intime"])
        all_stays["outtime"] = pd.to_datetime(all_stays["outtime"])
        all_stays["source_approved_icutype"] = all_stays["first_careunit"].map(APPROVED_ICU_MAP)
        if cohort_mode == "strict":
            cohort_stays = all_stays[all_stays["stay_id"].isin(set(cohort["stay_id"]))].copy()
        else:
            cohort_stays = all_stays[
                (all_stays["intime"] < all_stays["first_icu_intime"] + pd.Timedelta(hours=48))
                & (all_stays["outtime"] > all_stays["first_icu_intime"])
            ].copy()
        cohort_stays = cohort_stays.rename(
            columns={
                "first_careunit": "source_first_careunit",
                "last_careunit": "source_last_careunit",
            }
        )
        cohort_stays["stay_intime"] = cohort_stays["intime"]
        cohort_stays["stay_outtime"] = cohort_stays["outtime"]
        cohort_stays = cohort_stays[
            [
                "RecordID",
                "subject_id",
                "hadm_id",
                "stay_id",
                "first_icu_intime",
                "stay_intime",
                "stay_outtime",
                "source_first_careunit",
                "source_last_careunit",
                "source_approved_icutype",
            ]
        ].copy()

    cohort = cohort.copy()
    if "RecordID" not in cohort.columns:
        cohort["RecordID"] = cohort["hadm_id"]
    if "approved_icutype" not in cohort.columns:
        cohort["approved_icutype"] = cohort["first_careunit"].map(APPROVED_ICU_MAP)
    if "In-hospital_death" not in cohort.columns:
        cohort["In-hospital_death"] = cohort["hospital_expire_flag"].astype(int)
    for optional_col in ["race"]:
        if optional_col not in cohort.columns:
            cohort[optional_col] = pd.NA

    keep_cols = [
        "RecordID",
        "subject_id",
        "hadm_id",
        "stay_id",
        "admittime",
        "dischtime",
        "deathtime",
        "hospital_expire_flag",
        "In-hospital_death",
        "gender",
        "race",
        "admission_age",
        "first_careunit",
        "approved_icutype",
        "intime",
        "outtime",
        "icu_los_hours",
        "total_icu_los_hours",
        "n_icu_stays_hadm",
        "next_icu_stay_id",
        "next_icu_first_careunit",
        "next_icu_gap_hours",
        "cohort_mode",
        "is_stitched_extra",
    ]
    keep_cols = [c for c in keep_cols if c in cohort.columns]
    cohort = cohort[keep_cols].copy()
    cohort.to_parquet(cohort_out_path, index=False)
    cohort_stays.to_parquet(cohort_stays_out_path, index=False)

    con.register("cohort_df", cohort)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE cohort AS
        SELECT
            CAST(RecordID AS BIGINT) AS RecordID,
            CAST(subject_id AS BIGINT) AS subject_id,
            CAST(hadm_id AS BIGINT) AS hadm_id,
            CAST(stay_id AS BIGINT) AS stay_id,
            CAST(intime AS TIMESTAMP) AS intime,
            CAST(outtime AS TIMESTAMP) AS outtime,
            CAST(hospital_expire_flag AS INTEGER) AS hospital_expire_flag,
            CAST("In-hospital_death" AS INTEGER) AS "In-hospital_death",
            CAST(gender AS VARCHAR) AS gender,
            CAST(race AS VARCHAR) AS race,
            CAST(admission_age AS DOUBLE) AS admission_age,
            CAST(first_careunit AS VARCHAR) AS first_careunit,
            CAST(approved_icutype AS VARCHAR) AS approved_icutype,
            CAST(icu_los_hours AS DOUBLE) AS icu_los_hours,
            CAST(total_icu_los_hours AS DOUBLE) AS total_icu_los_hours,
            CAST(n_icu_stays_hadm AS DOUBLE) AS n_icu_stays_hadm,
            CAST(next_icu_gap_hours AS DOUBLE) AS next_icu_gap_hours,
            CAST(cohort_mode AS VARCHAR) AS cohort_mode,
            CAST(is_stitched_extra AS BOOLEAN) AS is_stitched_extra
        FROM cohort_df
        """
    )
    con.unregister("cohort_df")

    con.register("cohort_stays_df", cohort_stays)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE cohort_stays AS
        SELECT
            CAST(RecordID AS BIGINT) AS RecordID,
            CAST(subject_id AS BIGINT) AS subject_id,
            CAST(hadm_id AS BIGINT) AS hadm_id,
            CAST(stay_id AS BIGINT) AS stay_id,
            CAST(first_icu_intime AS TIMESTAMP) AS intime,
            CAST(stay_intime AS TIMESTAMP) AS stay_intime,
            CAST(stay_outtime AS TIMESTAMP) AS stay_outtime,
            CAST(source_first_careunit AS VARCHAR) AS source_first_careunit,
            CAST(source_last_careunit AS VARCHAR) AS source_last_careunit,
            CAST(source_approved_icutype AS VARCHAR) AS source_approved_icutype
        FROM cohort_stays_df
        """
    )
    con.unregister("cohort_stays_df")
    LOGGER.info("Cohort saved: %s rows -> %s", len(cohort), cohort_out_path)
    LOGGER.info("Cohort stay map saved: %s rows -> %s", len(cohort_stays), cohort_stays_out_path)
    return cohort


def conversion_sql(raw_expr: str, conversion: str) -> str:
    if conversion == "identity":
        return raw_expr
    if conversion == "inch_to_cm":
        return f"({raw_expr}) * 2.54"
    if conversion == "lb_to_kg":
        return f"({raw_expr}) * 0.45359237"
    if conversion == "fahrenheit_to_celsius":
        return f"(({raw_expr}) - 32.0) * 5.0 / 9.0"
    if conversion == "fio2_to_fraction":
        return (
            f"CASE WHEN {raw_expr} BETWEEN 21 AND 100 THEN {raw_expr} / 100.0 "
            f"WHEN {raw_expr} BETWEEN 0.21 AND 1.0 THEN {raw_expr} ELSE NULL END"
        )
    if conversion == "mgdl_magnesium_to_mmol_l":
        return f"({raw_expr}) * 0.4114"
    raise ValueError(f"Unknown conversion: {conversion}")


def filter_condition(value_expr: str, min_value: float | None, max_value: float | None, max_exclusive: bool) -> str:
    parts = [f"{value_expr} IS NOT NULL"]
    if min_value is not None:
        parts.append(f"{value_expr} >= {min_value}")
    if max_value is not None:
        op = "<" if max_exclusive else "<="
        parts.append(f"{value_expr} {op} {max_value}")
    return " AND ".join(parts)


def create_long_events(
    con: duckdb.DuckDBPyConnection,
    mimic_dir: Path,
    chartevents_parquet: Path,
    mapping: dict[str, Any],
    long_out_path: Path,
    audit_dir: Path,
) -> None:
    """Create and save the long-format event table."""

    char_mapping = mapping["char_numeric"]
    lab_mapping = mapping["lab_numeric"]
    write_mapping_table(con, char_mapping, "char_mapping")
    write_mapping_table(con, lab_mapping, "lab_mapping")

    char_itemids = sorted({int(r["itemid"]) for r in char_mapping})
    lab_itemids = sorted({int(r["itemid"]) for r in lab_mapping})
    urine_itemids = sorted(mapping["urine_outputevents_itemids"])
    mechvent_char_itemids = sorted(mapping["mechvent"]["chartevents_itemids"])
    mechvent_proc_itemids = sorted(mapping["mechvent"]["procedureevents_itemids"])
    gcs_itemids = sorted(mapping["gcs"]["components"].values())

    d_items = mimic_dir / "icu" / "d_items.csv.gz"
    d_labitems = mimic_dir / "hosp" / "d_labitems.csv.gz"
    labevents = mimic_dir / "hosp" / "labevents.csv.gz"
    outputevents = mimic_dir / "icu" / "outputevents.csv.gz"
    procedureevents = mimic_dir / "icu" / "procedureevents.csv.gz"

    con.execute(f"CREATE OR REPLACE TEMP VIEW d_items AS SELECT * FROM read_csv_auto('{q(d_items)}')")
    con.execute(f"CREATE OR REPLACE TEMP VIEW d_labitems AS SELECT * FROM read_csv_auto('{q(d_labitems)}')")

    char_value_case = "CASE " + " ".join(
        [
            f"WHEN ce.itemid = {row['itemid']} THEN {conversion_sql('CAST(ce.valuenum AS DOUBLE)', row['conversion'])}"
            for row in char_mapping
        ]
    ) + " ELSE NULL END"
    char_filter_case = "CASE " + " ".join(
        [
            (
                f"WHEN ce.itemid = {row['itemid']} THEN "
                f"CASE WHEN {filter_condition(conversion_sql('CAST(ce.valuenum AS DOUBLE)', row['conversion']), row['min_value'], row['max_value'], row['max_exclusive'])} "
                f"THEN TRUE ELSE FALSE END"
            )
            for row in char_mapping
        ]
    ) + " ELSE FALSE END"

    lab_value_case = "CASE " + " ".join(
        [
            f"WHEN le.itemid = {row['itemid']} THEN {conversion_sql('CAST(le.valuenum AS DOUBLE)', row['conversion'])}"
            for row in lab_mapping
        ]
    ) + " ELSE NULL END"
    lab_filter_case = "CASE " + " ".join(
        [
            (
                f"WHEN le.itemid = {row['itemid']} THEN "
                f"CASE WHEN {filter_condition(conversion_sql('CAST(le.valuenum AS DOUBLE)', row['conversion']), row['min_value'], row['max_value'], row['max_exclusive'])} "
                f"THEN TRUE ELSE FALSE END"
            )
            for row in lab_mapping
        ]
    ) + " ELSE FALSE END"

    LOGGER.info("Creating long event table")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE long_events_raw AS
        WITH char_numeric_events AS (
            SELECT
                c.RecordID,
                c.subject_id,
                c.hadm_id,
                c.stay_id,
                CAST(ce.charttime AS TIMESTAMP) AS charttime,
                date_diff('second', c.intime, CAST(ce.charttime AS TIMESTAMP)) / 3600.0 AS time_hours,
                cm.variable,
                CAST({char_value_case} AS DOUBLE) AS value,
                'chartevents' AS source_table,
                CAST(ce.itemid AS BIGINT) AS source_itemid,
                CAST(di.label AS VARCHAR) AS source_label,
                CAST(ce.value AS VARCHAR) AS source_value,
                CAST(COALESCE(ce.valueuom, di.unitname) AS VARCHAR) AS source_unit,
                cm.mapping_level,
                CAST(cm.source_preference AS INTEGER) AS source_preference
            FROM read_parquet('{q(chartevents_parquet)}') ce
            JOIN cohort_stays c USING (stay_id)
            JOIN char_mapping cm ON ce.itemid = cm.itemid
            LEFT JOIN d_items di ON ce.itemid = di.itemid
            WHERE ce.itemid IN ({",".join(map(str, char_itemids))})
              AND ce.valuenum IS NOT NULL
              AND (
                  (cm.variable IN ('Height', 'Weight') AND CAST(ce.charttime AS TIMESTAMP) >= c.intime - INTERVAL 6 HOURS AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS)
                  OR
                  (cm.variable NOT IN ('Height', 'Weight') AND CAST(ce.charttime AS TIMESTAMP) >= c.intime AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS)
              )
              AND {char_filter_case}
        ),
        lab_numeric_events AS (
            SELECT
                c.RecordID,
                c.subject_id,
                c.hadm_id,
                c.stay_id,
                CAST(le.charttime AS TIMESTAMP) AS charttime,
                date_diff('second', c.intime, CAST(le.charttime AS TIMESTAMP)) / 3600.0 AS time_hours,
                lm.variable,
                CAST({lab_value_case} AS DOUBLE) AS value,
                'labevents' AS source_table,
                CAST(le.itemid AS BIGINT) AS source_itemid,
                CAST(dli.label AS VARCHAR) AS source_label,
                CAST(le.value AS VARCHAR) AS source_value,
                CAST(le.valueuom AS VARCHAR) AS source_unit,
                lm.mapping_level,
                CAST(lm.source_preference AS INTEGER) AS source_preference
            FROM read_csv_auto('{q(labevents)}') le
            JOIN cohort c USING (hadm_id)
            JOIN lab_mapping lm ON le.itemid = lm.itemid
            LEFT JOIN d_labitems dli ON le.itemid = dli.itemid
            WHERE le.itemid IN ({",".join(map(str, lab_itemids))})
              AND le.valuenum IS NOT NULL
              AND CAST(le.charttime AS TIMESTAMP) >= c.intime
              AND CAST(le.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
              AND {lab_filter_case}
        ),
        gcs_events AS (
            WITH gcs_components AS (
                SELECT
                    c.RecordID,
                    c.subject_id,
                    c.hadm_id,
                    c.stay_id,
                    CAST(ce.charttime AS TIMESTAMP) AS charttime,
                    ce.itemid,
                    CAST(ce.valuenum AS DOUBLE) AS component_value
                FROM read_parquet('{q(chartevents_parquet)}') ce
                JOIN cohort_stays c USING (stay_id)
                WHERE ce.itemid IN ({",".join(map(str, gcs_itemids))})
                  AND ce.valuenum IS NOT NULL
                  AND CAST(ce.charttime AS TIMESTAMP) >= c.intime
                  AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
            )
            SELECT
                gc.RecordID,
                gc.subject_id,
                gc.hadm_id,
                gc.stay_id,
                gc.charttime,
                date_diff('second', ANY_VALUE(c.intime), gc.charttime) / 3600.0 AS time_hours,
                'GCS' AS variable,
                CAST(SUM(gc.component_value) AS DOUBLE) AS value,
                'chartevents' AS source_table,
                CAST(NULL AS BIGINT) AS source_itemid,
                'GCS total reconstructed from Eye+Verbal+Motor' AS source_label,
                CAST(NULL AS VARCHAR) AS source_value,
                CAST(NULL AS VARCHAR) AS source_unit,
                'reconstructed' AS mapping_level,
                CAST(1 AS INTEGER) AS source_preference
            FROM gcs_components gc
            JOIN cohort c USING (RecordID)
            GROUP BY gc.RecordID, gc.subject_id, gc.hadm_id, gc.stay_id, gc.charttime
            HAVING COUNT(DISTINCT gc.itemid) = 3 AND SUM(gc.component_value) BETWEEN 3 AND 15
        ),
        urine_events AS (
            SELECT
                c.RecordID,
                c.subject_id,
                c.hadm_id,
                c.stay_id,
                CAST(oe.charttime AS TIMESTAMP) AS charttime,
                date_diff('second', c.intime, CAST(oe.charttime AS TIMESTAMP)) / 3600.0 AS time_hours,
                'Urine' AS variable,
                CAST(oe.value AS DOUBLE) AS value,
                'outputevents' AS source_table,
                CAST(oe.itemid AS BIGINT) AS source_itemid,
                CAST(di.label AS VARCHAR) AS source_label,
                CAST(oe.value AS VARCHAR) AS source_value,
                CAST(oe.valueuom AS VARCHAR) AS source_unit,
                'main' AS mapping_level,
                CAST(1 AS INTEGER) AS source_preference
            FROM read_csv_auto('{q(outputevents)}') oe
            JOIN cohort_stays c USING (stay_id)
            LEFT JOIN d_items di ON oe.itemid = di.itemid
            WHERE oe.itemid IN ({",".join(map(str, urine_itemids))})
              AND oe.value IS NOT NULL
              AND CAST(oe.charttime AS TIMESTAMP) >= c.intime
              AND CAST(oe.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
              AND CAST(oe.value AS DOUBLE) >= 0
        ),
        mechvent_char_events AS (
            SELECT
                c.RecordID,
                c.subject_id,
                c.hadm_id,
                c.stay_id,
                CAST(ce.charttime AS TIMESTAMP) AS charttime,
                date_diff('second', c.intime, CAST(ce.charttime AS TIMESTAMP)) / 3600.0 AS time_hours,
                'MechVent' AS variable,
                CAST(1 AS DOUBLE) AS value,
                'chartevents' AS source_table,
                CAST(ce.itemid AS BIGINT) AS source_itemid,
                CAST(di.label AS VARCHAR) AS source_label,
                CAST(ce.value AS VARCHAR) AS source_value,
                CAST(ce.valueuom AS VARCHAR) AS source_unit,
                'main' AS mapping_level,
                CAST(1 AS INTEGER) AS source_preference
            FROM read_parquet('{q(chartevents_parquet)}') ce
            JOIN cohort_stays c USING (stay_id)
            LEFT JOIN d_items di ON ce.itemid = di.itemid
            WHERE ce.itemid IN ({",".join(map(str, mechvent_char_itemids))})
              AND CAST(ce.charttime AS TIMESTAMP) >= c.intime
              AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
              AND ce.value IS NOT NULL
              AND lower(trim(CAST(ce.value AS VARCHAR))) NOT IN ('standby', 'ambient')
        ),
        mechvent_procedure_events AS (
            SELECT
                c.RecordID,
                c.subject_id,
                c.hadm_id,
                c.stay_id,
                CASE
                    WHEN CAST(pe.starttime AS TIMESTAMP) < c.intime THEN c.intime
                    ELSE CAST(pe.starttime AS TIMESTAMP)
                END AS charttime,
                date_diff('second', c.intime, CASE WHEN CAST(pe.starttime AS TIMESTAMP) < c.intime THEN c.intime ELSE CAST(pe.starttime AS TIMESTAMP) END) / 3600.0 AS time_hours,
                'MechVent' AS variable,
                CAST(1 AS DOUBLE) AS value,
                'procedureevents' AS source_table,
                CAST(pe.itemid AS BIGINT) AS source_itemid,
                CAST(di.label AS VARCHAR) AS source_label,
                CAST(pe.value AS VARCHAR) AS source_value,
                CAST(pe.valueuom AS VARCHAR) AS source_unit,
                'main' AS mapping_level,
                CAST(1 AS INTEGER) AS source_preference
            FROM read_csv_auto('{q(procedureevents)}') pe
            JOIN cohort_stays c USING (stay_id)
            LEFT JOIN d_items di ON pe.itemid = di.itemid
            WHERE pe.itemid IN ({",".join(map(str, mechvent_proc_itemids))})
              AND CAST(pe.starttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
              AND CAST(pe.endtime AS TIMESTAMP) > c.intime
              AND (pe.statusdescription IS NULL OR lower(CAST(pe.statusdescription AS VARCHAR)) NOT LIKE '%cancel%')
        )
        SELECT * FROM char_numeric_events
        UNION ALL SELECT * FROM lab_numeric_events
        UNION ALL SELECT * FROM gcs_events
        UNION ALL SELECT * FROM urine_events
        UNION ALL SELECT * FROM mechvent_char_events
        UNION ALL SELECT * FROM mechvent_procedure_events
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE long_events AS
        SELECT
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
            mapping_level,
            source_preference
        FROM (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY RecordID, variable, charttime, value
                    ORDER BY source_preference, source_table, source_itemid
                ) AS rn
            FROM long_events_raw
        )
        WHERE rn = 1
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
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
            FROM long_events
        ) TO '{q(long_out_path)}' (FORMAT PARQUET)
        """
    )
    n_rows = con.execute("SELECT COUNT(*) FROM long_events").fetchone()[0]
    LOGGER.info("Long-format table saved: %s rows -> %s", n_rows, long_out_path)

    LOGGER.info("Creating before/after filter audit")
    filter_audit = con.execute(
        f"""
        WITH char_filter_audit AS (
            SELECT
                cm.variable,
                'chartevents' AS source_table,
                CAST(ce.itemid AS BIGINT) AS source_itemid,
                COUNT(*) AS n_raw_window_nonnull,
                SUM(CASE WHEN {char_filter_case} THEN 1 ELSE 0 END) AS n_after_sanity_filter,
                COUNT(*) - SUM(CASE WHEN {char_filter_case} THEN 1 ELSE 0 END) AS n_dropped_by_sanity_filter
            FROM read_parquet('{q(chartevents_parquet)}') ce
            JOIN cohort_stays c USING (stay_id)
            JOIN char_mapping cm ON ce.itemid = cm.itemid
            WHERE ce.itemid IN ({",".join(map(str, char_itemids))})
              AND ce.valuenum IS NOT NULL
              AND (
                  (cm.variable IN ('Height', 'Weight') AND CAST(ce.charttime AS TIMESTAMP) >= c.intime - INTERVAL 6 HOURS AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS)
                  OR
                  (cm.variable NOT IN ('Height', 'Weight') AND CAST(ce.charttime AS TIMESTAMP) >= c.intime AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS)
              )
            GROUP BY cm.variable, ce.itemid
        ),
        lab_filter_audit AS (
            SELECT
                lm.variable,
                'labevents' AS source_table,
                CAST(le.itemid AS BIGINT) AS source_itemid,
                COUNT(*) AS n_raw_window_nonnull,
                SUM(CASE WHEN {lab_filter_case} THEN 1 ELSE 0 END) AS n_after_sanity_filter,
                COUNT(*) - SUM(CASE WHEN {lab_filter_case} THEN 1 ELSE 0 END) AS n_dropped_by_sanity_filter
            FROM read_csv_auto('{q(labevents)}') le
            JOIN cohort c USING (hadm_id)
            JOIN lab_mapping lm ON le.itemid = lm.itemid
            WHERE le.itemid IN ({",".join(map(str, lab_itemids))})
              AND le.valuenum IS NOT NULL
              AND CAST(le.charttime AS TIMESTAMP) >= c.intime
              AND CAST(le.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
            GROUP BY lm.variable, le.itemid
        ),
        urine_filter_audit AS (
            SELECT
                'Urine' AS variable,
                'outputevents' AS source_table,
                CAST(oe.itemid AS BIGINT) AS source_itemid,
                COUNT(*) AS n_raw_window_nonnull,
                SUM(CASE WHEN CAST(oe.value AS DOUBLE) >= 0 THEN 1 ELSE 0 END) AS n_after_sanity_filter,
                COUNT(*) - SUM(CASE WHEN CAST(oe.value AS DOUBLE) >= 0 THEN 1 ELSE 0 END) AS n_dropped_by_sanity_filter
            FROM read_csv_auto('{q(outputevents)}') oe
            JOIN cohort_stays c USING (stay_id)
            WHERE oe.itemid IN ({",".join(map(str, urine_itemids))})
              AND oe.value IS NOT NULL
              AND CAST(oe.charttime AS TIMESTAMP) >= c.intime
              AND CAST(oe.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
            GROUP BY oe.itemid
        ),
        mechvent_char_filter_audit AS (
            SELECT
                'MechVent' AS variable,
                'chartevents' AS source_table,
                CAST(ce.itemid AS BIGINT) AS source_itemid,
                COUNT(*) AS n_raw_window_nonnull,
                SUM(CASE WHEN ce.value IS NOT NULL AND lower(trim(CAST(ce.value AS VARCHAR))) NOT IN ('standby', 'ambient') THEN 1 ELSE 0 END) AS n_after_sanity_filter,
                COUNT(*) - SUM(CASE WHEN ce.value IS NOT NULL AND lower(trim(CAST(ce.value AS VARCHAR))) NOT IN ('standby', 'ambient') THEN 1 ELSE 0 END) AS n_dropped_by_sanity_filter
            FROM read_parquet('{q(chartevents_parquet)}') ce
            JOIN cohort_stays c USING (stay_id)
            WHERE ce.itemid IN ({",".join(map(str, mechvent_char_itemids))})
              AND CAST(ce.charttime AS TIMESTAMP) >= c.intime
              AND CAST(ce.charttime AS TIMESTAMP) < c.intime + INTERVAL 48 HOURS
            GROUP BY ce.itemid
        )
        SELECT * FROM char_filter_audit
        UNION ALL SELECT * FROM lab_filter_audit
        UNION ALL SELECT * FROM urine_filter_audit
        UNION ALL SELECT * FROM mechvent_char_filter_audit
        ORDER BY variable, source_table, source_itemid
        """
    ).df()
    filter_audit.to_csv(audit_dir / "mimic_filter_audit_before_after.csv", index=False)


def create_static_features(
    con: duckdb.DuckDBPyConnection,
    static_out_path: Path,
) -> None:
    LOGGER.info("Creating static features")
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE static_features AS
        WITH height_summary AS (
            SELECT
                RecordID,
                median(value) AS Height
            FROM long_events
            WHERE variable = 'Height'
            GROUP BY RecordID
        ),
        admission_weight AS (
            SELECT RecordID, value AS Weight_admission
            FROM (
                SELECT
                    RecordID,
                    value,
                    ROW_NUMBER() OVER (PARTITION BY RecordID ORDER BY charttime, source_preference, source_itemid) AS rn
                FROM long_events
                WHERE variable = 'Weight' AND source_itemid IN (226512, 226531)
            )
            WHERE rn = 1
        )
        SELECT
            c.RecordID,
            c.subject_id,
            c.hadm_id,
            c.stay_id,
            c.admission_age AS Age,
            c.gender AS Gender,
            c.approved_icutype AS ICUType,
            hs.Height,
            aw.Weight_admission,
            c."In-hospital_death",
            c.hospital_expire_flag,
            c.first_careunit,
            c.intime,
            c.outtime,
            c.icu_los_hours
        FROM cohort c
        LEFT JOIN height_summary hs USING (RecordID)
        LEFT JOIN admission_weight aw USING (RecordID)
        """
    )
    con.execute(f"COPY static_features TO '{q(static_out_path)}' (FORMAT PARQUET)")
    LOGGER.info("Static features saved -> %s", static_out_path)


def create_coverage_and_audits(
    con: duckdb.DuckDBPyConnection,
    mapping: dict[str, Any],
    coverage_out_path: Path,
    audit_dir: Path,
) -> pd.DataFrame:
    LOGGER.info("Creating coverage and audit tables")
    coverage = con.execute(
        """
        WITH cohort_size AS (
            SELECT COUNT(*) AS n_cohort FROM cohort
        ),
        var_cov AS (
            SELECT
                variable,
                COUNT(*) AS n_events,
                COUNT(DISTINCT RecordID) AS n_patients,
                COUNT(DISTINCT RecordID) * 1.0 / (SELECT n_cohort FROM cohort_size) AS patient_coverage,
                min(value) AS min_value,
                approx_quantile(value, 0.01) AS p01,
                approx_quantile(value, 0.50) AS median_value,
                approx_quantile(value, 0.99) AS p99,
                max(value) AS max_value
            FROM long_events
            GROUP BY variable
        )
        SELECT * FROM var_cov ORDER BY variable
        """
    ).df()
    coverage.to_csv(coverage_out_path, index=False)

    item_counts = con.execute(
        """
        SELECT
            variable,
            source_table,
            source_itemid,
            source_label,
            mapping_level,
            COUNT(*) AS n_events,
            COUNT(DISTINCT RecordID) AS n_patients,
            min(value) AS min_value,
            approx_quantile(value, 0.50) AS median_value,
            max(value) AS max_value
        FROM long_events
        GROUP BY variable, source_table, source_itemid, source_label, mapping_level
        ORDER BY variable, source_table, source_itemid
        """
    ).df()
    item_counts.to_csv(audit_dir / "mimic_itemid_event_counts.csv", index=False)

    cohort_counts = con.execute(
        """
        SELECT
            approved_icutype,
            COUNT(*) AS n_hadm,
            COUNT(DISTINCT subject_id) AS n_subjects,
            SUM("In-hospital_death") AS n_deaths,
            AVG("In-hospital_death") AS mortality_rate
        FROM cohort
        GROUP BY approved_icutype
        ORDER BY approved_icutype
        """
    ).df()
    cohort_counts.to_csv(audit_dir / "mimic_cohort_counts_by_icutype.csv", index=False)

    duplicate_overlap = con.execute(
        """
        WITH lab_chart_pairs AS (
            SELECT
                RecordID,
                variable,
                charttime,
                value,
                COUNT(DISTINCT source_table) AS n_source_tables,
                string_agg(DISTINCT source_table, ',') AS source_tables
            FROM long_events_raw
            WHERE variable IN ('Albumin', 'BUN', 'Bilirubin', 'TroponinT')
            GROUP BY RecordID, variable, charttime, value
        )
        SELECT
            variable,
            COUNT(*) AS n_same_time_value_rows,
            SUM(CASE WHEN n_source_tables > 1 THEN 1 ELSE 0 END) AS n_lab_chart_exact_overlaps
        FROM lab_chart_pairs
        GROUP BY variable
        ORDER BY variable
        """
    ).df()
    duplicate_overlap.to_csv(audit_dir / "mimic_duplicate_source_overlap.csv", index=False)

    dropped_rows: list[dict[str, Any]] = []
    for variable, value in mapping["explicitly_excluded_itemids"].items():
        if isinstance(value, list):
            for itemid in value:
                dropped_rows.append(
                    {
                        "variable": variable,
                        "itemid": itemid,
                        "reason": "excluded by accepted mapping protocol",
                    }
                )
        else:
            dropped_rows.append(
                {
                    "variable": variable,
                    "itemid": None,
                    "reason": str(value),
                }
            )
    for variable, reason in mapping["excluded_harmonized_variables"].items():
        dropped_rows.append(
            {
                "variable": variable,
                "itemid": None,
                "reason": reason,
            }
        )
    pd.DataFrame(dropped_rows).to_csv(audit_dir / "mimic_dropped_itemids.csv", index=False)

    outlier_warnings = con.execute(
        """
        SELECT
            variable,
            source_table,
            source_itemid,
            source_label,
            COUNT(*) AS n_events,
            SUM(CASE WHEN variable = 'Urine' AND value > 5000 THEN 1 ELSE 0 END) AS n_urine_events_gt_5000_ml,
            SUM(CASE WHEN variable = 'HR' AND value = 0 THEN 1 ELSE 0 END) AS n_hr_zero,
            SUM(CASE WHEN variable = 'RespRate' AND value = 0 THEN 1 ELSE 0 END) AS n_resprate_zero,
            SUM(CASE WHEN variable = 'SpO2' AND value = 0 THEN 1 ELSE 0 END) AS n_spo2_zero,
            min(value) AS min_value,
            approx_quantile(value, 0.50) AS median_value,
            max(value) AS max_value
        FROM long_events
        GROUP BY variable, source_table, source_itemid, source_label
        HAVING n_urine_events_gt_5000_ml > 0
            OR n_hr_zero > 0
            OR n_resprate_zero > 0
            OR n_spo2_zero > 0
        ORDER BY variable, source_table, source_itemid
        """
    ).df()
    outlier_warnings.to_csv(audit_dir / "mimic_outlier_warnings_post_filter.csv", index=False)

    LOGGER.info("Coverage saved -> %s", coverage_out_path)
    return coverage


def save_protocol_doc(
    doc_path: Path,
    cohort_summary: dict[str, Any],
    coverage: pd.DataFrame,
) -> None:
    top_coverage = coverage.sort_values("patient_coverage", ascending=False).copy()
    top_rows = []
    for _, row in top_coverage.iterrows():
        top_rows.append(
            f"| {row['variable']} | {int(row['n_events'])} | {int(row['n_patients'])} | {row['patient_coverage']:.3f} |"
        )

    doc = f"""# Протокол построения MIMIC-IV PhysioNet/CinC 2012-like dataset

## Цель

Создать long-format датасет MIMIC-IV, приближенный к постановке PhysioNet/CinC Challenge 2012: прогноз внутрибольничной летальности по данным первых 48 часов после поступления в ICU.

## Единица наблюдения

Одна запись соответствует одной госпитализации `hadm_id`. Для каждой госпитализации берется первый ICU stay. `RecordID = hadm_id`, нулевое время `time zero = intime` первого ICU stay.

## Когорта

- Взрослые пациенты: `age >= 16`.
- Только первый ICU stay внутри `hadm_id`.
- Основная когорта: длительность первого ICU stay `>= 48` часов.
- Целевой признак: `admissions.hospital_expire_flag`.
- Используются только утвержденные отделения: CCU, CVICU/CSRU-like, MICU, SICU/TSICU.
- Neuro ICU, PACU, mixed/intermediate/stepdown units исключены из основной когорты.

Режим построения этого файла: `{cohort_summary['cohort_mode']}`.

Если режим `stitched_extra`, датасет содержит только дополнительные госпитализации: первый approved ICU stay короче 48 часов, есть следующий ICU stay в той же госпитализации, а суммарный ICU LOS внутри `hadm_id` не меньше 48 часов. Для таких случаев события берутся из всех ICU `stay_id`, пересекающих первые 48 часов от первого `intime`.

Если режим `stitched_combined`, датасет содержит strict cohort плюс эти дополнительные stitched cases.

Итоговые размеры:

- `hadm_id`: {cohort_summary['n_hadm']}
- `subject_id`: {cohort_summary['n_subjects']}
- deaths: {cohort_summary['n_deaths']}
- mortality rate: {cohort_summary['mortality_rate']:.4f}

## Временное окно

Для динамических переменных используются события:

`charttime/starttime >= intime` и `charttime/starttime < intime + 48h`.

Для `Height` и admission `Weight` разрешено окно `intime - 6h` до `intime + 48h`, потому что это статические/почти статические дескрипторы пациента, которые часто фиксируются около момента поступления.

## Основные правила маппинга

- Не используются будущие данные после первых 48 часов.
- Не используются target-derived, APACHE-derived, SOFA/SAPS-like и score-derived признаки.
- Для лабораторных признаков не смешиваются кровь/сыворотка с мочой, CSF, pleural/body fluid/stool.
- Инвазивное и неинвазивное артериальное давление хранятся отдельно.
- `RespRate` означает дыхательную частоту пациента, а не ventilator set rate.
- `MechVent` означает любую механическую дыхательную поддержку, включая invasive и non-invasive ventilation.
- `Standby` и `Ambient` не считаются самостоятельным доказательством активной вентиляции.
- `Urine` берется только из outputevents urine output itemids.
- `TroponinI` не создается в harmonized MIMIC common space из-за отсутствия пригодного покрытия в выбранной когорте.

## Выходные файлы

- `artifacts/mimic/processed/mimic_physionet_like_cohort.parquet`
- `artifacts/mimic/processed/mimic_timeseries_long.parquet`
- `artifacts/mimic/processed/mimic_static_features.parquet`
- `artifacts/mimic/processed/mimic_variable_coverage.csv`
- `artifacts/mimic/processed/mimic_mapping_used.json`
- `artifacts/mimic/processed/audit/mimic_itemid_event_counts.csv`
- `artifacts/mimic/processed/audit/mimic_dropped_itemids.csv`
- `artifacts/mimic/processed/audit/mimic_duplicate_source_overlap.csv`
- `artifacts/mimic/processed/audit/mimic_filter_audit_before_after.csv`
- `artifacts/mimic/processed/audit/mimic_outlier_warnings_post_filter.csv`

## Покрытие переменных

| variable | n_events | n_patients | patient_coverage |
|---|---:|---:|---:|
{chr(10).join(top_rows)}

## Ограничения

Этот датасет является harmonized PhysioNet-like представлением, а не точной копией исходного PhysioNet 2012. Некоторые переменные в MIMIC-IV имеют другую практику измерения, другие itemid и другие источники. Поэтому маппинг сохраняет `source_table`, `source_itemid`, `source_label`, `source_value` и `source_unit` для последующего аудита.

Percentile-based фильтры по значениям не применяются на уровне dataset construction, если они требуют знания train/development split. Их нужно fit-ить позже только на обучающей части конкретного эксперимента.

Отдельно сохранён файл `mimic_outlier_warnings_post_filter.csv`: он не означает автоматическое удаление строк, а подсвечивает значения, которые нужно проверить перед построением агрегированных признаков или sequence-моделей.
"""
    doc_path.write_text(doc, encoding="utf-8")
    LOGGER.info("Protocol document saved -> %s", doc_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic-dir", type=Path, default=PROJECT_ROOT / "MIMIC")
    parser.add_argument(
        "--chartevents-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "mimic" / "processed" / "chartevents.parquet",
    )
    parser.add_argument(
        "--audit-cohort-path",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "mimic"
        / "mapping_audit"
        / "mimic_physionet_like_mapping_cohort.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mimic" / "processed",
    )
    parser.add_argument("--docs-dir", type=Path, default=PROJECT_ROOT / "docs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--cohort-mode",
        choices=["strict", "stitched_extra", "stitched_combined"],
        default="strict",
        help=(
            "strict: first approved ICU stay must be >=48h; "
            "stitched_extra: only extra cases with first approved ICU stay <48h, later ICU stay, total ICU LOS >=48h; "
            "stitched_combined: strict plus stitched_extra"
        ),
    )
    parser.add_argument(
        "--max-stitch-gap-hours",
        type=float,
        default=None,
        help="Optional maximum gap between first ICU outtime and next ICU intime for stitched_extra selection.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = args.output_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    mapping = build_final_mapping()
    mapping_out = args.output_dir / "mimic_mapping_used.json"
    mapping_out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    config_mapping_out = PROJECT_ROOT / "configs" / "mimic_physionet_like_mapping_final.json"
    config_mapping_out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    con.execute("PRAGMA preserve_insertion_order=false")

    cohort_path = args.output_dir / "mimic_physionet_like_cohort.parquet"
    long_path = args.output_dir / "mimic_timeseries_long.parquet"
    static_path = args.output_dir / "mimic_static_features.parquet"
    coverage_path = args.output_dir / "mimic_variable_coverage.csv"
    doc_name = (
        "mimic_physionet_like_dataset_protocol.md"
        if args.cohort_mode == "strict"
        else f"mimic_physionet_like_dataset_protocol_{args.cohort_mode}.md"
    )
    doc_path = args.docs_dir / doc_name

    cohort_stays_path = args.output_dir / "mimic_cohort_stays.parquet"
    cohort = create_or_load_cohort(
        con,
        args.mimic_dir,
        args.audit_cohort_path,
        cohort_path,
        cohort_stays_path,
        args.cohort_mode,
        args.max_stitch_gap_hours,
    )
    create_long_events(con, args.mimic_dir, args.chartevents_parquet, mapping, long_path, audit_dir)
    create_static_features(con, static_path)
    coverage = create_coverage_and_audits(con, mapping, coverage_path, audit_dir)

    cohort_summary = {
        "n_hadm": int(cohort["hadm_id"].nunique()),
        "n_subjects": int(cohort["subject_id"].nunique()),
        "n_deaths": int(cohort["In-hospital_death"].sum()),
        "mortality_rate": float(cohort["In-hospital_death"].mean()),
        "cohort_mode": args.cohort_mode,
    }
    save_protocol_doc(doc_path, cohort_summary, coverage)

    LOGGER.info("Done")
    LOGGER.info("Cohort: %s", cohort_path)
    LOGGER.info("Cohort stays: %s", cohort_stays_path)
    LOGGER.info("Long table: %s", long_path)
    LOGGER.info("Static features: %s", static_path)
    LOGGER.info("Coverage: %s", coverage_path)
    LOGGER.info("Mapping: %s", mapping_out)
    LOGGER.info("Config mapping: %s", config_mapping_out)
    LOGGER.info("Protocol: %s", doc_path)


if __name__ == "__main__":
    main()
