from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIMIC_ROOT = PROJECT_ROOT / "MIMIC"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "mimic" / "mapping_audit"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "mimic_variable_mapping_audit.md"
DEFAULT_CONFIG_OUTPUT_PATH = PROJECT_ROOT / "configs" / "mimic_variable_mapping.json"
DEFAULT_CHARTEVENTS_PARQUET = PROJECT_ROOT / "data" / "mimic" / "processed" / "chartevents.parquet"


APPROVED_CAREUNIT_TO_ICUTYPE = {
    "Coronary Care Unit (CCU)": "CCU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU/CSRU-like",
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Surgical Intensive Care Unit (SICU)": "SICU/TSICU",
    "Trauma SICU (TSICU)": "SICU/TSICU",
}


@dataclass(frozen=True)
class ItemMapping:
    itemid: int
    source_table: str
    mapping_level: str
    decision: str
    reason: str
    target_unit: str
    conversion: str = "none"
    value_type: str = "numeric"


@dataclass(frozen=True)
class VariableSpec:
    variable: str
    physionet_definition: str
    synonyms: tuple[str, ...]
    items: tuple[ItemMapping, ...]
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit MIMIC itemid mapping to PhysioNet-like variables.")
    parser.add_argument("--mimic-root", type=Path, default=DEFAULT_MIMIC_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--config-output-path", type=Path, default=DEFAULT_CONFIG_OUTPUT_PATH)
    parser.add_argument("--chartevents-parquet", type=Path, default=DEFAULT_CHARTEVENTS_PARQUET)
    parser.add_argument("--adult-age-threshold", type=float, default=16.0)
    parser.add_argument("--require-full-48h", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--observation-window-hours", type=float, default=48.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.config_output_path.parent.mkdir(parents=True, exist_ok=True)

    specs = get_variable_specs()
    write_mapping_config(specs, args.config_output_path)

    d_items, d_labitems = load_dictionaries(args.mimic_root)
    cohort = build_physionet_like_cohort(
        mimic_root=args.mimic_root,
        adult_age_threshold=args.adult_age_threshold,
        require_full_48h=args.require_full_48h,
    )
    cohort_path = output_dir / "mimic_physionet_like_mapping_cohort.parquet"
    cohort.to_parquet(cohort_path, index=False)

    dictionary_candidates = build_dictionary_candidates(specs, d_items, d_labitems)
    dictionary_candidates_path = output_dir / "dictionary_candidates.csv"
    dictionary_candidates.to_csv(dictionary_candidates_path, index=False)

    selected_mapping = build_selected_mapping_table(specs, d_items, d_labitems)
    selected_mapping_path = output_dir / "selected_mapping_items.csv"
    selected_mapping.to_csv(selected_mapping_path, index=False)

    item_stats = compute_selected_item_stats(
        mimic_root=args.mimic_root,
        cohort_path=cohort_path,
        chartevents_parquet=args.chartevents_parquet,
        selected_mapping=selected_mapping,
        observation_window_hours=args.observation_window_hours,
    )
    item_stats_path = output_dir / "selected_itemid_48h_stats.csv"
    item_stats.to_csv(item_stats_path, index=False)

    variable_summary = build_variable_summary(item_stats, cohort_size=cohort["hadm_id"].nunique())
    variable_summary_path = output_dir / "variable_coverage_summary.csv"
    variable_summary.to_csv(variable_summary_path, index=False)

    write_report(
        path=args.report_path,
        cohort=cohort,
        selected_mapping=selected_mapping,
        item_stats=item_stats,
        variable_summary=variable_summary,
        dictionary_candidates=dictionary_candidates,
        output_dir=output_dir,
        config_path=args.config_output_path,
    )

    print(f"cohort: {cohort_path}")
    print(f"mapping config: {args.config_output_path}")
    print(f"dictionary candidates: {dictionary_candidates_path}")
    print(f"selected mapping: {selected_mapping_path}")
    print(f"item stats: {item_stats_path}")
    print(f"variable summary: {variable_summary_path}")
    print(f"report: {args.report_path}")


def get_variable_specs() -> list[VariableSpec]:
    return [
        VariableSpec("Age", "Age at hospital admission, years", ("age",), ()),
        VariableSpec("Gender", "Patient sex", ("gender", "sex"), ()),
        VariableSpec(
            "Height",
            "Patient height",
            ("height",),
            (
                ItemMapping(226730, "chartevents", "strict", "include", "Height in cm.", "cm"),
                ItemMapping(226707, "chartevents", "strict", "include", "Height in inches; convert to cm.", "cm", "inch_to_cm"),
            ),
        ),
        VariableSpec("ICUType", "ICU unit category", ("careunit", "icu type"), ()),
        VariableSpec(
            "Weight",
            "Admission and time-varying weight",
            ("weight",),
            (
                ItemMapping(226512, "chartevents", "strict", "include", "Admission weight in kg.", "kg"),
                ItemMapping(226531, "chartevents", "strict", "include", "Admission weight in lb; convert to kg.", "kg", "lb_to_kg"),
                ItemMapping(224639, "chartevents", "strict", "include", "Daily weight in kg.", "kg"),
            ),
        ),
        VariableSpec("HR", "Heart rate", ("heart rate", "hr"), (ItemMapping(220045, "chartevents", "strict", "include", "Direct Heart Rate charting.", "bpm"),)),
        VariableSpec("SysABP", "Invasive arterial systolic blood pressure", ("arterial blood pressure systolic",), (ItemMapping(220050, "chartevents", "strict", "include", "Invasive arterial systolic BP.", "mmHg"),)),
        VariableSpec("DiasABP", "Invasive arterial diastolic blood pressure", ("arterial blood pressure diastolic",), (ItemMapping(220051, "chartevents", "strict", "include", "Invasive arterial diastolic BP.", "mmHg"),)),
        VariableSpec("MAP", "Invasive arterial mean blood pressure", ("arterial blood pressure mean",), (ItemMapping(220052, "chartevents", "strict", "include", "Invasive arterial mean BP.", "mmHg"),)),
        VariableSpec("NISysABP", "Non-invasive systolic blood pressure", ("non invasive blood pressure systolic", "non-invasive blood pressure systolic"), (ItemMapping(220179, "chartevents", "strict", "include", "Non-invasive systolic BP.", "mmHg"),)),
        VariableSpec("NIDiasABP", "Non-invasive diastolic blood pressure", ("non invasive blood pressure diastolic", "non-invasive blood pressure diastolic"), (ItemMapping(220180, "chartevents", "strict", "include", "Non-invasive diastolic BP.", "mmHg"),)),
        VariableSpec("NIMAP", "Non-invasive mean blood pressure", ("non invasive blood pressure mean", "non-invasive blood pressure mean"), (ItemMapping(220181, "chartevents", "strict", "include", "Non-invasive mean BP.", "mmHg"),)),
        VariableSpec(
            "Temp",
            "Temperature in Celsius",
            ("temperature",),
            (
                ItemMapping(223762, "chartevents", "strict", "include", "Temperature already in Celsius.", "degC"),
                ItemMapping(223761, "chartevents", "strict", "include", "Temperature in Fahrenheit; convert to Celsius.", "degC", "fahrenheit_to_celsius"),
            ),
        ),
        VariableSpec("RespRate", "Respiratory rate", ("respiratory rate",), (ItemMapping(220210, "chartevents", "strict", "include", "Direct respiratory rate.", "insp/min"),)),
        VariableSpec("SpO2", "Pulse oximetry oxygen saturation", ("o2 saturation pulseoxymetry", "spo2"), (ItemMapping(220277, "chartevents", "strict", "include", "Pulse oximetry oxygen saturation.", "%"),)),
        VariableSpec(
            "FiO2",
            "Inspired oxygen fraction on 0.21-1.0 scale",
            ("fio2", "inspired o2 fraction", "o2 fraction"),
            (ItemMapping(223835, "chartevents", "strict", "include", "Raw inspired O2 fraction; convert percent-like values if needed.", "fraction", "fio2_to_fraction"),),
            "APACHE FiO2 items are deliberately excluded.",
        ),
        VariableSpec(
            "GCS",
            "Glasgow Coma Scale total score, reconstructed as Eye + Verbal + Motor",
            ("gcs", "glasgow"),
            (
                ItemMapping(220739, "chartevents", "strict", "include", "GCS Eye component.", "score"),
                ItemMapping(223900, "chartevents", "strict", "include", "GCS Verbal component.", "score"),
                ItemMapping(223901, "chartevents", "strict", "include", "GCS Motor component.", "score"),
            ),
            "APACHE GCS scores are excluded because they are derived severity-score inputs.",
        ),
        VariableSpec(
            "MechVent",
            "Mechanical ventilation binary evidence",
            ("ventilator", "ventilation", "mechanical ventilation"),
            (
                ItemMapping(225792, "procedureevents", "strict", "include", "Invasive ventilation procedure event.", "binary", "event_to_binary", "event"),
                ItemMapping(223848, "chartevents", "broad", "include", "Ventilator type text evidence; sensitive broad mapping.", "binary", "event_to_binary", "event"),
                ItemMapping(223849, "chartevents", "broad", "include", "Ventilator mode text evidence; sensitive broad mapping.", "binary", "event_to_binary", "event"),
                ItemMapping(229314, "chartevents", "broad", "include", "Hamilton ventilator mode text evidence; sensitive broad mapping.", "binary", "event_to_binary", "event"),
            ),
        ),
        VariableSpec(
            "Urine",
            "Urine output, mL",
            ("urine", "foley", "void", "condom cath", "straight cath", "suprapubic", "nephrostomy", "ileoconduit", "ureteral stent"),
            (
                ItemMapping(226559, "outputevents", "strict", "include", "Foley urine output.", "mL"),
                ItemMapping(226560, "outputevents", "strict", "include", "Void urine output.", "mL"),
                ItemMapping(226561, "outputevents", "strict", "include", "Condom catheter urine output.", "mL"),
                ItemMapping(226563, "outputevents", "strict", "include", "Suprapubic catheter urine output.", "mL"),
                ItemMapping(226564, "outputevents", "strict", "include", "Right nephrostomy urine output.", "mL"),
                ItemMapping(226565, "outputevents", "strict", "include", "Left nephrostomy urine output.", "mL"),
                ItemMapping(226566, "outputevents", "broad", "include", "Urine and GU irrigant output; sensitive broad source.", "mL"),
                ItemMapping(226567, "outputevents", "strict", "include", "Straight catheter urine output.", "mL"),
                ItemMapping(226584, "outputevents", "strict", "include", "Ileoconduit urine output.", "mL"),
                ItemMapping(226627, "outputevents", "strict", "include", "OR urine output.", "mL"),
                ItemMapping(226631, "outputevents", "strict", "include", "PACU urine output.", "mL"),
                ItemMapping(226557, "outputevents", "broad", "include", "Right ureteral stent output; sensitive broad source.", "mL"),
                ItemMapping(226558, "outputevents", "broad", "include", "Left ureteral stent output; sensitive broad source.", "mL"),
                ItemMapping(226713, "outputevents", "broad", "include", "Incontinent/voids estimate; sensitive broad source.", "mL"),
                ItemMapping(227489, "outputevents", "broad", "include", "GU irrigant/urine volume; sensitive broad source.", "mL"),
            ),
            "Urine/GU irrigant sources should be checked in sensitivity analysis.",
        ),
        lab_spec("Albumin", "Blood albumin", ("albumin",), (50862,), (53085,), "g/dL"),
        lab_spec("ALP", "Alkaline phosphatase", ("alkaline phosphatase",), (50863,), (53086,), "IU/L"),
        lab_spec("ALT", "Alanine aminotransferase", ("alanine aminotransferase",), (50861,), (53084,), "IU/L"),
        lab_spec("AST", "Aspartate aminotransferase", ("aspartate aminotransferase", "asparate aminotransferase"), (50878,), (53088,), "IU/L"),
        lab_spec("Bilirubin", "Total bilirubin", ("bilirubin",), (50885,), (53089,), "mg/dL"),
        lab_spec("BUN", "Blood urea nitrogen", ("urea nitrogen", "bun"), (51006,), (52647,), "mg/dL"),
        lab_spec("Cholesterol", "Total cholesterol", ("cholesterol",), (50907,), (), "mg/dL", notes="Sparse in ICU cohorts."),
        lab_spec("Creatinine", "Blood creatinine", ("creatinine",), (50912,), (52546,), "mg/dL"),
        lab_spec("Glucose", "Blood glucose", ("glucose",), (50931, 52569), (50809, 52027), "mg/dL", broad_reason="Blood gas glucose is clinically close but source differs from serum chemistry."),
        lab_spec("HCO3", "Bicarbonate", ("bicarbonate",), (50882,), (50803,), "mEq/L", broad_reason="Calculated bicarbonate from blood gas is kept as broad/sensitive."),
        lab_spec("HCT", "Hematocrit", ("hematocrit",), (51221,), (50810, 52028), "%", broad_reason="Blood gas calculated hematocrit is broad/sensitive."),
        lab_spec("K", "Potassium", ("potassium",), (50971, 52610), (50822, 52452), "mEq/L", broad_reason="Whole-blood blood gas potassium is broad/sensitive."),
        lab_spec("Lactate", "Blood lactate", ("lactate",), (50813, 52442, 53154), (), "mmol/L"),
        lab_spec("Mg", "Magnesium", ("magnesium",), (50960,), (), "mmol/L", conversion="mgdl_magnesium_to_mmol_l"),
        lab_spec("Na", "Sodium", ("sodium",), (50983, 52623), (50824, 52455), "mEq/L", broad_reason="Whole-blood blood gas sodium is broad/sensitive."),
        lab_spec("PaCO2", "Arterial pCO2", ("pco2",), (50818,), (), "mmHg"),
        lab_spec("PaO2", "Arterial pO2", ("po2",), (50821,), (), "mmHg"),
        lab_spec("pH", "Blood pH", ("pH",), (50820,), (), "pH"),
        lab_spec("Platelets", "Platelet count", ("platelet",), (51265,), (), "K/uL"),
        lab_spec("SaO2", "Arterial oxygen saturation", ("oxygen saturation",), (50817,), (), "%"),
        lab_spec("TroponinI", "Troponin I", ("troponin i",), (51002, 52642), (), "ng/mL"),
        VariableSpec(
            "TroponinT",
            "Troponin T",
            ("troponin t",),
            (
                ItemMapping(51003, "labevents", "strict", "include", "Troponin T laboratory measurement.", "ng/mL"),
                ItemMapping(227429, "chartevents", "broad", "include", "Troponin-T charted lab evidence; broad source.", "ng/mL"),
            ),
        ),
        lab_spec("WBC", "White blood cell count", ("white blood cells",), (51301,), (51755, 51756), "K/uL"),
    ]


def lab_spec(
    variable: str,
    definition: str,
    synonyms: tuple[str, ...],
    strict_itemids: tuple[int, ...],
    broad_itemids: tuple[int, ...],
    target_unit: str,
    conversion: str = "none",
    broad_reason: str = "Additional equivalent or near-equivalent lab itemid.",
    notes: str = "",
) -> VariableSpec:
    items: list[ItemMapping] = []
    for itemid in strict_itemids:
        items.append(ItemMapping(itemid, "labevents", "strict", "include", "Closest lab analogue.", target_unit, conversion))
    for itemid in broad_itemids:
        items.append(ItemMapping(itemid, "labevents", "broad", "include", broad_reason, target_unit, conversion))
    return VariableSpec(variable, definition, synonyms, tuple(items), notes)


def write_mapping_config(specs: list[VariableSpec], path: Path) -> None:
    serializable = {
        "cohort_policy": {
            "unit_of_observation": "hadm_id",
            "icu_source": "first stay_id within hadm_id",
            "adult_age_threshold": 16,
            "approved_first_careunit": APPROVED_CAREUNIT_TO_ICUTYPE,
            "require_first_icu_los_ge_48h": True,
            "observation_window_hours": 48,
        },
        "variables": [
            {
                "variable": spec.variable,
                "physionet_definition": spec.physionet_definition,
                "synonyms": list(spec.synonyms),
                "notes": spec.notes,
                "items": [asdict(item) for item in spec.items],
            }
            for spec in specs
        ],
    }
    path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dictionaries(mimic_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d_items = pd.read_csv(mimic_root / "icu" / "d_items.csv.gz", compression="gzip")
    d_labitems = pd.read_csv(mimic_root / "hosp" / "d_labitems.csv.gz", compression="gzip")
    return d_items, d_labitems


def build_physionet_like_cohort(
    mimic_root: Path,
    adult_age_threshold: float,
    require_full_48h: bool,
) -> pd.DataFrame:
    admissions = pd.read_csv(
        mimic_root / "hosp" / "admissions.csv.gz",
        compression="gzip",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"],
        parse_dates=["admittime", "dischtime", "deathtime"],
    )
    patients = pd.read_csv(
        mimic_root / "hosp" / "patients.csv.gz",
        compression="gzip",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
    )
    icustays_path = find_icustays_path(mimic_root)
    icustays = pd.read_csv(
        icustays_path,
        compression="gzip",
        parse_dates=["intime", "outtime"],
    )
    icu = (
        icustays.merge(admissions, on=["subject_id", "hadm_id"], how="left", validate="many_to_one")
        .merge(patients, on="subject_id", how="left", validate="many_to_one")
        .copy()
    )
    icu["admission_age"] = icu["anchor_age"] + (icu["admittime"].dt.year - icu["anchor_year"])
    icu["icu_los_hours"] = (icu["outtime"] - icu["intime"]).dt.total_seconds() / 3600.0
    first = (
        icu.sort_values(["hadm_id", "intime", "stay_id"])
        .groupby("hadm_id", as_index=False, sort=True)
        .first()
        .reset_index(drop=True)
    )
    first["approved_icutype"] = first["first_careunit"].map(APPROVED_CAREUNIT_TO_ICUTYPE)
    cohort = first[(first["admission_age"] >= adult_age_threshold) & first["approved_icutype"].notna()].copy()
    if require_full_48h:
        cohort = cohort[cohort["icu_los_hours"] >= 48.0].copy()
    cohort["RecordID"] = cohort["hadm_id"]
    return cohort[
        [
            "RecordID",
            "subject_id",
            "hadm_id",
            "stay_id",
            "intime",
            "outtime",
            "admittime",
            "dischtime",
            "deathtime",
            "hospital_expire_flag",
            "gender",
            "admission_age",
            "first_careunit",
            "approved_icutype",
            "icu_los_hours",
        ]
    ].reset_index(drop=True)


def find_icustays_path(mimic_root: Path) -> Path:
    candidates = sorted((mimic_root / "icu").glob("icustays*.csv.gz"))
    if not candidates:
        raise FileNotFoundError(f"No icustays*.csv.gz found under {mimic_root / 'icu'}")
    return candidates[0]


def build_dictionary_candidates(
    specs: list[VariableSpec],
    d_items: pd.DataFrame,
    d_labitems: pd.DataFrame,
) -> pd.DataFrame:
    selected_by_itemid = {
        item.itemid: (spec.variable, item.mapping_level, item.decision, item.reason)
        for spec in specs
        for item in spec.items
    }
    frames: list[pd.DataFrame] = []
    for spec in specs:
        if not spec.items and spec.variable in {"Age", "Gender", "ICUType"}:
            continue
        frames.append(search_dictionary_for_spec(spec, "icu_dictionary", d_items, selected_by_itemid))
        frames.append(search_dictionary_for_spec(spec, "lab_dictionary", d_labitems, selected_by_itemid))
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["canonical_variable", "dictionary", "itemid"])
    result = result.sort_values(["canonical_variable", "dictionary", "decision_rank", "itemid"]).drop(columns=["decision_rank"])
    return result.reset_index(drop=True)


def search_dictionary_for_spec(
    spec: VariableSpec,
    dictionary_name: str,
    dictionary_df: pd.DataFrame,
    selected_by_itemid: dict[int, tuple[str, str, str, str]],
) -> pd.DataFrame:
    text_columns = [column for column in ("label", "abbreviation", "category", "fluid", "unitname", "linksto") if column in dictionary_df.columns]
    if not text_columns:
        return pd.DataFrame()
    text = dictionary_df[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    mask = pd.Series(False, index=dictionary_df.index)
    for synonym in spec.synonyms:
        mask = mask | match_synonym(text, synonym)
    candidates = dictionary_df.loc[mask].copy()
    if candidates.empty:
        return pd.DataFrame()
    rows = []
    for row in candidates.itertuples(index=False):
        itemid = int(getattr(row, "itemid"))
        selected = selected_by_itemid.get(itemid)
        if selected is not None and selected[0] == spec.variable:
            decision = "selected_" + selected[1]
            reason = selected[3]
            decision_rank = 0 if selected[1] == "strict" else 1
        else:
            decision, reason, decision_rank = classify_candidate_exclusion(row)
        rows.append(
            {
                "canonical_variable": spec.variable,
                "dictionary": dictionary_name,
                "itemid": itemid,
                "label": getattr(row, "label", np.nan),
                "abbreviation": getattr(row, "abbreviation", np.nan),
                "category": getattr(row, "category", np.nan),
                "fluid": getattr(row, "fluid", np.nan),
                "unitname": getattr(row, "unitname", np.nan),
                "linksto": getattr(row, "linksto", np.nan),
                "candidate_decision": decision,
                "decision_reason": reason,
                "decision_rank": decision_rank,
            }
        )
    return pd.DataFrame(rows)


def match_synonym(text: pd.Series, synonym: str) -> pd.Series:
    term = synonym.lower()
    if len(term) <= 3 or not any(character.isspace() for character in term):
        pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        return text.str.contains(pattern, regex=True, na=False)
    return text.str.contains(term, regex=False, na=False)


def classify_candidate_exclusion(row: object) -> tuple[str, str, int]:
    text = " ".join(
        str(getattr(row, attr, ""))
        for attr in ("label", "abbreviation", "category", "fluid", "unitname", "linksto")
    ).lower()
    if any(pattern in text for pattern in ("apache", "sofa", "score")):
        return "excluded_score_or_derived", "Score/APACHE/SOFA-derived item, not raw measurement.", 3
    if "alarm" in text or "limit" in text:
        return "excluded_alarm_or_limit", "Alarm/limit configuration, not patient measurement.", 3
    if any(pattern in text for pattern in ("challenge", "result")):
        return "excluded_protocol_or_challenge", "Challenge/protocol item, not routine measurement.", 3
    if any(pattern in text for pattern in ("urine culture", "source", "color", "appearance", "specific gravity")):
        return "excluded_not_numeric_target", "Urine descriptor/culture, not urine output volume.", 3
    return "candidate_review_needed", "Candidate found by synonym search; review manually.", 2


def build_selected_mapping_table(
    specs: list[VariableSpec],
    d_items: pd.DataFrame,
    d_labitems: pd.DataFrame,
) -> pd.DataFrame:
    dictionary_frames = {
        "chartevents": d_items,
        "outputevents": d_items,
        "procedureevents": d_items,
        "labevents": d_labitems,
    }
    rows = []
    for spec in specs:
        if not spec.items:
            rows.append(
                {
                    "canonical_variable": spec.variable,
                    "itemid": pd.NA,
                    "source_table": "core_table",
                    "mapping_level": "strict",
                    "decision": "include",
                    "reason": "Core demographic/cohort variable.",
                    "target_unit": "",
                    "conversion": "none",
                    "value_type": "static",
                    "label": "",
                    "category": "",
                    "fluid": "",
                    "unitname": "",
                    "linksto": "",
                    "physionet_definition": spec.physionet_definition,
                    "notes": spec.notes,
                }
            )
            continue
        for item in spec.items:
            dictionary = dictionary_frames[item.source_table]
            match = dictionary[dictionary["itemid"] == item.itemid]
            meta = match.iloc[0].to_dict() if not match.empty else {}
            rows.append(
                {
                    "canonical_variable": spec.variable,
                    "itemid": item.itemid,
                    "source_table": item.source_table,
                    "mapping_level": item.mapping_level,
                    "decision": item.decision,
                    "reason": item.reason,
                    "target_unit": item.target_unit,
                    "conversion": item.conversion,
                    "value_type": item.value_type,
                    "label": meta.get("label", ""),
                    "category": meta.get("category", ""),
                    "fluid": meta.get("fluid", ""),
                    "unitname": meta.get("unitname", ""),
                    "linksto": meta.get("linksto", ""),
                    "physionet_definition": spec.physionet_definition,
                    "notes": spec.notes,
                }
            )
    return pd.DataFrame(rows)


def compute_selected_item_stats(
    mimic_root: Path,
    cohort_path: Path,
    chartevents_parquet: Path,
    selected_mapping: pd.DataFrame,
    observation_window_hours: float,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for source_table in ("chartevents", "labevents", "outputevents", "procedureevents"):
        source_items = selected_mapping[
            (selected_mapping["source_table"] == source_table)
            & selected_mapping["itemid"].notna()
        ].copy()
        if source_items.empty:
            continue
        itemids = sorted(source_items["itemid"].astype(int).unique().tolist())
        if source_table == "chartevents":
            table_expr = f"'{chartevents_parquet.as_posix()}'"
            time_column = "charttime"
            value_expr = "valuenum"
            join_key = "stay_id"
            height_items = source_items[source_items["canonical_variable"] == "Height"]
            regular_items = source_items[source_items["canonical_variable"] != "Height"]
            if not regular_items.empty:
                frames.append(
                    query_item_stats(
                        table_expr=table_expr,
                        source_table=source_table,
                        cohort_path=cohort_path,
                        itemids=sorted(regular_items["itemid"].astype(int).unique().tolist()),
                        time_column=time_column,
                        value_expr=value_expr,
                        join_key=join_key,
                        observation_window_hours=observation_window_hours,
                    )
                )
            if not height_items.empty:
                frames.append(
                    query_item_stats(
                        table_expr=table_expr,
                        source_table=source_table,
                        cohort_path=cohort_path,
                        itemids=sorted(height_items["itemid"].astype(int).unique().tolist()),
                        time_column=time_column,
                        value_expr=value_expr,
                        join_key=join_key,
                        observation_window_hours=observation_window_hours,
                        pre_intime_hours=6.0,
                    )
                )
            continue
        elif source_table == "labevents":
            table_expr = f"read_csv_auto('{(mimic_root / 'hosp' / 'labevents.csv.gz').as_posix()}')"
            time_column = "charttime"
            value_expr = "valuenum"
            join_key = "hadm_id"
        elif source_table == "outputevents":
            table_expr = f"read_csv_auto('{(mimic_root / 'icu' / 'outputevents.csv.gz').as_posix()}')"
            time_column = "charttime"
            value_expr = "value"
            join_key = "stay_id"
        else:
            table_expr = f"read_csv_auto('{(mimic_root / 'icu' / 'procedureevents.csv.gz').as_posix()}')"
            time_column = "starttime"
            value_expr = "value"
            join_key = "stay_id"
        frames.append(
            query_item_stats(
                table_expr=table_expr,
                source_table=source_table,
                cohort_path=cohort_path,
                itemids=itemids,
                time_column=time_column,
                value_expr=value_expr,
                join_key=join_key,
                observation_window_hours=observation_window_hours,
            )
        )
    if frames:
        stats = pd.concat(frames, ignore_index=True)
    else:
        stats = pd.DataFrame()
    merged = selected_mapping.merge(stats, on=["source_table", "itemid"], how="left")
    numeric_cols = [
        "n_events",
        "n_hadm_covered",
        "coverage_percent",
        "min_value",
        "p01",
        "median",
        "p99",
        "max_value",
    ]
    for column in numeric_cols:
        if column in merged.columns:
            merged[column] = merged[column].fillna(0.0 if column.startswith("n_") or column == "coverage_percent" else np.nan)
    return merged.sort_values(["canonical_variable", "mapping_level", "source_table", "itemid"]).reset_index(drop=True)


def query_item_stats(
    table_expr: str,
    source_table: str,
    cohort_path: Path,
    itemids: list[int],
    time_column: str,
    value_expr: str,
    join_key: str,
    observation_window_hours: float,
    pre_intime_hours: float = 0.0,
) -> pd.DataFrame:
    itemid_sql = ",".join(str(itemid) for itemid in itemids)
    query = f"""
    WITH cohort AS (
        SELECT hadm_id, stay_id, intime
        FROM '{cohort_path.as_posix()}'
    ),
    events AS (
        SELECT
            e.itemid,
            e.valueuom,
            e.{value_expr} AS numeric_value,
            c.hadm_id
        FROM {table_expr} e
        JOIN cohort c
          ON e.{join_key} = c.{join_key}
        WHERE e.itemid IN ({itemid_sql})
          AND e.{time_column} >= c.intime - INTERVAL {pre_intime_hours:g} HOUR
          AND e.{time_column} < c.intime + INTERVAL {observation_window_hours:g} HOUR
    )
    SELECT
        itemid,
        valueuom AS observed_unit,
        COUNT(*) AS n_events,
        COUNT(DISTINCT hadm_id) AS n_hadm_covered,
        MIN(numeric_value) AS min_value,
        quantile_cont(numeric_value, 0.01) AS p01,
        quantile_cont(numeric_value, 0.50) AS median,
        quantile_cont(numeric_value, 0.99) AS p99,
        MAX(numeric_value) AS max_value
    FROM events
    GROUP BY itemid, valueuom
    ORDER BY itemid, n_events DESC
    """
    df = duckdb.sql(query).df()
    if df.empty:
        df = pd.DataFrame(columns=["itemid", "observed_unit", "n_events", "n_hadm_covered", "min_value", "p01", "median", "p99", "max_value"])
    df["source_table"] = source_table
    df["itemid"] = df["itemid"].astype("Int64")
    cohort_size = duckdb.sql(f"SELECT COUNT(*) AS n FROM '{cohort_path.as_posix()}'").df()["n"].iloc[0]
    df["coverage_percent"] = df["n_hadm_covered"] / cohort_size * 100.0
    return df


def build_variable_summary(item_stats: pd.DataFrame, cohort_size: int) -> pd.DataFrame:
    event_stats = item_stats[item_stats["source_table"] != "core_table"].copy()
    rows = []
    for variable, group in event_stats.groupby("canonical_variable", sort=True):
        strict = group[group["mapping_level"] == "strict"]
        broad = group[group["mapping_level"] == "broad"]
        rows.append(
            {
                "canonical_variable": variable,
                "n_selected_itemids": int(group["itemid"].dropna().astype(int).nunique()),
                "n_strict_itemids": int(strict["itemid"].dropna().astype(int).nunique()),
                "n_broad_itemids": int(broad["itemid"].dropna().astype(int).nunique()),
                "strict_events": int(strict["n_events"].sum()),
                "broad_events": int(broad["n_events"].sum()),
                "max_itemid_coverage_percent": float(group["coverage_percent"].max()) if not group.empty else 0.0,
                "has_broad_or_sensitive_sources": bool((group["mapping_level"] == "broad").any() or group["reason"].fillna("").str.contains("sensitive", case=False).any()),
                "cohort_size": cohort_size,
            }
        )
    static_variables = sorted(set(item_stats.loc[item_stats["source_table"] == "core_table", "canonical_variable"]))
    for variable in static_variables:
        rows.append(
            {
                "canonical_variable": variable,
                "n_selected_itemids": 0,
                "n_strict_itemids": 0,
                "n_broad_itemids": 0,
                "strict_events": 0,
                "broad_events": 0,
                "max_itemid_coverage_percent": 100.0,
                "has_broad_or_sensitive_sources": False,
                "cohort_size": cohort_size,
            }
        )
    return pd.DataFrame(rows).sort_values("canonical_variable").reset_index(drop=True)


def write_report(
    path: Path,
    cohort: pd.DataFrame,
    selected_mapping: pd.DataFrame,
    item_stats: pd.DataFrame,
    variable_summary: pd.DataFrame,
    dictionary_candidates: pd.DataFrame,
    output_dir: Path,
    config_path: Path,
) -> None:
    cohort_size = cohort["hadm_id"].nunique()
    deaths = int(cohort["hospital_expire_flag"].sum())
    low_coverage = variable_summary[
        (variable_summary["max_itemid_coverage_percent"] < 5.0)
        & ~variable_summary["canonical_variable"].isin(["Age", "Gender", "ICUType"])
    ].copy()
    review_needed = dictionary_candidates[dictionary_candidates["candidate_decision"] == "candidate_review_needed"].copy()
    sensitive = variable_summary[variable_summary["has_broad_or_sensitive_sources"]].copy()

    lines = [
        "# MIMIC -> PhysioNet variable mapping audit",
        "",
        "Этот отчёт проверяет candidate mapping MIMIC `itemid` к PhysioNet-like переменным.",
        "Цель отчёта - не построить финальный датасет, а зафиксировать, какие `itemid` выбраны, какие альтернативы найдены в словарях, каковы единицы, покрытие и распределения значений.",
        "",
        "## Cohort для аудита",
        "",
        f"- Единица наблюдения: `hadm_id`, первый ICU stay внутри госпитализации.",
        f"- Фильтр отделений: `CCU`, `CVICU`, `MICU`, `SICU`, `TSICU`.",
        f"- Фильтр длительности: первый ICU stay `>=48h`.",
        f"- Размер cohort: `{cohort_size}` госпитализаций.",
        f"- In-hospital deaths: `{deaths}` ({deaths / cohort_size:.2%}).",
        "",
        "## Основные артефакты",
        "",
        f"- Config mapping: `{config_path.as_posix()}`",
        f"- Selected mapping items: `{(output_dir / 'selected_mapping_items.csv').as_posix()}`",
        f"- Dictionary candidates: `{(output_dir / 'dictionary_candidates.csv').as_posix()}`",
        f"- Item statistics: `{(output_dir / 'selected_itemid_48h_stats.csv').as_posix()}`",
        f"- Variable coverage summary: `{(output_dir / 'variable_coverage_summary.csv').as_posix()}`",
        "",
        "## Переменные с broad/sensitive источниками",
        "",
    ]
    if sensitive.empty:
        lines.append("Нет переменных, помеченных как broad/sensitive.")
    else:
        lines.extend(to_markdown_table(sensitive[["canonical_variable", "n_selected_itemids", "n_broad_itemids", "max_itemid_coverage_percent"]]))
    lines.extend(
        [
            "",
            "## Переменные с низким покрытием выбранных itemid",
            "",
            "Низкое покрытие не означает ошибку mapping: часть лабораторных показателей действительно редкая. Но такие переменные нужно отдельно учитывать при интерпретации missingness.",
            "",
        ]
    )
    if low_coverage.empty:
        lines.append("Нет переменных с максимальным покрытием itemid ниже 5%.")
    else:
        lines.extend(to_markdown_table(low_coverage[["canonical_variable", "n_selected_itemids", "max_itemid_coverage_percent", "strict_events", "broad_events"]]))
    lines.extend(
        [
            "",
            "## Кандидаты, найденные словарём и требующие ручного просмотра",
            "",
            "Это места, где synonym search нашёл потенциальные `itemid`, но они не включены в текущий mapping и не были автоматически отброшены как score/alarm/descriptor.",
            "",
        ]
    )
    if review_needed.empty:
        lines.append("Нет нерешённых кандидатов.")
    else:
        preview_cols = ["canonical_variable", "dictionary", "itemid", "label", "category", "unitname", "linksto"]
        lines.extend(to_markdown_table(review_needed[preview_cols].head(80)))
        if len(review_needed) > 80:
            lines.append("")
            lines.append(f"Показаны первые 80 из {len(review_needed)} кандидатов; полный список в CSV.")
    lines.extend(
        [
            "",
            "## Как читать `selected_itemid_48h_stats.csv`",
            "",
            "- `n_events` - число событий выбранного `itemid` в первые 48 часов.",
            "- `n_hadm_covered` - число госпитализаций cohort, где этот `itemid` встретился хотя бы один раз.",
            "- `coverage_percent` - покрытие cohort этим `itemid`.",
            "- `observed_unit` - фактическая единица из event table.",
            "- `min/p01/median/p99/max` - грубый sanity-check распределения.",
            "",
            "## Методологическое решение",
            "",
            "Синонимы используются только для поиска кандидатов. Финальный pipeline должен использовать фиксированный `configs/mimic_variable_mapping.json`. Перед extractor шагом нужно вручную просмотреть строки `candidate_review_needed` и принять решение: `include_strict`, `include_broad` или `exclude_with_reason`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def to_markdown_table(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    formatted = df.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return formatted.to_markdown(index=False).splitlines()


if __name__ == "__main__":
    main()
