from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIMIC_ROOT = PROJECT_ROOT / "MIMIC"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "mimic" / "eda"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "mimic_eda_report.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MIMIC EDA for PhysioNet-like ICU cohort construction.")
    parser.add_argument("--mimic-root", type=Path, default=DEFAULT_MIMIC_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--adult-age-threshold", type=float, default=16.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = make_output_dirs(args.output_dir)

    admissions, patients, icustays = load_core_tables(args.mimic_root)
    icu = build_icu_table(admissions, patients, icustays)
    all_first = select_first_icu_stay_per_hadm(icu)
    adult_first = all_first[all_first["admission_age"] >= args.adult_age_threshold].reset_index(drop=True)
    adult_all_icu_stays = icu[icu["admission_age"] >= args.adult_age_threshold].reset_index(drop=True)

    cohort_tables = build_cohort_tables(
        admissions=admissions,
        patients=patients,
        icustays=icustays,
        icu=icu,
        all_first=all_first,
        adult_first=adult_first,
        adult_all_icu_stays=adult_all_icu_stays,
        adult_age_threshold=args.adult_age_threshold,
    )
    mortality_tables = build_mortality_tables(adult_first)
    short_stay_tables = build_short_stay_tables(adult_first)
    demographic_tables = build_demographic_tables(all_first, adult_age_threshold=args.adult_age_threshold)

    save_tables(paths["tables"], cohort_tables | mortality_tables | short_stay_tables | demographic_tables)
    make_figures(paths["figures"], cohort_tables, mortality_tables, short_stay_tables, demographic_tables)
    write_report(
        path=args.report_path,
        cohort_tables=cohort_tables,
        mortality_tables=mortality_tables,
        short_stay_tables=short_stay_tables,
        demographic_tables=demographic_tables,
        figures_dir=paths["figures"],
        tables_dir=paths["tables"],
    )

    print(args.report_path)
    print(paths["tables"])
    print(paths["figures"])


def make_output_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "base": output_dir,
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def load_core_tables(mimic_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    admissions_path = mimic_root / "hosp" / "admissions.csv.gz"
    patients_path = mimic_root / "hosp" / "patients.csv.gz"
    icustays_path = find_icustays_path(mimic_root)

    admissions = pd.read_csv(
        admissions_path,
        compression="gzip",
        parse_dates=["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    )
    patients = pd.read_csv(patients_path, compression="gzip", parse_dates=["dod"])
    icustays = pd.read_csv(icustays_path, compression="gzip", parse_dates=["intime", "outtime"])
    return admissions, patients, icustays


def find_icustays_path(mimic_root: Path) -> Path:
    candidates = sorted((mimic_root / "icu").glob("icustays*.csv.gz"))
    if not candidates:
        raise FileNotFoundError(f"No icustays*.csv.gz found under {mimic_root / 'icu'}")
    return candidates[0]


def build_icu_table(admissions: pd.DataFrame, patients: pd.DataFrame, icustays: pd.DataFrame) -> pd.DataFrame:
    icu = (
        icustays.merge(
            admissions,
            on=["subject_id", "hadm_id"],
            how="left",
            validate="many_to_one",
        )
        .merge(
            patients[["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"]],
            on="subject_id",
            how="left",
            validate="many_to_one",
        )
        .copy()
    )
    icu["admission_age"] = icu["anchor_age"] + (icu["admittime"].dt.year - icu["anchor_year"])
    icu["icu_los_hours"] = (icu["outtime"] - icu["intime"]).dt.total_seconds() / 3600.0
    icu["first_careunit_clean"] = icu["first_careunit"].fillna("Unknown")
    icu["broad_icutype"] = icu["first_careunit_clean"].map(map_broad_icutype)
    add_death_timing_flags(icu)
    return icu


def select_first_icu_stay_per_hadm(icu: pd.DataFrame) -> pd.DataFrame:
    return (
        icu.sort_values(["hadm_id", "intime", "stay_id"])
        .groupby("hadm_id", as_index=False, sort=True)
        .first()
        .reset_index(drop=True)
    )


def map_broad_icutype(careunit: str) -> str:
    text = careunit.lower()
    if "coronary care" in text or "(ccu)" in text:
        return "CCU"
    if "cardiac vascular" in text or "cvicu" in text or "cardiac surgery" in text:
        return "CSRU/CVICU"
    if "medical/surgical" in text:
        return "MICU/SICU"
    if "medical intensive" in text or "(micu)" in text:
        return "MICU"
    if "surgical intensive" in text or "trauma sicu" in text or "(sicu)" in text:
        return "SICU"
    if "neuro" in text:
        return "Neuro"
    return "Other/Unknown"


def add_death_timing_flags(df: pd.DataFrame) -> None:
    deathtime = df["deathtime"]
    df["death_during_first_icu"] = (
        deathtime.notna() & (deathtime >= df["intime"]) & (deathtime <= df["outtime"])
    )
    df["death_after_first_icu_before_discharge"] = (
        deathtime.notna() & (deathtime > df["outtime"]) & (deathtime <= df["dischtime"])
    )
    df["death_within_48h_from_icu_intime"] = (
        deathtime.notna()
        & (deathtime >= df["intime"])
        & (deathtime <= df["intime"] + pd.Timedelta(hours=48))
    )
    df["hospital_death_missing_deathtime"] = (df["hospital_expire_flag"] == 1) & deathtime.isna()


def build_cohort_tables(
    admissions: pd.DataFrame,
    patients: pd.DataFrame,
    icustays: pd.DataFrame,
    icu: pd.DataFrame,
    all_first: pd.DataFrame,
    adult_first: pd.DataFrame,
    adult_all_icu_stays: pd.DataFrame,
    adult_age_threshold: float,
) -> dict[str, pd.DataFrame]:
    stays_per_hadm_adult = adult_all_icu_stays.groupby("hadm_id")["stay_id"].nunique()
    admissions_per_subject_adult = adult_first.groupby("subject_id")["hadm_id"].nunique()
    subjects_with_multiple_hadm = int((admissions_per_subject_adult > 1).sum())

    cohort_counts = pd.DataFrame(
        [
            ("all_mimic_subject_id", patients["subject_id"].nunique()),
            ("all_mimic_hadm_id", admissions["hadm_id"].nunique()),
            ("all_mimic_stay_id", icustays["stay_id"].nunique()),
            (f"all_subjects_anchor_age_ge_{adult_age_threshold:g}", patients.loc[patients["anchor_age"] >= adult_age_threshold, "subject_id"].nunique()),
            ("all_hadm_with_icu_stay", icu["hadm_id"].nunique()),
            ("adult_hadm_with_icu_stay", adult_all_icu_stays["hadm_id"].nunique()),
            ("adult_hadm_with_multiple_icu_stays", int((stays_per_hadm_adult > 1).sum())),
            ("adult_first_icu_objects_hadm", adult_first["hadm_id"].nunique()),
            ("adult_subjects_in_first_icu_cohort", adult_first["subject_id"].nunique()),
            ("adult_subjects_with_multiple_icu_hadm", subjects_with_multiple_hadm),
            ("all_first_icu_objects_hadm_no_age_filter", all_first["hadm_id"].nunique()),
        ],
        columns=["metric", "value"],
    )

    first_careunit_distribution = count_table(adult_first, "first_careunit_clean")
    broad_icutype_distribution = count_table(adult_first, "broad_icutype")

    subject_hadm_distribution = (
        admissions_per_subject_adult.value_counts()
        .sort_index()
        .rename_axis("n_icu_hadm_per_subject")
        .reset_index(name="n_subjects")
    )
    subject_mortality_distribution = (
        adult_first.groupby("subject_id")
        .agg(n_icu_hadm=("hadm_id", "nunique"), ever_hospital_death=("hospital_expire_flag", "max"))
        .reset_index()
    )
    subject_mortality_by_hadm_count = (
        subject_mortality_distribution.groupby("n_icu_hadm")
        .agg(n_subjects=("subject_id", "count"), n_with_any_hospital_death=("ever_hospital_death", "sum"))
        .reset_index()
    )
    subject_mortality_by_hadm_count["mortality_rate"] = (
        subject_mortality_by_hadm_count["n_with_any_hospital_death"]
        / subject_mortality_by_hadm_count["n_subjects"]
    )

    return {
        "cohort_counts": cohort_counts,
        "first_careunit_distribution_adult_first_icu": first_careunit_distribution,
        "broad_icutype_distribution_adult_first_icu": broad_icutype_distribution,
        "subject_icu_hadm_count_distribution_adult": subject_hadm_distribution,
        "subject_mortality_by_icu_hadm_count_adult": subject_mortality_by_hadm_count,
    }


def build_mortality_tables(adult_first: pd.DataFrame) -> dict[str, pd.DataFrame]:
    overall = pd.DataFrame(
        [
            {
                "cohort": "adult_first_icu_per_hadm",
                "n_hadm": len(adult_first),
                "n_deaths": int(adult_first["hospital_expire_flag"].sum()),
                "mortality_rate": float(adult_first["hospital_expire_flag"].mean()),
            }
        ]
    )
    mortality_by_first_careunit = mortality_table(adult_first, "first_careunit_clean")
    mortality_by_broad_icutype = mortality_table(adult_first, "broad_icutype")
    timing = pd.DataFrame(
        [
            ("in_hospital_deaths", int(adult_first["hospital_expire_flag"].sum())),
            ("deaths_during_first_icu", int(adult_first["death_during_first_icu"].sum())),
            (
                "deaths_after_first_icu_before_discharge",
                int(adult_first["death_after_first_icu_before_discharge"].sum()),
            ),
            ("deaths_within_48h_from_icu_intime", int(adult_first["death_within_48h_from_icu_intime"].sum())),
            ("hospital_deaths_with_missing_deathtime", int(adult_first["hospital_death_missing_deathtime"].sum())),
        ],
        columns=["metric", "value"],
    )
    return {
        "overall_mortality_adult_first_icu": overall,
        "mortality_by_first_careunit_adult_first_icu": mortality_by_first_careunit,
        "mortality_by_broad_icutype_adult_first_icu": mortality_by_broad_icutype,
        "death_timing_adult_first_icu": timing,
    }


def build_short_stay_tables(adult_first: pd.DataFrame) -> dict[str, pd.DataFrame]:
    short = adult_first[adult_first["icu_los_hours"] < 48.0].copy()
    total_short = len(short)
    short_summary = pd.DataFrame(
        [
            ("short_first_icu_stay_lt_48h", total_short),
            ("short_lt_48h_survived_hospitalization", int(((short["hospital_expire_flag"] == 0)).sum())),
            ("short_lt_48h_died_in_hospital", int(((short["hospital_expire_flag"] == 1)).sum())),
            ("short_lt_48h_death_during_first_icu", int(short["death_during_first_icu"].sum())),
            (
                "short_lt_48h_death_after_first_icu_before_discharge",
                int(short["death_after_first_icu_before_discharge"].sum()),
            ),
            ("short_lt_48h_death_before_intime_plus_48h", int(short["death_within_48h_from_icu_intime"].sum())),
            ("all_adult_first_icu_objects", len(adult_first)),
        ],
        columns=["metric", "value"],
    )
    short_summary["percent_of_short"] = np.where(
        short_summary["metric"] == "all_adult_first_icu_objects",
        np.nan,
        short_summary["value"] / total_short if total_short else np.nan,
    )
    mutually_exclusive = pd.DataFrame(
        [
            ("survived_hospitalization", int(((short["hospital_expire_flag"] == 0)).sum())),
            ("died_during_first_icu", int(short["death_during_first_icu"].sum())),
            (
                "died_after_first_icu_before_discharge",
                int(short["death_after_first_icu_before_discharge"].sum()),
            ),
            (
                "died_in_hospital_other_or_missing_time",
                int(
                    (
                        (short["hospital_expire_flag"] == 1)
                        & ~short["death_during_first_icu"]
                        & ~short["death_after_first_icu_before_discharge"]
                    ).sum()
                ),
            ),
        ],
        columns=["group", "n_hadm"],
    )
    mutually_exclusive["percent"] = mutually_exclusive["n_hadm"] / total_short if total_short else np.nan
    return {
        "short_first_icu_stay_lt_48h_summary_adult": short_summary,
        "short_first_icu_stay_lt_48h_mutually_exclusive_adult": mutually_exclusive,
    }


def build_demographic_tables(all_first: pd.DataFrame, adult_age_threshold: float) -> dict[str, pd.DataFrame]:
    age_summary = pd.DataFrame(
        [
            {
                "n_hadm_all_first_icu": len(all_first),
                "n_subjects_all_first_icu": all_first["subject_id"].nunique(),
                "n_hadm_age_ge_16": int((all_first["admission_age"] >= adult_age_threshold).sum()),
                "share_hadm_age_ge_16": float((all_first["admission_age"] >= adult_age_threshold).mean()),
                "n_subjects_with_any_first_icu_age_ge_16": all_first.loc[
                    all_first["admission_age"] >= adult_age_threshold, "subject_id"
                ].nunique(),
            }
        ]
    )
    age_bins = [-np.inf, 16, 40, 60, 80, np.inf]
    age_labels = ["<16", "16-40", "40-60", "60-80", "80+"]
    demographic = all_first.copy()
    demographic["age_group"] = pd.cut(
        demographic["admission_age"],
        bins=age_bins,
        labels=age_labels,
        right=False,
    )
    mortality_by_age_group = mortality_table(demographic, "age_group")
    mortality_by_gender = mortality_table(demographic, "gender")
    race_distribution = count_table(demographic, "race")
    mortality_by_race = mortality_table(demographic, "race")
    age_distribution = demographic[["hadm_id", "subject_id", "admission_age", "hospital_expire_flag"]].copy()
    return {
        "demographic_age_summary_all_first_icu": age_summary,
        "age_distribution_all_first_icu": age_distribution,
        "mortality_by_age_group_all_first_icu": mortality_by_age_group,
        "mortality_by_gender_all_first_icu": mortality_by_gender,
        "race_distribution_all_first_icu": race_distribution,
        "mortality_by_race_all_first_icu": mortality_by_race,
    }


def count_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    output = (
        df[column]
        .fillna("Unknown")
        .value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="n")
    )
    output["percent"] = output["n"] / output["n"].sum()
    return output


def mortality_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    output = (
        df.assign(_group=df[column].astype(str).fillna("Unknown"))
        .groupby("_group")
        .agg(
            n_hadm=("hadm_id", "count"),
            n_deaths=("hospital_expire_flag", "sum"),
        )
        .reset_index()
        .rename(columns={"_group": column})
    )
    output["n_survivors"] = output["n_hadm"] - output["n_deaths"]
    output["mortality_rate"] = output["n_deaths"] / output["n_hadm"]
    return output.sort_values(["mortality_rate", "n_hadm"], ascending=[False, False])


def save_tables(tables_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)


def make_figures(
    figures_dir: Path,
    cohort_tables: dict[str, pd.DataFrame],
    mortality_tables: dict[str, pd.DataFrame],
    short_stay_tables: dict[str, pd.DataFrame],
    demographic_tables: dict[str, pd.DataFrame],
) -> None:
    plot_count_bar(
        cohort_tables["first_careunit_distribution_adult_first_icu"],
        category_col="first_careunit_clean",
        value_col="n",
        title="Adult first ICU stay cohort: first_careunit distribution",
        xlabel="Number of hospital admissions",
        output_path=figures_dir / "adult_first_icu_first_careunit_distribution.png",
    )
    plot_count_bar(
        cohort_tables["broad_icutype_distribution_adult_first_icu"],
        category_col="broad_icutype",
        value_col="n",
        title="Adult first ICU stay cohort: broad ICUType distribution",
        xlabel="Number of hospital admissions",
        output_path=figures_dir / "adult_first_icu_broad_icutype_distribution.png",
    )
    plot_mortality_bar(
        mortality_tables["mortality_by_first_careunit_adult_first_icu"],
        category_col="first_careunit_clean",
        title="Hospital mortality by first_careunit",
        output_path=figures_dir / "mortality_by_first_careunit.png",
    )
    plot_mortality_bar(
        mortality_tables["mortality_by_broad_icutype_adult_first_icu"],
        category_col="broad_icutype",
        title="Hospital mortality by broad ICUType",
        output_path=figures_dir / "mortality_by_broad_icutype.png",
    )
    plot_count_bar(
        cohort_tables["subject_icu_hadm_count_distribution_adult"],
        category_col="n_icu_hadm_per_subject",
        value_col="n_subjects",
        title="Adult ICU cohort: number of ICU hospitalizations per subject",
        xlabel="Number of subjects",
        output_path=figures_dir / "adult_subject_icu_hadm_count_distribution.png",
        horizontal=False,
    )
    plot_mortality_bar(
        cohort_tables["subject_mortality_by_icu_hadm_count_adult"].rename(
            columns={"n_icu_hadm": "n_icu_hadm_per_subject", "n_subjects": "n_hadm"}
        ),
        category_col="n_icu_hadm_per_subject",
        title="Any hospital death by number of ICU hospitalizations per subject",
        output_path=figures_dir / "adult_subject_mortality_by_icu_hadm_count.png",
        horizontal=False,
    )
    plot_count_bar(
        short_stay_tables["short_first_icu_stay_lt_48h_mutually_exclusive_adult"],
        category_col="group",
        value_col="n_hadm",
        title="Adult first ICU stay < 48h: mutually exclusive outcome groups",
        xlabel="Number of hospital admissions",
        output_path=figures_dir / "short_first_icu_lt_48h_outcome_groups.png",
    )
    plot_age_histogram(
        demographic_tables["age_distribution_all_first_icu"],
        figures_dir / "age_distribution_all_first_icu.png",
    )
    plot_mortality_bar(
        demographic_tables["mortality_by_age_group_all_first_icu"],
        category_col="age_group",
        title="Hospital mortality by age group",
        output_path=figures_dir / "mortality_by_age_group.png",
        horizontal=False,
    )
    plot_mortality_bar(
        demographic_tables["mortality_by_gender_all_first_icu"],
        category_col="gender",
        title="Hospital mortality by gender",
        output_path=figures_dir / "mortality_by_gender.png",
        horizontal=False,
    )
    race_top = demographic_tables["race_distribution_all_first_icu"].head(15)
    plot_count_bar(
        race_top,
        category_col="race",
        value_col="n",
        title="Race/ethnicity distribution, top 15 groups",
        xlabel="Number of hospital admissions",
        output_path=figures_dir / "race_distribution_top15.png",
    )


def plot_count_bar(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
    xlabel: str,
    output_path: Path,
    horizontal: bool = True,
) -> None:
    data = df.copy()
    if horizontal:
        data = data.sort_values(value_col, ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(data))), dpi=160)
    if horizontal:
        ax.barh(data[category_col].astype(str), data[value_col], color="#3A6EA5")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
    else:
        ax.bar(data[category_col].astype(str), data[value_col], color="#3A6EA5")
        ax.set_ylabel(xlabel)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)
    ax.set_title(title)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_mortality_bar(
    df: pd.DataFrame,
    category_col: str,
    title: str,
    output_path: Path,
    horizontal: bool = True,
) -> None:
    data = df.copy()
    data["mortality_percent"] = 100 * data["mortality_rate"]
    if horizontal:
        data = data.sort_values("mortality_percent", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(data))), dpi=160)
    labels = data[category_col].astype(str)
    values = data["mortality_percent"]
    if horizontal:
        ax.barh(labels, values, color="#C44E52")
        ax.set_xlabel("Hospital mortality, %")
        for y, value, n in zip(labels, values, data["n_hadm"]):
            ax.text(value + 0.2, y, f"{value:.1f}% (n={int(n)})", va="center", fontsize=8)
    else:
        ax.bar(labels, values, color="#C44E52")
        ax.set_ylabel("Hospital mortality, %")
        ax.tick_params(axis="x", rotation=35)
        for i, (value, n) in enumerate(zip(values, data["n_hadm"])):
            ax.text(i, value + 0.2, f"{value:.1f}%\nn={int(n)}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_age_histogram(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.hist(df["admission_age"].dropna(), bins=40, color="#55A868", edgecolor="white")
    ax.axvline(16, color="black", linestyle="--", linewidth=1.2, label="age = 16")
    ax.set_title("Age distribution among first ICU stays per hospital admission")
    ax.set_xlabel("Admission age")
    ax.set_ylabel("Number of hospital admissions")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_report(
    path: Path,
    cohort_tables: dict[str, pd.DataFrame],
    mortality_tables: dict[str, pd.DataFrame],
    short_stay_tables: dict[str, pd.DataFrame],
    demographic_tables: dict[str, pd.DataFrame],
    figures_dir: Path,
    tables_dir: Path,
) -> None:
    cohort_counts = cohort_tables["cohort_counts"]
    overall_mortality = mortality_tables["overall_mortality_adult_first_icu"].iloc[0]
    short_summary = short_stay_tables["short_first_icu_stay_lt_48h_summary_adult"]
    age_summary = demographic_tables["demographic_age_summary_all_first_icu"].iloc[0]

    lines = [
        "# MIMIC EDA для PhysioNet-like ICU cohort",
        "",
        "Дата формирования: 2026-05-07.",
        "",
        "Блоки 1-3 рассчитаны для взрослых пациентов `age >= 16`. Блок демографии рассчитан для всего ICU cohort без adult-фильтра, как отдельный audit.",
        "",
        "Единица аналитики для PhysioNet-like cohort: `hadm_id`; ICU-данные берутся из первого `stay_id` внутри госпитализации.",
        "",
        "## 1. Cohort Construction",
        "",
        cohort_counts.to_markdown(index=False),
        "",
        "Графики:",
        "",
        image_markdown("Распределение первого ICU stay по first_careunit", figures_dir / "adult_first_icu_first_careunit_distribution.png"),
        "",
        image_markdown("Распределение по укрупнённому ICUType", figures_dir / "adult_first_icu_broad_icutype_distribution.png"),
        "",
        image_markdown("Распределение числа ICU-госпитализаций на пациента", figures_dir / "adult_subject_icu_hadm_count_distribution.png"),
        "",
        "## 2. Target / Mortality",
        "",
        f"Общая доля `hospital_expire_flag = 1` среди взрослых ICU-госпитализаций с первым ICU stay: `{overall_mortality['mortality_rate']:.4f}` "
        f"({int(overall_mortality['n_deaths'])} из {int(overall_mortality['n_hadm'])}).",
        "",
        "### Mortality by first_careunit",
        "",
        mortality_tables["mortality_by_first_careunit_adult_first_icu"].to_markdown(index=False),
        "",
        "### Mortality by broad ICUType",
        "",
        mortality_tables["mortality_by_broad_icutype_adult_first_icu"].to_markdown(index=False),
        "",
        "### Timing of deaths",
        "",
        mortality_tables["death_timing_adult_first_icu"].to_markdown(index=False),
        "",
        "Графики:",
        "",
        image_markdown("Mortality by first_careunit", figures_dir / "mortality_by_first_careunit.png"),
        "",
        image_markdown("Mortality by broad ICUType", figures_dir / "mortality_by_broad_icutype.png"),
        "",
        image_markdown("Mortality by number of ICU hospitalizations per subject", figures_dir / "adult_subject_mortality_by_icu_hadm_count.png"),
        "",
        "## 3. First ICU Stay < 48h",
        "",
        short_summary.to_markdown(index=False),
        "",
        "### Mutually exclusive outcome groups for short first ICU stays",
        "",
        short_stay_tables["short_first_icu_stay_lt_48h_mutually_exclusive_adult"].to_markdown(index=False),
        "",
        "График:",
        "",
        image_markdown("Short first ICU stay outcome groups", figures_dir / "short_first_icu_lt_48h_outcome_groups.png"),
        "",
        "## 4. Возраст и демография: all ICU cohort без adult-фильтра",
        "",
        "### Age summary",
        "",
        pd.DataFrame([age_summary]).to_markdown(index=False),
        "",
        "### Mortality by age group",
        "",
        demographic_tables["mortality_by_age_group_all_first_icu"].to_markdown(index=False),
        "",
        "### Mortality by gender",
        "",
        demographic_tables["mortality_by_gender_all_first_icu"].to_markdown(index=False),
        "",
        "### Race/ethnicity distribution",
        "",
        demographic_tables["race_distribution_all_first_icu"].head(20).to_markdown(index=False),
        "",
        "Графики:",
        "",
        image_markdown("Age distribution", figures_dir / "age_distribution_all_first_icu.png"),
        "",
        image_markdown("Mortality by age group", figures_dir / "mortality_by_age_group.png"),
        "",
        image_markdown("Mortality by gender", figures_dir / "mortality_by_gender.png"),
        "",
        image_markdown("Race/ethnicity distribution top 15", figures_dir / "race_distribution_top15.png"),
        "",
        "## 5. Сохранённые таблицы",
        "",
        f"Все CSV-таблицы лежат в `{relative_path(tables_dir)}`.",
        "",
        "## 6. Методологические замечания",
        "",
        "- `hospital_expire_flag` используется только как target/audit label, не как признак.",
        "- `deathtime`, `dischtime`, `outtime`, `los` используются только для EDA и cohort audit; они не должны попадать в model input.",
        "- Пациенты с первым ICU stay короче 48 часов неоднородны: часть быстро выписывается из ICU живыми, часть умирает рано, часть умирает после выхода из ICU.",
        "- При дальнейшем train/test split для MIMIC нужно группировать по `subject_id`, чтобы один пациент не попадал одновременно в train и test.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def image_markdown(title: str, path: Path) -> str:
    return f"![{title}]({relative_path_from_docs(path)})"


def relative_path_from_docs(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT / "docs")).replace("\\", "/")
    except ValueError:
        return "../" + relative_path(path)


if __name__ == "__main__":
    main()
