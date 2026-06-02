from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LONG_MEASUREMENTS = PROJECT_ROOT / "artifacts" / "processed" / "long_measurements.parquet"
DEFAULT_TABLE_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "physionet_feature_patient_coverage.csv"
DEFAULT_FIGURE_PATH = PROJECT_ROOT / "artifacts" / "figures" / "physionet_feature_patient_coverage.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count how many PhysioNet patients have at least one non-missing "
            "measurement for each parameter."
        )
    )
    parser.add_argument("--long-measurements", type=Path, default=DEFAULT_LONG_MEASUREMENTS)
    parser.add_argument("--table-path", type=Path, default=DEFAULT_TABLE_PATH)
    parser.add_argument("--figure-path", type=Path, default=DEFAULT_FIGURE_PATH)
    parser.add_argument(
        "--include-recordid-parameter",
        action="store_true",
        help="Keep the raw RecordID row as a parameter. By default it is treated as metadata.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.long_measurements)
    excluded_parameters = set() if args.include_recordid_parameter else {"RecordID"}
    coverage = compute_feature_coverage(df, excluded_parameters=excluded_parameters)

    args.table_path.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.table_path, index=False)

    args.figure_path.parent.mkdir(parents=True, exist_ok=True)
    plot_feature_coverage(coverage, args.figure_path)

    print(f"Patients: {int(coverage['n_total_patients'].iloc[0])}")
    print(f"Parameters: {len(coverage)}")
    print(args.table_path)
    print(args.figure_path)
    print(coverage.head(12).to_string(index=False))


def compute_feature_coverage(
    df: pd.DataFrame,
    excluded_parameters: set[str],
) -> pd.DataFrame:
    required_columns = {"Set", "RecordID", "Parameter", "Value"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    total_patients = df[["Set", "RecordID"]].drop_duplicates().shape[0]
    parameter_mask = df["Parameter"].notna() & ~df["Parameter"].isin(excluded_parameters)
    all_parameters = (
        df.loc[parameter_mask, "Parameter"]
        .drop_duplicates()
        .sort_values()
        .rename("Parameter")
        .to_frame()
    )

    measured = (
        df.loc[parameter_mask & df["Value"].notna(), ["Set", "RecordID", "Parameter"]]
        .drop_duplicates()
        .groupby("Parameter", as_index=False)
        .size()
        .rename(columns={"size": "n_patients_measured"})
    )

    coverage = all_parameters.merge(measured, on="Parameter", how="left")
    coverage["n_patients_measured"] = coverage["n_patients_measured"].fillna(0).astype(int)
    coverage["n_total_patients"] = int(total_patients)
    coverage["n_patients_missing"] = coverage["n_total_patients"] - coverage["n_patients_measured"]
    coverage["patient_coverage_percent"] = (
        100.0 * coverage["n_patients_measured"] / coverage["n_total_patients"]
    )
    coverage = coverage.sort_values(
        ["n_patients_measured", "Parameter"],
        ascending=[False, True],
    ).reset_index(drop=True)
    coverage.insert(0, "rank", range(1, len(coverage) + 1))
    return coverage[
        [
            "rank",
            "Parameter",
            "n_patients_measured",
            "n_total_patients",
            "n_patients_missing",
            "patient_coverage_percent",
        ]
    ]


def plot_feature_coverage(coverage: pd.DataFrame, output_path: Path) -> None:
    data = coverage.sort_values("n_patients_measured", ascending=True)
    height = max(8.0, 0.28 * len(data) + 1.8)
    fig, ax = plt.subplots(figsize=(10.5, height), dpi=180)

    ax.barh(data["Parameter"], data["patient_coverage_percent"], color="#4C78A8")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Patients with at least one non-missing value, %")
    ax.set_ylabel("")
    ax.set_title("PhysioNet feature coverage across patients")
    ax.grid(axis="x", alpha=0.25)

    for y, percent, n_patients in zip(
        data["Parameter"],
        data["patient_coverage_percent"],
        data["n_patients_measured"],
    ):
        ax.text(
            percent + 0.8,
            y,
            f"{percent:.1f}% ({int(n_patients):,})",
            va="center",
            fontsize=7.5,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
