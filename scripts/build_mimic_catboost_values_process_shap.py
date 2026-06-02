from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.features.common import get_common_model_columns
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_json


PROBABILITY_COLUMN = "selected_probability_event2"
CALIBRATOR_METHOD_COLUMN = "selected_method_event2"
TARGET_PREDICTION_COLUMN = "In-hospital_death"
EPS = 1e-6

PROCESS_SUFFIXES = ("_count", "_missing")
VALUE_SUFFIXES = (
    "_rate_per_hour",
    "_total_48h",
    "_total_24h",
    "_median",
    "_first",
    "_last",
    "_mean",
    "_min",
    "_max",
    "_std",
    "_slope",
    "_total",
    "_rate",
)


@dataclass(slots=True)
class IdentityCalibrator:
    epsilon: float = EPS

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return clip_probabilities(probability, self.epsilon)


@dataclass(slots=True)
class PlattCalibrator:
    model: LogisticRegression
    input_transform: str = "logit"
    epsilon: float = EPS

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return clip_probabilities(
            self.model.predict_proba(prepare_platt_input(probability, self.input_transform, self.epsilon))[:, 1],
            self.epsilon,
        )


@dataclass(slots=True)
class BetaCalibrator:
    model: LogisticRegression
    epsilon: float = EPS

    def predict(self, probability: np.ndarray) -> np.ndarray:
        return clip_probabilities(
            self.model.predict_proba(prepare_beta_input(probability, self.epsilon))[:, 1],
            self.epsilon,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Values/process grouped KernelSHAP audit for final calibrated mimic_catboost probabilities."
    )
    parser.add_argument("--model-id", default="mimic_catboost")
    parser.add_argument(
        "--features-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "harmonized_classical" / "processed" / "mimic_common_aligned.parquet",
    )
    parser.add_argument(
        "--split-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "harmonized_classical" / "splits" / "mimic_split.csv",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "harmonized_classical" / "models" / "mimic_catboost.joblib",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "final_multicalibration_event2_selection_n500" / "mimic_catboost",
    )
    parser.add_argument(
        "--previous-interpretability-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "interpretability_risk_bins" / "mimic_catboost_final_event2",
    )
    parser.add_argument(
        "--selected-cases-path",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "interpretability_selected_cases"
        / "mimic_catboost_final_event2"
        / "tables"
        / "selected_cases.csv",
    )
    parser.add_argument(
        "--previous-selection-config-path",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "interpretability_selected_cases"
        / "mimic_catboost_final_event2"
        / "selection_config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "interpretability_values_process"
        / "mimic_catboost_final_event2_global100",
    )
    parser.add_argument("--expected-background-size", type=int, default=300)
    parser.add_argument("--expected-global-size", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--nsamples", default="128", help="KernelSHAP nsamples value; integer or 'auto'.")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--case-top-n", type=int, default=18)
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    output_dir = ensure_directory(args.output_dir)
    tables_dir = ensure_directory(output_dir / "tables")
    figures_dir = ensure_directory(output_dir / "figures")
    cases_figures_dir = ensure_directory(figures_dir / "cases")

    previous_background = pd.read_csv(args.previous_interpretability_dir / "tables" / "background_sample.csv")
    previous_global = pd.read_csv(args.previous_interpretability_dir / "tables" / "global_sample.csv")
    selected_cases = pd.read_csv(args.selected_cases_path)
    warnings = _sample_size_warnings(previous_background, previous_global, args)

    features = pd.read_parquet(args.features_path)
    splits = pd.read_csv(args.split_path)
    test_predictions = pd.read_csv(args.calibration_dir / "test_predictions_event2_selected.csv")
    selected_info = json.loads((args.calibration_dir / "selected_calibration_event2.json").read_text(encoding="utf-8"))
    previous_selection_config = json.loads(args.previous_selection_config_path.read_text(encoding="utf-8"))

    model = joblib.load(args.model_path)
    calibrator = joblib.load(args.calibration_dir / "selected_calibrator_event2.joblib")
    feature_columns = _feature_columns_for_model(model, features)
    feature_groups, group_metadata = build_values_process_feature_groups(feature_columns)
    nsamples = _parse_nsamples(args.nsamples)

    data = _attach_split(features, splits)
    dev_data = data[data["Split"] != "test"].reset_index(drop=True)
    test_data = _attach_final_probabilities(data, test_predictions)

    background_meta = _reuse_sample(
        sample=previous_background,
        source=dev_data,
        sample_name="background_sample.csv",
        required_split_not_test=True,
    )
    global_meta = _reuse_sample(
        sample=previous_global,
        source=test_data,
        sample_name="global_sample.csv",
        required_split_not_test=False,
    )
    selected_case_meta = _build_selected_case_meta(selected_cases, test_data)
    explained_meta = _combine_explained_samples(global_meta, selected_case_meta, args.random_state)

    background_X = background_meta[feature_columns].reset_index(drop=True)
    explained_X = explained_meta[feature_columns].reset_index(drop=True)

    def model_fn(X: pd.DataFrame) -> np.ndarray:
        raw_probability = np.asarray(model.predict_proba(X[feature_columns])[:, 1], dtype=float)
        return clip_probabilities(calibrator.predict(raw_probability), EPS)

    from icu_mortality.interpretability.grouped_shap import (
        GroupedKernelShapExplainer,
        results_to_patient_dataframe,
        save_feature_groups,
    )

    explainer = GroupedKernelShapExplainer(
        model_fn=model_fn,
        background=background_X,
        feature_groups=feature_groups,
        nsamples=nsamples,
    )
    results = _explain_with_progress(
        explainer=explainer,
        X=explained_X,
        record_ids=explained_meta["RecordID"].to_numpy(dtype=int),
        y_true=explained_meta[TARGET_COLUMN].to_numpy(dtype=int),
        progress_every=args.progress_every,
    )

    group_names = explainer.group_names
    patient_df = results_to_patient_dataframe(results, group_names)
    patient_df = patient_df.merge(
        explained_meta[
            [
                "Source",
                "GlobalRecordID",
                "RecordID",
                "Split",
                TARGET_COLUMN,
                PROBABILITY_COLUMN,
                CALIBRATOR_METHOD_COLUMN,
                "is_global_sample",
                "is_selected_case",
                "case_type",
                "case_order",
                "selection_reason",
            ]
        ],
        on="RecordID",
        how="left",
        suffixes=("", "_metadata"),
    )
    patient_df["source_probability_file_abs_diff"] = (
        patient_df["predicted_probability"].astype(float) - patient_df[PROBABILITY_COLUMN].astype(float)
    ).abs()

    group_metadata = group_metadata[group_metadata["group_name"].isin(group_names)].reset_index(drop=True)
    save_feature_groups(output_dir / "feature_groups.json", feature_groups)
    save_dataframe(group_metadata, tables_dir / "feature_group_metadata.csv")
    save_dataframe(previous_background, tables_dir / "background_sample_reused.csv")
    save_dataframe(previous_global, tables_dir / "global_sample_reused.csv")
    save_dataframe(selected_cases, tables_dir / "selected_cases_reused.csv")
    save_dataframe(patient_df, tables_dir / "patient_values_process_shap_values.csv")

    global_patient_df = patient_df[patient_df["is_global_sample"].astype(bool)].reset_index(drop=True)
    importance = values_process_importance_dataframe(args.model_id, global_patient_df, group_metadata)
    save_dataframe(importance, tables_dir / "global_values_process_shap_importance.csv")
    save_importance_plot(
        importance=importance,
        path=figures_dir / "global_values_process_top20.png",
        title="Global values/process SHAP audit",
        top_n=args.top_n,
    )

    summary = values_process_summary_dataframe(
        analysis_group="global100",
        patient_df=global_patient_df,
        group_metadata=group_metadata,
    )
    save_dataframe(summary, tables_dir / "values_vs_process_summary.csv")
    save_values_process_share_plot(summary, figures_dir / "values_vs_process_share.png")

    selected_case_patient_df = patient_df[patient_df["is_selected_case"].astype(bool)].copy()
    selected_case_summary = selected_cases_values_process_summary(
        selected_case_patient_df,
        group_metadata,
        cases_figures_dir,
        args.case_top_n,
    )
    save_dataframe(selected_case_summary, tables_dir / "selected_cases_values_process_summary.csv")

    selected_json_threshold = float(selected_info["threshold_selected_on_development"]["threshold"])
    previous_case_threshold = float(previous_selection_config["threshold"])
    diagnostics = {
        "model_id": args.model_id,
        "model_path": str(args.model_path),
        "features_path": str(args.features_path),
        "split_path": str(args.split_path),
        "calibration_dir": str(args.calibration_dir),
        "selected_calibration_method": selected_info["selected_method"],
        "background_sample_path": str(args.previous_interpretability_dir / "tables" / "background_sample.csv"),
        "global_sample_path": str(args.previous_interpretability_dir / "tables" / "global_sample.csv"),
        "selected_cases_path": str(args.selected_cases_path),
        "background_size": int(len(background_meta)),
        "global_sample_size": int(len(global_meta)),
        "selected_cases_count": int(len(selected_cases)),
        "explained_unique_patients": int(len(explained_meta)),
        "number_of_features": int(len(feature_columns)),
        "number_of_groups": int(len(group_names)),
        "number_of_values_groups": int((group_metadata["group_kind"] == "values").sum()),
        "number_of_process_groups": int((group_metadata["group_kind"] == "process").sum()),
        "nsamples": nsamples,
        "random_state": args.random_state,
        "background_positive_rate": float(background_meta[TARGET_COLUMN].mean()),
        "global_sample_positive_rate": float(global_meta[TARGET_COLUMN].mean()),
        "selected_cases_positive_rate": float(selected_case_meta[TARGET_COLUMN].mean()),
        "prediction_consistency": {
            "max_abs_difference": float(patient_df["source_probability_file_abs_diff"].max()),
            "mean_abs_difference": float(patient_df["source_probability_file_abs_diff"].mean()),
        },
        "max_additivity_error": float(patient_df["additivity_error"].max()),
        "mean_additivity_error": float(patient_df["additivity_error"].mean()),
        "selected_json_threshold": selected_json_threshold,
        "case_study_threshold_used_previously": previous_case_threshold,
        "background_sample_reused_exactly": True,
        "global_sample_reused_exactly": True,
        "selected_cases_reused_exactly": True,
        "warnings": warnings,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    save_json(output_dir / "diagnostics.json", diagnostics)
    (output_dir / "README.md").write_text(_readme(diagnostics, summary), encoding="utf-8")

    print(f"Saved values/process SHAP artifacts to: {output_dir}", flush=True)
    print(f"Elapsed seconds: {diagnostics['elapsed_seconds']}", flush=True)
    print(summary.to_string(index=False), flush=True)


def build_values_process_feature_groups(feature_columns: list[str]) -> tuple[dict[str, list[str]], pd.DataFrame]:
    groups: dict[str, list[str]] = {}
    rows: list[dict[str, Any]] = []
    for column in feature_columns:
        clinical_variable, group_kind = split_feature_into_values_process_group(column)
        group_name = f"{clinical_variable}_{group_kind}"
        groups.setdefault(group_name, []).append(column)

    for group_name, columns in sorted(groups.items(), key=lambda item: item[0].lower()):
        if group_name.endswith("_process"):
            group_kind = "process"
            clinical_variable = group_name[: -len("_process")]
        else:
            group_kind = "values"
            clinical_variable = group_name[: -len("_values")]
        rows.append(
            {
                "group_name": group_name,
                "group_kind": group_kind,
                "clinical_variable": clinical_variable,
                "n_features": len(columns),
                "features": ";".join(columns),
            }
        )
    return dict(sorted(groups.items(), key=lambda item: item[0].lower())), pd.DataFrame(rows)


def split_feature_into_values_process_group(column: str) -> tuple[str, str]:
    for suffix in PROCESS_SUFFIXES:
        if column.endswith(suffix):
            return column[: -len(suffix)], "process"
    for suffix in VALUE_SUFFIXES:
        if column.endswith(suffix):
            return column[: -len(suffix)], "values"
    return column, "values"


def values_process_importance_dataframe(
    model_id: str,
    patient_df: pd.DataFrame,
    group_metadata: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    metadata_by_group = group_metadata.set_index("group_name")
    group_names = list(group_metadata["group_name"])
    for group_name in group_names:
        values = patient_df[f"shap_{group_name}"].to_numpy(dtype=float)
        abs_values = np.abs(values)
        metadata = metadata_by_group.loc[group_name]
        rows.append(
            {
                "model_id": model_id,
                "output_target": "final_probability",
                "group_name": group_name,
                "group_kind": metadata["group_kind"],
                "clinical_variable": metadata["clinical_variable"],
                "mean_abs_shap": float(np.mean(abs_values)),
                "mean_shap": float(np.mean(values)),
                "std_abs_shap": float(np.std(abs_values, ddof=0)),
            }
        )
    importance = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance["rank"] = np.arange(1, len(importance) + 1)
    return importance


def values_process_summary_dataframe(
    analysis_group: str,
    patient_df: pd.DataFrame,
    group_metadata: pd.DataFrame,
) -> pd.DataFrame:
    value_groups = group_metadata.loc[group_metadata["group_kind"] == "values", "group_name"].tolist()
    process_groups = group_metadata.loc[group_metadata["group_kind"] == "process", "group_name"].tolist()
    total_mean_abs_values = sum(float(np.abs(patient_df[f"shap_{group}"]).mean()) for group in value_groups)
    total_mean_abs_process = sum(float(np.abs(patient_df[f"shap_{group}"]).mean()) for group in process_groups)
    denominator = total_mean_abs_values + total_mean_abs_process
    return pd.DataFrame(
        [
            {
                "analysis_group": analysis_group,
                "total_mean_abs_values_shap": total_mean_abs_values,
                "total_mean_abs_process_shap": total_mean_abs_process,
                "process_share": total_mean_abs_process / denominator if denominator > 0 else np.nan,
                "n_patients": int(len(patient_df)),
                "n_positive": int(patient_df["true_label"].sum()),
                "positive_rate": float(patient_df["true_label"].mean()),
            }
        ]
    )


def selected_cases_values_process_summary(
    selected_case_patient_df: pd.DataFrame,
    group_metadata: pd.DataFrame,
    figures_dir: Path,
    top_n: int,
) -> pd.DataFrame:
    value_groups = group_metadata.loc[group_metadata["group_kind"] == "values", "group_name"].tolist()
    process_groups = group_metadata.loc[group_metadata["group_kind"] == "process", "group_name"].tolist()
    group_names = group_metadata["group_name"].tolist()
    rows: list[dict[str, Any]] = []

    for _, row in selected_case_patient_df.sort_values(["case_type", "case_order"]).iterrows():
        total_abs_values = sum(abs(float(row[f"shap_{group}"])) for group in value_groups)
        total_abs_process = sum(abs(float(row[f"shap_{group}"])) for group in process_groups)
        denominator = total_abs_values + total_abs_process
        case_type = str(row["case_type"])
        case_order = int(row["case_order"])
        record_id = int(row["RecordID"])
        plot_path = figures_dir / f"{case_type}_{case_order:02d}_RecordID_{record_id}_values_process.png"
        save_case_values_process_plot(row, group_names, group_metadata, plot_path, top_n)
        rows.append(
            {
                "case_type": case_type,
                "case_order": case_order,
                "RecordID": record_id,
                "true_label": int(row["true_label"]),
                "predicted_probability": float(row["predicted_probability"]),
                "total_abs_values_shap": total_abs_values,
                "total_abs_process_shap": total_abs_process,
                "process_share": total_abs_process / denominator if denominator > 0 else np.nan,
                "top_values_groups": format_top_abs_groups(row, value_groups),
                "top_process_groups": format_top_abs_groups(row, process_groups),
                "plot_path": str(plot_path.relative_to(PROJECT_ROOT)),
            }
        )
    return pd.DataFrame(rows)


def save_importance_plot(importance: pd.DataFrame, path: Path, title: str, top_n: int) -> None:
    top = importance.head(top_n).iloc[::-1]
    colors = top["group_kind"].map({"values": "#2F6B5F", "process": "#C46A2B"}).fillna("#555555")
    plt.figure(figsize=(9.5, max(5.0, 0.36 * len(top))))
    plt.barh(top["group_name"], top["mean_abs_shap"], color=colors)
    plt.xlabel("Mean |grouped SHAP| on final calibrated probability")
    plt.ylabel("Values/process group")
    plt.title(title)
    _add_kind_legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def save_values_process_share_plot(summary: pd.DataFrame, path: Path) -> None:
    row = summary.iloc[0]
    values = [
        float(row["total_mean_abs_values_shap"]),
        float(row["total_mean_abs_process_shap"]),
    ]
    labels = ["values", "process"]
    colors = ["#2F6B5F", "#C46A2B"]
    plt.figure(figsize=(6.5, 4.2))
    plt.bar(labels, values, color=colors)
    plt.ylabel("Sum of mean |grouped SHAP|")
    plt.title(f"Values vs process contribution, process share = {float(row['process_share']):.3f}")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def save_case_values_process_plot(
    row: pd.Series,
    group_names: list[str],
    group_metadata: pd.DataFrame,
    output_path: Path,
    top_n: int,
) -> None:
    values = np.asarray([float(row[f"shap_{group}"]) for group in group_names], dtype=float)
    order = np.argsort(np.abs(values))[::-1][:top_n]
    selected_groups = [group_names[index] for index in order][::-1]
    selected_values = values[order][::-1]
    kind_by_group = group_metadata.set_index("group_name")["group_kind"].to_dict()
    colors = [
        "#B33A3A" if value > 0 and kind_by_group.get(group) == "values"
        else "#2F63B0" if value < 0 and kind_by_group.get(group) == "values"
        else "#D88A30" if value > 0
        else "#5C8BC2"
        for group, value in zip(selected_groups, selected_values, strict=True)
    ]

    plt.figure(figsize=(10.5, max(5.5, 0.36 * len(selected_groups))))
    plt.barh(selected_groups, selected_values, color=colors)
    plt.axvline(0.0, color="black", linewidth=0.8)
    plt.xlabel("Grouped SHAP contribution to final calibrated probability")
    plt.title(
        f"{row['case_type']} | RecordID = {int(row['RecordID'])} | "
        f"p = {float(row['predicted_probability']):.3f} | y = {int(row['true_label'])} | "
        "values/process audit"
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def format_top_abs_groups(row: pd.Series, group_names: list[str], top_n: int = 5) -> str:
    pairs = [(group, float(row[f"shap_{group}"])) for group in group_names]
    pairs = sorted(pairs, key=lambda item: abs(item[1]), reverse=True)
    return "; ".join(f"{group}:{value:.4f}" for group, value in pairs[:top_n])


def _feature_columns_for_model(model: Any, features: pd.DataFrame) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return get_common_model_columns(features)


def _attach_split(features: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    required = {"GlobalRecordID", "Split"}
    missing = required.difference(splits.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {sorted(missing)}")
    data = features.merge(
        splits[["GlobalRecordID", "Split"]],
        on="GlobalRecordID",
        how="left",
        validate="one_to_one",
    )
    if data["Split"].isna().any():
        missing_count = int(data["Split"].isna().sum())
        raise ValueError(f"{missing_count} feature rows have no split metadata.")
    return data


def _attach_final_probabilities(features: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    required = {
        "GlobalRecordID",
        PROBABILITY_COLUMN,
        CALIBRATOR_METHOD_COLUMN,
        TARGET_PREDICTION_COLUMN,
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    prediction_columns = predictions[
        [
            "GlobalRecordID",
            PROBABILITY_COLUMN,
            CALIBRATOR_METHOD_COLUMN,
            TARGET_PREDICTION_COLUMN,
        ]
    ].rename(columns={TARGET_PREDICTION_COLUMN: "_prediction_target"})
    test_data = features[features["Split"] == "test"].merge(
        prediction_columns,
        on="GlobalRecordID",
        how="inner",
        validate="one_to_one",
    )
    if len(test_data) != len(predictions):
        raise ValueError(f"Matched {len(test_data)} test rows, but prediction file has {len(predictions)} rows.")
    if not np.array_equal(
        test_data[TARGET_COLUMN].to_numpy(dtype=int),
        test_data["_prediction_target"].to_numpy(dtype=int),
    ):
        raise ValueError("Target labels in feature matrix and prediction file do not match.")
    return test_data.drop(columns=["_prediction_target"]).reset_index(drop=True)


def _reuse_sample(
    sample: pd.DataFrame,
    source: pd.DataFrame,
    sample_name: str,
    required_split_not_test: bool,
) -> pd.DataFrame:
    required = {"GlobalRecordID", "RecordID", TARGET_COLUMN}
    missing = required.difference(sample.columns)
    if missing:
        raise ValueError(f"{sample_name} is missing columns: {sorted(missing)}")

    reused = sample[["GlobalRecordID"]].merge(source, on="GlobalRecordID", how="left", validate="one_to_one")
    if reused["RecordID"].isna().any():
        missing_ids = reused.loc[reused["RecordID"].isna(), "GlobalRecordID"].tolist()[:5]
        raise ValueError(f"{sample_name} contains ids absent from feature data: {missing_ids}")

    if required_split_not_test and (reused["Split"] == "test").any():
        raise ValueError(f"{sample_name} is expected to be development-only but contains test rows.")
    if not required_split_not_test and (reused["Split"] != "test").any():
        raise ValueError(f"{sample_name} is expected to be test-only but contains non-test rows.")

    if not np.array_equal(sample["GlobalRecordID"].to_numpy(), reused["GlobalRecordID"].to_numpy()):
        raise ValueError(f"{sample_name} order changed during reuse.")
    if not np.array_equal(sample["RecordID"].astype(str).to_numpy(), reused["RecordID"].astype(str).to_numpy()):
        raise ValueError(f"{sample_name} RecordID values changed during reuse.")
    if not np.array_equal(sample[TARGET_COLUMN].astype(int).to_numpy(), reused[TARGET_COLUMN].astype(int).to_numpy()):
        raise ValueError(f"{sample_name} target values changed during reuse.")
    return reused.reset_index(drop=True)


def _build_selected_case_meta(selected_cases: pd.DataFrame, test_data: pd.DataFrame) -> pd.DataFrame:
    required = {"GlobalRecordID", "RecordID", "case_type", "case_order", "selection_reason"}
    missing = required.difference(selected_cases.columns)
    if missing:
        raise ValueError(f"selected_cases.csv is missing columns: {sorted(missing)}")

    case_columns = ["GlobalRecordID", "case_type", "case_order", "selection_reason"]
    case_meta = selected_cases[case_columns].merge(test_data, on="GlobalRecordID", how="left", validate="one_to_one")
    if case_meta["RecordID"].isna().any():
        missing_ids = case_meta.loc[case_meta["RecordID"].isna(), "GlobalRecordID"].tolist()[:5]
        raise ValueError(f"selected_cases.csv contains ids absent from test feature data: {missing_ids}")
    return case_meta.reset_index(drop=True)


def _combine_explained_samples(
    global_meta: pd.DataFrame,
    selected_case_meta: pd.DataFrame,
    random_state: int,
) -> pd.DataFrame:
    global_part = global_meta.copy()
    global_part["is_global_sample"] = True
    global_part["is_selected_case"] = False
    global_part["case_type"] = ""
    global_part["case_order"] = np.nan
    global_part["selection_reason"] = ""

    selected_part = selected_case_meta.copy()
    selected_part["is_global_sample"] = False
    selected_part["is_selected_case"] = True

    combined = pd.concat([global_part, selected_part], ignore_index=True, sort=False)
    combined = combined.sort_values("is_selected_case", ascending=False)
    combined = combined.groupby("GlobalRecordID", as_index=False, sort=False).agg(_merge_duplicate_explained_rows)
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return combined


def _merge_duplicate_explained_rows(series: pd.Series):
    if series.name in {"is_global_sample", "is_selected_case"}:
        return bool(series.astype(bool).any())
    if series.name == "case_order":
        non_null = series.dropna()
        return float(non_null.iloc[0]) if not non_null.empty else np.nan
    if series.name in {"case_type", "selection_reason"}:
        non_empty = series.astype(str)
        non_empty = non_empty[non_empty != ""]
        return non_empty.iloc[0] if not non_empty.empty else ""
    return series.iloc[0]


def _explain_with_progress(
    explainer: Any,
    X: pd.DataFrame,
    record_ids: np.ndarray,
    y_true: np.ndarray,
    progress_every: int,
) -> list[Any]:
    results: list[Any] = []
    X = X.reset_index(drop=True)
    total = len(X)
    started = time.perf_counter()
    for idx, row in X.iterrows():
        results.append(explainer.explain_row(row, int(record_ids[idx]), int(y_true[idx])))
        completed = idx + 1
        if completed == 1 or completed == total or completed % progress_every == 0:
            elapsed = time.perf_counter() - started
            seconds_per_patient = elapsed / completed
            remaining = seconds_per_patient * (total - completed)
            print(
                f"Explained {completed}/{total} patients | "
                f"elapsed={elapsed / 60:.1f} min | eta={remaining / 60:.1f} min",
                flush=True,
            )
    return results


def _sample_size_warnings(previous_background: pd.DataFrame, previous_global: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    warnings = []
    if len(previous_background) != args.expected_background_size:
        warnings.append(
            f"Expected background size {args.expected_background_size}, got {len(previous_background)}. Reusing file anyway."
        )
    if len(previous_global) != args.expected_global_size:
        warnings.append(
            f"Expected global sample size {args.expected_global_size}, got {len(previous_global)}. Reusing file anyway."
        )
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)
    return warnings


def _parse_nsamples(value: str) -> int | str:
    if value == "auto":
        return value
    return int(value)


def clip_probabilities(probability: np.ndarray, eps: float = EPS) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=float), eps, 1.0 - eps)


def probability_to_logit(probability: np.ndarray, eps: float = EPS) -> np.ndarray:
    p = clip_probabilities(probability, eps)
    return np.log(p / (1.0 - p))


def prepare_platt_input(probability: np.ndarray, input_transform: str, eps: float = EPS) -> np.ndarray:
    if input_transform == "logit":
        x = probability_to_logit(probability, eps)
    elif input_transform == "probability":
        x = clip_probabilities(probability, eps)
    else:
        raise ValueError(f"Unsupported Platt input transform: {input_transform!r}")
    return x.reshape(-1, 1)


def prepare_beta_input(probability: np.ndarray, eps: float = EPS) -> np.ndarray:
    p = clip_probabilities(probability, eps)
    return np.column_stack([np.log(p), np.log1p(-p)])


def _add_kind_legend() -> None:
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#2F6B5F", label="values"),
        plt.Rectangle((0, 0), 1, 1, color="#C46A2B", label="process"),
    ]
    plt.legend(handles=handles, loc="lower right")


def _readme(diagnostics: dict[str, Any], summary: pd.DataFrame) -> str:
    row = summary.iloc[0]
    lines = [
        "# Values/process SHAP audit for mimic_catboost",
        "",
        "Этот эксперимент повторяет только второй этап предыдущего interpretability-запуска: global/test-sample SHAP на фиксированной подвыборке test-госпитализаций.",
        "Risk-bin анализ здесь не повторялся.",
        "",
        "## Что объясняется",
        "",
        "Объясняется финальная откалиброванная вероятность смерти:",
        "",
        "`CatBoost -> selected calibrator -> final calibrated probability`",
        "",
        f"Выбранный калибратор: `{diagnostics['selected_calibration_method']}`.",
        "",
        "## Что было переиспользовано",
        "",
        f"- Background sample: `{diagnostics['background_sample_path']}`",
        f"- Global test sample: `{diagnostics['global_sample_path']}`",
        f"- Selected TP/FN/TN/FP cases: `{diagnostics['selected_cases_path']}`",
        "",
        "Новые case studies не выбирались. Пациенты, участвовавшие в исследовании, были повторно использованы с использованием предыдущего артефакта выбора случаев. Поэтому их метки TP/FN/TN/FP соответствуют предыдущему протоколу выбора случаев. Эксперимент с текущими значениями/процессом не выполняет выбор нового порогового значения и не производит повторный выбор случаев.",
        "",
        "## Схема группировки",
        "",
        "SHAP был пересчитан заново с grouped masking по группам `values/process`.",
        "",
        "- `values`: агрегаты измеренных значений, например `mean`, `median`, `min`, `max`, `first`, `last`, `std`.",
        "- `process`: признаки процесса наблюдения, то есть `*_count` и `*_missing`.",
        "",
        "Это не постфактум-разделение старых SHAP values, а новый запуск KernelSHAP с новой схемой коалиций.",
        "",
        "## Основная сводка",
        "",
        f"- Number of features: `{diagnostics['number_of_features']}`",
        f"- Number of groups: `{diagnostics['number_of_groups']}`",
        f"- Values groups: `{diagnostics['number_of_values_groups']}`",
        f"- Process groups: `{diagnostics['number_of_process_groups']}`",
        f"- Background size: `{diagnostics['background_size']}`",
        f"- Global sample size: `{diagnostics['global_sample_size']}`",
        f"- Explained unique patients: `{diagnostics['explained_unique_patients']}`",
        f"- Process share on global100: `{float(row['process_share']):.4f}`",
        "",
        "## Diagnostics",
        "",
        f"- Max prediction consistency error: `{diagnostics['prediction_consistency']['max_abs_difference']:.6g}`",
        f"- Max additivity error: `{diagnostics['max_additivity_error']:.6g}`",
        f"- Selected JSON threshold: `{diagnostics['selected_json_threshold']}`",
        f"- Previous case-study threshold: `{diagnostics['case_study_threshold_used_previously']}`",
        "",
        "## Ограничения",
        "",
        "- Анализ не является причинной интерпретацией.",
        "- `values` и `process` внутри одной клинической переменной статистически связаны.",
        "- Высокий вклад process-признаков означает зависимость от процесса наблюдения, а не target leakage сам по себе.",
        "- KernelSHAP является приближённым методом и зависит от выбранного background distribution.",
        "",
    ]
    if diagnostics["warnings"]:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in diagnostics["warnings"])
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
