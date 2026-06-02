from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from icu_mortality.evaluation.calibration import apply_calibrator
from icu_mortality.features.common import get_common_model_columns
from icu_mortality.features.specs import TARGET_COLUMN
from icu_mortality.features.svm_article import build_article_feature_matrix
from icu_mortality.interpretability.grouped_shap import (
    GroupedKernelShapExplainer,
    build_article_feature_groups,
    build_common_feature_groups,
    case_studies_markdown,
    enrich_case_studies,
    global_importance_dataframe,
    results_to_patient_dataframe,
    save_case_plot,
    save_feature_groups,
    save_global_importance_plot,
    select_case_studies,
    stratified_sample,
)
from icu_mortality.utils.io import ensure_directory, save_dataframe, save_json


SUPPORTED_MODELS = ("logistic", "catboost", "svm_glm", "svm_common_glm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grouped KernelSHAP for final mortality probabilities.")
    parser.add_argument("--model-name", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--features-path", type=Path, default=PROJECT_ROOT / "artifacts" / "processed" / "common_features.parquet")
    parser.add_argument("--long-data-path", type=Path, default=PROJECT_ROOT / "artifacts" / "processed" / "long_measurements.parquet")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--test-predictions", type=Path, default=None)
    parser.add_argument("--calibration-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "calibration")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "interpretability")
    parser.add_argument("--background-size", type=int, default=200)
    parser.add_argument("--explained-size", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--nsamples", default="128", help="KernelSHAP nsamples value; integer or 'auto'.")
    parser.add_argument("--target-output", default="final_probability", choices=("final_probability",))
    parser.add_argument("--disable-calibration", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_directory(args.output_dir / args.model_name)
    common_df = pd.read_parquet(args.features_path)
    dev_df = common_df[common_df["Set"].isin(["A", "B"])].reset_index(drop=True)
    test_df = common_df[common_df["Set"] == "C"].reset_index(drop=True)

    model_path = args.model_path or _default_model_path(args.model_name)
    model = joblib.load(model_path)
    calibrator, calibration_info = _load_selected_calibrator(
        args.calibration_dir,
        args.model_name,
        disable=args.disable_calibration,
    )
    threshold = calibration_info.get("threshold")

    background_meta = stratified_sample(dev_df, TARGET_COLUMN, args.background_size, args.random_state)
    explained_meta = stratified_sample(test_df, TARGET_COLUMN, args.explained_size, args.random_state)

    if args.model_name == "svm_glm":
        if not args.long_data_path.exists():
            raise FileNotFoundError(args.long_data_path)
        long_df = pd.read_parquet(args.long_data_path)
        background_X = build_article_feature_matrix(
            long_df,
            background_meta["RecordID"].to_numpy(dtype=int),
            model.base_model_.normalizer,
        ).reset_index(drop=True)
        explained_X = build_article_feature_matrix(
            long_df,
            explained_meta["RecordID"].to_numpy(dtype=int),
            model.base_model_.normalizer,
        ).reset_index(drop=True)
        feature_groups = build_article_feature_groups(list(explained_X.columns))
        model_fn = _article_svm_probability_fn(model, calibrator)
    else:
        feature_columns = _common_feature_columns_for_model(model, dev_df)
        background_X = background_meta[feature_columns].reset_index(drop=True)
        explained_X = explained_meta[feature_columns].reset_index(drop=True)
        feature_groups = build_common_feature_groups(feature_columns)
        model_fn = _predict_proba_probability_fn(model, calibrator, feature_columns)

    nsamples = _parse_nsamples(args.nsamples)
    explainer = GroupedKernelShapExplainer(
        model_fn=model_fn,
        background=background_X,
        feature_groups=feature_groups,
        nsamples=nsamples,
    )
    results = explainer.explain(
        explained_X,
        record_ids=explained_meta["RecordID"].to_numpy(dtype=int),
        y_true=explained_meta[TARGET_COLUMN].to_numpy(dtype=int),
    )

    group_names = explainer.group_names
    patient_df = results_to_patient_dataframe(results, group_names)
    importance = global_importance_dataframe(args.model_name, patient_df, group_names)
    case_df = enrich_case_studies(select_case_studies(patient_df, threshold=threshold), group_names)

    save_dataframe(
        background_meta[["RecordID", TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "true_label"}),
        output_dir / "background_record_ids.csv",
    )
    save_dataframe(
        explained_meta[["RecordID", TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "true_label"}),
        output_dir / "explained_record_ids.csv",
    )
    save_feature_groups(output_dir / "feature_groups.json", feature_groups)
    save_dataframe(importance, output_dir / "global_grouped_shap_importance.csv")
    save_global_importance_plot(importance, output_dir / "global_grouped_shap_top20.png")
    save_dataframe(patient_df, output_dir / "patient_grouped_shap_values.csv")
    save_dataframe(case_df, output_dir / "case_studies.csv")
    (output_dir / "case_studies_summary.md").write_text(case_studies_markdown(case_df), encoding="utf-8")
    for _, row in case_df.iterrows():
        save_case_plot(
            row,
            group_names,
            output_dir / f"case_{row['case_type']}_{int(row['RecordID'])}.png",
        )

    test_prediction_check = _prediction_consistency_check(
        args=args,
        record_ids=explained_meta["RecordID"].to_numpy(dtype=int),
        predictions=patient_df["predicted_probability"].to_numpy(dtype=float),
    )
    diagnostics = {
        "model_name": args.model_name,
        "target_output": args.target_output,
        "background_size": int(len(background_meta)),
        "explained_size": int(len(explained_meta)),
        "number_of_groups": int(len(group_names)),
        "number_of_features": int(explained_X.shape[1]),
        "positive_rate_background": float(background_meta[TARGET_COLUMN].mean()),
        "positive_rate_explained": float(explained_meta[TARGET_COLUMN].mean()),
        "mean_prediction_background": float(np.mean(model_fn(background_X))),
        "mean_prediction_explained": float(patient_df["predicted_probability"].mean()),
        "max_additivity_error": float(patient_df["additivity_error"].max()),
        "mean_additivity_error": float(patient_df["additivity_error"].mean()),
        "calibration": calibration_info,
        "prediction_consistency_check": test_prediction_check,
        "nsamples": nsamples,
    }
    save_json(output_dir / "diagnostics.json", diagnostics)
    save_json(
        output_dir / "config.json",
        {
            "model_name": args.model_name,
            "model_path": str(model_path),
            "features_path": str(args.features_path),
            "long_data_path": str(args.long_data_path),
            "calibration_dir": str(args.calibration_dir),
            "background_size": args.background_size,
            "explained_size": args.explained_size,
            "random_state": args.random_state,
            "nsamples": nsamples,
            "target_output": args.target_output,
        },
    )
    print(f"Interpretability artifacts saved to: {output_dir}")
    print(f"Max additivity error: {diagnostics['max_additivity_error']:.6g}")


def _default_model_path(model_name: str) -> Path:
    if model_name == "svm_common_glm":
        return PROJECT_ROOT / "artifacts" / "svm_common_space" / "models" / "svm_common_glm.joblib"
    return PROJECT_ROOT / "artifacts" / "models" / f"{model_name}.joblib"


def _default_test_predictions_path(model_name: str) -> Path:
    if model_name == "svm_common_glm":
        return PROJECT_ROOT / "artifacts" / "svm_common_space" / "test_predictions" / "svm_common_glm_set_c_predictions.csv"
    return PROJECT_ROOT / "artifacts" / "test_predictions" / f"{model_name}_set_c_predictions.csv"


def _load_selected_calibrator(calibration_dir: Path, model_name: str, disable: bool) -> tuple[Any | None, dict[str, Any]]:
    if disable:
        return None, {"selected_method": "disabled", "used": False}
    model_calibration_dir = calibration_dir / model_name
    selected_path = model_calibration_dir / "selected_calibration.json"
    calibrator_path = model_calibration_dir / "calibrator.joblib"
    if not selected_path.exists() or not calibrator_path.exists():
        return None, {"selected_method": "not_found", "used": False}
    info = json.loads(selected_path.read_text(encoding="utf-8"))
    info["used"] = True
    return joblib.load(calibrator_path), info


def _common_feature_columns_for_model(model: Any, dev_df: pd.DataFrame) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return get_common_model_columns(dev_df)


def _predict_proba_probability_fn(
    model: Any,
    calibrator: Any | None,
    feature_columns: list[str],
) -> Any:
    def predict(X: pd.DataFrame) -> np.ndarray:
        probabilities = np.asarray(model.predict_proba(X[feature_columns])[:, 1], dtype=float)
        return apply_calibrator(calibrator, probabilities) if calibrator is not None else probabilities

    return predict


def _article_svm_probability_fn(model: Any, calibrator: Any | None) -> Any:
    def predict(X: pd.DataFrame) -> np.ndarray:
        outputs = [
            np.asarray(svm_model.decision_function(X), dtype=float)
            for svm_model in model.base_model_.svm_models
        ]
        sorted_outputs = np.sort(np.column_stack(outputs), axis=1)
        design = sm.add_constant(sorted_outputs, prepend=True, has_constant="add")
        probabilities = np.asarray(model.meta_model_.predict(design), dtype=float)
        return apply_calibrator(calibrator, probabilities) if calibrator is not None else probabilities

    return predict


def _prediction_consistency_check(
    args: argparse.Namespace,
    record_ids: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    path = args.test_predictions or _default_test_predictions_path(args.model_name)
    calibrated_path = args.calibration_dir / args.model_name / "calibrated_test_predictions.csv"
    if not args.disable_calibration and calibrated_path.exists():
        path = calibrated_path
        prediction_column = "calibrated_probability"
    else:
        prediction_column = "probability"
    if not path.exists():
        return {"available": False, "path": str(path)}
    reference = pd.read_csv(path)
    reference = reference[reference["RecordID"].isin(record_ids)]
    merged = pd.DataFrame({"RecordID": record_ids, "current_probability": predictions}).merge(
        reference[["RecordID", prediction_column]],
        on="RecordID",
        how="left",
    )
    diff = np.abs(merged["current_probability"].to_numpy(dtype=float) - merged[prediction_column].to_numpy(dtype=float))
    return {
        "available": True,
        "path": str(path),
        "prediction_column": prediction_column,
        "n_checked": int(len(merged)),
        "max_abs_difference": float(np.nanmax(diff)),
        "mean_abs_difference": float(np.nanmean(diff)),
    }


def _parse_nsamples(value: str) -> int | str:
    if value == "auto":
        return value
    return int(value)


if __name__ == "__main__":
    main()
