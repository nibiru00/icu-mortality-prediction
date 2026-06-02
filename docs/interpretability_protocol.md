# Interpretability Protocol

## Target

The primary interpretation target is the final reported probability:

```text
P(In-hospital death)
```

If a post-hoc calibrator was selected on development OOF predictions, explanations are computed for:

```text
model -> selected calibrator -> final probability
```

If the selected calibration method is `none`, explanations are computed for the original model probability.

## Why Grouped KernelSHAP

The project contains heterogeneous model families:

- Logistic Regression with preprocessing
- CatBoost
- SVM+GLM cascade
- Common-space SVM+GLM

For a clinician-facing explanation, the output should be explained at the clinical-variable group level rather than at the level of hundreds of engineered aggregate columns. For example, all `Lactate_*` aggregates are treated as one group.

Grouped masking is used directly inside KernelSHAP:

- group included: all columns in the group are taken from the explained patient;
- group excluded: all columns in the group are replaced by values from the background patient.

This is preferable to independent masking of 343 individual features followed by post-hoc aggregation, because it avoids splitting one clinical variable into inconsistent partial coalitions.

## Background and Explained Patients

Background patients are sampled from `set_A + set_B` only. `set_C` is not used as SHAP background.

Explained patients are sampled from `set_C`, using a fixed stratified random sample. This sample is used for global importance and case studies.

Default parameters:

- background size: `200`
- explained size: `200`
- random seed: `42`

For quick checks, smaller values can be used.

## Model-Specific Notes

### Logistic Regression

The main explanation uses grouped KernelSHAP for the full final probability pipeline. Coefficients/odds ratios may be saved separately later as a technical logit-space interpretation, but they are not the primary clinician-facing explanation.

### CatBoost

The implemented primary path uses grouped KernelSHAP for final probability. This is robust to the external Platt calibrator selected for the current CatBoost run. TreeSHAP in raw CatBoost space is not used as the primary explanation because it would not explain the final externally calibrated probability.

### SVM+GLM

The SVM+GLM pipeline is interpreted as a black box:

```text
article-style features -> 6 SVM decision scores -> sorting -> GLM/probit -> optional calibrator -> final probability
```

GLM coefficients are not treated as clinical feature importance because the GLM sees sorted SVM scores, not clinical variables.

For the article-style SVM, SHAP groups are built over the article-style normalized aggregate feature space. This explains the final trained SVM+GLM model in its actual model-input representation. It is not a raw time-series attribution method.

## Outputs

For each model:

```text
artifacts/interpretability/<model_name>/
```

Expected files:

- `config.json`
- `diagnostics.json`
- `background_record_ids.csv`
- `explained_record_ids.csv`
- `feature_groups.json`
- `global_grouped_shap_importance.csv`
- `global_grouped_shap_top20.png`
- `patient_grouped_shap_values.csv`
- `case_studies.csv`
- `case_studies_summary.md`
- `case_<case_type>_<RecordID>.png`

## Diagnostics

The script saves:

- number of features and groups
- background/explained positive rates
- mean predicted probabilities
- SHAP additivity errors
- prediction consistency check against saved test predictions

The additivity check verifies:

```text
base_value + sum(group_SHAP_values) ≈ final_probability
```

## Limitations

- SHAP values are not causal effects.
- KernelSHAP is approximate unless run with exhaustive coalitions.
- Results depend on the background distribution.
- Grouped masking can still create hybrid patients.
- Correlated clinical groups can share or redistribute attribution.
- Interpretations are specific to the trained PhysioNet 2012 pipeline and may not transfer to another ICU population.
