from __future__ import annotations

TARGET_COLUMN = "In-hospital_death"
LEAKAGE_COLUMNS = ("SAPS-I", "SOFA", "Length_of_stay", "Survival")

STATIC_PARAMETERS = ("Age", "Gender", "Height", "ICUType", "Weight")

TIME_SERIES_PARAMETERS = (
    "Albumin",
    "ALP",
    "ALT",
    "AST",
    "Bilirubin",
    "BUN",
    "Cholesterol",
    "Creatinine",
    "DiasABP",
    "FiO2",
    "GCS",
    "Glucose",
    "HCO3",
    "HCT",
    "HR",
    "K",
    "Lactate",
    "MAP",
    "MechVent",
    "Mg",
    "Na",
    "NIDiasABP",
    "NIMAP",
    "NISysABP",
    "PaCO2",
    "PaO2",
    "Platelets",
    "RespRate",
    "SaO2",
    "SysABP",
    "Temp",
    "TroponinI",
    "TroponinT",
    "Urine",
    "WBC",
    "Weight",
    "pH",
)

COMMON_STATIC_RENAME = {"Weight": "Weight_admission"}
COMMON_AGGREGATIONS = ("median", "first", "last", "mean", "min", "max", "std", "count")

SVM_ARTICLE_DESCRIPTOR_PARAMETERS = ("Age", "Gender", "Height", "ICUType")
SVM_ARTICLE_MERGED_PARAMETERS = {
    "DiasABP_combined": ("DiasABP", "NIDiasABP"),
    "MAP_combined": ("MAP", "NIMAP"),
    "SysABP_combined": ("SysABP", "NISysABP"),
}
SVM_ARTICLE_DIRECT_TIME_SERIES = (
    "Albumin",
    "ALP",
    "ALT",
    "AST",
    "Bilirubin",
    "BUN",
    "Cholesterol",
    "Creatinine",
    "FiO2",
    "GCS",
    "Glucose",
    "HCO3",
    "HCT",
    "HR",
    "K",
    "Lactate",
    "Mg",
    "Na",
    "PaCO2",
    "PaO2",
    "Platelets",
    "RespRate",
    "SaO2",
    "Temp",
    "TroponinI",
    "TroponinT",
    "Urine",
    "WBC",
    "Weight",
    "pH",
)
SVM_ARTICLE_TIME_SERIES = (
    "Albumin",
    "ALP",
    "ALT",
    "AST",
    "Bilirubin",
    "BUN",
    "Cholesterol",
    "Creatinine",
    "DiasABP_combined",
    "FiO2",
    "GCS",
    "Glucose",
    "HCO3",
    "HCT",
    "HR",
    "K",
    "Lactate",
    "MAP_combined",
    "Mg",
    "Na",
    "PaCO2",
    "PaO2",
    "Platelets",
    "RespRate",
    "SaO2",
    "SysABP_combined",
    "Temp",
    "TroponinI",
    "TroponinT",
    "Urine",
    "WBC",
    "Weight",
    "pH",
    "CumUrine",
)
SVM_ARTICLE_PERIODS = ("p1", "p2")
SVM_ARTICLE_PERIOD_STATS = ("min", "mean", "max")


def get_svm_article_feature_names() -> list[str]:
    feature_names = ["Age", "Gender", "Height"]
    feature_names.extend([f"ICUType_{icu_type}" for icu_type in (1, 2, 3, 4)])
    for variable in SVM_ARTICLE_TIME_SERIES:
        for period in SVM_ARTICLE_PERIODS:
            for stat_name in SVM_ARTICLE_PERIOD_STATS:
                feature_names.append(f"{variable}_{period}_{stat_name}")
    return feature_names
