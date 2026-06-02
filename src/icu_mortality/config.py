from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PathsConfig:
    raw_data_root: Path
    artifacts_dir: Path = Path("artifacts")
    processed_dir: Path = Path("artifacts/processed")
    oof_dir: Path = Path("artifacts/oof")
    test_predictions_dir: Path = Path("artifacts/test_predictions")
    models_dir: Path = Path("artifacts/models")
    metrics_dir: Path = Path("artifacts/metrics")
    figures_dir: Path = Path("artifacts/figures")
    docs_dir: Path = Path("docs")
    logs_dir: Path = Path("artifacts/logs")


@dataclass(slots=True)
class CVConfig:
    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42
    catboost_eval_fraction: float = 0.1
    svm_meta_cv_splits: int = 5


@dataclass(slots=True)
class CommonFeaturesConfig:
    include_slope: bool = False
    force_rebuild: bool = False


@dataclass(slots=True)
class LogisticConfig:
    selection_metric: str = "auprc"
    param_grid: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "penalty": ["l1", "l2"],
            "C": [0.01, 0.1, 1.0, 10.0],
            "class_weight": [None, "balanced"],
        }
    )


@dataclass(slots=True)
class CatBoostConfig:
    selection_metric: str = "auprc"
    param_grid: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "depth": [4, 6],
            "learning_rate": [0.03, 0.1],
            "l2_leaf_reg": [3.0, 10.0],
        }
    )
    iterations: int = 600
    early_stopping_rounds: int = 50
    loss_function: str = "Logloss"


@dataclass(slots=True)
class SVMGLMConfig:
    selection_metric: str = "auprc"
    nus: tuple[float, ...] = (0.52, 0.52, 0.52, 0.56, 0.56, 0.56)
    gammas: tuple[float, ...] = (
        10 ** (-1.7),
        10 ** (-1.3),
        10 ** (-0.9),
        10 ** (-1.7),
        10 ** (-1.3),
        10 ** (-0.9),
    )
    degree: int = 2
    coef0: float = 1.0
    cache_size: int = 512


@dataclass(slots=True)
class CalibrationConfig:
    enabled: bool = True
    methods: list[str] = field(default_factory=lambda: ["none", "platt", "beta", "isotonic"])
    selection_metric: str = "brier"
    n_splits: int = 5
    random_state: int = 42
    platt_input: str = "probability"
    isotonic_out_of_bounds: str = "clip"
    epsilon: float = 1e-6
    prefer_simpler_if_delta_less_than: float = 0.0005


@dataclass(slots=True)
class ExperimentConfig:
    project_root: Path
    random_seed: int
    paths: PathsConfig
    cv: CVConfig = field(default_factory=CVConfig)
    common_features: CommonFeaturesConfig = field(default_factory=CommonFeaturesConfig)
    logistic: LogisticConfig = field(default_factory=LogisticConfig)
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)
    svm_glm: SVMGLMConfig = field(default_factory=SVMGLMConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)


def _merge_dataclass(default_obj: Any, payload: dict[str, Any]) -> Any:
    values = {}
    for field_name in default_obj.__dataclass_fields__:
        default_value = getattr(default_obj, field_name)
        if field_name not in payload:
            values[field_name] = default_value
            continue
        incoming = payload[field_name]
        if hasattr(default_value, "__dataclass_fields__"):
            values[field_name] = _merge_dataclass(default_value, incoming)
        else:
            values[field_name] = incoming
    return type(default_obj)(**values)


def load_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path).resolve()
    project_root = config_path.parent.parent
    payload = json.loads(config_path.read_text(encoding="utf-8"))

    default = ExperimentConfig(
        project_root=project_root,
        random_seed=42,
        paths=PathsConfig(raw_data_root=Path(payload["paths"]["raw_data_root"])),
    )
    merged = _merge_dataclass(default, payload)
    paths = merged.paths
    merged.paths = PathsConfig(
        raw_data_root=Path(paths.raw_data_root),
        artifacts_dir=project_root / Path(paths.artifacts_dir),
        processed_dir=project_root / Path(paths.processed_dir),
        oof_dir=project_root / Path(paths.oof_dir),
        test_predictions_dir=project_root / Path(paths.test_predictions_dir),
        models_dir=project_root / Path(paths.models_dir),
        metrics_dir=project_root / Path(paths.metrics_dir),
        figures_dir=project_root / Path(paths.figures_dir),
        docs_dir=project_root / Path(paths.docs_dir),
        logs_dir=project_root / Path(paths.logs_dir),
    )
    merged.project_root = project_root
    return merged
