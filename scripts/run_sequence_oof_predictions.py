from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_sequence_model import (  # noqa: E402
    GRUDClassifier,
    SequenceDataset,
    TCNClassifier,
    compute_metrics,
    find_best_threshold_min_se_ppv,
    plot_history,
    resolve_device,
    run_epoch,
    seed_everything,
)


DATASET_SOURCES = {
    "physionet": ("physionet",),
    "mimic": ("mimic",),
    "harmonized": ("physionet", "mimic"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate strict group-aware OOF predictions for sequence models. "
            "Designed for GPU/DataSphere runs after hyperparameters are fixed."
        )
    )
    parser.add_argument("--data-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz"))
    parser.add_argument("--index-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv"))
    parser.add_argument("--split-metadata-path", type=Path, default=Path("artifacts/harmonized_classical/splits/harmonized_split.csv"))
    parser.add_argument("--params-root", type=Path, default=Path("artifacts/sequence_models"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sequence_oof"))
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASET_SOURCES), default=["physionet", "mimic", "harmonized"])
    parser.add_argument("--models", nargs="+", choices=("tcn", "grud"), default=["tcn", "grud"])
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    parser.add_argument("--batch-size-override", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-fold-models", action="store_true")
    return parser.parse_args()


def load_index(index_path: Path, split_metadata_path: Path) -> pd.DataFrame:
    index_df = pd.read_csv(index_path)
    split_df = pd.read_csv(split_metadata_path)
    metadata_cols = ["Source", "RecordID", "ICUType"]
    if "ICUType" in split_df.columns and "ICUType" not in index_df.columns:
        index_df = index_df.merge(split_df[metadata_cols], on=["Source", "RecordID"], how="left", validate="one_to_one")
    if "ICUType" not in index_df.columns:
        index_df["ICUType"] = np.nan
    return index_df


def load_model_config(params_root: Path, dataset: str, model: str) -> dict[str, Any]:
    config_path = params_root / dataset / model / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing fixed hyperparameter config: {config_path}. "
            "Run/tune the sequence model first, then use this OOF script."
        )
    return json.loads(config_path.read_text(encoding="utf-8"))


def subset_indices(index_df: pd.DataFrame, dataset: str, split_values: tuple[str, ...]) -> np.ndarray:
    sources = DATASET_SOURCES[dataset]
    mask = index_df["Source"].isin(sources) & index_df["Split"].isin(split_values)
    return np.flatnonzero(mask.to_numpy())


def make_group_labels(index_df: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
    rows = index_df.iloc[indices]
    return (rows["Source"].astype(str) + "_" + rows["subject_id"].astype(str)).to_numpy()


def make_stratification_labels(index_df: pd.DataFrame, indices: np.ndarray, n_splits: int) -> np.ndarray:
    rows = index_df.iloc[indices].copy()
    y = rows["In-hospital_death"].astype(int).astype(str)
    source = rows["Source"].astype(str)
    icu = rows["ICUType"].fillna("missing").astype(str)

    candidates = [
        y + "__" + source + "__" + icu,
        y + "__" + source,
        y,
    ]
    for labels in candidates:
        counts = labels.value_counts()
        if not counts.empty and int(counts.min()) >= n_splits:
            return labels.to_numpy()
    return y.to_numpy()


def split_group_stratified(
    index_df: pd.DataFrame,
    indices: np.ndarray,
    n_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y_labels = make_stratification_labels(index_df, indices, n_splits=n_splits)
    groups = make_group_labels(index_df, indices)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []
    for train_pos, valid_pos in splitter.split(np.zeros(len(indices)), y_labels, groups=groups):
        splits.append((indices[train_pos], indices[valid_pos]))
    return splits


def make_model_from_config(config: dict[str, Any], model_name: str, feature_count: int) -> nn.Module:
    if model_name == "tcn":
        return TCNClassifier(
            feature_count=feature_count,
            channels=int(config.get("tcn_channels", 64)),
            blocks=int(config.get("tcn_blocks", 2)),
            kernel_size=int(config.get("tcn_kernel_size", 2)),
            dropout=float(config.get("dropout", 0.5)),
            input_mode=str(config.get("tcn_input", "values_mask_delta")),
        )
    if model_name == "grud":
        return GRUDClassifier(
            feature_count=feature_count,
            hidden_size=int(config.get("hidden_size", 64)),
            dropout=float(config.get("dropout", 0.5)),
        )
    raise ValueError(model_name)


def make_loader(
    x: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        SequenceDataset(x, mask, delta, y, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )


def train_with_internal_validation(
    x: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    index_df: pd.DataFrame,
    train_indices: np.ndarray,
    model_name: str,
    model_config: dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    inner_splits: int,
    epochs: int,
    patience: int,
    random_state: int,
    output_dir: Path,
    fold_name: str,
) -> tuple[nn.Module, pd.DataFrame]:
    inner_train, inner_valid = split_group_stratified(
        index_df=index_df,
        indices=train_indices,
        n_splits=inner_splits,
        random_state=random_state,
    )[0]
    model = make_model_from_config(model_config, model_name, feature_count=x.shape[2]).to(device)
    no_pos_weight = bool(model_config.get("no_pos_weight", False))
    if no_pos_weight:
        pos_weight = None
    else:
        n_pos = int(y[inner_train].sum())
        n_neg = int(len(inner_train) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config.get("lr", 1e-3)),
        weight_decay=float(model_config.get("weight_decay", 1e-4)),
    )
    train_loader = make_loader(x, mask, delta, y, inner_train, batch_size, num_workers, device, shuffle=True)
    valid_loader = make_loader(x, mask, delta, y, inner_valid, batch_size, num_workers, device, shuffle=False)

    best_value = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        with torch.no_grad():
            valid_loss, valid_probability, valid_y, _ = run_epoch(model, valid_loader, criterion, device)
        valid_auprc = float(average_precision_score(valid_y, valid_probability))
        valid_auroc = float(roc_auc_score(valid_y, valid_probability)) if len(np.unique(valid_y)) > 1 else float("nan")
        valid_brier = float(brier_score_loss(valid_y, np.clip(valid_probability, 1e-7, 1 - 1e-7)))
        row = {
            "fold": fold_name,
            "epoch": epoch,
            "train_loss": float(train_loss),
            "inner_valid_loss": float(valid_loss),
            "inner_valid_auroc": valid_auroc,
            "inner_valid_auprc": valid_auprc,
            "inner_valid_brier": valid_brier,
        }
        history_rows.append(row)
        if valid_auprc > best_value:
            best_value = valid_auprc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(
            f"{fold_name} epoch={epoch:03d} train_loss={train_loss:.5f} "
            f"inner_val_auprc={valid_auprc:.4f} inner_val_auroc={valid_auroc:.4f}"
        )
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"No best state captured for {fold_name}.")
    model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
    history = pd.DataFrame(history_rows)
    history.to_csv(output_dir / f"{fold_name}_history.csv", index=False)
    try:
        plot_history(
            history.rename(
                columns={
                    "inner_valid_loss": "val_loss",
                    "inner_valid_auroc": "val_auroc",
                    "inner_valid_auprc": "val_auprc",
                    "inner_valid_brier": "val_brier",
                }
            ),
            output_dir,
            filename=f"{fold_name}_training_curves.png",
            show_inline=False,
        )
    except Exception:
        pass
    return model, history


def predict_probabilities(
    model: nn.Module,
    x: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    criterion = nn.BCEWithLogitsLoss()
    loader = make_loader(x, mask, delta, y, indices, batch_size, num_workers, device, shuffle=False)
    model.eval()
    with torch.no_grad():
        _, probability, _, out_indices = run_epoch(model, loader, criterion, device)
    ordered = np.empty(len(indices), dtype=np.float32)
    position = {int(index): pos for pos, index in enumerate(indices)}
    for source_pos, global_index in enumerate(out_indices):
        ordered[position[int(global_index)]] = probability[source_pos]
    return ordered, out_indices


def save_prediction_frame(
    path: Path,
    index_df: pd.DataFrame,
    indices: np.ndarray,
    probabilities: np.ndarray,
    probability_column: str,
) -> pd.DataFrame:
    output = index_df.iloc[indices][
        ["Source", "GlobalRecordID", "RecordID", "subject_id", "Split", "In-hospital_death", "ICUType"]
    ].copy()
    output[probability_column] = probabilities
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    return output


def run_dataset_model(
    dataset: str,
    model_name: str,
    args: argparse.Namespace,
    arrays: dict[str, np.ndarray],
    index_df: pd.DataFrame,
    device: torch.device,
) -> None:
    seed_everything(args.seed)
    output_dir = args.output_dir / dataset / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config = load_model_config(args.params_root, dataset, model_name)
    epochs = int(args.epochs_override or model_config.get("epochs", 80))
    patience = int(args.patience_override or model_config.get("patience", 12))
    batch_size = int(args.batch_size_override or model_config.get("batch_size", 256))

    x = arrays["x"]
    mask = arrays["mask"]
    delta = arrays["delta"]
    y = arrays["y"]
    dev_indices = subset_indices(index_df, dataset, ("train", "val"))
    test_indices = subset_indices(index_df, dataset, ("test",))
    if len(dev_indices) == 0 or len(test_indices) == 0:
        raise ValueError(f"Empty dev/test split for dataset={dataset}.")

    oof = np.zeros(len(dev_indices), dtype=np.float32)
    outer_splits = split_group_stratified(index_df, dev_indices, args.outer_splits, args.seed)
    fold_summaries = []
    for fold_idx, (train_indices, valid_indices) in enumerate(outer_splits, start=1):
        fold_name = f"fold_{fold_idx}"
        print(
            f"[{dataset}/{model_name}] {fold_name}: train={len(train_indices)} valid={len(valid_indices)} "
            f"groups_train={len(np.unique(make_group_labels(index_df, train_indices)))}"
        )
        model, history = train_with_internal_validation(
            x=x,
            mask=mask,
            delta=delta,
            y=y,
            index_df=index_df,
            train_indices=train_indices,
            model_name=model_name,
            model_config=model_config,
            device=device,
            batch_size=batch_size,
            num_workers=args.num_workers,
            inner_splits=args.inner_splits,
            epochs=epochs,
            patience=patience,
            random_state=args.seed + fold_idx,
            output_dir=output_dir,
            fold_name=fold_name,
        )
        valid_probabilities, _ = predict_probabilities(
            model, x, mask, delta, y, valid_indices, batch_size, args.num_workers, device
        )
        dev_position = {int(index): pos for pos, index in enumerate(dev_indices)}
        for local_pos, global_index in enumerate(valid_indices):
            oof[dev_position[int(global_index)]] = valid_probabilities[local_pos]
        if args.save_fold_models:
            torch.save(model.state_dict(), output_dir / f"{fold_name}_model.pt")
        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_size": int(len(train_indices)),
                "valid_size": int(len(valid_indices)),
                "best_inner_valid_auprc": float(history["inner_valid_auprc"].max()),
                "epochs_run": int(history["epoch"].max()),
            }
        )

    threshold_info = find_best_threshold_min_se_ppv(y[dev_indices], oof)
    dev_metrics = compute_metrics(y[dev_indices], oof, threshold=threshold_info["threshold"])
    oof_frame = save_prediction_frame(output_dir / "oof_predictions.csv", index_df, dev_indices, oof, "oof_probability")

    print(f"[{dataset}/{model_name}] training final model on full development pool.")
    final_model, final_history = train_with_internal_validation(
        x=x,
        mask=mask,
        delta=delta,
        y=y,
        index_df=index_df,
        train_indices=dev_indices,
        model_name=model_name,
        model_config=model_config,
        device=device,
        batch_size=batch_size,
        num_workers=args.num_workers,
        inner_splits=args.inner_splits,
        epochs=epochs,
        patience=patience,
        random_state=args.seed + 999,
        output_dir=output_dir,
        fold_name="final",
    )
    test_probabilities, _ = predict_probabilities(
        final_model, x, mask, delta, y, test_indices, batch_size, args.num_workers, device
    )
    test_metrics = compute_metrics(y[test_indices], test_probabilities, threshold=threshold_info["threshold"])
    test_frame = save_prediction_frame(output_dir / "test_predictions.csv", index_df, test_indices, test_probabilities, "probability")
    flat_oof_dir = args.output_dir / "oof"
    flat_test_dir = args.output_dir / "test_predictions"
    flat_oof_dir.mkdir(parents=True, exist_ok=True)
    flat_test_dir.mkdir(parents=True, exist_ok=True)
    oof_frame.to_csv(flat_oof_dir / f"{dataset}_{model_name}_oof_predictions.csv", index=False)
    test_frame.to_csv(flat_test_dir / f"{dataset}_{model_name}_test_predictions.csv", index=False)
    torch.save(final_model.state_dict(), output_dir / "final_model.pt")

    config_payload = {
        "dataset": dataset,
        "model": model_name,
        "fixed_model_config": model_config,
        "outer_splits": args.outer_splits,
        "inner_splits": args.inner_splits,
        "epochs": epochs,
        "patience": patience,
        "batch_size": batch_size,
        "device": str(device),
        "group_definition": "Source + subject_id",
        "stratification_preference": "target + Source + ICUType, fallback target + Source, fallback target",
        "dev_size": int(len(dev_indices)),
        "test_size": int(len(test_indices)),
        "fold_summaries": fold_summaries,
        "threshold_selected_on_oof": threshold_info,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(fold_summaries).to_csv(output_dir / "fold_summaries.csv", index=False)
    pd.DataFrame([{"stage": "dev_oof", **dev_metrics}, {"stage": "test", **test_metrics}]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )
    print(json.dumps({"dataset": dataset, "model": model_name, "dev_metrics": dev_metrics, "test_metrics": test_metrics}, indent=2))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    data = np.load(args.data_path, allow_pickle=False)
    arrays = {
        "x": data["x"].astype(np.float32),
        "mask": data["mask"].astype(np.float32),
        "delta": data["delta"].astype(np.float32),
        "y": data["y"].astype(np.int64),
    }
    index_df = load_index(args.index_path, args.split_metadata_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        for model_name in args.models:
            run_dataset_model(dataset, model_name, args, arrays, index_df, device)


if __name__ == "__main__":
    main()
