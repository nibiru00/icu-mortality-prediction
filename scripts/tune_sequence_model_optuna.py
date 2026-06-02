from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from train_sequence_model import (
    GRUDClassifier,
    SequenceDataset,
    TCNClassifier,
    compute_metrics,
    find_best_threshold_min_se_ppv,
    resolve_device,
    run_epoch,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna tuning for TCN/GRU-D sequence models.")
    parser.add_argument("--data-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz"))
    parser.add_argument("--index-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv"))
    parser.add_argument("--metadata-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sequence_models_optuna"))
    parser.add_argument("--model", choices=("tcn", "grud"), required=True)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--study-name",
        default=None,
        help="Optuna study name. Defaults to sequence_<model>.",
    )
    parser.add_argument(
        "--storage",
        default=None,
        help="Optional Optuna storage, e.g. sqlite:///artifacts/sequence_models_optuna/tcn.db.",
    )
    parser.add_argument(
        "--direction",
        choices=("maximize",),
        default="maximize",
        help="Currently fixed to maximize validation AUPRC.",
    )
    return parser.parse_args()


def make_trial_model(trial: optuna.Trial, model_name: str, feature_count: int) -> tuple[nn.Module, dict[str, Any]]:
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 3e-3, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    use_pos_weight = trial.suggest_categorical("use_pos_weight", [False, True])

    params: dict[str, Any] = {
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "use_pos_weight": use_pos_weight,
    }
    if model_name == "tcn":
        channels = trial.suggest_categorical("tcn_channels", [32, 64, 96, 128])
        blocks = trial.suggest_int("tcn_blocks", 2, 5)
        kernel_size = trial.suggest_categorical("tcn_kernel_size", [2, 3, 5])
        input_mode = trial.suggest_categorical("tcn_input", ["values", "values_mask_delta"])
        params.update(
            {
                "tcn_channels": channels,
                "tcn_blocks": blocks,
                "tcn_kernel_size": kernel_size,
                "tcn_input": input_mode,
            }
        )
        model = TCNClassifier(
            feature_count=feature_count,
            channels=channels,
            blocks=blocks,
            kernel_size=kernel_size,
            dropout=dropout,
            input_mode=input_mode,
        )
    elif model_name == "grud":
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 96, 128])
        params.update({"hidden_size": hidden_size})
        model = GRUDClassifier(feature_count=feature_count, hidden_size=hidden_size, dropout=dropout)
    else:
        raise ValueError(model_name)
    return model, params


def evaluate_trial(
    model: nn.Module,
    params: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_train: np.ndarray,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[float, dict[str, Any]]:
    if params["use_pos_weight"]:
        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    else:
        pos_weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])

    best_auprc = -np.inf
    best_row: dict[str, Any] = {}
    epochs_without_improvement = 0
    for epoch in range(1, max_epochs + 1):
        train_loss, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        with torch.no_grad():
            val_loss, probability, y_val, _ = run_epoch(model, val_loader, criterion, device)
        auprc = float(average_precision_score(y_val, probability))
        auroc = float(roc_auc_score(y_val, probability)) if len(np.unique(y_val)) > 1 else float("nan")
        brier = float(brier_score_loss(y_val, np.clip(probability, 1e-7, 1 - 1e-7)))
        if auprc > best_auprc:
            best_auprc = auprc
            best_row = {
                "best_epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_auprc": auprc,
                "val_auroc": auroc,
                "val_brier": brier,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    best_row["epochs_run"] = epoch
    best_row["pos_weight"] = float(pos_weight.item()) if pos_weight is not None else None
    return best_auprc, best_row


def build_loaders(
    x: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader, np.ndarray, np.ndarray, np.ndarray]:
    train_indices = np.where(split == "train")[0]
    val_indices = np.where(split == "val")[0]
    test_indices = np.where(split == "test")[0]
    train_loader = DataLoader(
        SequenceDataset(x, mask, delta, y, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        SequenceDataset(x, mask, delta, y, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        SequenceDataset(x, mask, delta, y, test_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    return train_loader, val_loader, test_loader, train_indices, val_indices, test_indices


def final_fit_and_evaluate(
    model_name: str,
    best_params: dict[str, Any],
    x: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
    index_df: pd.DataFrame,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
    max_epochs: int,
    patience: int,
) -> dict[str, Any]:
    seed_everything(seed)
    train_loader, val_loader, test_loader, train_indices, _, _ = build_loaders(
        x, mask, delta, y, split, batch_size, num_workers, device
    )
    if model_name == "tcn":
        model = TCNClassifier(
            feature_count=x.shape[2],
            channels=int(best_params["tcn_channels"]),
            blocks=int(best_params["tcn_blocks"]),
            kernel_size=int(best_params["tcn_kernel_size"]),
            dropout=float(best_params["dropout"]),
            input_mode=str(best_params["tcn_input"]),
        )
    else:
        model = GRUDClassifier(
            feature_count=x.shape[2],
            hidden_size=int(best_params["hidden_size"]),
            dropout=float(best_params["dropout"]),
        )
    model = model.to(device)
    _, final_info = evaluate_trial(
        model=model,
        params=best_params,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train=y[train_indices],
        device=device,
        max_epochs=max_epochs,
        patience=patience,
    )
    torch.save(model.state_dict(), output_dir / "best_model_refit.pt")

    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    with torch.no_grad():
        _, val_probability, y_val, val_indices_out = run_epoch(model, val_loader, criterion, device)
        _, test_probability, y_test, test_indices_out = run_epoch(model, test_loader, criterion, device)
    threshold = find_best_threshold_min_se_ppv(y_val, val_probability)["threshold"]
    val_metrics = compute_metrics(y_val, val_probability, threshold=threshold)
    test_metrics = compute_metrics(y_test, test_probability, threshold=threshold)

    def save_predictions(path: Path, indices: np.ndarray, probability: np.ndarray) -> None:
        pred = index_df.iloc[indices][["Source", "RecordID", "GlobalRecordID", "subject_id", "Split", "In-hospital_death"]].copy()
        pred["probability"] = probability
        pred.to_csv(path, index=False)

    save_predictions(output_dir / "val_predictions_refit.csv", val_indices_out, val_probability)
    save_predictions(output_dir / "test_predictions_refit.csv", test_indices_out, test_probability)
    return {
        "refit_info": final_info,
        "threshold_selected_on_validation": threshold,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    output_dir = args.output_dir / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data_path, allow_pickle=False)
    x = data["x"].astype(np.float32)
    mask = data["mask"].astype(np.float32)
    delta = data["delta"].astype(np.float32)
    y = data["y"].astype(np.int64)
    split = data["split"].astype(str)
    index_df = pd.read_csv(args.index_path)
    metadata = json.loads(args.metadata_path.read_text(encoding="utf-8")) if args.metadata_path.exists() else {}

    train_loader, val_loader, _, train_indices, _, _ = build_loaders(
        x, mask, delta, y, split, args.batch_size, args.num_workers, device
    )
    trial_rows: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        seed_everything(args.seed + trial.number)
        model, params = make_trial_model(trial, args.model, feature_count=x.shape[2])
        model = model.to(device)
        score, best_row = evaluate_trial(
            model=model,
            params=params,
            train_loader=train_loader,
            val_loader=val_loader,
            y_train=y[train_indices],
            device=device,
            max_epochs=args.max_epochs,
            patience=args.patience,
        )
        row = {"trial": trial.number, **params, **best_row}
        trial_rows.append(row)
        pd.DataFrame(trial_rows).to_csv(output_dir / "trials_live.csv", index=False)
        print(json.dumps(row, ensure_ascii=False))
        return score

    study_name = args.study_name or f"sequence_{args.model}"
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=args.storage,
        load_if_exists=bool(args.storage),
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(output_dir / "optuna_trials.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(output_dir / "trial_metrics.csv", index=False)
    best_params = dict(study.best_params)
    best_summary = {
        "model": args.model,
        "best_value_val_auprc": float(study.best_value),
        "best_params": best_params,
        "n_trials": args.n_trials,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "device": str(device),
        "data_shape": list(x.shape),
        "metadata_summary": {
            "hours": metadata.get("hours"),
            "feature_count": len(metadata.get("feature_names", [])),
        },
        "note": "Hyperparameters selected only on validation AUPRC; test is evaluated once after refit.",
    }
    (output_dir / "best_params.json").write_text(json.dumps(best_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    final_summary = final_fit_and_evaluate(
        model_name=args.model,
        best_params=best_params,
        x=x,
        mask=mask,
        delta=delta,
        y=y,
        split=split,
        index_df=index_df,
        output_dir=output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
    )
    (output_dir / "final_refit_metrics.json").write_text(
        json.dumps({**best_summary, **final_summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({**best_summary, **final_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
