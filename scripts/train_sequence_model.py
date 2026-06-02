from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


EPS = 1e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train simple TCN or GRU-D on prepared ICU sequence arrays.")
    parser.add_argument("--data-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/sequence_dataset.npz"))
    parser.add_argument("--index-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/sequence_index.csv"))
    parser.add_argument("--metadata-path", type=Path, default=Path("artifacts/sequences/harmonized_48h_1h_last/metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sequence_models"))
    parser.add_argument("--model", choices=("tcn", "grud"), required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--hidden-size", type=int, default=96, help="GRU-D hidden size.")
    parser.add_argument("--tcn-channels", type=int, default=96)
    parser.add_argument("--tcn-blocks", type=int, default=5)
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument(
        "--tcn-input",
        choices=("values", "values_mask_delta"),
        default="values_mask_delta",
        help="Use filled values only, or concatenate values, observation mask and deltas.",
    )
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help="Disable BCEWithLogitsLoss pos_weight. By default pos_weight is computed on train only.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("val_auprc", "val_auroc", "val_brier"),
        default="val_auprc",
    )
    parser.add_argument(
        "--live-plot",
        action="store_true",
        help=(
            "Update training curves during training. In a Jupyter/DataSphere notebook this displays "
            "the plot inline; in a terminal it still updates training_curves_live.png."
        ),
    )
    parser.add_argument(
        "--plot-every",
        type=int,
        default=1,
        help="How often to refresh the live training plot, in epochs.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, mask: np.ndarray, delta: np.ndarray, y: np.ndarray, indices: np.ndarray) -> None:
        self.x = x
        self.mask = mask
        self.delta = delta
        self.y = y
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = self.indices[item]
        return {
            "x": torch.from_numpy(self.x[index]).float(),
            "mask": torch.from_numpy(self.mask[index]).float(),
            "delta": torch.from_numpy(self.delta[index]).float(),
            "y": torch.tensor(self.y[index], dtype=torch.float32),
            "index": torch.tensor(index, dtype=torch.long),
        }


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x) + self.downsample(x))


class TCNClassifier(nn.Module):
    def __init__(
        self,
        feature_count: int,
        channels: int,
        blocks: int,
        kernel_size: int,
        dropout: float,
        input_mode: str,
    ) -> None:
        super().__init__()
        self.input_mode = input_mode
        in_channels = feature_count if input_mode == "values" else feature_count * 3
        layers = []
        current_channels = in_channels
        for block_index in range(blocks):
            dilation = 2**block_index
            layers.append(TemporalBlock(current_channels, channels, kernel_size, dilation, dropout))
            current_channels = channels
        self.tcn = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "values_mask_delta":
            x = torch.cat([x, mask, delta / 48.0], dim=-1)
        x = x.transpose(1, 2)
        hidden = self.tcn(x)
        last_hidden = hidden[:, :, -1]
        return self.classifier(last_hidden).squeeze(-1)


class GRUDClassifier(nn.Module):
    def __init__(self, feature_count: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.feature_count = feature_count
        self.hidden_size = hidden_size
        self.gamma_x = nn.Linear(feature_count, feature_count)
        self.gamma_h = nn.Linear(feature_count, hidden_size)
        self.gru_cell = nn.GRUCell(feature_count * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        h = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
        for hour in range(x.shape[1]):
            x_t = x[:, hour, :]
            mask_t = mask[:, hour, :]
            delta_t = delta[:, hour, :] / 48.0

            gamma_x = torch.exp(-F.relu(self.gamma_x(delta_t)))
            gamma_h = torch.exp(-F.relu(self.gamma_h(delta_t)))
            x_hat = torch.where(mask_t > 0.5, x_t, gamma_x * x_t)
            h = gamma_h * h
            h = self.gru_cell(torch.cat([x_hat, mask_t], dim=-1), h)
        return self.classifier(self.dropout(h)).squeeze(-1)


def make_model(args: argparse.Namespace, feature_count: int) -> nn.Module:
    if args.model == "tcn":
        return TCNClassifier(
            feature_count=feature_count,
            channels=args.tcn_channels,
            blocks=args.tcn_blocks,
            kernel_size=args.tcn_kernel_size,
            dropout=args.dropout,
            input_mode=args.tcn_input,
        )
    if args.model == "grud":
        return GRUDClassifier(feature_count=feature_count, hidden_size=args.hidden_size, dropout=args.dropout)
    raise ValueError(args.model)


def safe_auroc(y_true: np.ndarray, probability: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, probability))


def find_best_threshold_min_se_ppv(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    thresholds = np.unique(probability)
    best = {"threshold": 0.5, "event1": -1.0, "sensitivity": 0.0, "ppv": 0.0}
    positives = y_true == 1
    for threshold in thresholds:
        predicted = probability >= threshold
        tp = int(np.sum(predicted & positives))
        fp = int(np.sum(predicted & ~positives))
        fn = int(np.sum(~predicted & positives))
        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        ppv = tp / (tp + fp) if (tp + fp) else 0.0
        score = min(sensitivity, ppv)
        if score > best["event1"]:
            best = {
                "threshold": float(threshold),
                "event1": float(score),
                "sensitivity": float(sensitivity),
                "ppv": float(ppv),
            }
    return best


def compute_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    probability = np.clip(probability, EPS, 1.0 - EPS)
    positive_rate = float(np.mean(y_true))
    result = {
        "auroc": safe_auroc(y_true, probability),
        "auprc": float(average_precision_score(y_true, probability)),
        "random_auprc": positive_rate,
        "auprc_lift": float(average_precision_score(y_true, probability) / positive_rate) if positive_rate > 0 else float("nan"),
        "brier": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
    }
    if threshold is not None:
        predicted = probability >= threshold
        positives = y_true == 1
        negatives = ~positives
        tp = int(np.sum(predicted & positives))
        fp = int(np.sum(predicted & negatives))
        tn = int(np.sum(~predicted & negatives))
        fn = int(np.sum(~predicted & positives))
        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else 0.0
        result.update(
            {
                "threshold": float(threshold),
                "event1": float(min(sensitivity, precision)),
                "sensitivity": float(sensitivity),
                "specificity": float(specificity),
                "precision": float(precision),
                "f1": float(f1),
            }
        )
    return result


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)
    losses: list[float] = []
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        delta = batch["delta"].to(device)
        y = batch["y"].to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask, delta)
        loss = criterion(logits, y)
        if is_train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        losses.append(float(loss.detach().cpu()) * len(y))
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(y.detach().cpu().numpy())
        indices.append(batch["index"].cpu().numpy())
    total = sum(len(chunk) for chunk in labels)
    mean_loss = sum(losses) / max(total, 1)
    return mean_loss, np.concatenate(probabilities), np.concatenate(labels).astype(int), np.concatenate(indices)


def is_improvement(history_row: dict[str, float], best_value: float | None, metric: str) -> bool:
    value = history_row[metric]
    if best_value is None:
        return True
    if metric == "val_brier":
        return value < best_value
    return value > best_value


def save_predictions(path: Path, index_df: pd.DataFrame, indices: np.ndarray, probability: np.ndarray) -> None:
    output = index_df.iloc[indices][["Source", "RecordID", "GlobalRecordID", "subject_id", "Split", "In-hospital_death"]].copy()
    output["probability"] = probability
    output.to_csv(path, index=False)


def plot_history(
    history: pd.DataFrame,
    output_dir: Path,
    filename: str = "training_curves.png",
    show_inline: bool = False,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["val_auroc"], label="val AUROC")
    axes[1].plot(history["epoch"], history["val_auprc"], label="val AUPRC")
    axes[1].set_title("Validation ranking metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(history["epoch"], history["val_brier"], label="val Brier")
    axes[2].set_title("Validation Brier")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=160)
    if show_inline:
        try:
            from IPython.display import clear_output, display

            clear_output(wait=True)
            display(fig)
        except Exception:
            pass
    plt.close(fig)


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

    train_indices = np.where(split == "train")[0]
    val_indices = np.where(split == "val")[0]
    test_indices = np.where(split == "test")[0]
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError("Prepared dataset must contain train and val splits.")

    train_dataset = SequenceDataset(x, mask, delta, y, train_indices)
    val_dataset = SequenceDataset(x, mask, delta, y, val_indices)
    test_dataset = SequenceDataset(x, mask, delta, y, test_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = make_model(args, feature_count=x.shape[2]).to(device)
    if args.no_pos_weight:
        pos_weight = None
    else:
        n_pos = int(y[train_indices].sum())
        n_neg = int(len(train_indices) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = vars(args).copy()
    config.update(
        {
            "device_resolved": str(device),
            "input_shape": list(x.shape),
            "train_size": int(len(train_indices)),
            "val_size": int(len(val_indices)),
            "test_size": int(len(test_indices)),
            "train_positive_rate": float(np.mean(y[train_indices])),
            "val_positive_rate": float(np.mean(y[val_indices])),
            "test_positive_rate": float(np.mean(y[test_indices])) if len(test_indices) else None,
            "pos_weight": float(pos_weight.item()) if pos_weight is not None else None,
            "metadata_summary": {
                "hours": metadata.get("hours"),
                "feature_count": len(metadata.get("feature_names", [])),
                "dynamic_variables": metadata.get("dynamic_variables", []),
                "static_features": metadata.get("static_features", []),
            },
        }
    )
    (output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    best_value: float | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows: list[dict[str, float]] = []
    best_val_probability: np.ndarray | None = None
    best_val_indices: np.ndarray | None = None

    for epoch in range(1, args.epochs + 1):
        train_loss, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        with torch.no_grad():
            val_loss, val_probability, val_y, val_epoch_indices = run_epoch(model, val_loader, criterion, device)
        val_metrics = compute_metrics(val_y, val_probability)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
            "val_brier": val_metrics["brier"],
            "val_log_loss": val_metrics["log_loss"],
        }
        history_rows.append(row)
        if args.live_plot and (epoch == 1 or epoch % max(args.plot_every, 1) == 0):
            plot_history(
                pd.DataFrame(history_rows),
                output_dir,
                filename="training_curves_live.png",
                show_inline=True,
            )
        metric_value = row[args.selection_metric]
        if is_improvement(row, best_value, args.selection_metric):
            best_value = metric_value
            best_epoch = epoch
            epochs_without_improvement = 0
            best_val_probability = val_probability.copy()
            best_val_indices = val_epoch_indices.copy()
            torch.save(model.state_dict(), output_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        print(
            f"epoch={epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"val_auroc={val_metrics['auroc']:.4f} val_auprc={val_metrics['auprc']:.4f} "
            f"val_brier={val_metrics['brier']:.5f}"
        )
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}.")
            break

    history = pd.DataFrame(history_rows)
    history.to_csv(output_dir / "history.csv", index=False)
    plot_history(history, output_dir)

    try:
        state_dict = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        val_loss, val_probability, val_y, val_indices_out = run_epoch(model, val_loader, criterion, device)
        test_loss, test_probability, test_y, test_indices_out = run_epoch(model, test_loader, criterion, device)

    threshold_info = find_best_threshold_min_se_ppv(val_y, val_probability)
    val_metrics = compute_metrics(val_y, val_probability, threshold=threshold_info["threshold"])
    test_metrics = compute_metrics(test_y, test_probability, threshold=threshold_info["threshold"]) if len(test_y) else {}
    val_metrics["loss"] = float(val_loss)
    test_metrics["loss"] = float(test_loss) if len(test_y) else float("nan")

    save_predictions(output_dir / "val_predictions.csv", index_df, val_indices_out, val_probability)
    if len(test_y):
        save_predictions(output_dir / "test_predictions.csv", index_df, test_indices_out, test_probability)

    summary = {
        "model": args.model,
        "best_epoch": int(best_epoch),
        "selection_metric": args.selection_metric,
        "best_selection_value": float(best_value) if best_value is not None else None,
        "threshold_selected_on_validation": threshold_info,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
