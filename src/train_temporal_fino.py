"""Train FINO-Net on causally labelled short RGB-D/audio FAILURE windows.

This entry point deliberately does not replace ``train_autodl_0.py``.  That
script remains the operation-level reproduction baseline; this one reports
window-level normal/failure metrics using the manual ``start`` annotations.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from convlstm import ConvLSTM
from fino_evaluation import binary_classification_metrics, format_binary_metrics, split_indices_from_manifest
from fino_experiment_logging import append_run_summary
from fino_temporal_dataset import ACTION_NAMES, TemporalFinoDataset, discover_temporal_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("FINO_DATASET_ROOT", PROJECT_ROOT / "failnet_dataset")),
        help="FAILURE root containing rgb_imgs/, depth_imgs/, and audio/ (default: FINO_DATASET_ROOT or repo dataset)",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=PROJECT_ROOT / "splits" / "failure_70_30_seed42.json",
        help="Operation-level split manifest; sequences are split before their windows are created.",
    )
    parser.add_argument("--window-seconds", type=float, default=3.0)
    parser.add_argument("--window-stride-seconds", type=float, default=1.0)
    parser.add_argument("--n-sample-frames", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=224, help="Reserved for the fixed 224px FINO crop.")
    parser.add_argument("--depth-threshold", type=float, default=500.0)
    parser.add_argument("--depth-scale", type=float, default=2560.0)
    parser.add_argument("--audio-max-frames", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-flip", action="store_true", help="Disable the training-only horizontal flip.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "temporal_fino",
        help="Directory for this experiment's checkpoint and append-only history.",
    )
    args = parser.parse_args()
    if args.window_seconds <= 0 or args.window_stride_seconds <= 0:
        parser.error("--window-seconds and --window-stride-seconds must be positive")
    if args.n_sample_frames <= 0 or args.epochs <= 0 or args.batch_size <= 0:
        parser.error("frame count, epochs, and batch size must be positive")
    if args.img_size != 224:
        parser.error("the existing FINO-Net RGB-D encoder requires --img-size 224")
    return args


class FinoNetRGBD(nn.Module):
    """The paper's RGB-D ConvLSTM encoder, retained for a temporal window."""

    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.conv1 = nn.Conv2d(4, 64, 3)
        self.conv11 = nn.Conv2d(64, 64, 3)
        self.bn1 = nn.BatchNorm2d(64)
        self.bn11 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2)
        self.convlstm1 = ConvLSTM(64, [64], (3, 3), 1, batch_first=True)

        self.conv2 = nn.Conv2d(64, 128, 3)
        self.conv22 = nn.Conv2d(128, 128, 3)
        self.bn2 = nn.BatchNorm2d(128)
        self.bn22 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2)
        self.convlstm2 = ConvLSTM(128, [128], (3, 3), 1, batch_first=True)

        self.conv3 = nn.Conv2d(128, 128, 3)
        self.conv33 = nn.Conv2d(128, 128, 3)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn33 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, batch_first=True)
        self.relu = nn.ReLU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, steps, channels, height, width = values.shape
        values = values.view(batch * steps, channels, height, width)
        values = self.pool1(self.relu(self.bn11(self.conv11(self.relu(self.bn1(self.conv1(values)))))))
        values = F.dropout(values, self.dropout, training=self.training)
        values = values.view(batch, steps, 64, values.shape[-2], values.shape[-1])
        values = self.convlstm1(values)[0][0]

        batch, steps, channels, height, width = values.shape
        values = values.view(batch * steps, channels, height, width)
        values = self.pool2(self.relu(self.bn22(self.conv22(self.relu(self.bn2(self.conv2(values)))))))
        values = F.dropout(values, self.dropout, training=self.training)
        values = values.view(batch, steps, 128, values.shape[-2], values.shape[-1])
        values = self.convlstm2(values)[0][0]

        batch, steps, channels, height, width = values.shape
        values = values.view(batch * steps, channels, height, width)
        values = self.pool3(self.relu(self.bn33(self.conv33(self.relu(self.bn3(self.conv3(values)))))))
        values = F.dropout(values, self.dropout, training=self.training)
        values = values.view(batch, steps, 128, values.shape[-2], values.shape[-1])
        values = self.convlstm3(values)[0][0]
        return values[:, -1, :].view(batch, -1)


class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, (32, 20))
        self.conv2 = nn.Conv1d(64, 64, 32)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = values.unsqueeze(1)
        values = F.relu(self.conv1(values))
        values = values.squeeze(3)
        values = F.relu(self.conv2(values))
        return F.max_pool1d(values, values.size(2)).squeeze(2)


class TemporalFinonetRGBDA(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.rgbd = FinoNetRGBD(dropout)
        self.audio = AudioCNN()
        self.fc1 = nn.Linear(128 * 24 * 24 + 64, 1024)
        self.fc2 = nn.Linear(1024, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, rgbd: torch.Tensor, mfcc: torch.Tensor) -> torch.Tensor:
        visual_features = self.rgbd(rgbd)
        audio_features = self.audio(mfcc)
        features = torch.cat([visual_features, audio_features], dim=1)
        return self.fc2(self.dropout(F.relu(self.fc1(features))))


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    class_weight: torch.Tensor | None,
    device: torch.device,
    epoch: int,
    split_name: str,
) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels, predictions = [], []
    for batch_index, (rgbd, mfcc, target) in enumerate(loader):
        rgbd, mfcc, target = rgbd.to(device), mfcc.to(device), target.to(device)
        with torch.set_grad_enabled(training):
            output = model(rgbd, mfcc)
            loss = F.cross_entropy(output, target, weight=class_weight if training else None)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item()
        predictions.extend(output.argmax(dim=1).detach().cpu().tolist())
        labels.extend(target.detach().cpu().tolist())
        if training and batch_index % 10 == 0:
            print(f"  Batch {batch_index}/{len(loader)}, Loss: {loss.item():.4f}")
    metrics = binary_classification_metrics(labels, predictions)
    print(format_binary_metrics(split_name, epoch, total_loss / len(loader), metrics))
    return metrics


def _window_counts(dataset: TemporalFinoDataset) -> dict[int, int]:
    return {label: sum(window.label == label for window in dataset.windows) for label in (0, 1)}


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Reading and validating five action annotations...")
    records = discover_temporal_records(args.dataset_root, ACTION_NAMES)
    with args.split_manifest.open(encoding="utf-8") as file:
        manifest = json.load(file)
    train_indices, evaluation_indices = split_indices_from_manifest(records, manifest)

    dataset_options = dict(
        window_seconds=args.window_seconds,
        stride_seconds=args.window_stride_seconds,
        n_sample_frames=args.n_sample_frames,
        depth_threshold=args.depth_threshold,
        depth_scale=args.depth_scale,
        audio_max_frames=args.audio_max_frames,
    )
    train_dataset = TemporalFinoDataset(records, train_indices, training=True, flip=not args.no_flip, **dataset_options)
    evaluation_dataset = TemporalFinoDataset(records, evaluation_indices, training=False, flip=False, **dataset_options)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    evaluation_loader = DataLoader(evaluation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    train_counts = _window_counts(train_dataset)
    evaluation_counts = _window_counts(evaluation_dataset)
    confidence_counts: dict[str, int] = {}
    for record in records:
        if record["bag_label"] == 1:
            confidence = record["confidence"]
            confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1
    print(f"Operations: train={len(train_indices)}, evaluation={len(evaluation_indices)}")
    print(
        "Excluded low-confidence operations without a valid start: "
        f"train={len(train_dataset.excluded_record_keys)}, "
        f"evaluation={len(evaluation_dataset.excluded_record_keys)}"
    )
    print(
        "Excluded windows without aligned WAV coverage: "
        f"train={train_dataset.excluded_audio_window_count}, "
        f"evaluation={evaluation_dataset.excluded_audio_window_count}"
    )
    print(f"Windows: train={len(train_dataset)} {train_counts}, evaluation={len(evaluation_dataset)} {evaluation_counts}")
    print("Failure label policy: window end timestamp is at or after annotation start")
    print(f"Failure annotation confidence: {confidence_counts}")
    if not all(train_counts.values()):
        raise ValueError(f"Training split requires both normal and failure windows, got {train_counts}")

    class_weight = torch.tensor(
        [1.0 / train_counts[0], 1.0 / train_counts[1]], dtype=torch.float32, device=device
    )
    class_weight /= class_weight.sum()
    model = TemporalFinonetRGBDA(args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    started_at = datetime.now().astimezone()
    run_id = started_at.strftime("%Y%m%dT%H%M%S%z")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"temporal_fino_best_{run_id}.pth"
    best_epoch, best_metrics, best_f1 = None, None, -1.0
    final_metrics = None
    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        run_epoch(model, train_loader, optimizer, class_weight, device, epoch, "Train")
        final_metrics = run_epoch(model, evaluation_loader, None, None, device, epoch, "Evaluation")
        if final_metrics["weighted"]["f1"] > best_f1:
            best_epoch, best_metrics, best_f1 = epoch, final_metrics, final_metrics["weighted"]["f1"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best temporal model to {checkpoint_path} (weighted F1={best_f1:.4f})")

    finished_at = datetime.now().astimezone()
    append_run_summary(
        args.output_dir / "temporal_fino_run_history.csv",
        {
            "run_id": run_id,
            "started_at": started_at.isoformat(timespec="seconds"),
            "finished_at": finished_at.isoformat(timespec="seconds"),
            "device": str(device),
            "window_seconds": args.window_seconds,
            "window_stride_seconds": args.window_stride_seconds,
            "label_policy": "window_end_at_or_after_failure_start;low_without_valid_start_excluded;audio_offset_before_wav_duration",
            "train_operations": len(train_indices),
            "evaluation_operations": len(evaluation_indices),
            "train_excluded_low_confidence_operations": len(train_dataset.excluded_record_keys),
            "evaluation_excluded_low_confidence_operations": len(evaluation_dataset.excluded_record_keys),
            "train_excluded_unavailable_audio_windows": train_dataset.excluded_audio_window_count,
            "evaluation_excluded_unavailable_audio_windows": evaluation_dataset.excluded_audio_window_count,
            "train_windows": len(train_dataset),
            "evaluation_windows": len(evaluation_dataset),
            "train_normal_windows": train_counts[0],
            "train_failure_windows": train_counts[1],
            "evaluation_normal_windows": evaluation_counts[0],
            "evaluation_failure_windows": evaluation_counts[1],
            "confidence_high": confidence_counts.get("high", 0),
            "confidence_medium": confidence_counts.get("medium", 0),
            "confidence_low": confidence_counts.get("low", 0),
            "n_epoch_configured": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "best_epoch": best_epoch,
            "best_evaluation_weighted_precision": best_metrics["weighted"]["precision"],
            "best_evaluation_weighted_recall": best_metrics["weighted"]["recall"],
            "best_evaluation_weighted_f1": best_metrics["weighted"]["f1"],
            "final_evaluation_weighted_precision": final_metrics["weighted"]["precision"],
            "final_evaluation_weighted_recall": final_metrics["weighted"]["recall"],
            "final_evaluation_weighted_f1": final_metrics["weighted"]["f1"],
            "checkpoint_path": str(checkpoint_path),
        },
    )
    print(f"Temporal run history appended to {args.output_dir / 'temporal_fino_run_history.csv'}")
    print(f"Best evaluation weighted F1: {best_f1:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
