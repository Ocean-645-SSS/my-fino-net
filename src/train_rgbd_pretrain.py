"""Train a local RGB-D visual initialization for the FINO-Net baseline.

This command deliberately trains only the 70% ``train`` partition from the
checked-in manifest.  Its output is a *bare* ``FinoNetRGBD`` encoder state
dictionary, not an author-released checkpoint and not a complete RGB-D-A
model.  The neighbouring provenance JSON records that distinction.
"""

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:  # Supports both ``python src/...`` and ``python -m src...``.
    from .fino_evaluation import split_indices_from_manifest
    from .fino_experiment_logging import load_fino_config
    from .fino_models import FinoNetRGBDClassifier
    from .fino_operation_data import OperationDataset, build_operation_records
except ImportError:  # pragma: no cover - exercised by script entry points.
    from fino_evaluation import split_indices_from_manifest
    from fino_experiment_logging import load_fino_config
    from fino_models import FinoNetRGBDClassifier
    from fino_operation_data import OperationDataset, build_operation_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    """Parse arguments without loading records or creating model weights."""
    parser = argparse.ArgumentParser(
        description="Train a local RGB-D encoder initialization for FINO-Net."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "paper_aligned_fino.json",
        help="Paper-aligned FINO JSON configuration (default: configs/paper_aligned_fino.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path for the bare local RGB-D encoder state_dict (.pth).",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """Set the random sources used by the local RGB-D pretraining command."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def apply_dataset_override(config: dict) -> dict:
    """Honor FINO_DATASET_ROOT in the same way as RGB-D-A training."""
    dataset_root = os.environ.get("FINO_DATASET_ROOT")
    if not dataset_root:
        return config

    root = Path(dataset_root)
    config = dict(config)
    config.update(
        {
            "img_path": root / "rgb_imgs",
            "depth_path": root / "depth_imgs",
            "audio_path": root / "audio",
        }
    )
    return config


def train_epoch(model, loader, optimizer, device) -> float:
    """Run one unweighted RGB-D binary-classification epoch."""
    model.train()
    total_loss = 0.0
    for images, _audio, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def provenance_path(output_path: Path) -> Path:
    """Return the sidecar JSON path for a saved encoder checkpoint."""
    return output_path.with_suffix(".provenance.json")


def save_encoder_with_provenance(
    encoder_state_dict,
    output_path: Path,
    *,
    config_path: Path,
    seed: int,
    split_manifest_path: Path,
    split_manifest_seed,
    train_samples: int,
    epochs: int,
) -> None:
    """Save a bare encoder checkpoint and an explicit local-training record."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder_state_dict, output_path)

    provenance = {
        "checkpoint_type": "self_trained_rgbd",
        "author_released_weight": False,
        "description": "Locally trained RGB-D visual encoder initialization for FINO-Net RGB-D-A.",
        "config_path": str(Path(config_path).resolve()),
        "seed": seed,
        "split": "train",
        "split_manifest_path": str(Path(split_manifest_path).resolve()),
        "split_manifest_seed": split_manifest_seed,
        "train_samples": train_samples,
        "epochs_completed": epochs,
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with provenance_path(output_path).open("w", encoding="utf-8") as file:
        json.dump(provenance, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv=None) -> None:
    args = parse_args(argv)
    config_path = args.config.resolve()
    config = apply_dataset_override(load_fino_config(config_path))
    seed = int(config.get("seed", 42))
    set_seed(seed)

    with Path(config["split_manifest_path"]).open(encoding="utf-8") as file:
        split_manifest = json.load(file)

    print("正在读取 FINO 操作级记录...")
    records = build_operation_records(config)
    train_indices, _evaluation_indices = split_indices_from_manifest(
        records.to_dict("records"), split_manifest
    )
    train_dataset = OperationDataset(records, train_indices, config, training=True)
    # OperationDataset owns a NumPy Generator separate from np.random.seed().
    train_dataset.rng = np.random.default_rng(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 0),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FinoNetRGBDClassifier(dropout_p=config["dropout_p"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 0.0),
    )

    print(f"使用设备: {device}; RGB-D 训练样本: {len(train_dataset)}")
    for epoch in range(1, config["n_epoch"] + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        print(f"[RGB-D pretrain] Epoch {epoch}/{config['n_epoch']}, Loss: {loss:.4f}")

    output_path = args.output.resolve()
    save_encoder_with_provenance(
        model.encoder.state_dict(),
        output_path,
        config_path=config_path,
        seed=seed,
        split_manifest_path=config["split_manifest_path"],
        split_manifest_seed=split_manifest.get("seed"),
        train_samples=len(train_dataset),
        epochs=config["n_epoch"],
    )
    print(f"已保存本地自训 RGB-D 初始化权重: {output_path}")
    print(f"权重来源说明: {provenance_path(output_path)}")


if __name__ == "__main__":
    main()
