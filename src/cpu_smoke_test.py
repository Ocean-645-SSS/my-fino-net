"""Small CPU pipeline check; not a paper-aligned training entry point."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .fino_models import AudioCNN, FinoNetRGBD
except ImportError:
    from fino_models import AudioCNN, FinoNetRGBD


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CpuSmokeModel(nn.Module):
    """Reuse encoder implementations with a separate, small fusion head."""

    def __init__(self):
        super().__init__()
        self.rgbd = FinoNetRGBD(dropout_p=0.4)
        self.audio = AudioCNN()
        self.head = nn.Sequential(nn.Linear(128 + 64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, images, audio):
        visual = self.rgbd(images).reshape(images.shape[0], 128, -1).mean(dim=2)
        return self.head(torch.cat((visual, self.audio(audio)), dim=1))


def real_samples(config_path):
    try:
        from .fino_operation_data import OperationDataset, build_operation_records
        from .fino_evaluation import split_indices_from_manifest
    except ImportError:
        from fino_operation_data import OperationDataset, build_operation_records
        from fino_evaluation import split_indices_from_manifest

    # This separate entry point intentionally bypasses paper-only validation.
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    for key in ("img_path", "depth_path", "audio_path", "split_manifest_path"):
        path = Path(config[key])
        config[key] = path if path.is_absolute() else PROJECT_ROOT / path
    dataset_root = os.environ.get("FINO_DATASET_ROOT")
    if dataset_root:
        root = Path(dataset_root)
        config.update(img_path=root / "rgb_imgs", depth_path=root / "depth_imgs", audio_path=root / "audio")
    config.update(n_sample_frames=2, audio_max_frames=128)
    print("Reading real operation records...", flush=True)
    records = build_operation_records(config)
    manifest = json.loads(config["split_manifest_path"].read_text(encoding="utf-8"))
    train_indices, test_indices = split_indices_from_manifest(records.to_dict("records"), manifest)
    if not train_indices or not test_indices:
        raise ValueError("Both train and test splits must contain operations")

    def load_one(indices, training):
        dataset = OperationDataset(records, indices[:1], config, training=training)
        images, audio, label = dataset[0]
        images = F.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
        return images.unsqueeze(0), audio.unsqueeze(0), torch.tensor([label], dtype=torch.long)

    return load_one(train_indices, True), load_one(test_indices, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/paper_aligned_fino.json")
    parser.add_argument("--synthetic", action="store_true", help="Check model only with random inputs; skip dataset/audio loading")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("CPU smoke test: batch=1, frames=2, image=64x64, MFCC=128x20", flush=True)
    print("Reduced fusion head; no checkpoints or paper experiment results are saved.", flush=True)
    if args.synthetic:
        def sample(label):
            return torch.rand(1, 2, 4, 64, 64), torch.randn(1, 128, 20), torch.tensor([label])
        train_sample, test_sample = sample(0), sample(1)
    else:
        train_sample, test_sample = real_samples(args.config)
    model = CpuSmokeModel().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    model.train()
    print("Running one forward/backward/optimizer step...", flush=True)
    images, audio, labels = train_sample
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images, audio), labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Non-finite gradients")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print(f"Training step passed, loss={loss.item():.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        images, audio, labels = test_sample
        logits = model(images, audio)
        eval_loss = F.cross_entropy(logits, labels)
        if logits.shape != (1, 2) or not torch.isfinite(eval_loss):
            raise RuntimeError("Invalid evaluation output")
    print(f"Evaluation passed, loss={eval_loss.item():.6f}, prediction={logits.argmax(1).item()}, label={labels.item()}", flush=True)
    print("PASS (synthetic model check)" if args.synthetic else "PASS (real-data reduced CPU pipeline)", flush=True)


if __name__ == "__main__":
    main()
