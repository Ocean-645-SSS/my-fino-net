"""总训练文件：
读取配置、训练RGB-D-A模型、在测试集上评估、保存最终检查点，并将运行摘要附加到历史记录中。
"""

import argparse
import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:  # Supports both ``python src/...`` and ``python -m src...``.
    from .fino_evaluation import binary_classification_metrics, format_binary_metrics, split_indices_from_manifest, split_training_validation
    from .fino_experiment_logging import append_run_summary, load_fino_config
    from .fino_models import FinonetRGBDA, load_rgbd_initialization
    from .fino_operation_data import build_operation_loaders, build_operation_records
except ImportError:  # pragma: no cover - exercised by script entry points.
    from fino_evaluation import binary_classification_metrics, format_binary_metrics, split_indices_from_manifest, split_training_validation
    from fino_experiment_logging import append_run_summary, load_fino_config
    from fino_models import FinonetRGBDA, load_rgbd_initialization
    from fino_operation_data import build_operation_loaders, build_operation_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "paper_aligned_fino.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the paper-aligned operation-level FINO RGB-D-A baseline."
    )
    #配置文件路径
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    #可选的已训练模型的checkpoint路径，用于初始化RGB-D-A模型
    parser.add_argument(
        "--rgbd-checkpoint",
        type=Path,
        help="Optional self-trained RGB-D encoder checkpoint used to initialize RGB-D-A.",
    )
    #覆盖配置中的随机种子
    parser.add_argument("--seed", type=int, help="Override the configuration seed.")
    #覆盖模型输出目录
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override the configuration output directory for checkpoints and run history.",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """固定随机性，尽量让统一配置下的实验结果具有可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_dataset_override(config: dict) -> dict:
    """通过环境变量修改数据集根目录"""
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


def train_epoch(model, loader, optimizer, epoch, device):
    """一个完整的epoch训练，使用交叉熵损失函数和Adam优化器。"""

    model.train()
    total_loss = 0.0
    all_predictions, all_labels = [], []
    for batch_index, (images, audio, labels) in enumerate(loader):
        #取出图像、音频数据传到CPU/GPU上进行训练
        images, audio, labels = images.to(device), audio.to(device), labels.to(device)
        #梯度清空
        optimizer.zero_grad()
        #向前传播，得到分类logits，计算预测错误的程度
        output = model(images, audio)
        #交叉熵计算损失，不用类别权重
        loss = F.cross_entropy(output, labels)
        #反向传播梯度：根据loss计算每个参数的梯度
        loss.backward()
        #根据梯度更新模型参数
        optimizer.step()

        #记录loss、预测类别和真实标签
        total_loss += loss.item()
        all_predictions.extend(output.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        if batch_index % 10 == 0:
            print(f"  Batch {batch_index}/{len(loader)}, Loss: {loss.item():.4f}")

    #获得二分类指标
    metrics = binary_classification_metrics(all_labels, all_predictions)
    print(format_binary_metrics("Train", epoch, total_loss / len(loader), metrics))
    return metrics


def evaluate_once(model, loader, device, split_name="Held-out test", epoch="final"):
    """一个完整的epoch评估，使用交叉熵损失函数。"""

    #推理模式（关闭dropout随机失活）
    model.eval()
    total_loss = 0.0
    all_predictions, all_labels = [], []
    with torch.no_grad(): #不计算梯度
        for images, audio, labels in loader:
            #把图像、音频数据和标签传到CPU/GPU上进行评估
            images, audio, labels = images.to(device), audio.to(device), labels.to(device)
            #前向传播，得到分类logits
            output = model(images, audio)
            #计算交叉熵损失
            total_loss += F.cross_entropy(output, labels).item()
            #记录预测类别和真实标签
            all_predictions.extend(output.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = binary_classification_metrics(all_labels, all_predictions)
    print(format_binary_metrics(split_name, epoch, total_loss / len(loader), metrics))
    return metrics


def build_run_paths(config: dict, output_override: Path | None) -> tuple[Path, Path]:
    """统一构建输出路径，包括检查点目录和运行历史记录文件路径"""
    output_dir = Path(output_override or config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    checkpoint_dir = output_dir / "checkpoints"
    return checkpoint_dir, output_dir / "fino_run_history.csv"


def main(argv=None):
    args = parse_args(argv)
    config_path = args.config.resolve()
    config = apply_dataset_override(load_fino_config(config_path))
    seed = args.seed if args.seed is not None else config["seed"]
    set_seed(seed)

    if config["test_evaluation"] != "final_epoch_only":
        raise ValueError("This runner only supports final_epoch_only test evaluation")
    if config["class_weighting"]:
        raise ValueError("This paper-aligned runner only supports unweighted cross entropy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir, history_path = build_run_paths(config, args.output_dir)
    print(f"使用设备: {device}")
    print(f"论文对齐配置: {config_path}")
    print("正在读取操作级数据...")

    #读取操作级数据记录
    records = build_operation_records(config)
    with Path(config["split_manifest_path"]).open(encoding="utf-8") as file:
        split_manifest = json.load(file)
    #划分数据集：训练集和测试集
    train_indices, test_indices = split_indices_from_manifest(records.to_dict("records"), split_manifest)
    print(f"训练集: {len(train_indices)} 条完整操作，测试集: {len(test_indices)} 条完整操作")
    validation_ratio = config.get("validation_ratio", 0)
    validation_loader = None
    if validation_ratio:
        train_indices, validation_indices = split_training_validation(
            records.to_dict("records"), train_indices, validation_ratio, seed
        )
        config = {**config, "deterministic_evaluation": True}
        _, validation_loader = build_operation_loaders(records, config, train_indices, validation_indices)
        print(f"内部划分：训练 {len(train_indices)}，验证 {len(validation_indices)}，测试 {len(test_indices)}")
        history_path = history_path.with_name("fino_validation_run_history.csv")
    train_loader, test_loader = build_operation_loaders(records, config, train_indices, test_indices)

    #创建FINO-Net RGB-D-A模型
    model = FinonetRGBDA(dropout_p=config["dropout_p"]).to(device)
    initialization_source = "random"
    #如果传入checkpoint路径，则加载RGB-D分支的参数进行初始化
    if args.rgbd_checkpoint:
        loaded_tensors = load_rgbd_initialization(model, args.rgbd_checkpoint)
        initialization_source = f"self_trained_rgbd:{Path(args.rgbd_checkpoint).resolve()}"
        print(f"已加载 {loaded_tensors} 个 RGB-D 初始化参数。")

    #Adam优化器，学习率和权重衰减从配置中读取
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    run_started_at = datetime.now().astimezone()
    run_id = run_started_at.strftime("%Y%m%dT%H%M%S%z")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"best_rgbda_{run_id}.pth"
    best_f1, best_epoch = -1.0, None
    if validation_loader is not None:
        split_path = checkpoint_dir / f"split_{run_id}.json"
        record_list = records.to_dict("records")
        split_path.write_text(json.dumps({
            "seed": seed, "validation_ratio": validation_ratio,
            **{name: [f"{record_list[i]['action']}/{record_list[i]['bag_no']}" for i in indices]
               for name, indices in (("train", train_indices), ("validation", validation_indices), ("test", test_indices))},
        }, indent=2), encoding="utf-8")
    #n次epoch循环调用train_epoch
    for epoch in range(1, config["n_epoch"] + 1):
        print(f"\n--- Epoch {epoch}/{config['n_epoch']} ---")
        training_metrics = train_epoch(model, train_loader, optimizer, epoch, device)
        if validation_loader is not None:
            validation_metrics = evaluate_once(model, validation_loader, device, "Validation", epoch)
            score = validation_metrics["weighted"]["f1"]
            append_run_summary(checkpoint_dir / f"epochs_{run_id}.csv", {
                "epoch": epoch, "train_f1": training_metrics["weighted"]["f1"], "validation_f1": score,
            })
            if score > best_f1:
                best_f1, best_epoch = score, epoch
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_f1": score,
                            "seed": seed, "config_path": str(config_path), "deterministic_evaluation": True,
                            "split_manifest_path": str(split_path)}, best_path)
                print(f"保存最佳模型：Epoch {epoch}, Validation F1={score:.4f}")

    if validation_loader is not None:
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["state_dict"])
        print(f"使用验证集最佳模型进行最终测试：Epoch {best_epoch}, Validation F1={best_f1:.4f}")
    #最终测试评估
    final_test_metrics = evaluate_once(model, test_loader, device)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"final_rgbda_{run_id}.pth"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "run_id": run_id,
            "config_path": str(config_path),
            "seed": seed,
            "initialization_source": initialization_source,
            "test_evaluation": config["test_evaluation"],
            "selected_epoch": best_epoch or config["n_epoch"],
            "selection_metric": "validation_weighted_f1" if validation_loader is not None else "final_epoch",
            "validation_f1": best_f1 if validation_loader is not None else None,
            "deterministic_evaluation": bool(validation_loader is not None),
        },
        checkpoint_path,
    )

    #写入运行记录
    run_finished_at = datetime.now().astimezone()
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    append_run_summary(
        history_path,
        {
            "run_id": run_id,
            "started_at": run_started_at.isoformat(timespec="seconds"),
            "finished_at": run_finished_at.isoformat(timespec="seconds"),
            "device": str(device),
            "config_path": str(config_path),
            "config_sha256": config_sha256,
            "seed": seed,
            "split_manifest_path": str(config["split_manifest_path"]),
            "test_evaluation": config["test_evaluation"],
            "initialization_source": initialization_source,
            "checkpoint_path": str(checkpoint_path),
            "train_samples": len(train_indices),
            "test_samples": len(test_indices),
            "n_epoch_configured": config["n_epoch"],
            "batch_size": config["batch_size"],
            "learning_rate": config["lr"],
            "test_weighted_precision": final_test_metrics["weighted"]["precision"],
            "test_weighted_recall": final_test_metrics["weighted"]["recall"],
            "test_weighted_f1": final_test_metrics["weighted"]["f1"],
        },
    )
    print(f"训练完成；最终模型：{checkpoint_path}")
    print(f"本次记录：{history_path}")


if __name__ == "__main__":
    main()
