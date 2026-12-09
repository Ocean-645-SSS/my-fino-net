"""读取每个完整操作的RGB、深度、音频、bag_label，
并将它们作为PyTorch数据集和DataLoader返回。"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:  # Supports both ``python src/...`` and ``import src...``.
    from .fino_experiment_logging import parse_manual_onset
    from .fino_preprocessing import load_depth_crop, normalize_depth, pad_mfcc, select_frame_indices
except ImportError:  # pragma: no cover - exercised by script entry points.
    from fino_experiment_logging import parse_manual_onset
    from fino_preprocessing import load_depth_crop, normalize_depth, pad_mfcc, select_frame_indices


CROP_BOX = (220, 160, 444, 384) #固定裁剪区域

#两种预处理协议
PAPER_NOTEBOOK = "paper_notebook" #复现论文版：对深度每一帧独立归一化
STABLE_LOCAL = "stable_local" #训练稳定性：对深度固定尺度归一化

def build_operation_records(config: dict) -> Any:
    """按照配置的图像、深度和音频根目录遍历数据集，读取annotation.txt文件"""
    import pandas as pd

    image_root = Path(config["img_path"])
    depth_root = Path(config["depth_path"])
    audio_root = Path(config["audio_path"])
    data = []
    id_counter = 0

    for action_directory in sorted(path for path in image_root.iterdir() if path.is_dir()):
        annotation_path = action_directory / "annotation.txt"
        annotation_df = pd.read_csv(annotation_path)
        annotation_df["name"] = annotation_df["name"].astype(int)

        for bag_directory in sorted(
            (path for path in action_directory.iterdir() if path.is_dir() and path.name.isdigit()),
            key=lambda path: int(path.name),
        ):
            bag_no = int(bag_directory.name)
            matching_rows = annotation_df[annotation_df["name"] == bag_no]
            if matching_rows.empty:
                continue
            row = matching_rows.iloc[0]
            bag_label = int(row["label"])
            fail_timestamp, confidence = parse_manual_onset(
                row.get("start"), row.get("confidence", "not_available")
            )

            image_paths = sorted(bag_directory.glob("*.png"))
            timestamp_paths = sorted(bag_directory.glob("*.txt"))
            bag_content = []
            for image_path, timestamp_path in zip(image_paths, timestamp_paths):
                """读取 RGB .png 与同名时间戳 .txt
                找到对应深度图 .tiff
                计算深度图均值 depth_avg，后续用于筛掉无效帧
                根据人工标注的失败开始时间 start，给每一帧生成 img_label
                    操作标签为失败、且该帧时间不早于失败开始时间 → 1
                    否则 → 0
                找到对应 .wav 音频后，汇总成一条操作级记录"""
                timestamp = float(timestamp_path.read_text(encoding="utf-8"))
                depth_path = depth_root / action_directory.name / bag_directory.name / f"{image_path.stem}.tiff"
                with Image.open(depth_path) as depth_image:
                    depth_average = float(np.mean(depth_image))
                bag_content.append(
                    {
                        "img_id": image_path.name,
                        "timestamp": timestamp,
                        "img_path": str(image_path),
                        "img_label": int(
                            bag_label == 1
                            and fail_timestamp is not None
                            and timestamp >= fail_timestamp
                        ),
                        "depth_path": str(depth_path),
                        "depth_avg": depth_average,
                    }
                )

            audio_path = audio_root / action_directory.name / f"{bag_no}.wav"
            if audio_path.is_file():
                data.append(
                    {
                        "unique_id": id_counter,
                        "action": action_directory.name,
                        "bag_no": bag_no,
                        "bag_label": bag_label, #整体是否失败
                        "failure_onset": fail_timestamp,
                        "confidence": confidence,
                        "bag_content": bag_content, #操作所有帧的路径、时间、标签、深度平均值
                        "audio_path": str(audio_path),
                    }
                )
                id_counter += 1

    return pd.DataFrame.from_records(data)


class OperationDataset(Dataset):
    """PyTorch Dataset实现：
    把一次操作的多模态输入转化为模型输入张量，返回 RGB-D图像张量、MFCC音频张量、bag_label。"""

    def __init__(self, records, indices, config: dict, training: bool):
        self.data = records.iloc[indices].reset_index(drop=True)
        self.config = config
        self.training = training
        self.protocol = config.get("preprocessing_protocol", STABLE_LOCAL)
        if self.protocol not in {STABLE_LOCAL, PAPER_NOTEBOOK}:
            raise ValueError(f"Unknown preprocessing_protocol: {self.protocol}")
        self.rng = np.random.default_rng() if training else None
        self.rgb_transform = self._build_stable_rgb_transform()

    def __len__(self):
        return len(self.data)

    def _build_stable_rgb_transform(self):
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def _get_frame_indices(self, frames):
        random_sampling = self.training or (self.protocol == PAPER_NOTEBOOK and not self.config.get("deterministic_evaluation", False))
        rng = self.rng if self.training else np.random.default_rng()
        return select_frame_indices(
            frames,
            depth_threshold=self.config["depth_thresh"],
            n_sample_frames=self.config["n_sample_frames"],
            training=random_sampling,
            rng=rng,
        )

    def load_mfcc(self, wav_path):
        # Keep optional audio dependencies out of module import so record
        # construction and CLI help remain usable in a lightweight environment.
        import librosa
        from scipy.io import wavfile

        sample_rate, samples = wavfile.read(wav_path)
        if samples.ndim > 1:
            mfcc = librosa.feature.mfcc(y=samples[:, 0].astype(np.float32), sr=sample_rate).T
        else:
            mfcc = librosa.feature.mfcc(y=samples.astype(np.float32), sr=sample_rate).T
        return torch.from_numpy(pad_mfcc(mfcc, self.config["audio_max_frames"]))

    def _paper_color_transform(self):
        if not self.config.get("jitter", True):
            return None
        color_jitter = transforms.ColorJitter(
            brightness=self.config.get("j_brightness", 0.2),
            contrast=self.config.get("j_contrast", 0.2),
            saturation=self.config.get("j_saturation", 0.2),
            hue=self.config.get("j_hue", 0.2),
        )
        params = transforms.ColorJitter.get_params(
            color_jitter.brightness,
            color_jitter.contrast,
            color_jitter.saturation,
            color_jitter.hue,
        )
        # Older torchvision returns a callable; newer versions return sampled
        # order and factors. Reuse one sample across all frames and modalities.
        if callable(params):
            return params
        order, brightness, contrast, saturation, hue = params

        def apply_color(image):
            for transform_id in order:
                if transform_id == 0 and brightness is not None:
                    image = TF.adjust_brightness(image, brightness)
                elif transform_id == 1 and contrast is not None:
                    image = TF.adjust_contrast(image, contrast)
                elif transform_id == 2 and saturation is not None:
                    image = TF.adjust_saturation(image, saturation)
                elif transform_id == 3 and hue is not None:
                    image = TF.adjust_hue(image, hue)
            return image

        return apply_color

    def _load_paper_image(self, path, horizontal_flip, color_transform, is_depth):
        with Image.open(path) as source:
            image = source.crop(CROP_BOX)
            if is_depth:
                depth_array = np.asarray(image, dtype=np.float32)
                maximum = float(depth_array.max())
                if maximum > 0:
                    depth_array = depth_array / maximum
                image = Image.fromarray(np.uint8(depth_array * 255))
            else:
                image = image.convert("RGB")
            if horizontal_flip:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if color_transform is not None:
                image = color_transform(image)
            return transforms.ToTensor()(image)

    def _load_stable_pair(self, frame, horizontal_flip):
        with Image.open(frame["img_path"]) as source:
            rgb_image = source.crop(CROP_BOX).convert("RGB")
        depth_values = load_depth_crop(frame["depth_path"], CROP_BOX)
        rgb = self.rgb_transform(rgb_image)
        depth = torch.from_numpy(
            normalize_depth(depth_values, self.config["depth_scale"])
        ).unsqueeze(0)
        depth = (depth - 0.5) / 0.5
        if horizontal_flip:
            rgb = torch.flip(rgb, [2])
            depth = torch.flip(depth, [2])
        return torch.cat([rgb, depth], dim=0)

    def __getitem__(self, index):
        record = self.data.iloc[index]
        frames = record["bag_content"]
        frame_indices = self._get_frame_indices(frames)

        if self.protocol == PAPER_NOTEBOOK:
            flip_rng = self.rng if self.training else np.random.default_rng()
            augment = self.training or not self.config.get("deterministic_evaluation", False)
            horizontal_flip = bool(flip_rng.integers(2)) if augment and self.config.get("flip", True) else False
            color_transform = self._paper_color_transform() if augment else None
            image_batch = torch.stack(
                [
                    torch.cat(
                        [
                            self._load_paper_image(frames[i]["img_path"], horizontal_flip, color_transform, False),
                            self._load_paper_image(frames[i]["depth_path"], horizontal_flip, color_transform, True),
                        ],
                        dim=0,
                    )
                    for i in frame_indices
                ]
            )
        else:
            horizontal_flip = self.training and self.config.get("flip", True) and bool(self.rng.integers(2))
            #前三通道是RGB，第四通道是深度
            image_batch = torch.stack(
                [self._load_stable_pair(frames[i], horizontal_flip) for i in frame_indices]
            )

        #返回 RGB-D图像张量、MFCC音频张量、bag_label
        return image_batch, self.load_mfcc(record["audio_path"]), int(record["bag_label"])


def build_operation_loaders(records, config: dict, train_indices, evaluation_indices):
    """根据训练集和评估索引构造两个 PyTorch DataLoader"""
    train_dataset = OperationDataset(records, train_indices, config, training=True)
    evaluation_dataset = OperationDataset(records, evaluation_indices, config, training=False)
    return (
        DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=config.get("num_workers", 0),
        ),
        DataLoader(
            evaluation_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config.get("num_workers", 0),
        ),
    )
