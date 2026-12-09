"""FINO模型：RGB-D ConvLSTM分支+Audio CNN分支+融合二分类头
整体数据流：
RGB-D 序列 [B, T, 4, 224, 224]
  ↓
FinoNetRGBD：卷积提取空间特征 + ConvLSTM 学习时间变化
  ↓
视觉特征 [B, 128 × 24 × 24] = [B, 73728]

MFCC [B, audio_frames, mfcc_coefficients]
  ↓
AudioCNN：卷积与全局最大池化
  ↓
音频特征 [B, 64]

视觉特征 + 音频特征
  ↓
全连接层
  ↓
[B, 2]：成功 / 失败的分类分数"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # Supports both ``python src/...`` and ``import src...``.
    from .convlstm import ConvLSTM
except ImportError:  # pragma: no cover - exercised by script entry points.
    from convlstm import ConvLSTM


class FinoNetRGBD(nn.Module):
    """RGB-D ConvLSTM分支，用于提取视觉特征。
    输入：RGB-D序列 [batch, time, 4(通道), 224, 224]，
    输出：视觉特征 [B, 128 × 24 × 24] = [B, 73728]"""

    def __init__(self, dropout_p: float):
        super().__init__()
        self.dropout_p = dropout_p
        self.num_filters1, self.num_filters2, self.num_filters3 = 64, 128, 128

        #卷积层 + 批归一化 + 池化 + ConvLSTM：提取空间特征后学习每一帧之间的动态变化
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

    def forward(self, x):
        """把RGB-D序列 [B, T, 4, 224, 224] 转化为视觉特征 [B, 128 × 24 × 24]"""

        b, t, c, h, w = x.shape
        #展平，再逐帧卷积
        x = x.view(b * t, c, h, w)
        x = self.pool1(self.relu(self.bn11(self.conv11(self.relu(self.bn1(self.conv1(x)))))))
        x = F.dropout(x, self.dropout_p, training=self.training)
        x = x.view(b, t, 64, x.shape[-2], x.shape[-1])
        x = self.convlstm1(x)[0][0]

        b, t, c, h, w = x.shape
        #展平，再逐帧卷积
        x = x.view(b * t, c, h, w)
        x = self.pool2(self.relu(self.bn22(self.conv22(self.relu(self.bn2(self.conv2(x)))))))
        x = F.dropout(x, self.dropout_p, training=self.training)
        x = x.view(b, t, 128, x.shape[-2], x.shape[-1])
        x = self.convlstm2(x)[0][0]

        b, t, c, h, w = x.shape
        #展平，再逐帧卷积
        x = x.view(b * t, c, h, w)
        x = self.pool3(self.relu(self.bn33(self.conv33(self.relu(self.bn3(self.conv3(x)))))))
        x = F.dropout(x, self.dropout_p, training=self.training)
        x = x.view(b, t, 128, x.shape[-2], x.shape[-1])
        x = self.convlstm3(x)[0][0]

        return x[:, -1, :].view(b, -1) #最后一个时间点的状态


class FinoNetRGBDClassifier(nn.Module):
    """视觉数据的预训练模型，不处理音频
    FinoNetRGBD
    ↓
    Linear(73728 → 1024)
    ↓
    ReLU + Dropout
    ↓
    Linear(1024 → 2)
    被train_rgbd_pretrain.py用于训练视觉编码器"""

    def __init__(self, dropout_p: float):
        super().__init__()
        self.encoder = FinoNetRGBD(dropout_p=dropout_p)
        self.classifier = nn.Sequential(
            nn.Linear(128 * 24 * 24, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(1024, 2),
        )

    def forward(self, x):
        """Classify a complete RGB-D operation sequence into success/failure."""
        return self.classifier(self.encoder(x))


class AudioCNN(nn.Module):
    """音频编码器，输入MFCC特征：[batch，时间帧数，MFCC系数]

    MFCC
    ↓ 增加一个通道维
    [B, 1, 时间, 系数]
    ↓ Conv2d(1 → 64, kernel=(32, 20))
    [B, 64, 新时间, 1]
    ↓ 压掉最后的宽度维
    [B, 64, 新时间]
    ↓ Conv1d(64 → 64)
    [B, 64, 更短时间]
    ↓ 全局最大池化
    [B, 64]"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, (32, 20))
        self.conv2 = nn.Conv1d(64, 64, 32)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = F.relu(self.conv1(x))
        x = x.squeeze(3)
        x = F.relu(self.conv2(x))
        return F.max_pool1d(x, x.size(2)).squeeze(2)


class FinonetRGBDA(nn.Module):
    """完整模型"""

    def __init__(self, dropout_p: float):
        """输入RGB-D序列+音频MFCC，分别提取特征拼接"""
        super().__init__()
        self.rgbd = FinoNetRGBD(dropout_p=dropout_p)
        self.audio = AudioCNN()
        self.fc1 = nn.Linear(128 * 24 * 24 + 64, 1024) #视觉：128*24*24，音频：64
        self.fc2 = nn.Linear(1024, 2)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, x_audio):
        visual_features = self.rgbd(x)
        audio_features = self.audio(x_audio)
        features = torch.cat([visual_features, audio_features], dim=1)
        features = F.relu(self.fc1(features))
        #输出[B,2]
        return self.fc2(self.dropout(features))


def load_rgbd_initialization(model: FinonetRGBDA, checkpoint_path: Path) -> int:
    """把预训练好的RGB-D视觉编码器加载到完整模型的rgbd分支"""
    
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise ValueError("RGB-D checkpoint must contain a state dictionary")

    rgbd_state = {
        key.removeprefix("rgbd."): value
        for key, value in state.items()
        if key.startswith("rgbd.")
    } or state
    missing, unexpected = model.rgbd.load_state_dict(rgbd_state, strict=False)
    if missing or unexpected:
        raise ValueError(
            "RGB-D checkpoint is incompatible: "
            f"missing={list(missing)}, unexpected={list(unexpected)}"
        )
    return len(rgbd_state)
