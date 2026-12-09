"""选前+后共8帧、深度处理、MFCC填充和其他预处理功能"""

from pathlib import Path

import numpy as np
from PIL import Image


def load_depth_crop(path, crop_box):
    """读取深度图并按照crop_box裁剪到指定区域"""
    with Image.open(Path(path)) as image:
        return np.asarray(image.crop(crop_box), dtype=np.float32)


def normalize_depth(depth, depth_scale):
    """映射深度值到[0,1]"""
    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive")
    return np.clip(depth.astype(np.float32, copy=False) / depth_scale, 0.0, 1.0)


def pad_mfcc(mfcc, max_frames):
    """MFCC特征统一为固定长度"""
    if mfcc.ndim != 2:
        raise ValueError("mfcc must be a rank-2 array of windows and coefficients")
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")

    result = np.zeros((max_frames, mfcc.shape[1]), dtype=np.float32)
    retained = mfcc[-max_frames:].astype(np.float32, copy=False)
    result[-len(retained):] = retained
    return result


def _sample_segment(segment, count, training, rng):
    """从一个帧索引段中采样指定数量的帧索引"""

    if segment.size == 0:
        raise ValueError("A frame-selection segment cannot be empty")
    if training:
        return np.sort(rng.choice(segment, size=count, replace=segment.size < count))
    positions = np.linspace(0, segment.size - 1, num=count, dtype=int)
    return segment[positions]


def select_frame_indices(frames, depth_threshold, n_sample_frames, training, rng=None):
    """从一次完整操作的视频帧中选出用于训练或评估的若干有效帧索引：

    全部帧
    ↓ 仅保留平均深度 > depth_threshold 的帧
    有效帧
    ↓ 平均拆成前 / 中 / 后三段
    取前段与后段
    ↓ 每段各选 n_sample_frames / 2 帧
    最终输入帧"""

    if n_sample_frames <= 0 or n_sample_frames % 2:
        raise ValueError("n_sample_frames must be a positive even number")

    valid_indices = np.flatnonzero(
        [frame["depth_avg"] > depth_threshold for frame in frames]
    )
    if valid_indices.size == 0:
        raise ValueError("No frames passed the depth threshold")

    first, _, last = np.array_split(valid_indices, 3)
    if first.size == 0:
        first = valid_indices
    if last.size == 0:
        last = valid_indices

    random_generator = rng if rng is not None else np.random.default_rng()
    count_per_phase = n_sample_frames // 2
    return np.concatenate(
        (
            _sample_segment(first, count_per_phase, training, random_generator),
            _sample_segment(last, count_per_phase, training, random_generator),
        )
    )
