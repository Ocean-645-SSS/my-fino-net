"""Temporal FAILURE dataset construction for window-level FINO-Net training."""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

try:  # Supports both `python src/train_temporal_fino.py` and package imports in tests.
    from .fino_preprocessing import load_depth_crop, normalize_depth, pad_mfcc
except ImportError:
    from fino_preprocessing import load_depth_crop, normalize_depth, pad_mfcc


ACTION_NAMES = ("place", "pour", "push", "put_in", "put_on")
REQUIRED_ANNOTATION_COLUMNS = frozenset({"name", "label", "start", "confidence"})
FAILURE_CONFIDENCES = frozenset({"high", "medium", "low"})
CROP_BOX = (220, 160, 444, 384)
RGB_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@dataclass(frozen=True)
class TemporalAnnotation:
    """The manual temporal annotation for one manipulation sequence."""

    bag_no: int
    label: int
    failure_onset: float | None
    confidence: str
    temporal_supervision: bool


@dataclass(frozen=True)
class TemporalWindow:
    """One fixed-duration RGB-D/audio window and its causal binary target."""

    action: str
    bag_no: int
    frames: tuple[dict[str, Any], ...]
    audio_path: Path
    audio_offset_seconds: float
    duration_seconds: float
    label: int
    confidence: str
    start_timestamp: float
    end_timestamp: float


def _parse_positive_float(value: object, field_name: str, context: str) -> float:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: {field_name} must be a positive timestamp") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{context}: {field_name} must be a positive timestamp")
    return parsed


@lru_cache(maxsize=None)
def get_audio_duration_seconds(audio_path: str | Path) -> float:
    """Read WAV duration once, with audioread for files SoundFile cannot decode."""
    path = os.fspath(audio_path)
    try:
        import soundfile

        duration = float(soundfile.info(path).duration)
    except (ImportError, OSError, RuntimeError):
        try:
            import audioread

            with audioread.audio_open(path) as audio_file:
                duration = float(audio_file.duration)
        except (ImportError, OSError, RuntimeError) as error:
            raise ValueError(f"Cannot determine audio duration for {path}") from error
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{path}: audio duration must be positive")
    return duration


def audio_window_is_available(audio_offset_seconds: float, audio_duration_seconds: float) -> bool:
    """True when a temporally aligned audio window has at least some audio."""
    return 0 <= audio_offset_seconds < audio_duration_seconds


def load_temporal_annotations(
    path: str | Path,
    required_bag_nos: set[int] | None = None,
) -> dict[int, TemporalAnnotation]:
    """Read annotations, strictly validating only sequence directories in scope.

    FAILURE annotation files can retain historical rows for sequences no longer
    present in a local dataset copy.  Those rows are not training examples, so
    callers may pass their actual RGB sequence numbers to ignore their empty
    temporal fields while retaining strict validation for every used sequence.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or ())
        missing = REQUIRED_ANNOTATION_COLUMNS - columns
        if missing:
            raise ValueError(f"{path}: missing required annotation columns: {sorted(missing)}")

        annotations: dict[int, TemporalAnnotation] = {}
        for row_number, row in enumerate(reader, start=2):
            context = f"{path}:{row_number}"
            try:
                bag_no = int(str(row["name"]).strip())
            except (TypeError, ValueError) as error:
                raise ValueError(f"{context}: name must be an integer") from error
            if bag_no <= 0:
                raise ValueError(f"{context}: name must be a positive sequence number")
            if required_bag_nos is not None and bag_no not in required_bag_nos:
                continue
            try:
                label = int(str(row["label"]).strip())
            except (TypeError, ValueError) as error:
                raise ValueError(f"{context}: label must be an integer") from error
            if label not in (0, 1):
                raise ValueError(f"{context}: label must be 0 (normal) or 1 (failure)")
            if bag_no in annotations:
                raise ValueError(f"{context}: duplicate annotation name {bag_no}")

            confidence = str(row.get("confidence") or "").strip().lower()
            onset_value = row.get("start")
            if label == 1:
                if confidence not in FAILURE_CONFIDENCES:
                    allowed = ", ".join(sorted(FAILURE_CONFIDENCES))
                    raise ValueError(f"{context}: failure confidence must be one of {allowed}")
                try:
                    onset = _parse_positive_float(onset_value, "start", context)
                    temporal_supervision = True
                except ValueError:
                    if confidence != "low":
                        raise
                    onset = None
                    temporal_supervision = False
            else:
                onset = None
                confidence = confidence or "not_available"
                temporal_supervision = True

            annotations[bag_no] = TemporalAnnotation(
                bag_no, label, onset, confidence, temporal_supervision
            )
    return annotations


def _validate_frames(frames: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    result = tuple(frames)
    if not result:
        raise ValueError("A temporal sequence must contain at least one RGB-D frame")
    timestamps = [float(frame["timestamp"]) for frame in result]
    if any(not math.isfinite(timestamp) for timestamp in timestamps):
        raise ValueError("Frame timestamps must be finite")
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Frame timestamps must be strictly increasing")
    return result


def build_temporal_windows(
    *,
    action: str,
    bag_no: int,
    frames: Iterable[dict[str, Any]],
    audio_path: str | Path,
    bag_label: int,
    failure_onset: float | None,
    confidence: str,
    window_seconds: float,
    stride_seconds: float,
) -> list[TemporalWindow]:
    """Expand a sequence into complete windows labelled at their final timestamp.

    This causal convention means the first failure sample is the first window
    whose last RGB-D observation is at or after the manual failure onset.
    """
    if bag_label not in (0, 1):
        raise ValueError("bag_label must be 0 or 1")
    if bag_label == 1 and failure_onset is None:
        raise ValueError(f"{action}/{bag_no}: failure sequence requires a positive start")
    if window_seconds <= 0 or stride_seconds <= 0:
        raise ValueError("window_seconds and stride_seconds must be positive")

    sequence_frames = _validate_frames(frames)
    first_timestamp = float(sequence_frames[0]["timestamp"])
    final_timestamp = float(sequence_frames[-1]["timestamp"])
    epsilon = 1e-6
    windows: list[TemporalWindow] = []
    start_timestamp = first_timestamp
    while start_timestamp + window_seconds <= final_timestamp + epsilon:
        end_timestamp = start_timestamp + window_seconds
        contained_frames = tuple(
            frame
            for frame in sequence_frames
            if start_timestamp - epsilon <= float(frame["timestamp"]) <= end_timestamp + epsilon
        )
        if contained_frames:
            observed_end_timestamp = float(contained_frames[-1]["timestamp"])
            label = int(bag_label == 1 and observed_end_timestamp >= float(failure_onset))
            windows.append(
                TemporalWindow(
                    action=action,
                    bag_no=bag_no,
                    frames=contained_frames,
                    audio_path=Path(audio_path),
                    audio_offset_seconds=start_timestamp - first_timestamp,
                    duration_seconds=window_seconds,
                    label=label,
                    confidence=confidence,
                    start_timestamp=start_timestamp,
                    end_timestamp=observed_end_timestamp,
                )
            )
        start_timestamp += stride_seconds
    return windows


def _read_frames(rgb_directory: Path, depth_directory: Path) -> list[dict[str, Any]]:
    rgb_paths = sorted(rgb_directory.glob("*.png"))
    if not rgb_paths:
        raise ValueError(f"{rgb_directory}: no RGB PNG frames found")

    frames: list[dict[str, Any]] = []
    for rgb_path in rgb_paths:
        stem = rgb_path.stem
        timestamp_path = rgb_directory / f"{stem}.txt"
        depth_path = depth_directory / f"{stem}.tiff"
        if not timestamp_path.is_file() or not depth_path.is_file():
            raise ValueError(f"{rgb_path}: missing matching timestamp or depth TIFF")
        try:
            timestamp = float(timestamp_path.read_text(encoding="utf-8").strip())
        except ValueError as error:
            raise ValueError(f"{timestamp_path}: timestamp must be numeric") from error
        with Image.open(depth_path) as image:
            depth_average = float(np.asarray(image, dtype=np.float32).mean())
        frames.append(
            {
                "timestamp": timestamp,
                "img_path": rgb_path,
                "depth_path": depth_path,
                "depth_avg": depth_average,
            }
        )
    _validate_frames(frames)
    return frames


def discover_temporal_records(
    dataset_root: str | Path,
    action_names: Iterable[str] = ACTION_NAMES,
) -> list[dict[str, Any]]:
    """Load all RGB-D/audio sequence records after validating five annotations."""
    dataset_root = Path(dataset_root)
    rgb_root = dataset_root / "rgb_imgs"
    depth_root = dataset_root / "depth_imgs"
    audio_root = dataset_root / "audio"
    records: list[dict[str, Any]] = []

    for action in action_names:
        annotation_path = rgb_root / action / "annotation.txt"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotation file for {action}: {annotation_path}")
        rgb_action_directory = rgb_root / action
        depth_action_directory = depth_root / action
        audio_action_directory = audio_root / action
        if not depth_action_directory.is_dir() or not audio_action_directory.is_dir():
            raise FileNotFoundError(f"{action}: RGB, depth, and audio action directories are all required")

        sequence_directories = [
            directory
            for directory in sorted(rgb_action_directory.iterdir(), key=lambda item: item.name)
            if directory.is_dir() and directory.name.isdigit()
        ]
        annotations = load_temporal_annotations(
            annotation_path,
            required_bag_nos={int(directory.name) for directory in sequence_directories},
        )

        for rgb_sequence_directory in sequence_directories:
            bag_no = int(rgb_sequence_directory.name)
            annotation = annotations.get(bag_no)
            if annotation is None:
                raise ValueError(f"{action}/{bag_no}: RGB sequence has no annotation row")
            depth_sequence_directory = depth_action_directory / str(bag_no)
            audio_path = audio_action_directory / f"{bag_no}.wav"
            if not depth_sequence_directory.is_dir() or not audio_path.is_file():
                raise FileNotFoundError(f"{action}/{bag_no}: matching depth directory and WAV are required")
            records.append(
                {
                    "action": action,
                    "bag_no": bag_no,
                    "bag_label": annotation.label,
                    "failure_onset": annotation.failure_onset,
                    "confidence": annotation.confidence,
                    "temporal_supervision": annotation.temporal_supervision,
                    "frames": _read_frames(rgb_sequence_directory, depth_sequence_directory),
                    "audio_path": audio_path,
                    "audio_duration_seconds": get_audio_duration_seconds(audio_path),
                }
            )
    if not records:
        raise ValueError(f"No annotated RGB-D/audio sequences found in {dataset_root}")
    return records


def select_window_frame_indices(
    frames: tuple[dict[str, Any], ...],
    depth_threshold: float,
    n_sample_frames: int,
    training: bool,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a chronological RGB-D subsequence without looking outside its window."""
    if n_sample_frames <= 0:
        raise ValueError("n_sample_frames must be positive")
    valid_indices = np.flatnonzero([frame["depth_avg"] > depth_threshold for frame in frames])
    if valid_indices.size == 0:
        raise ValueError("No window frames passed the depth threshold")
    if training:
        generator = rng if rng is not None else np.random.default_rng()
        return np.sort(generator.choice(valid_indices, size=n_sample_frames, replace=valid_indices.size < n_sample_frames))
    positions = np.linspace(0, valid_indices.size - 1, num=n_sample_frames, dtype=int)
    return valid_indices[positions]


class TemporalFinoDataset(Dataset):
    """Materialize timestamp-aligned RGB-D and MFCC windows for FINO-Net."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        record_indices: Iterable[int],
        *,
        window_seconds: float,
        stride_seconds: float,
        n_sample_frames: int,
        depth_threshold: float,
        depth_scale: float,
        audio_max_frames: int,
        training: bool,
        flip: bool,
    ):
        self.n_sample_frames = n_sample_frames
        self.depth_threshold = depth_threshold
        self.depth_scale = depth_scale
        self.audio_max_frames = audio_max_frames
        self.training = training
        self.flip = flip
        self.rng = np.random.default_rng() if training else None
        self.windows: list[TemporalWindow] = []
        self.excluded_record_keys: list[str] = []
        self.excluded_audio_window_count = 0
        for record_index in record_indices:
            record = records[record_index]
            if not record.get("temporal_supervision", True):
                self.excluded_record_keys.append(f"{record['action']}/{record['bag_no']}")
                continue
            candidate_windows = build_temporal_windows(
                action=record["action"],
                bag_no=record["bag_no"],
                frames=record["frames"],
                audio_path=record["audio_path"],
                bag_label=record["bag_label"],
                failure_onset=record["failure_onset"],
                confidence=record["confidence"],
                window_seconds=window_seconds,
                stride_seconds=stride_seconds,
            )
            audio_duration_seconds = record.get("audio_duration_seconds")
            if audio_duration_seconds is None:
                audio_duration_seconds = get_audio_duration_seconds(record["audio_path"])
            for window in candidate_windows:
                if audio_window_is_available(window.audio_offset_seconds, audio_duration_seconds):
                    self.windows.append(window)
                else:
                    self.excluded_audio_window_count += 1
        self.windows = [
            window
            for window in self.windows
            if any(frame["depth_avg"] > self.depth_threshold for frame in window.frames)
        ]
        if not self.windows:
            raise ValueError("Temporal dataset contains no usable windows")

    def __len__(self) -> int:
        return len(self.windows)

    def _load_window_mfcc(self, window: TemporalWindow) -> torch.Tensor:
        try:
            import librosa
        except ImportError as error:
            raise ImportError("Temporal audio loading requires librosa; install the README dependencies") from error
        audio, sample_rate = librosa.load(
            os.fspath(window.audio_path),
            sr=None,
            mono=True,
            offset=window.audio_offset_seconds,
            duration=window.duration_seconds,
        )
        if audio.size == 0:
            raise ValueError(f"{window.action}/{window.bag_no}: audio window is empty")
        mfcc = librosa.feature.mfcc(y=audio.astype(np.float32, copy=False), sr=sample_rate).T
        return torch.from_numpy(pad_mfcc(mfcc, self.audio_max_frames))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window = self.windows[index]
        frame_indices = select_window_frame_indices(
            window.frames,
            self.depth_threshold,
            self.n_sample_frames,
            self.training,
            self.rng,
        )
        horizontal_flip = self.training and self.flip and bool(self.rng.integers(2))
        rgbd_frames = []
        for frame_index in frame_indices:
            frame = window.frames[int(frame_index)]
            with Image.open(frame["img_path"]) as image:
                rgb = image.crop(CROP_BOX).convert("RGB")
            depth = torch.from_numpy(
                normalize_depth(load_depth_crop(frame["depth_path"], CROP_BOX), self.depth_scale)
            ).unsqueeze(0)
            rgb_tensor = RGB_TRANSFORM(rgb)
            depth = (depth - 0.5) / 0.5
            if horizontal_flip:
                rgb_tensor = torch.flip(rgb_tensor, [2])
                depth = torch.flip(depth, [2])
            rgbd_frames.append(torch.cat([rgb_tensor, depth], dim=0))
        return (
            torch.stack(rgbd_frames),
            self._load_window_mfcc(window),
            torch.tensor(window.label, dtype=torch.long),
        )
