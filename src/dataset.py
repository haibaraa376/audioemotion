"""RAVDESS 四分类数据扫描、按说话人划分和音频预处理。"""

from collections import Counter
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import random

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from torch.utils.data import Dataset


# 全项目只在此处定义标签 ID，训练和模型配置均复用它。
LABEL2ID = {"happy": 0, "angry": 1, "sad": 2, "fearful": 3}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}
EMOTION_CODES = {"03": "happy", "05": "angry", "04": "sad", "06": "fearful"}


@dataclass(frozen=True)
class AudioRecord:
    path: Path
    actor_id: int
    label: int


def scan_ravdess(data_dir: Path) -> list[AudioRecord]:
    """递归查找 WAV，仅保留文件名符合 RAVDESS 规范的四类音频。"""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")

    records = []
    wav_files = sorted(path for path in data_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    for path in wav_files:
        parts = path.stem.split("-")
        if len(parts) != 7 or any(len(part) != 2 or not part.isdigit() for part in parts):
            continue
        if parts[0] != "03" or parts[2] not in EMOTION_CODES:
            continue
        actor_id = int(parts[6])
        if actor_id < 1:
            continue
        records.append(AudioRecord(path, actor_id, LABEL2ID[EMOTION_CODES[parts[2]]]))

    if not records:
        raise ValueError(f"在 {data_dir} 下没有找到符合条件的 RAVDESS 四分类 WAV 文件")
    return records


def split_by_actor(records: list[AudioRecord], seed: int = 42) -> tuple[list[AudioRecord], list[AudioRecord], list[AudioRecord]]:
    """固定种子按 Actor 划分，确保同一人不会跨越数据子集。"""
    actors = sorted({record.actor_id for record in records})
    if len(actors) < 3:
        raise ValueError("至少需要 3 位 Actor 才能划分训练、验证和测试集")
    random.Random(seed).shuffle(actors)
    n_train = min(max(round(len(actors) * 0.70), 1), len(actors) - 2)
    n_val = min(max(round(len(actors) * 0.15), 1), len(actors) - n_train - 1)
    actor_groups = (set(actors[:n_train]), set(actors[n_train:n_train + n_val]), set(actors[n_train + n_val:]))
    splits = tuple([record for record in records if record.actor_id in group] for group in actor_groups)
    for name, subset in zip(("Train", "Validation", "Test"), splits):
        if not subset:
            raise ValueError(f"{name} 数据集为空，请检查 Actor 分布")
        missing = [label for label in LABEL2ID.values() if label not in {record.label for record in subset}]
        if missing:
            raise ValueError(f"{name} 数据集缺少类别：{[ID2LABEL[label] for label in missing]}")
    return splits


def print_split_summary(train: list[AudioRecord], validation: list[AudioRecord], test: list[AudioRecord]) -> None:
    """输出每组样本、Actor 和类别数量，方便核查划分。"""
    groups = (("Train", train), ("Validation", validation), ("Test", test))
    for name, records in groups:
        print(f"{name} samples: {len(records)}")
    print()
    for name, records in groups:
        print(f"{name} actors: {sorted({record.actor_id for record in records})}")
    print()
    for name, records in groups:
        counts = Counter(record.label for record in records)
        print(f"{name} classes: " + ", ".join(f"{label}={counts[label_id]}" for label, label_id in LABEL2ID.items()))


class RavdessDataset(Dataset):
    """按需读音频，动态转换为单声道、16 kHz 的 float32 waveform。"""

    def __init__(self, records: list[AudioRecord], sample_rate: int = 16000, max_duration: float = 8.0):
        if sample_rate <= 0 or max_duration <= 0:
            raise ValueError("sample_rate 和 max_duration 必须大于 0")
        self.records = records
        self.sample_rate = sample_rate
        self.max_samples = round(sample_rate * max_duration)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        try:
            waveform, source_rate = sf.read(record.path, dtype="float32", always_2d=True)
            if waveform.size == 0 or source_rate <= 0:
                raise ValueError("空音频或无效采样率")
            # soundfile 返回 [时间, 声道]；取声道均值后再重采样。
            waveform = waveform.mean(axis=1)
            if source_rate != self.sample_rate:
                divisor = gcd(source_rate, self.sample_rate)
                waveform = resample_poly(waveform, self.sample_rate // divisor, source_rate // divisor)
            waveform = np.asarray(waveform[:self.max_samples], dtype=np.float32)
            if waveform.size == 0 or not np.isfinite(waveform).all():
                raise ValueError("音频为空或含有 NaN/Inf")
        except Exception as exc:
            raise RuntimeError(f"音频读取或预处理失败：{record.path}；原因：{exc}") from exc
        return {"input_values": waveform, "labels": record.label}


class AudioCollator:
    """仅在当前 batch 中补齐波形长度。"""

    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor

    def __call__(self, items: list[dict]) -> dict:
        import torch

        batch = self.feature_extractor.pad(
            [{"input_values": item["input_values"]} for item in items],
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor([item["labels"] for item in items], dtype=torch.long)
        return batch
