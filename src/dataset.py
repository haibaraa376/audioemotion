"""从固定 CSV 划分加载五类 RAVDESS 语音。"""

import csv
from dataclasses import dataclass
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from .audio_utils import LogMel, add_noise_with_snr, fit_audio, read_audio
from .settings import project_path


@dataclass(frozen=True)
class AudioRecord:
    path: Path
    actor_id: int
    label: int


def scan_ravdess(data_dir, emotion_codes, labels):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")
    label_ids = {label: index for index, label in enumerate(labels)}
    records = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        parts = path.stem.split("-")
        if len(parts) != 7 or any(len(part) != 2 or not part.isdigit() for part in parts):
            continue
        if parts[:2] != ["03", "01"] or parts[2] not in emotion_codes:
            continue
        records.append(AudioRecord(path, int(parts[6]), label_ids[emotion_codes[parts[2]]]))
    return records


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_split(cfg, split):
    path = project_path(cfg["data"]["splits_dir"]) / f"{split}.csv"
    return [
        AudioRecord(project_path(row["path"]), int(row["actor_id"]), int(row["label_id"]))
        for row in csv_rows(path)
    ]


class RavdessDataset(Dataset):
    def __init__(self, cfg, split, return_type="mel", noise_type="clean", snr_db=None, seed=42):
        if return_type not in ("mel", "waveform"):
            raise ValueError(f"未知输出类型：{return_type}")
        if noise_type not in ("clean", "gaussian", "esc50", "random"):
            raise ValueError(f"未知噪声类型：{noise_type}")
        if noise_type == "random" and split != "train":
            raise ValueError("在线随机增强仅用于训练集")
        if noise_type in ("gaussian", "esc50") and snr_db is None:
            raise ValueError("固定噪声必须配置 SNR")
        self.records = read_split(cfg, split)
        if not self.records:
            raise ValueError(f"{split} 数据划分为空")
        feature = cfg["feature"]
        self.sample_rate = feature["sample_rate"]
        self.samples = round(self.sample_rate * feature["duration"])
        self.mel = LogMel(
            self.sample_rate, feature["n_fft"], feature["hop_length"], feature["n_mels"],
        ) if return_type == "mel" else None
        self.noise_type = noise_type
        self.snr_db = snr_db
        self.seed = seed
        self.noise_cfg = cfg["noise"]
        self.noise_paths = []
        if noise_type in ("esc50", "random"):
            subset = "train" if split == "train" else "test"
            path = project_path(cfg["data"]["splits_dir"]) / f"noise_{subset}.csv"
            if path.is_file():
                self.noise_paths = [project_path(row["path"]) for row in csv_rows(path)]
            if noise_type == "esc50" and not self.noise_paths:
                raise FileNotFoundError(f"缺少 ESC-50 清单或清单为空：{path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        waveform = fit_audio(read_audio(record.path, self.sample_rate), self.samples)
        noise_type, snr = self.noise_type, self.snr_db
        rng = random
        generator = None
        if noise_type == "random":
            noise_type = "clean"
            if rng.random() < self.noise_cfg["train_probability"]:
                noise_type = rng.choice(("gaussian", "esc50")) if self.noise_paths else "gaussian"
                snr = rng.uniform(*self.noise_cfg["train_snr_db"])
        elif noise_type != "clean":
            rng = random.Random(self.seed + index)
            generator = torch.Generator().manual_seed(self.seed + index)
        if noise_type == "esc50":
            # 首次采样命中静音后，最多再试 5 次。
            for _ in range(6):
                noise = read_audio(rng.choice(self.noise_paths), self.sample_rate)
                if noise.numel() < self.samples:
                    noise = noise.repeat((self.samples + noise.numel() - 1) // noise.numel())
                start = rng.randrange(noise.numel() - self.samples + 1)
                segment = noise[start:start + self.samples]
                if segment.square().mean().sqrt() > 1e-6:
                    waveform = add_noise_with_snr(waveform, segment, snr)
                    break
            else:
                noise_type = "gaussian"
        if noise_type == "gaussian":
            waveform = add_noise_with_snr(waveform, torch.randn(self.samples, generator=generator), snr)
        values = self.mel(waveform) if self.mel is not None else waveform
        return {"input_values": values, "labels": record.label}
