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
    data = cfg["data"]
    records = []
    for row in csv_rows(path):
        audio = project_path(row["path"])
        actor = int(row["actor_id"])
        label = int(row["label_id"])
        parts = audio.stem.split("-")
        if (actor not in data["actors"][split] or int(parts[6]) != actor
                or not 0 <= label < len(data["labels"]) or row["label"] != data["labels"][label]
                or data["emotion_codes"].get(parts[2]) != row["label"]):
            raise ValueError(f"{path} 中的说话人或标签与配置不符：{audio}")
        records.append(AudioRecord(audio, actor, label))
    return records


def noise_splits(cfg):
    """按文件、源录音和官方 fold 检查噪声隔离。"""
    directory = project_path(cfg["data"]["splits_dir"])
    paths = [directory / f"noise_{name}.csv" for name in ("train", "test")]
    if not any(path.exists() for path in paths):
        return {}
    result = {}
    sources = {}
    folds = set(cfg["noise"]["esc50_test_folds"])
    for name, path in zip(("train", "test"), paths):
        rows = csv_rows(path)
        files = [project_path(row["path"]).resolve() for row in rows]
        if not files or len(set(files)) != len(files):
            raise ValueError(f"噪声清单为空或有重复文件：{path}")
        if any((int(row["fold"]) in folds) != (name == "test") for row in rows):
            raise ValueError(f"噪声 fold 与配置不符：{path}")
        for file in files:
            if not file.is_file():
                raise FileNotFoundError(file)
        result[name] = files
        sources[name] = {row["src_file"] for row in rows}
    if set(result["train"]) & set(result["test"]) or sources["train"] & sources["test"]:
        raise ValueError("ESC-50 训练与测试噪声文件或源录音有重叠")
    return result


def esc50_segment(noise_paths, noises, sample_rate, samples, rng):
    # 随机裁剪失败时遍历真实录音，避免将合成白噪声计入 ESC-50。
    for attempt in range(6 + len(noise_paths)):
        path = rng.choice(noise_paths) if attempt < 6 else noise_paths[attempt - 6]
        if path not in noises:
            noise = read_audio(path, sample_rate)
            if noise.numel() < samples:
                noise = noise.repeat((samples + noise.numel() - 1) // noise.numel())
            noises[path] = noise
        noise = noises[path]
        last = noise.numel() - samples
        start = rng.randrange(last + 1) if attempt < 6 else min(last, max(
            0, noise.abs().argmax().item() - samples // 2,
        ))
        segment = noise[start:start + samples]
        if segment.square().mean().sqrt() > 1e-6:
            return segment, path
    raise ValueError("ESC-50 清单中没有有效的非静音噪声片段")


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
        self.rng = random.Random(seed)
        self.generator = torch.Generator().manual_seed(seed)
        # 仅缓存原始波形，在线增强仍逐次重新采样。
        self.waveforms = {}
        self.noises = {}
        self.noise_paths = []
        if noise_type in ("esc50", "random"):
            subset = "train" if split == "train" else "test"
            path = project_path(cfg["data"]["splits_dir"]) / f"noise_{subset}.csv"
            self.noise_paths = noise_splits(cfg).get(subset, [])
            if noise_type == "esc50" and not self.noise_paths:
                raise FileNotFoundError(f"缺少 ESC-50 清单或清单为空：{path}")

    def __len__(self):
        return len(self.records)

    def esc50_segment(self, rng):
        return esc50_segment(self.noise_paths, self.noises, self.sample_rate, self.samples, rng)[0]

    def __getitem__(self, index):
        record = self.records[index]
        if index not in self.waveforms:
            self.waveforms[index] = fit_audio(read_audio(record.path, self.sample_rate), self.samples)
        waveform = self.waveforms[index]
        noise_type, snr = self.noise_type, self.snr_db
        rng = self.rng
        generator = self.generator
        if noise_type == "random":
            noise_type = "clean"
            if rng.random() < self.noise_cfg["train_probability"]:
                noise_type = rng.choice(("gaussian", "esc50")) if self.noise_paths else "gaussian"
                snr = rng.uniform(*self.noise_cfg["train_snr_db"])
        elif noise_type != "clean":
            rng = random.Random(self.seed + index)
            generator = torch.Generator().manual_seed(self.seed + index)
        if noise_type == "esc50":
            waveform = add_noise_with_snr(waveform, self.esc50_segment(rng), snr)
        elif noise_type == "gaussian":
            waveform = add_noise_with_snr(waveform, torch.randn(self.samples, generator=generator), snr)
        values = self.mel(waveform) if self.mel is not None else waveform
        return {"input_values": values, "labels": record.label}
