from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def project_path(path):
    return PROJECT_ROOT / path


def load_config(path="config.yaml"):
    with project_path(path).open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    sections = ("data", "feature", "noise", "model", "train")
    if not isinstance(cfg, dict) or any(not isinstance(cfg.get(key), dict) for key in sections):
        raise ValueError(f"配置必须包含 {', '.join(sections)} 五个区块")
    feature = cfg["feature"]
    if feature["sample_rate"] != 16000:
        raise ValueError("所有模型统一使用 16000 Hz")
    if any(feature[key] <= 0 for key in ("duration", "n_fft", "hop_length", "n_mels")):
        raise ValueError("声学参数必须大于 0")
    if round(feature["sample_rate"] * feature["duration"]) <= feature["n_fft"] // 2:
        raise ValueError("音频长度不足以完成 STFT")
    labels = cfg["data"]["labels"]
    if len(labels) != 5 or set(cfg["data"]["emotion_codes"].values()) != set(labels):
        raise ValueError("情感映射必须涵盖五种标签")
    return cfg
