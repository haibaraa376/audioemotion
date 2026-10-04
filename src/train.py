"""Wav2Vec2 四分类训练、验证和最终测试。"""

from pathlib import Path
import math
import random
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, get_linear_schedule_with_warmup
import yaml

from dataset import AudioCollator, ID2LABEL, LABEL2ID, RavdessDataset, print_split_summary, scan_ravdess, split_by_actor


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    config_path = PROJECT_ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"配置文件内容无效：{config_path}")
    required = ("data_dir", "model_name", "sample_rate", "max_duration", "num_labels", "epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "warmup_ratio", "seed")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"config.yaml 缺少字段：{missing}")
    if config["num_labels"] != len(LABEL2ID):
        raise ValueError("num_labels 必须为 4")
    if config["sample_rate"] != 16000:
        raise ValueError("facebook/wav2vec2-base 要求 sample_rate 为 16000")
    if any(int(config[key]) <= 0 for key in ("epochs", "batch_size", "gradient_accumulation_steps")):
        raise ValueError("epochs、batch_size 和 gradient_accumulation_steps 必须大于 0")
    if float(config["learning_rate"]) <= 0 or float(config["weight_decay"]) < 0 or not 0 <= float(config["warmup_ratio"]) <= 1:
        raise ValueError("学习率、权重衰减或 warmup_ratio 无效")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device) -> tuple[float, float, float]:
    """计算平均损失、准确率和固定类别集合的 Macro-F1。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    predictions, targets = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            count = batch["labels"].size(0)
            total_loss += output.loss.item() * count
            total_samples += count
            predictions.extend(output.logits.argmax(dim=-1).cpu().tolist())
            targets.extend(batch["labels"].cpu().tolist())
    accuracy = accuracy_score(targets, predictions)
    macro_f1 = f1_score(targets, predictions, labels=list(ID2LABEL), average="macro", zero_division=0)
    return total_loss / total_samples, accuracy, macro_f1


def main() -> None:
    config = load_config()
    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    data_dir = Path(config["data_dir"])
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    records = scan_ravdess(data_dir)
    train_records, val_records, test_records = split_by_actor(records, int(config["seed"]))
    print(f"Device: {device}")
    print(f"Model: {config['model_name']}")
    print(f"Number of classes: {len(LABEL2ID)}")
    print_split_summary(train_records, val_records, test_records)

    feature_extractor = AutoFeatureExtractor.from_pretrained(config["model_name"])
    if feature_extractor.sampling_rate != int(config["sample_rate"]):
        raise ValueError(f"模型特征提取器需要 {feature_extractor.sampling_rate} Hz，与 config.yaml 不一致")
    collator = AudioCollator(feature_extractor)
    datasets = [RavdessDataset(group, int(config["sample_rate"]), float(config["max_duration"])) for group in (train_records, val_records, test_records)]
    loaders = [DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=(index == 0), collate_fn=collator, num_workers=0) for index, dataset in enumerate(datasets)]
    train_loader, val_loader, test_loader = loaders

    model = AutoModelForAudioClassification.from_pretrained(
        config["model_name"], num_labels=len(LABEL2ID), label2id=LABEL2ID, id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    accumulation = int(config["gradient_accumulation_steps"])
    update_steps = math.ceil(len(train_loader) / accumulation) * int(config["epochs"])
    warmup_steps = round(update_steps * float(config["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, update_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_f1 = -1.0
    best_dir = PROJECT_ROOT / "outputs" / "best_model"

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        train_samples = 0
        for index, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            group_start = (index // accumulation) * accumulation
            group_size = min(accumulation, len(train_loader) - group_start)
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss = model(**batch).loss
            count = batch["labels"].size(0)
            train_loss += loss.item() * count
            train_samples += count
            scaler.scale(loss / group_size).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # AMP 溢出时优化器会跳过更新，学习率也应保持在当前步。
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_loss, val_accuracy, val_f1 = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}/{config['epochs']}")
        print(f"Train Loss: {train_loss / train_samples:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")
        print(f"Val Macro-F1: {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            model.save_pretrained(best_dir)
            feature_extractor.save_pretrained(best_dir)
            print(f"Best model saved: {best_dir}", flush=True)

    # 测试集只在训练结束后，用重新加载的最佳验证模型评估一次。
    best_model = AutoModelForAudioClassification.from_pretrained(best_dir).to(device)
    best_feature_extractor = AutoFeatureExtractor.from_pretrained(best_dir)
    test_loader = DataLoader(datasets[2], batch_size=int(config["batch_size"]), collate_fn=AudioCollator(best_feature_extractor), num_workers=0)
    _, test_accuracy, test_f1 = evaluate(best_model, test_loader, device)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Macro-F1: {test_f1:.4f}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
