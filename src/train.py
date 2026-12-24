"""使用公共数据划分训练语音情感分类模型。"""

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import RavdessDataset
from src.energy import EnergyMonitor
from src.models import MODELS, build_model, input_type
from src.settings import PROJECT_ROOT, SPLITS, load_config, project_path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_fingerprints(cfg):
    directory = project_path(cfg["data"]["splits_dir"])
    files = [directory / f"{split}.csv" for split in SPLITS]
    files.extend(sorted(directory.glob("noise_*.csv")))
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


def make_loader(cfg, model_name, split, device, noise_type="clean", snr_db=None, seed=42):
    train = cfg["train"]
    dataset = RavdessDataset(cfg, split, input_type(model_name), noise_type, snr_db, seed)
    batch_size = train["wav2vec2_batch_size"] if model_name == "wav2vec2" else train["batch_size"]
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=split == "train",
        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
    )


def classification_scores(matrix):
    matrix = np.asarray(matrix)
    true_positive = matrix.diagonal()
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * true_positive, denominator, out=np.zeros(len(matrix)), where=denominator != 0)
    return {"accuracy": float(true_positive.sum() / matrix.sum()), "macro_f1": float(f1.mean())}


def training_criterion(records, num_classes, device):
    counts = torch.bincount(torch.tensor([record.label for record in records]), minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError(f"训练集标签分布无效：{counts.tolist()}")
    weights = len(records) / (num_classes * counts.float())
    return nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)


def run_epoch(model, loader, device, num_classes, amp, optimizer=None, scheduler=None,
              scaler=None, accumulation=1, criterion=None):
    training = optimizer is not None
    model.train(training)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    if training:
        optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    loss_weight = torch.zeros((), device=device)
    predictions, targets = [], []
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader):
            x = batch["input_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            batch_weight = criterion.weight[y].sum() if criterion.weight is not None else len(y)
            loss_sum += loss.detach() * batch_weight
            loss_weight += batch_weight
            predictions.append(logits.detach().argmax(dim=1))
            targets.append(y)
            if training:
                group_start = index // accumulation * accumulation
                group_samples = min(
                    accumulation * loader.batch_size, len(loader.dataset) - group_start * loader.batch_size,
                )
                scaler.scale(loss * (len(y) / group_samples)).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= before:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
    matrix = confusion_matrix(
        torch.cat(targets).cpu().numpy(), torch.cat(predictions).cpu().numpy(), labels=range(num_classes),
    )
    stats = {"loss": (loss_sum / loss_weight).item(), **classification_scores(matrix)}
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"出现非有限训练或验证指标：{stats}")
    return stats, matrix.tolist()


def train_model(model_name, cfg, device, epochs, seed):
    set_seed(seed)
    settings = cfg["train"]
    amp = bool(settings["amp"] and device.type == "cuda")
    class_count = len(cfg["data"]["labels"])
    model = build_model(model_name, class_count, cfg).to(device)
    train_loader = make_loader(cfg, model_name, "train", device, "random", seed=seed)
    val_loader = make_loader(cfg, model_name, "val", device, seed=seed)
    criterion = training_criterion(train_loader.dataset.records, class_count, device)
    prefix = "wav2vec2_" if model_name == "wav2vec2" else ""
    learning_rate = settings[prefix + "learning_rate"]
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=learning_rate, weight_decay=settings["weight_decay"],
    )
    accumulation = settings[prefix + "gradient_accumulation_steps"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * math.ceil(len(train_loader) / accumulation),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    output = PROJECT_ROOT / "outputs"
    logs = output / "logs" / model_name
    logs.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoints" / model_name / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_cfg = copy.deepcopy(cfg)
    checkpoint_cfg["train"].update(seed=seed, epochs=epochs, gradient_accumulation_steps=accumulation)
    if model_name == "wav2vec2":
        checkpoint_cfg["model"]["wav2vec2_architecture"] = model.model.config.to_dict()
    metadata = {
        "model": model_name, "config": checkpoint_cfg, "seed": seed,
        "split_fingerprints": split_fingerprints(cfg),
        "augmentation": {
            "types": ["gaussian", "esc50"] if train_loader.dataset.noise_paths else ["gaussian"],
            "probability": cfg["noise"]["train_probability"],
            "snr_db": cfg["noise"]["train_snr_db"],
        },
    }
    best_f1 = -1.0
    fields = ["epoch", "train_loss", "train_accuracy", "train_macro_f1", "val_loss", "val_accuracy", "val_macro_f1"]
    print(f"{model_name}: device={device}, epochs={epochs}, seed={seed}, amp={amp}, "
          f"lr={learning_rate}, accumulation={accumulation}, class_weights={criterion.weight.tolist()}", flush=True)
    with EnergyMonitor(device, settings) as monitor, (logs / "history.csv").open(
        "w", encoding="utf-8", newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            train, _ = run_epoch(
                model, train_loader, device, class_count, amp, optimizer, scheduler, scaler, accumulation,
                criterion=criterion,
            )
            val, _ = run_epoch(model, val_loader, device, class_count, amp)
            writer.writerow({
                "epoch": epoch, **{f"train_{key}": value for key, value in train.items()},
                **{f"val_{key}": value for key, value in val.items()},
            })
            file.flush()
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                temporary = checkpoint.with_suffix(".tmp")
                try:
                    torch.save({**metadata, "epoch": epoch, "validation": val, "state_dict": model.state_dict()}, temporary)
                    temporary.replace(checkpoint)
                finally:
                    temporary.unlink(missing_ok=True)
            print(f"{model_name} {epoch:02d}/{epochs:02d}  "
                  f"train loss={train['loss']:.4f} F1={train['macro_f1']:.4f}  "
                  f"val loss={val['loss']:.4f} acc={val['accuracy']:.4f} F1={val['macro_f1']:.4f}", flush=True)
    energy = monitor.report()
    (logs / "energy.json").write_text(json.dumps(energy, indent=2) + "\n", encoding="utf-8")
    print(f"{model_name} energy: {json.dumps(energy, ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="base_cnn")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["train"]["seed"]
    if (args.epochs is not None and args.epochs < 1) or any(cfg["train"][key] < 1 for key in (
        "epochs", "wav2vec2_epochs", "batch_size", "wav2vec2_batch_size", "cpu_threads",
        "gradient_accumulation_steps", "wav2vec2_gradient_accumulation_steps",
    )):
        parser.error("训练轮数、批大小、梯度累积步数及线程数必须为正")
    torch.set_num_threads(cfg["train"]["cpu_threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in MODELS if args.model == "all" else (args.model,):
        epoch_key = "wav2vec2_epochs" if name == "wav2vec2" else "epochs"
        epochs = args.epochs if args.epochs is not None else cfg["train"][epoch_key]
        train_model(name, cfg, device, epochs, seed)


if __name__ == "__main__":
    main()
