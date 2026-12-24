"""在固定测试集上评测所有最佳权重，并合并真实训练与复杂度记录。"""

import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.dataset import csv_rows
from src.models import MODELS, build_model
from src.settings import PROJECT_ROOT, SPLITS, load_config, project_path
from src.train import make_loader, run_epoch, split_fingerprints


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def conditions(cfg):
    items = [("clean", None)]
    noise_types = ["gaussian"]
    directory = project_path(cfg["data"]["splits_dir"])
    noise_test = directory / "noise_test.csv"
    noise_train = directory / "noise_train.csv"
    if noise_test.is_file():
        if noise_train.is_file():
            train_paths = {project_path(row["path"]).resolve() for row in csv_rows(noise_train)}
            test_paths = {project_path(row["path"]).resolve() for row in csv_rows(noise_test)}
            if train_paths & test_paths:
                raise ValueError("ESC-50 训练与测试噪声文件有重叠")
        noise_types.append("esc50")
    for noise_type in noise_types:
        items.extend((noise_type, snr) for snr in cfg["noise"]["test_snr_db"])
    return items


def evaluate_checkpoint(path, cfg, cfg_fingerprints, test_conditions, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    name = path.parent.name
    saved_fingerprints = checkpoint["split_fingerprints"]
    if checkpoint["model"] != name or any(
        saved_fingerprints.get(f"{split}.csv") != cfg_fingerprints[f"{split}.csv"] for split in SPLITS
    ):
        raise ValueError(f"模型名或数据清单已改变：{path}")
    trained_noise = saved_fingerprints.get("noise_train.csv")
    if trained_noise is not None and any(kind == "esc50" for kind, _ in test_conditions):
        if trained_noise != cfg_fingerprints.get("noise_train.csv"):
            raise ValueError(f"需要原训练噪声清单来核对 ESC-50 测试隔离：{path}")
    saved = checkpoint["config"]
    if saved["feature"] != cfg["feature"] or saved["data"]["labels"] != cfg["data"]["labels"]:
        raise ValueError(f"声学配置或标签顺序与权重不一致：{path}")
    count = len(cfg["data"]["labels"])
    model = build_model(name, count, saved)
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint["state_dict"]
    model.to(device)
    tests = {}
    for kind, snr in test_conditions:
        loader = make_loader(cfg, name, "test", device, kind, snr, cfg["train"]["seed"])
        with torch.inference_mode():
            scores, matrix = run_epoch(model, loader, device, count, amp=False)
        scores.update(confusion_matrix=matrix, n_samples=len(loader.dataset))
        if kind == "clean":
            tests["clean"] = scores
        else:
            clean = tests["clean"]
            scores.update(
                snr_db=snr,
                accuracy_drop=clean["accuracy"] - scores["accuracy"],
                macro_f1_drop=clean["macro_f1"] - scores["macro_f1"],
            )
            tests.setdefault(kind, {})[str(snr)] = scores
    return {
        "best_epoch": checkpoint["epoch"],
        "best_validation": checkpoint["validation"],
        "training_seed": checkpoint["seed"],
        "epochs_requested": saved["train"]["epochs"],
        "test": tests,
    }


def fmt(value, digits=4):
    return f"{value:.{digits}f}" if value is not None and math.isfinite(value) else "N/A"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--allow-partial", action="store_true", help="仅评测已有最佳权重的模型")
    args = parser.parse_args()
    root = PROJECT_ROOT / "outputs"
    checkpoint_dir = root / "checkpoints"
    checkpoints = {name: checkpoint_dir / name / "best.pt" for name in MODELS}
    available = {name: path for name, path in checkpoints.items() if path.is_file()}
    missing = sorted(checkpoints.keys() - available.keys())
    if not available or (missing and not args.allow_partial):
        raise FileNotFoundError(f"在 {checkpoint_dir} 缺少以下模型的 best.pt：{', '.join(missing)}")

    cfg = load_config(args.config)
    torch.set_num_threads(cfg["train"]["cpu_threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile_path = root / "metrics" / "model_profile.json"
    profile = read_json(profile_path) if profile_path.is_file() else {}
    efficiency = {row["model"]: row for row in profile.get("models", [])}
    test_conditions = conditions(cfg)
    fingerprints = split_fingerprints(cfg)
    summary = {
        "schema_version": 1,
        "labels": cfg["data"]["labels"],
        "eval_seed": cfg["train"]["seed"],
        "test_conditions": [{"noise": kind, "snr_db": snr} for kind, snr in test_conditions],
        "split_fingerprints": fingerprints,
        "profile_protocol": {key: value for key, value in profile.items() if key != "models"},
        "models": {},
        "ablation": [],
    }
    print(f"{'Model':<13} {'Clean Acc':>10} {'Clean F1':>10} {'0dB Acc':>10} {'0dB F1':>10} "
          f"{'Seconds':>9} {'Power W':>9} {'kWh':>11} {'Source':>14}", flush=True)
    for name, path in available.items():
        result = evaluate_checkpoint(path, cfg, fingerprints, test_conditions, device)
        energy_path = root / "logs" / name / "energy.json"
        energy = read_json(energy_path) if energy_path.is_file() else {}
        result.update(efficiency=efficiency.get(name), energy=energy or None)
        summary["models"][name] = result
        clean = result["test"]["clean"]
        noisy = result["test"].get("gaussian", {}).get("0", {})
        print(f"{name:<13} {fmt(clean['accuracy']):>10} {fmt(clean['macro_f1']):>10} "
              f"{fmt(noisy.get('accuracy')):>10} {fmt(noisy.get('macro_f1')):>10} "
              f"{fmt(energy.get('duration_seconds'), 1):>9} {fmt(energy.get('average_power_w'), 2):>9} "
              f"{fmt(energy.get('estimated_energy_kwh'), 7):>11} {energy.get('power_source', 'N/A'):>14}",
              flush=True)
        if name != "wav2vec2":
            summary["ablation"].append({
                "model": name,
                "multiscale": name in ("tf_msnet", "tf_msanet", "lite_msanet"),
                "tf_attention": name in ("tf_anet", "tf_msanet", "lite_msanet"),
                "residual_stats_pooling": name in ("tf_msanet", "lite_msanet"),
                "depthwise": name == "lite_msanet",
                "clean_macro_f1": clean["macro_f1"],
                "gaussian_0db_macro_f1": noisy.get("macro_f1"),
            })
    path = root / "metrics" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
