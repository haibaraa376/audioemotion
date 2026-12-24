"""对一条固定长度语音进行前后向冒烟测试及模型级复杂度测量。"""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.flop_counter import FlopCounterMode

from src.dataset import RavdessDataset
from src.models import MODELS, build_model, input_type
from src.settings import PROJECT_ROOT, load_config


def benchmark(model, x, device, repeats):
    model.to(device).eval()
    x = x.to(device)
    with torch.inference_mode():
        for _ in range(5):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        for _ in range(repeats):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return 1000 * (perf_counter() - start) / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats 必须大于 0")
    cfg = load_config(args.config)
    torch.set_num_threads(cfg["train"]["cpu_threads"])
    torch.manual_seed(cfg["train"]["seed"])
    cpu = torch.device("cpu")
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    inputs = {}
    for mode in ("mel", "waveform"):
        sample = RavdessDataset(cfg, "val", mode)[0]
        inputs[mode] = sample["input_values"].unsqueeze(0)
    count = len(cfg["data"]["labels"])
    rows = []
    for name in MODELS:
        x = inputs[input_type(name)]
        model = build_model(name, count, cfg).to(device).train()
        if name == "wav2vec2":
            # 冒烟测试覆盖全部编码器层，训练脚本仍使用预训练配置的 LayerDrop。
            model.model.config.layerdrop = 0.0
        logits = model(x.to(device))
        assert logits.shape == (1, count) and torch.isfinite(logits).all()
        F.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device=device)).backward()
        invalid_gradients = [
            key for key, parameter in model.named_parameters()
            if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all())
        ]
        if invalid_gradients:
            raise RuntimeError(f"{name}: missing or non-finite gradients in {invalid_gradients}")
        model.zero_grad(set_to_none=True)
        del logits
        params = sum(p.numel() for p in model.parameters())
        mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1_000_000
        cpu_ms = benchmark(model, x, cpu, args.repeats)
        gpu_ms = benchmark(model, x, device, args.repeats) if has_cuda else None
        model.to(cpu).eval()
        # FLOP 计数器无法跟踪权重归一化的参数化卷积。延迟仍通过原始模型测量。
        for module in model.modules():
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(x)
        row = {
            "model": name,
            "params": params,
            "flops": counter.get_total_flops(),
            "weight_mb": mb,
            "cpu_ms": cpu_ms,
            "gpu_ms": gpu_ms,
        }
        rows.append(row)
        print(f"{name}: forward/backward OK", flush=True)
        del model
    params = {row["model"]: row["params"] for row in rows}
    compression = 1 - params["lite_msanet"] / params["tf_msanet"]
    assert compression >= 0.5
    metadata = {
        "duration_seconds": cfg["feature"]["duration"],
        "cpu_threads": torch.get_num_threads(),
        "gpu_device": torch.cuda.get_device_name() if has_cuda else None,
        "latency_repeats": args.repeats,
        "latency_scope": "FP32 model forward, batch=1, excludes preprocessing and transfer",
        "flops_method": "torch FlopCounterMode, materialized weight parametrizations; supported operators only; multiply-add=2",
        "lite_parameter_reduction": compression,
        "models": rows,
    }
    output = PROJECT_ROOT / "outputs" / "metrics"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "model_profile.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "model_profile.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{'Model':<13} {'Params':>12} {'FLOPs':>15} {'MB':>9} {'CPU ms':>9} {'GPU ms':>9}")
    for row in rows:
        gpu = f"{row['gpu_ms']:.3f}" if row["gpu_ms"] is not None else "N/A"
        print(f"{row['model']:<13} {row['params']:12,} {row['flops']:15,} "
              f"{row['weight_mb']:9.3f} {row['cpu_ms']:9.3f} {gpu:>9}")
    print(f"Lite parameter reduction: {compression:.2%}")


if __name__ == "__main__":
    main()
