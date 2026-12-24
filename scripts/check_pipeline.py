"""验证固定划分、两种 DataLoader 输入和叠加后的实测信噪比。"""

from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.audio_utils import add_noise_with_snr
from src.dataset import RavdessDataset, noise_splits, read_split
from src.settings import SPLITS, load_config


def main():
    cfg = load_config()
    torch.set_num_threads(cfg["train"]["cpu_threads"])
    actors = [{record.actor_id for record in read_split(cfg, split)} for split in SPLITS]
    assert all(not (first & second) for first, second in combinations(actors, 2))
    assert actors == [set(cfg["data"]["actors"][split]) for split in SPLITS]
    feature = cfg["feature"]
    samples = round(feature["sample_rate"] * feature["duration"])
    frames = 1 + samples // feature["hop_length"]
    for split in SPLITS:
        for mode, shape in (("mel", (1, feature["n_mels"], frames)), ("waveform", (samples,))):
            dataset = RavdessDataset(cfg, split, mode)
            for batch in DataLoader(dataset, batch_size=8):
                assert batch["input_values"].shape == (len(batch["labels"]), *shape)
                assert torch.isfinite(batch["input_values"]).all()
            print(f"{split} {mode}: [B, {', '.join(map(str, shape))}], finite")

    clean = RavdessDataset(cfg, "test", "waveform")
    noise_types = ["gaussian"]
    noise = noise_splits(cfg)
    if noise:
        print(f"ESC-50 train={len(noise['train'])}, test={len(noise['test'])}, file/source overlap=0")
        noise_types.append("esc50")
    for noise_type in noise_types:
        for snr in cfg["noise"]["test_snr_db"]:
            noisy = RavdessDataset(cfg, "test", "waveform", noise_type, snr, cfg["train"]["seed"])
            errors = []
            for index in range(len(clean)):
                signal = clean[index]["input_values"].double()
                mixed = noisy[index]["input_values"]
                if index == 0:
                    assert torch.equal(mixed, noisy[index]["input_values"])
                residual = mixed.double() - signal
                actual = 10 * (signal.square().sum() / residual.square().sum()).log10()
                errors.append(abs(actual.item() - snr))
            assert max(errors) < 0.1
            print(f"{noise_type} {snr:3d} dB: maximum error {max(errors):.8f} dB")
    silence = torch.zeros(samples)
    assert torch.equal(add_noise_with_snr(silence, torch.ones_like(silence), 0), silence)


if __name__ == "__main__":
    main()
