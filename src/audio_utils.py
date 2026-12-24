"""统一波形预处理、Log-Mel 特征和全波形 RMS 信噪比。"""

from math import gcd, isfinite

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F


def read_audio(path, sample_rate=16000):
    waveform, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError(f"空音频或含有 NaN/Inf：{path}")
    waveform = waveform.mean(axis=1)
    if source_rate != sample_rate:
        divisor = gcd(source_rate, sample_rate)
        waveform = resample_poly(waveform, sample_rate // divisor, source_rate // divisor)
    return torch.from_numpy(waveform)


def fit_audio(waveform, samples):
    """从中心裁剪过长语音，在尾部补齐较短语音。"""
    start = max(0, (waveform.numel() - samples) // 2)
    waveform = waveform[start:start + samples]
    return F.pad(waveform, (0, samples - waveform.numel()))


class LogMel:
    def __init__(self, sample_rate, n_fft, hop_length, n_mels):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(n_fft)
        frequencies = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
        max_mel = 2595 * np.log10(1 + sample_rate / 1400)
        edges = 700 * (10 ** (torch.linspace(0, max_mel, n_mels + 2) / 2595) - 1)
        left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        self.filters = torch.minimum(
            (frequencies - left) / (center - left),
            (right - frequencies) / (right - center),
        ).clamp_min(0)

    def __call__(self, waveform):
        spectrum = torch.stft(
            waveform, self.n_fft, self.hop_length, window=self.window, return_complex=True,
        )
        mel = (self.filters @ spectrum.abs().square()).clamp_min(1e-10).log()
        mel = (mel - mel.mean()) / mel.std(unbiased=False).clamp_min(1e-6)
        return mel.unsqueeze(0)


def add_noise_with_snr(waveform, noise, snr_db):
    """将等长噪声缩放后叠加，不限幅；静音信号保持静音。"""
    if waveform.shape != noise.shape or not waveform.numel():
        raise ValueError("波形和噪声必须等长且非空")
    signal_rms = waveform.double().square().mean().sqrt()
    noise_rms = noise.double().square().mean().sqrt()
    if not isfinite(snr_db) or not torch.isfinite(signal_rms) or not torch.isfinite(noise_rms):
        raise ValueError("信号、噪声和 SNR 必须为有限值")
    if signal_rms == 0:
        return waveform.clone()
    if noise_rms == 0:
        raise ValueError("静音噪声无法达到指定 SNR")
    scale = (signal_rms / noise_rms) * 10 ** (-snr_db / 20)
    return (waveform.double() + noise.double() * scale).to(waveform.dtype)
