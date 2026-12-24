"""五类语音情感推理与辅助质检。置信度为未校准的模型分数。"""

import argparse
import json
import math
from pathlib import Path
import random
import sys
from threading import RLock
from time import perf_counter

import soundfile as sf
import torch

from .audio_utils import LogMel, add_noise_with_snr, fit_audio, read_audio
from .dataset import esc50_segment, noise_splits
from .models import MODELS, build_model, input_type
from .settings import PROJECT_ROOT, load_config

NAMES = {
    "base_cnn": "Base-CNN", "tf_msnet": "TF-MSNet", "tf_anet": "TF-ANet",
    "tf_msanet": "TF-MSANet", "lite_msanet": "Lite-MSANet", "wav2vec2": "Wav2Vec2-Base",
}
NEGATIVE = ("Angry", "Sad", "Fearful")


def elapsed(start):
    return (perf_counter() - start) * 1000


class AudioError(ValueError):
    pass


class InferenceEngine:
    def __init__(self, config_path="config.yaml", device=None):
        self.cfg = load_config(config_path)
        self.labels = self.cfg["data"]["labels"]
        if self.labels != ["Happy", "Angry", "Sad", "Fearful", "Neutral"]:
            raise ValueError("情感标签顺序不符合五分类契约")
        feature = self.cfg["feature"]
        self.rate = feature["sample_rate"]
        self.samples = round(self.rate * feature["duration"])
        self.mel = LogMel(self.rate, feature["n_fft"], feature["hop_length"], feature["n_mels"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            torch.set_num_threads(self.cfg["train"]["cpu_threads"])
        self.cache = {}
        self.lock = RLock()

    def list_models(self):
        with self.lock:
            return [
                {"model_id": name, "display_name": NAMES[name], "cached": name in self.cache,
                 "weight_exists": (PROJECT_ROOT / "outputs/checkpoints" / name / "best.pt").is_file()}
                for name in MODELS
            ]

    def _model(self, name):
        if name not in MODELS:
            raise ValueError(f"未知模型：{name}")
        with self.lock:
            if name not in self.cache:
                path = PROJECT_ROOT / "outputs/checkpoints" / name / "best.pt"
                if not path.is_file():
                    raise FileNotFoundError(f"缺少权重：{path}")
                saved = torch.load(path, map_location="cpu", weights_only=True)
                cfg = saved.get("config", {})
                if (saved.get("model") != name or cfg.get("data", {}).get("labels") != self.labels
                        or cfg.get("feature") != self.cfg["feature"] or "state_dict" not in saved):
                    raise ValueError(f"权重或元数据不匹配：{path}")
                if name == "wav2vec2" and not cfg.get("model", {}).get("wav2vec2_architecture"):
                    raise ValueError("缺少 Wav2Vec2 架构元数据")
                model = build_model(name, len(self.labels), cfg)
                model.load_state_dict(saved["state_dict"], strict=True)
                self.cache[name] = model.to(self.device).eval()
            return self.cache[name]

    def _batch_size(self, name):
        key = "wav2vec2_batch_size" if name == "wav2vec2" else "batch_size"
        return self.cfg["train"][key]

    @torch.inference_mode()
    def _predict_waveforms(self, model_id, waveforms):
        model = self._model(model_id)
        size = self._batch_size(model_id)
        results = []
        for offset in range(0, len(waveforms), size):
            inputs = [fit_audio(w, self.samples) for w in waveforms[offset:offset + size]]
            if input_type(model_id) == "mel":
                inputs = [self.mel(w) for w in inputs]
            with self.lock:
                x = torch.stack(inputs).to(self.device)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                start = perf_counter()
                logits = model(x)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                ms = elapsed(start)
            probabilities = logits.softmax(dim=1).cpu()
            if probabilities.shape != (len(inputs), len(self.labels)) or not probabilities.isfinite().all():
                raise RuntimeError(f"{model_id} 输出无效")
            for row in probabilities.tolist():
                scores = dict(zip(self.labels, row))
                emotion = max(scores, key=scores.get)
                result = dict(emotion=emotion, confidence=scores[emotion], probabilities=scores)
                if len(inputs) == 1:
                    result["inference_ms"] = ms
                results.append(result)
        return results

    def _read(self, path):
        try:
            audio = read_audio(path, self.rate)
        except (OSError, RuntimeError, ValueError) as exc:
            raise AudioError(f"无法解码音频：{Path(path).name}，{exc}") from exc
        if not audio.isfinite().all():
            raise AudioError("音频含非有限值")
        return audio

    def _center(self, path):
        audio = self._read(path)
        start = max(0, (len(audio) - self.samples) // 2)
        clip = audio[start:start + self.samples]
        if not clip.any():
            raise ValueError("分析区间为纯静音")
        return audio, clip, dict(duration_s=len(audio) / self.rate, analyzed_start_s=start / self.rate,
                                 analyzed_end_s=(start + len(clip)) / self.rate)

    def predict(self, audio_path, model_id):
        self._model(model_id)
        start = perf_counter()
        _, clip, times = self._center(audio_path)
        result = self._predict_waveforms(model_id, [clip])[0]
        return dict(model_id=model_id, **times, **result, processing_ms=elapsed(start))

    def _preview(self, audio, clip):
        buckets = torch.tensor_split(audio, min(len(audio), 1000))
        mel = self.mel(fit_audio(clip, self.samples))
        if not mel.isfinite().all():
            raise ValueError("谱图含非有限值")
        return dict(sample_rate=self.rate, envelope=[[b.min().item(), b.max().item()] for b in buckets],
                    log_mel=mel[0].tolist(), feature="standardized_log_mel")

    def audio_preview(self, audio_path):
        audio, clip, times = self._center(audio_path)
        return {**times, **self._preview(audio, clip)}

    def analyze_long(self, audio_path, model_id, threshold=0.6, negative_labels=NEGATIVE):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("阈值须在 0 到 1 之间")
        if not set(negative_labels).issubset(self.labels):
            raise ValueError("未知负面情感标签")
        self._model(model_id)
        start = perf_counter()
        audio = self._read(audio_path)
        last = max(0, len(audio) - self.samples)
        step = self.samples // 2
        offsets = list(range(0, last + 1, step))
        if offsets[-1] != last:
            offsets.append(last)
        segments, intervals = [], []
        flagged = 0
        size = self._batch_size(model_id)
        for index in range(0, len(offsets), size):
            clips = [audio[i:i + self.samples] for i in offsets[index:index + size]]
            active = [bool(clip.any()) for clip in clips]
            predictions = iter(self._predict_waveforms(model_id, [c for c, ok in zip(clips, active) if ok]))
            for pos, clip, ok in zip(offsets[index:index + size], clips, active):
                end = pos + len(clip)
                result = next(predictions) if ok else dict(emotion=None, confidence=None, probabilities=None)
                mark = ok and result["emotion"] in negative_labels and result["confidence"] >= threshold
                segments.append(dict(start_s=pos / self.rate, end_s=end / self.rate,
                                     status="ok" if ok else "silence", flagged=mark, **result))
                if mark:
                    flagged += 1
                    if intervals and pos <= intervals[-1][1]:
                        intervals[-1][1] = end
                    else:
                        intervals.append([pos, end])
        covered = sum(b - a for a, b in intervals)
        return dict(model_id=model_id, duration_s=len(audio) / self.rate, segments=segments,
                    window_count=len(segments), valid_window_count=sum(s["status"] == "ok" for s in segments),
                    flagged_window_count=flagged, flagged_duration_s=covered / self.rate,
                    flagged_ratio=covered / len(audio), processing_ms=elapsed(start),
                    flagged_intervals=[dict(start_s=a / self.rate, end_s=b / self.rate) for a, b in intervals])

    def analyze_batch(self, audio_paths, model_id, threshold=0.6, negative_labels=NEGATIVE):
        self._model(model_id)
        start = perf_counter()
        items = []
        failed = 0
        for index, path in enumerate(audio_paths):
            item = dict(index=index, filename=Path(path).name)
            try:
                result = self.analyze_long(path, model_id, threshold, negative_labels)
            except AudioError as exc:
                item.update(status="error", error=str(exc))
                failed += 1
            else:
                item.update(status="ok", **result)
            items.append(item)
        if not items:
            raise ValueError("批次为空")
        return dict(total=len(items), success_count=len(items) - failed, failed_count=failed,
                    items=items, processing_ms=elapsed(start))

    def compare_noise(self, audio_path, model_ids, noise_type, snr_db, seed=42, output_path=None):
        if not math.isfinite(snr_db) or not -5 <= snr_db <= 20:
            raise ValueError("SNR 须在 -5 到 20 dB 之间")
        names = list(model_ids)
        if not names or len(set(names)) != len(names):
            raise ValueError("须指定至少一个模型且不能重复")
        for name in names:
            self._model(name)
        _, clip, times = self._center(audio_path)
        clean = fit_audio(clip, self.samples)
        if noise_type == "gaussian":
            noise = torch.randn(self.samples, generator=torch.Generator().manual_seed(seed))
            source = "gaussian"
        elif noise_type == "esc50":
            paths = noise_splits(self.cfg).get("test")
            if not paths:
                raise FileNotFoundError("缺少 ESC-50 测试噪声清单")
            noise, path = esc50_segment(paths, {}, self.rate, self.samples, random.Random(seed))
            source = path.name
        else:
            raise ValueError(f"未知噪声类型：{noise_type}")
        noisy = add_noise_with_snr(clean, noise, snr_db)
        signal = clean.double()
        actual = (10 * torch.log10(signal.square().sum() / (noisy - signal).square().sum())).item()
        if not math.isfinite(actual) or abs(actual - snr_db) >= 0.1:
            raise ValueError("实际 SNR 超出允许误差")
        models = {}
        for name in names:
            models[name] = {}
            for key, waveform in (("clean", clean), ("noisy", noisy)):
                start = perf_counter()
                prediction = self._predict_waveforms(name, [waveform])[0]
                models[name][key] = dict(**prediction, processing_ms=elapsed(start))
        previews = {"clean": self._preview(clean, clean), "noisy": self._preview(noisy, noisy)}
        if output_path is not None:
            target = Path(output_path)
            if target.resolve() == Path(audio_path).resolve() or (
                    target.exists() and target.samefile(audio_path)):
                raise ValueError("禁止覆盖源音频")
            sf.write(target, noisy.numpy(), self.rate, format="WAV", subtype="FLOAT")
        return dict(**times, noise_type=noise_type, requested_snr_db=float(snr_db), actual_snr_db=actual,
                    seed=int(seed), noise_source=source, models=models, previews=previews,
                    output_path=str(output_path) if output_path is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models")
    for name in ("predict", "long", "batch", "noise"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--audio", required=True, nargs="+" if name == "batch" else None)
        if name == "noise":
            cmd.add_argument("--models", choices=MODELS, nargs="+", required=True)
            cmd.add_argument("--noise-type", choices=["gaussian", "esc50"], required=True)
            cmd.add_argument("--snr", type=float, required=True)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--output")
        else:
            cmd.add_argument("--model", choices=MODELS, required=True)
            if name != "predict":
                cmd.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()
    try:
        engine = InferenceEngine(device=args.device)
        if args.command == "models":
            result = engine.list_models()
        elif args.command == "predict":
            result = engine.predict(args.audio, args.model)
        elif args.command == "noise":
            result = engine.compare_noise(args.audio, args.models, args.noise_type, args.snr,
                                          args.seed, args.output)
        else:
            analyze = engine.analyze_long if args.command == "long" else engine.analyze_batch
            result = analyze(args.audio, args.model, args.threshold)
        sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    except Exception as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
