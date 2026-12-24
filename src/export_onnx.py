"""把已训练的 Wav2Vec2 四分类模型导出为固定音频长度的 ONNX。"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEST_MODEL_DIR = PROJECT_ROOT / "outputs" / "best_model"
ONNX_PATH = PROJECT_ROOT / "outputs" / "model.onnx"
# 此导出器仍服务于已经部署的旧版四分类网站。
LABEL2ID = {"happy": 0, "angry": 1, "sad": 2, "fearful": 3}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}
# 网站单次输入上限为 65535 点，因此导出固定 4 秒的 16 kHz 波形。
WEB_AUDIO_DURATION_SECONDS = 4


class OneHotPrediction(torch.nn.Module):
    """在模型内部取最大 logit，并输出 float32 的四分类 one-hot。"""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        # 训练时 AudioCollator 只调用 feature_extractor.pad()，没有执行 __call__ 中的归一化。
        # 因此这里直接输入 float32 波形，保持与训练时相同的输入分布。
        logits = self.model(input_values=input_values).logits
        predicted_class = torch.argmax(logits, dim=-1)
        return torch.nn.functional.one_hot(predicted_class, num_classes=len(LABEL2ID)).to(torch.float32)


def main() -> None:
    with (PROJECT_ROOT / "config.yaml").open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("config.yaml 内容无效")
    sample_rate = int(config["feature"]["sample_rate"] if "feature" in config else config["sample_rate"])
    fixed_audio_length = sample_rate * WEB_AUDIO_DURATION_SECONDS
    if sample_rate <= 0 or fixed_audio_length > 65535:
        raise ValueError("网站输入长度必须为 1 到 65535 个采样点")
    if not BEST_MODEL_DIR.is_dir():
        raise FileNotFoundError(f"找不到训练好的模型：{BEST_MODEL_DIR}")

    extractor = AutoFeatureExtractor.from_pretrained(BEST_MODEL_DIR)
    model = AutoModelForAudioClassification.from_pretrained(BEST_MODEL_DIR, attn_implementation="eager")
    if extractor.sampling_rate != sample_rate:
        raise ValueError("config.yaml 的 sample_rate 与保存的特征提取器不一致")
    if model.config.num_labels != len(LABEL2ID) or model.config.label2id != LABEL2ID:
        raise ValueError("保存模型的四分类标签 ID 与训练代码不一致")
    if {int(key): value for key, value in model.config.id2label.items()} != ID2LABEL:
        raise ValueError("保存模型的类别顺序与训练代码不一致")

    model.eval().cpu()
    wrapper = OneHotPrediction(model).eval()
    example = torch.zeros((1, fixed_audio_length), dtype=torch.float32)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        # 仅 batch 轴可变；音频长度固定，网站需传入准确数量的采样点。
        torch.onnx.export(
            wrapper,
            (example,),
            ONNX_PATH,
            input_names=["input_values"],
            output_names=["predicted_class"],
            dynamic_axes={"input_values": {0: "batch"}, "predicted_class": {0: "batch"}},
            opset_version=17,
            dynamo=False,
            external_data=False,
        )

    # 只做一次最基本的 ONNX Runtime 检查，不运行训练或数据集评估。
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    if input_meta.name != "input_values" or input_meta.type != "tensor(float)" or input_meta.shape != ["batch", fixed_audio_length]:
        raise RuntimeError(f"ONNX 输入不符合要求：{input_meta.name}, {input_meta.type}, {input_meta.shape}")
    if output_meta.name != "predicted_class" or output_meta.type != "tensor(float)" or output_meta.shape != ["batch", len(LABEL2ID)]:
        raise RuntimeError(f"ONNX 输出不符合要求：{output_meta.name}, {output_meta.type}, {output_meta.shape}")
    predicted_class = session.run(["predicted_class"], {"input_values": np.zeros((1, fixed_audio_length), dtype=np.float32)})[0]
    if predicted_class.shape != (1, len(LABEL2ID)) or predicted_class.dtype != np.float32:
        raise RuntimeError(f"ONNX Runtime 输出不符合要求：{predicted_class.shape}, {predicted_class.dtype}")
    if not np.isin(predicted_class, [0.0, 1.0]).all() or not np.all(predicted_class.sum(axis=1) == 1.0):
        raise RuntimeError(f"ONNX Runtime 输出不是严格 one-hot：{predicted_class}")

    print(f"ONNX: {ONNX_PATH}")
    print(f"Size: {ONNX_PATH.stat().st_size} bytes")
    print(f"Input: {input_meta.name}, {input_meta.type}, {input_meta.shape}")
    print(f"Output: {output_meta.name}, {output_meta.type}, {output_meta.shape}")
    print(f"Labels: {[ID2LABEL[index] for index in range(len(ID2LABEL))]}")
    print(f"ONNX Runtime: OK, output shape {predicted_class.shape}, dtype {predicted_class.dtype}")
    print(f"Actual output: {predicted_class}")


if __name__ == "__main__":
    main()
