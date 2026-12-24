from .base_cnn import BaseCNN
from .lite_msanet import LiteMSANet
from .tf_anet import TFANet
from .tf_msanet import TFMSANet
from .tf_msnet import TFMSNet
from .wav2vec2_wrapper import Wav2Vec2Classifier


MODELS = {
    "base_cnn": BaseCNN,
    "tf_msnet": TFMSNet,
    "tf_anet": TFANet,
    "tf_msanet": TFMSANet,
    "lite_msanet": LiteMSANet,
    "wav2vec2": Wav2Vec2Classifier,
}


def build_model(model_name, num_classes, cfg):
    if model_name not in MODELS:
        raise ValueError(f"未知模型：{model_name}")
    model_class = MODELS[model_name]
    return model_class(num_classes, cfg) if model_name == "wav2vec2" else model_class(num_classes)


def input_type(model_name):
    return "waveform" if model_name == "wav2vec2" else "mel"
