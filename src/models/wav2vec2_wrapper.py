from torch import nn


class Wav2Vec2Classifier(nn.Module):
    def __init__(self, num_classes, cfg):
        super().__init__()
        from transformers import AutoModelForAudioClassification, Wav2Vec2Config

        labels = cfg["data"]["labels"]
        id2label = dict(enumerate(labels))
        model_cfg = cfg["model"]
        if "wav2vec2_architecture" in model_cfg:
            architecture = Wav2Vec2Config.from_dict(model_cfg["wav2vec2_architecture"])
            self.model = AutoModelForAudioClassification.from_config(
                architecture, attn_implementation="eager",
            )
        else:
            self.model = AutoModelForAudioClassification.from_pretrained(
                model_cfg["wav2vec2_source"], num_labels=num_classes,
                id2label=id2label, label2id={label: index for index, label in id2label.items()},
                ignore_mismatched_sizes=True, attn_implementation="eager",
            )
        if model_cfg.get("wav2vec2_freeze_feature_encoder", False):
            self.model.freeze_feature_encoder()

    def forward(self, x):
        variance = x.var(dim=-1, unbiased=False, keepdim=True)
        x = (x - x.mean(dim=-1, keepdim=True)) / (variance + 1e-7).clamp_min(1e-7).sqrt()
        return self.model(input_values=x).logits
