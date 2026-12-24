from torch import nn

from .blocks import AttentiveStatsPooling, DSConvTFBlock, conv_stage
from .tf_msanet import ResidualTFStage


class LiteMSANet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_stage(1, 12, 2),
            ResidualTFStage(12, 24, DSConvTFBlock, attention_kernel=3),
            ResidualTFStage(24, 32, DSConvTFBlock, attention_kernel=3),
            conv_stage(32, 48, 2),
        )
        self.pool = AttentiveStatsPooling(48)
        self.classifier = nn.Linear(96, num_classes)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
