from torch import nn

from .blocks import AttentiveStatsPooling, TFAttention, TFMultiScaleBlock, conv_stage


class ResidualTFStage(nn.Module):
    def __init__(self, in_channels, out_channels, block=TFMultiScaleBlock, attention_kernel=7):
        super().__init__()
        self.transform = nn.Sequential(
            block(in_channels, out_channels, stride=2),
            TFAttention(attention_kernel),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(self.transform(x) + self.skip(x))


class TFMSANet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_stage(1, 24, 2),
            ResidualTFStage(24, 48),
            ResidualTFStage(48, 72),
            conv_stage(72, 96, 2),
        )
        self.pool = AttentiveStatsPooling(96)
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
