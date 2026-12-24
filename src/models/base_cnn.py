from torch import nn

from .blocks import conv_stage


class BaseCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_stage(1, 24, 2),
            conv_stage(24, 48, 2),
            conv_stage(48, 72, 2),
            conv_stage(72, 96, 2),
        )
        self.classifier = nn.Linear(96, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).mean(dim=(2, 3)))
