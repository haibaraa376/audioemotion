from torch import nn

from .base_cnn import BaseCNN
from .blocks import TFAttention


class TFANet(BaseCNN):
    def __init__(self, num_classes):
        super().__init__(num_classes)
        for index in (1, 2):
            self.features[index] = nn.Sequential(self.features[index], TFAttention())
