import torch
from torch import nn


def conv_stage(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


class TFMultiScaleBlock(nn.Module):
    """分别用两个时间尺度和两个频率尺度提取局部模式。"""

    def __init__(self, in_channels, out_channels, stride=1, depthwise=False):
        super().__init__()
        width = max(2, out_channels // 4)
        self.branches = nn.ModuleList()
        for height, width_kernel in ((1, 5), (1, 9), (5, 1), (9, 1)):
            kernel = (height, width_kernel)
            padding = (height // 2, width_kernel // 2)
            if depthwise:
                branch = nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel, stride, padding,
                              groups=in_channels, bias=False),
                    nn.Conv2d(in_channels, width, 1, bias=False),
                )
            else:
                branch = nn.Conv2d(in_channels, width, kernel, stride, padding, bias=False)
            self.branches.append(branch)
        self.fuse = nn.Sequential(
            nn.Conv2d(4 * width, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))


class DSConvTFBlock(TFMultiScaleBlock):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(in_channels, out_channels, stride, depthwise=True)


class TFAttention(nn.Module):
    """对时间帧与频率位置分别生成通道共享的权重。"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.time = nn.Conv1d(2, 1, kernel_size, padding=kernel_size // 2)
        self.frequency = nn.Conv1d(2, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        time = torch.stack((x.mean(dim=(1, 2)), x.amax(dim=(1, 2))), dim=1)
        freq = torch.stack((x.mean(dim=(1, 3)), x.amax(dim=(1, 3))), dim=1)
        return x * self.time(time).sigmoid().unsqueeze(2) * self.frequency(freq).sigmoid().unsqueeze(3)


class AttentiveStatsPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels, max(4, channels // 4), 1),
            nn.Tanh(),
            nn.Conv1d(max(4, channels // 4), channels, 1),
        )

    def forward(self, x):
        x = x.mean(dim=2)
        weights = self.attention(x).float().softmax(dim=-1)
        mean = (weights * x).sum(dim=-1, keepdim=True)
        variance = (weights * (x - mean).square()).sum(dim=-1)
        return torch.cat((mean.squeeze(-1), variance.clamp_min(1e-5).sqrt()), dim=1)
