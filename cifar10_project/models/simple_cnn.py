"""自设计的 VGG 风格小型 CNN(对应作业基础要求:含 BatchNorm 与 Dropout 正则化)。"""
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """3×3 卷积 + BatchNorm + ReLU"""

    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """3 个卷积阶段(每阶段 2 层 Conv-BN-ReLU + MaxPool)→ 全局平均池化 → Dropout + 全连接。

    对 32×32 输入特征图尺寸变化:32→16→8→4,约 0.8M 参数,单卡训练很快。
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 64), ConvBlock(64, 64), nn.MaxPool2d(2),        # 32 → 16
            ConvBlock(64, 128), ConvBlock(128, 128), nn.MaxPool2d(2),    # 16 → 8
            ConvBlock(128, 256), ConvBlock(256, 256), nn.MaxPool2d(2),   # 8 → 4
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, num_classes))
        self.gradcam_layer = self.features[-2]  # 最后一个卷积块,供 Grad-CAM 挂钩

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)
