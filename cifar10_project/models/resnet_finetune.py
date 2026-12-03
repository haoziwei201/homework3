"""ResNet-18:支持 ImageNet 预训练微调与从零训练两种模式。"""
import torch.nn as nn
from torchvision import models


def resnet18(num_classes=10, pretrained=False, adapt_small_input=False):
    """构建 ResNet-18 并把分类头换成 10 类。

    - pretrained=True 加载 ImageNet 预训练权重,用于微调(transfer learning)
    - adapt_small_input=True 时(32×32 输入)把 7×7/stride-2 首卷积换成 3×3/stride-1,
      并去掉 maxpool,避免小图的特征图过早缩小
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if adapt_small_input:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.gradcam_layer = model.layer4  # 供 Grad-CAM 挂钩
    return model
