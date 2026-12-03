"""模型工厂:train / evaluate / visualize 统一通过 build_model 构建,保证结构一致。"""
from .resnet_finetune import resnet18
from .simple_cnn import SimpleCNN


def build_model(name, num_classes=10, pretrained=False, image_size=32):
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    if name in ("resnet18_scratch", "resnet18_pretrained"):
        # 32×32 输入时需适配首层卷积;224 输入用标准结构
        return resnet18(num_classes, pretrained=pretrained,
                        adapt_small_input=image_size <= 32)
    raise ValueError(f"未知模型名: {name}")
