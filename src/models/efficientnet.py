from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0 as _efficientnet_b0


def efficientnet_b0(num_classes, pretrained=False):
    """EfficientNet-B0（ImageNet 结构，输入 224×224，输出 num_classes 维 logits）。

    pretrained=True 时加载 ImageNet 权重（需联网或本地已缓存）；
    pretrained=False 时随机初始化，完全不联网下载。
    """
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = _efficientnet_b0(weights=weights, progress=False)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model