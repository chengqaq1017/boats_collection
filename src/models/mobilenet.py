from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2 as _mobilenet_v2


def mobilenet_v2(num_classes, pretrained=False):
    """MobileNetV2（ImageNet 结构，输入 224×224，输出 num_classes 维 logits）。

    pretrained=True 时加载 ImageNet 权重（需联网或本地已缓存）；
    pretrained=False 时随机初始化，完全不联网下载。
    """
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = _mobilenet_v2(weights=weights, progress=False)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model