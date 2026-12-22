"""模型注册表与统一构建入口。

当前支持四类五分类模型：``custom_cnn``、``resnet18``、``mobilenet_v2``、
``efficientnet_b0``。所有 ``build_model`` 返回的模型输入 ``[N, 3, 224, 224]``，
输出 ``[N, 5]`` 原始 logits（不加 softmax）。

约定：
- ``pretrained=True`` 表示加载 ImageNet 预训练权重（仅前三个 torchvision 模型支持，
  首次使用需联网或已有本地缓存）；
- ``pretrained=False`` 时随机初始化、完全不联网下载，用于加载已保存的 ``best.pth``
  以及避免测试时下载权重。
"""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from ..config import CLASS_TO_IDX
from .custom_cnn import CustomCNN
from .efficientnet import efficientnet_b0
from .mobilenet import mobilenet_v2

MODELS = ("custom_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0")
# 已注册的可用模型名称（顺序与文档、实验表一致）


def build_model(name, pretrained=False):
    """按名称构建模型并返回 ``[batch, 5]`` 的 logits。

    Parameters
    ----------
    name : str
        模型名称，必须是 ``MODELS`` 之一。
    pretrained : bool
        是否加载 ImageNet 预训练权重。``custom_cnn`` 仅支持 ``pretrained=False``，
        其余三个模型默认随机初始化（``False``），加载 checkpoint 时无需联网。

    Raises
    ------
    ValueError
        模型名称不受支持，或对 ``custom_cnn`` 请求预训练权重。

    Notes
    -----
    输出层已替换为 5 类（散货船、集装箱船、客船、油轮、拖轮）线性层；
    新增模型需同时在 ``MODELS`` 与本函数中注册。
    """
    classes = len(CLASS_TO_IDX)
    if name == "custom_cnn" and not pretrained:
        return CustomCNN(classes)
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights, progress=False)
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model
    if name == "mobilenet_v2":
        return mobilenet_v2(classes, pretrained)
    if name == "efficientnet_b0":
        return efficientnet_b0(classes, pretrained)
    raise ValueError(f"Unsupported model/weights: {name}, pretrained={pretrained}")