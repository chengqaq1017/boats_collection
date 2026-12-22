"""自建轻量基线 CNN（CustomCNN），用于与迁移学习模型对比。

结构：4 组 ``Conv3×3 + BatchNorm + ReLU + MaxPool2`` 逐级将通道数从 3 提升到
256（特征图边长由 224 下采样至 14），再接全局平均池化、Dropout(0.5) 与 5 类
全连接层；始终随机初始化、从头训练，无预训练权重。
"""

from torch import nn


class CustomCNN(nn.Module):
    """四层卷积的轻量五分类基线网络。

    Parameters
    ----------
    num_classes : int
        输出类别数（本项目为 5）。

    Forward
    -------
    images : torch.Tensor
        输入形状 ``[N, 3, 224, 224]``。
    returns : torch.Tensor
        原始 logits，形状 ``[N, num_classes]``（不加 softmax）。
    """

    def __init__(self, num_classes):
        super().__init__()
        layers = []
        channels = 3
        # 4 个阶段：每阶段 3×3 卷积 + BN + ReLU + 2×2 最大池化，通道 32→64→128→256
        for width in (32, 64, 128, 256):
            layers.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*layers)
        # 分类头：全局平均池化 → 展平 → Dropout(0.5) → 线性层输出 num_classes 个 logits
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.5), nn.Linear(channels, num_classes))

    def forward(self, images):
        """前向传播：返回 ``[N, num_classes]`` 的未归一化 logits。"""
        return self.head(self.features(images))