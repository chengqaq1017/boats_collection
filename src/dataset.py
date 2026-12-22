"""五类船舶数据集的加载与图像预处理。

提供与训练/验证/测试一致的图像变换和 ``DataLoader`` 构建：
- 训练集默认使用随机裁剪、水平翻转、旋转与颜色抖动做数据增强；
- 验证集、测试集以及 ``augment=False``（消融 B：关闭增强）时统一使用
  ``Resize(256) + CenterCrop(224)`` 中心裁剪；
- 所有划分最后都转为张量并按 ImageNet 均值/标准差归一化。
"""

from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from .config import CLASS_TO_IDX, IMAGE_SIZE


def transform(training=False, augment=True):
    """构建图像预处理流水线。

    Parameters
    ----------
    training : bool
        是否为训练集。仅当 ``training=True`` 且 ``augment=True`` 时启用随机增强，
        其余情况使用 ``Resize(256) + CenterCrop(224)``。
    augment : bool
        是否启用训练集随机增强。``False`` 时（Day 5 消融 B：关闭数据增强）训练集
        改用与验证集一致的 ``Resize(256) + CenterCrop(224)``，保证单变量对照。

    Returns
    -------
    torchvision.transforms.Compose
        输出均包含 ``ToTensor`` 与 ImageNet 归一化。
    """
    # augment=False 时（Day 5 消融 B：关闭数据增强）训练集改用与验证集一致的 Resize(256)+CenterCrop(224)
    if training and augment:
        ops = [
            T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(0.2, 0.2, 0.2),
        ]
    else:
        ops = [T.Resize(256), T.CenterCrop(IMAGE_SIZE)]
    return T.Compose(ops + [
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def make_loader(root, split, batch_size, workers=0, pin_memory=False, augment=True):
    """按 ``ImageFolder`` 约定加载某个划分，并返回 ``DataLoader``。

    Parameters
    ----------
    root : Path
        数据集根目录（如 ``data/full_v1``），其下应有 ``train`` / ``val`` / ``test``
        子目录，每个子目录按五个类别名再分子目录。
    split : {"train", "val", "test"}
        要加载的划分。仅 ``train`` 打乱顺序，其余划分保持文件顺序。
    batch_size : int
        批次大小。
    workers : int
        数据加载子进程数，默认 0（单进程，便于测试与调试）。
    pin_memory : bool
        是否启用锁页内存，GPU 训练时可设为 True。
    augment : bool
        仅对 ``train`` 生效；设为 False 时关闭随机增强（消融 B）。

    Raises
    ------
    ValueError
        ``split`` 非法，或数据集的类别索引与 ``src.config.CLASS_TO_IDX`` 不一致。
    """
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    training = split == "train"
    dataset = ImageFolder(root / split, transform=transform(training, augment))
    if dataset.class_to_idx != CLASS_TO_IDX:
        raise ValueError(f"{split}: expected {CLASS_TO_IDX}, found {dataset.class_to_idx}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=workers, pin_memory=pin_memory)