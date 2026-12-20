from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from .config import CLASS_TO_IDX, IMAGE_SIZE


def transform(training=False, augment=True):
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
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    training = split == "train"
    dataset = ImageFolder(root / split, transform=transform(training, augment))
    if dataset.class_to_idx != CLASS_TO_IDX:
        raise ValueError(f"{split}: expected {CLASS_TO_IDX}, found {dataset.class_to_idx}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=workers, pin_memory=pin_memory)
