"""民用船舶五分类训练主脚本：支持 CustomCNN、ResNet-18、MobileNetV2、EfficientNet-B0、CUDA AMP、消融开关与断点续训。"""
import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import CLASS_TO_IDX, LOG_FIELDS, SEED
from .dataset import make_loader
from .models import MODELS, build_model


def run_epoch(model, loader, criterion, device, scaler, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                logits = model(images)
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += len(targets)
            correct += (logits.detach().argmax(1) == targets).sum().item()
            loss_sum += loss.item() * len(targets)
    return loss_sum / total, correct / total


def save(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train(config, folder, device, resume=False, stop_after=None):
    """按给定 config 在 train/val 上训练模型，自动保存 best.pth、last.pth 与 history.csv（不读取 test）。"""
    latest = folder / "last.pth"
    if resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["class_to_idx"] != CLASS_TO_IDX:
            raise ValueError("Class mapping changed")
        config = state["config"]
    elif folder.exists():
        raise FileExistsError(f"Use --resume or a new --run path: {folder}")

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    cuda = device.type == "cuda"
    # 旧 checkpoint 的 config 没有 augment 键时按默认 True（保留数据增强）处理
    augment = config.get("augment", True)
    train_loader, val_loader = [
        make_loader(Path(config["data"]), split, config["batch_size"], config["workers"], cuda,
                    augment=augment)
        for split in ("train", "val")
    ]
    model = build_model(config["model"], config["pretrained"] and not resume).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and config["amp"])
    history = []
    best = -1
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    if resume:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best = state["history"], state["best_acc"]
        torch.set_rng_state(state["rng"])
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])

    print(config, device, "AMP:", scaler.is_enabled(), flush=True)
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, criterion, device, scaler, optimizer)
        val = run_epoch(model, val_loader, criterion, device, scaler)
        scheduler.step()
        row = dict(zip(LOG_FIELDS, (epoch, *tr, *val, lr), strict=True))
        history.append(row)
        print(row, flush=True)
        snapshot = dict(config=config, class_to_idx=CLASS_TO_IDX, epoch=epoch,
                        model=model.state_dict(), val_acc=val[1])
        if val[1] > best:
            best = val[1]
            save(snapshot, folder / "best.pth")
        save(dict(snapshot, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                  scaler=scaler.state_dict(), history=history, best_acc=best,
                  rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if cuda else None),
             latest)
        with (folder / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(history)
        if epoch == stop_after:
            break
    return history


def main():
    parser = argparse.ArgumentParser(
        description="训练民用船舶五分类模型（仅读取 train/val，不触碰 test；自动保存 best.pth、last.pth 与 history.csv）")
    parser.add_argument("--model", choices=MODELS, default="custom_cnn",
                        help="模型名称，可选 custom_cnn / resnet18 / mobilenet_v2 / efficientnet_b0（默认 custom_cnn）")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="已划分的数据集根目录，需包含 train/ 与 val/（默认 data）")
    parser.add_argument("--run", type=Path, required=True,
                        help="实验输出目录（新实验必须为不存在的目录，断点续训配合 --resume 复用原目录）")
    parser.add_argument("--epochs", type=int, default=30, help="训练总轮数（默认 30，正式实验推荐 40）")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小（默认 32，显存紧张可改 16）")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数（Windows 推荐 0）")
    parser.add_argument("--lr", type=float,
                        help="初始学习率（不指定时预训练微调默认 1e-4，从头训练默认 1e-3）")
    parser.add_argument("--scratch", action="store_true",
                        help="关闭 ImageNet 预训练权重、从头随机初始化训练（消融 A）")
    parser.add_argument("--no-amp", action="store_true", help="关闭 CUDA 自动混合精度训练")
    parser.add_argument("--no-aug", action="store_true",
                        help="关闭训练集随机数据增强，改用与验证集一致的 Resize(256)+CenterCrop(224)（消融 B）")
    parser.add_argument("--resume", action="store_true",
                        help="从 --run/last.pth 恢复训练（沿用原配置、优化器、调度器与随机状态）")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="运行设备，默认有 GPU 时使用 cuda，否则自动回退 cpu")
    args = parser.parse_args()
    pretrained = args.model != "custom_cnn" and not args.scratch
    lr = args.lr if args.lr is not None else (1e-4 if pretrained else 1e-3)
    if min(args.batch_size, args.epochs, lr) <= 0 or not math.isfinite(lr) or args.workers < 0:
        parser.error("Invalid training parameters")
    config = dict(data=str(args.data.resolve()), model=args.model, pretrained=pretrained,
                  epochs=args.epochs, batch_size=args.batch_size, workers=args.workers,
                  lr=lr, amp=not args.no_amp, seed=SEED, augment=not args.no_aug)
    train(config, args.run, torch.device(args.device), args.resume)


if __name__ == "__main__":
    main()
