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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="custom_cnn")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-aug", action="store_true",
                        help="Disable random augmentation on train split (ablation; uses Resize+CenterCrop like val)")
    parser.add_argument("--resume", action="store_true", help="Reuse saved settings from --run")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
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
