SEED = 42
IMAGE_SIZE = 224
SPLIT_RATIOS = (0.70, 0.15, 0.15)
CLASS_CN = {
    "bulk_carrier": "散货船",
    "container_ship": "集装箱船",
    "cruise_ship": "客船",
    "tanker": "油轮",
    "tugboat": "拖轮",
}
CLASS_TO_IDX = {name: i for i, name in enumerate(sorted(CLASS_CN))}
LOG_FIELDS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "learning_rate")
PRED_FIELDS = ("filepath", "true_label", "pred_label", "confidence")
