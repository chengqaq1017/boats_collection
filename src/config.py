"""项目共享常量与公共字段定义。

本模块集中存放数据划分、模型输入、类别映射与日志/预测 CSV 字段等约定，
供数据处理、数据集加载、模型、训练、评估与可视化脚本统一引用。
修改这里的类别顺序或字段名会影响多个模块，调整前需同步检查测试与文档。

- ``CLASS_CN`` 与 ``CLASS_TO_IDX`` 使用按类名排序后的固定顺序（0–4）：
  bulk_carrier, container_ship, cruise_ship, tanker, tugboat。
- ``SEED = 42`` 固定数据划分、模型初始化与训练随机种子，保证结果可复现。
"""

SEED = 42  # 全局随机种子：用于数据划分与训练初始化，固定为 42
IMAGE_SIZE = 224  # 模型输入图像边长（224×224 像素）
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # 数据集划分比例（训练集、验证集、测试集）
CLASS_CN = {
    "bulk_carrier": "散货船",
    "container_ship": "集装箱船",
    "cruise_ship": "客船",
    "tanker": "油轮",
    "tugboat": "拖轮",
}  # 英文类别名到中文显示名的映射，也是五类船型的固定集合
CLASS_TO_IDX = {name: i for i, name in enumerate(sorted(CLASS_CN))}  # 类别名到 0–4 索引（按英文名排序）
LOG_FIELDS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "learning_rate")  # history.csv 字段顺序
PRED_FIELDS = ("filepath", "true_label", "pred_label", "confidence")  # 逐图预测表字段顺序