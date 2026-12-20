# 船舶图像分类｜代码组 Day 4 工作总结

**日期**　2026 年 12 月 20 日（Day 4）　｜　**负责人**　郝嘉诚　｜　**组员**　肖玉键、刘军泽

---

## 一、核心结论

**代码组 Day 4 目标已 100% 完成，且提前完成了部分 Day 5 工具开发与统一测速。**

- 正式数据集 `data/full_v1`（`v1.0`）已完成冻结（908 张，`train 636 / val 136 / test 136`），**测试集 `test` 全程严格锁存未动**。
- `CustomCNN`、`ResNet-18`、`MobileNetV2`、`EfficientNet-B0` 四个模型已在同一划分与同一随机种子（`seed=42`）下完成 40 轮首轮对比训练，并在验证集 `val`（136 张）完成统一评估与 RTX 4060 GPU 统一测速。
- 肖玉键与刘军泽的 Day 4 分支均已审核通过并合并进 `main`（[PR #5](https://github.com/chengqaq1017/boats_collection/pull/5)、[PR #6](https://github.com/chengqaq1017/boats_collection/pull/6)），合并后 `main`（`ce41d3b3`）**40 项自动化测试全部通过**。

---

## 二、首轮四模型对比实验结果（`data/full_v1` 验证集 `val`，136 张）

统一训练环境与配置：NVIDIA GeForce RTX 4060 Laptop GPU（CUDA AMP）、`epochs=40`、`batch_size=32`、`seed=42`、`AdamW(weight_decay=1e-4)`、`CosineAnnealingLR`、`CrossEntropyLoss(label_smoothing=0.05)`。测速配置：`batch_size=1`、`warmup=20`、`repeats=100`、CUDA 计时前后同步。

| 实验 | 模型 | 初始化 / 学习率 | 最佳轮次 | **Val Acc** | **Macro-P** | **Macro-R** | **Macro-F1** | 最低 Val Loss | 参数量 (M) | 权重大小 (MB) | 单张耗时 (ms) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** | `custom_cnn` | 从头训练 / `1e-3` | 35 | **68.38%** | 67.85% | 68.15% | 66.36% | 0.9566 (ep 36) | 0.39 M | 1.50 MB | **0.48 ms** |
| **Exp 2** | `resnet18` | 预训练 / `1e-4` | 14 | **94.85%** | 94.80% | 94.81% | 94.77% | 0.4355 (ep 14) | 11.18 M | 42.71 MB | **1.95 ms** |
| **Exp 3** | `mobilenet_v2` | 预训练 / `1e-4` | 39 | **94.85%** | 94.90% | 94.81% | **94.79%** | **0.4158** (ep 39) | **2.23 M** | **8.73 MB** | 5.08 ms |
| **Exp 4** | `efficientnet_b0` | 预训练 / `1e-4` | 25 | **94.12%** | 94.54% | 94.07% | 93.98% | 0.4253 (ep 27) | 4.01 M | 15.58 MB | 6.61 ms |

> 说明：以上均为验证集 `val` 首轮对比结果，用于模型/超参定版与中期分析；**测试集 `test`（136 张）留待 Day 5 定版后做一次性最终测试**。

### 首轮核心发现
1. **迁移学习收益显著**：3 个 ImageNet 预训练模型验证准确率全部突破 **94%**（远超计划 90%+ 预期），较自建 `CustomCNN`（68.38%）提升 **25.7–26.5 个百分点**。
2. **精度 / 速度 / 体积权衡鲜明**：
   - `ResNet-18` 在桌面 GPU 上推理最快（**1.95 ms/张**）且验证准确率并列最高（**94.85%**），适合岸基/云端监测；
   - `MobileNetV2` 参数量仅 **2.23 M**、权重仅 **8.73 MB**（不足 ResNet-18 的 1/4.9），却取得并列最高的 **94.85%** 准确率与最高的 **94.79%** Macro-F1，极契合船载边缘端与无人机巡检需求。
3. **误差特征契合船舶工程背景**：`ResNet-18` 在客船（28/28）和拖轮（27/27）上均达 **100%**，集装箱船 **96%**（26/27），主要错分集中在**散货船 ↔ 油轮互误**（各 2 张）。
4. **发现典型标注噪声**：查看 `resnet18_full_v1_val_wrong_samples.png` 发现，第 1 张错分样本画面主体为满载彩色集装箱的集装箱船，模型以 **90.8%** 置信度判为 `container_ship`，而原标注误归入 `tanker`，将在 Day 5 协同第一组核实并作为误差分析重点素材。

---

## 三、分支与 PR 合并记录

| PR | 来源分支 | 最新提交 | 合并提交 | 主要内容 | 测试情况 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **PR #5** | `feature/data-day4` | `4ed6db4a` | `96b16dbe` | `src/dataset.py` 与 `src/train.py` 新增 `--no-aug` 消融开关、`tests/test_dataset.py`（5 项测试）、`docs/代码组-Day4-肖玉键数据冻结与消融准备.md` | 合并前 32 项全过 |
| **PR #6** | `feature/evaluation-day4` | `2ea18f17` | `ce41d3b3` | 新增 `src/benchmark.py`、`src/gradcam.py`、完善 `src/visualize.py`（对比图/权衡图/正确与错分样例拼图/曲线标注修复）及对应 3 个测试文件 | 合并前 **40 项全过** |
| — | `main`（当前） | `ce41d3b3` | — | 整合全部 Day 4 代码与测试；工作区干净，无数据/权重/日志入库 | **40 项全过** |

---

## 四、成员完成情况

- **肖玉键**：完成 `data/full_v1` 正式集 5 项硬指标自检、数据统计汇总与 5 类典型样例挑选（全取自 `train`，未动 `val`/`test`）；提前实现 Day 5 `--no-aug` 数据增强消融开关与 5 项测试（PR #5 已合入 `main`），给出两组消融实验完整命令。
- **刘军泽**：完成 `src/benchmark.py`（参数量/权重大小/CUDA 同步单图测速）、完善 `src/visualize.py`（多模型对比柱状图、精度-效率权衡图、正确与错分样例拼图、曲线标注优化）、提前完成纯 PyTorch Hook 版 `src/gradcam.py`（零新增依赖，支持全部 4 个模型）及全部单元测试（PR #6 已合入 `main`）。
- **郝嘉诚**：正式冻结 `data/full_v1`、跑完 4 模型 40 轮首轮训练、完成验证集 `val` 统一评估与 RTX 4060 GPU 统一测速、生成首轮全套图表并打包交接包 `outputs/day4_training_handoff/day4-v1-first-round-handoff.zip`、审核并合并 PR #5/#6、完成与第三组（报告组）的数据集统计与模型/增强参数口径对接。

---

## 五、本地产物与待微调细节

### 本机已生成产物（均不进 Git）
- 冻结数据集：`data/full_v1/`（`labels.csv`、`stats.csv`、`review.csv`、`train/val/test` 共 908 张）
- 四模型权重与日志：`checkpoints/v1_exp{1..4}_*/{best.pth, last.pth, history.csv}`
- 指标与测速表：`outputs/metrics_summary.csv`、`outputs/benchmark_summary_cuda_nvidia_geforce_rtx_4060_laptop_gpu.csv`
- 首轮图表：`outputs/figures/` 下 8 张训练曲线、4 张 `val` 混淆矩阵、2 张多模型对比/权衡图、6 张正确/错分样例拼图
- 交接压缩包：`outputs/day4_training_handoff/day4-v1-first-round-handoff.zip`（含清单、统计表、指标表、测速表、4 份 `history.csv` 与 `val` 预测表）

### 明日正式出报告图前待微调的 3 处细节（已安排在 Day 5）
1. `compare_full_v1_val_accuracy_f1.png`：右上角图例遮挡了最右柱（`resnet18`）顶部数字，需移至图外顶部或提高 `ylim`。
2. `compare_full_v1_val_tradeoff.png`：右图 `mobilenet_v2` 与 `efficientnet_b0` 文本略重叠，右侧标签贴边，需微调偏移与留白。
3. `src/gradcam.py`：叠加底图建议对齐 `Resize(256)+CenterCrop(224)`，使热力图与模型实际裁剪视野严格 1:1 对齐。

---

## 六、明日（Day 5 / M2 节点）预告

详见 [代码组-Day5详细分工与验收标准.md](代码组-Day5详细分工与验收标准.md)：完成 2 组消融实验、修完上述 3 处出图细节、模型定版后在 `test` 测试集做**唯一一次最终评估**，交付全套 300 DPI 终版实验图表与指标总表给报告组与 PPT 组。

[项目仓库](https://github.com/chengqaq1017/boats_collection)
