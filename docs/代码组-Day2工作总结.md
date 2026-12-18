# 船舶图像分类｜代码组 Day 2 工作总结

**日期**　2026 年 12 月 18 日　｜　**负责人**　郝嘉诚　｜　**组员**　肖玉键、刘军泽

**验收结论**　代码组 Day 2 联调已完成：100 张样板图像已完成检查、去重和 70/15/15 划分，CustomCNN 与 ResNet18 在同一划分上各训练 5 轮，四张训练/验证曲线与两份 history.csv 一一对应。两个 PR 已于当日晚合并到 main：[PR #1](https://github.com/chengqaq1017/boats_collection/pull/1)（feature/data-clean）和 [PR #2](https://github.com/chengqaq1017/boats_collection/pull/2)（feature/evaluation）。

## 一、今日验收结果

| 验收项 | 实际结果 | 状态 |
| :--- | :--- | :--- |
| 数据划分 | 5 类各 20 张，共 100 张；按类分层 70/15/15，每类 14/3/3；labels.csv 100 行；无损坏、完全重复或近似组 | 已完成 |
| 模型训练 | CustomCNN 与 ImageNet 预训练 ResNet18 在同一 `data/day2_xiao` 上各训练 5 轮；日志与最佳/最新权重保存 | 已完成 |
| 训练曲线 | 四张 PNG：CustomCNN、ResNet18 各一张 Accuracy、一张 Loss；标题含模型和数据划分；最优标注与日志一致；此前来源不明的 20% 旧图作废 | 已完成 |
| 代码测试 | 合并后 `main` 13 项测试全部通过 | 已完成 |
| PR 与合并 | PR #1、#2 已合并；`main` 已包含组员代码 | 已完成 |

## 二、数据与划分

- 第一组 100 张样板图像覆盖集装箱船、散货船、客船、油轮、拖轮 5 类，每类 20 张；检查损坏图片、转 RGB、MD5 完全重复、pHash 近似重复及镜像 pHash，固定 `seed=42` 分层划分。
- 输出 `data/day2_xiao`：总 100 张，训练 70、验证 15、测试 15；每类 14/3/3。测试集保持锁定，不参与训练和调参。
- `labels.csv` 共 100 行，与 `feature/data` 分支的标签清单一致；`stats.csv` 显示 5 类均无损坏、无重复、无近似组。

## 三、训练与曲线

环境：RTX 4060 Laptop 8 GB、Python 3.12.14、PyTorch 2.12.1、CUDA 12.6，启用混合精度训练。配置：5 轮、batch size 16、seed 42；CustomCNN 从头训练、学习率 0.001；ResNet18 加载 ImageNet 预训练权重、学习率 0.0001。

```powershell
.\.venv\Scripts\python.exe -m src.train --device cuda --data data/day2_xiao --model custom_cnn --epochs 5 --batch-size 16 --run checkpoints/day2_xiao/custom_cnn
.\.venv\Scripts\python.exe -m src.train --device cuda --data data/day2_xiao --model resnet18 --epochs 5 --batch-size 16 --run checkpoints/day2_xiao/resnet18
```

| 模型 | 最佳验证 Accuracy | 对应轮次 | 最低验证 Loss | 对应轮次 |
| :--- | :---: | :---: | :---: | :---: |
| CustomCNN | 33.33% | 1 | 1.594 | 1 |
| ResNet18 | 80.00% | 4 | 0.699 | 5 |

- 验证集仅 15 张，以上数据只用于验证流程，不作为模型最终对比结论；100 张样板不是最终数据集。
- 交接压缩包 `outputs/day2_training_handoff/day2-training-logs.zip` 内含 `labels.csv`、`stats.csv`、`training_config.json` 和两份 `history.csv`；图片和权重保留在本地，不随 Git 上传。
- 四张曲线文件为 `custom_cnn_day2_xiao_acc.png`、`custom_cnn_day2_xiao_loss.png`、`resnet18_day2_xiao_acc.png`、`resnet18_day2_xiao_loss.png`，由刘军泽使用 `feature/evaluation` 分支生成。

## 四、分支与代码验收

以下分支状态为 2026 年 12 月 18 日验收时的情况；当晚两个 PR 已合并到 main。

| 分支 | 验收时提交 | 整理人 | 内容 | 测试/状态 |
| :--- | :--- | :--- | :--- | :--- |
| `feature/data-clean` | `5214dc83` | 刘军泽 | 基于最新 main，含 `src/prepare_data.py`、`tests/test_prepare_data.py`、镜像 pHash 查重；不含图片、标签或统计文件 | 10 项测试通过；PR #1 已合并 |
| `feature/evaluation` | `c06644a6` | 刘军泽 | `src/visualize.py`、`tests/test_visualize.py`；增加 `--history`/`--output` 别名，标题标注模型与数据划分 | 4 项测试通过；PR #2 已合并 |
| `feature/data` | `260a4ca3` | 肖玉键 | 数据处理脚本；100 张样板图片已从分支中移除，但仍保留 `data/sample/labels.csv` | 不作合并来源 |
| `main` | `22321dd5` | 郝嘉诚 | 训练主流程、组员数据处理与绘图代码、Day 2 文档 | 合并后 13 项测试通过 |

- `feature/data-clean` 中的测试覆盖损坏图、完全重复、跨类别冲突、镜像/近似图、固定种子复现、拒绝覆盖等；该分支提前完成了原计划 12 月 19 日的部分测试和镜像 pHash 检查。
- 原 `feature/data` 分支中 100 张样板图片的旧提交已不再出现在当前分支历史中，但仓库页面仍带有 `labels.csv`，不要用它创建 PR。
- PR #1（`feature/data-clean`）和 PR #2（`feature/evaluation`）已由郝嘉诚创建并合并；合并提交分别为 `d36e566b` 和 `22321dd5`。

## 五、成员完成情况

- **肖玉键**：完成 `src/prepare_data.py`，生成 100 张样板集划分、`labels.csv` 和 `stats.csv`；将样板图片从 `feature/data` 分支中移除。
- **刘军泽**：完成 `src/visualize.py` 与 `tests/test_visualize.py`，补齐图标题和参数接口；另整理 `feature/data-clean` 分支，补充数据处理测试与镜像 pHash 查重。
- **郝嘉诚**：接收并审核样板集、在同一划分上训练两个模型、整理训练日志交接包、完成本次验收与总结。

## 六、后续安排

- **郝嘉诚**：两个 PR 已合并；接下来收齐数据组正式数据集后继续 Day 3 工作。
- **肖玉键**：Day 3 使用完整数据检查重复、近似图及错标冲突，输出待复核清单。
- **刘军泽**：Day 3–4 准备 `src/evaluate.py` 和测试。
- 请数据组按计划在 Day 3 移交正式清洗标注集；当前 100 张样板只用于联调。

[项目仓库](https://github.com/chengqaq1017/boats_collection) · [Day2 任务与交接](Day2-郝嘉诚任务与交接.md) · [组员分支验收与修改说明](Day2-组员分支验收与修改说明.md)
