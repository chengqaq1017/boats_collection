# 船舶图像分类｜代码组 Day 2 汇报总结

**汇报日期**　2026 年 12 月 18 日　｜　**汇报人**　郝嘉诚　｜　**成员**　肖玉键、刘军泽

## 一、一句话结论

代码组 Day 2 已完成样板集联调：100 张样板图完成 70/15/15 划分，CustomCNN 与 ResNet18 各训练 5 轮，四张训练/验证曲线与两份日志一致；代码和测试已通过，剩余工作只是由郝嘉诚创建 PR 并合并。

## 二、完成情况

| 项目 | 结果 |
| :--- | :--- |
| 数据处理 | 5 类各 20 张，共 100 张；每类 14/3/3，总计 70/15/15；`labels.csv` 100 行；无损坏、完全重复或近似组 |
| 模型训练 | CustomCNN 与预训练 ResNet18 在同一 `data/day2_xiao` 上各训练 5 轮；日志、最佳权重和最新权重已保存 |
| 训练曲线 | 四张 PNG：两个模型各一张 Accuracy、一张 Loss；标题含模型和数据划分；最优标注与日志一致 |
| 代码测试 | `feature/data-clean` 10 项、`feature/evaluation` 4 项、`main` 1 项，全部通过 |
| PR 与合并 | 验收时 0 个 PR，`main` 尚未合并组员代码 |

## 三、关键结果

| 模型 | 最佳验证 Accuracy | 对应轮次 | 最低验证 Loss | 对应轮次 |
| :--- | :---: | :---: | :---: | :---: |
| CustomCNN | 33.33% | 1 | 1.594 | 1 |
| ResNet18 | 80.00% | 4 | 0.699 | 5 |

- 验证集只有 15 张，以上数字只用于验证流程；100 张样板不是最终数据集，不能据此下最终模型结论。
- 测试集 15 张保持锁定，未参与训练和调参。
- 交接压缩包在 `outputs/day2_training_handoff/day2-training-logs.zip`，含两份 `history.csv`、`labels.csv`、`stats.csv` 和 `training_config.json`；图片和权重保留在本地，不随 Git 上传。

## 四、问题与处理

- 之前的两张 20% 截图来源不明，与本次两份日志不一致，已作废；刘军泽现在给出的四张图已与 `day2_xiao` 日志核对一致。
- 刘军泽已补齐图标题中的模型名和数据划分名，并增加 `--history`/`--output` 参数别名。
- 肖玉键原 `feature/data` 分支仍保留 `data/sample/labels.csv`，不建议合并；应使用刘军泽整理好的 `feature/data-clean`。该分支只含数据处理代码与测试，不含图片或 `labels.csv`，并补上了镜像 pHash 查重。
- 当前分支可直接使用：`feature/data-clean`（数据处理代码与测试）和 `feature/evaluation`（绘图代码与测试）。

## 五、下一步

1. **郝嘉诚**：从 `feature/data-clean` 和 `feature/evaluation` 创建 PR，审核通过后合并。
2. **肖玉键**：Day 3 使用数据组移交的完整数据集检查重复、近似图和错标冲突，输出待复核清单。
3. **刘军泽**：Day 3–4 准备 `src/evaluate.py` 和测试。
4. **数据组**：按计划在 Day 3 移交正式清洗标注集；当前 100 张只用于样板联调。

详细过程见 [代码组 Day 2 工作总结](代码组-Day2工作总结.md)。

[项目仓库](https://github.com/chengqaq1017/boats_collection) · [Day2 任务与交接](Day2-郝嘉诚任务与交接.md) · [组员分支验收与修改说明](Day2-组员分支验收与修改说明.md)
