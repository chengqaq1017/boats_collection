# Day 2 郝嘉诚任务与交接

**你负责模型训练、代码审核和联调。** 肖玉键提供处理后的数据和标签清单，刘军泽使用训练日志生成曲线与评估结果。

## 今天按这个顺序做

| 步骤 | 你的工作 | 当前进度 |
|---|---|---|
| 1 | 接收数据组的 100 张样板照片，交给肖玉键处理 | 已收到，肖玉键程序已完成实测 |
| 2 | 审核肖玉键的划分输出，确认五类各 14/3/3 张 | 已复跑核对，划分结果与其分支 labels.csv 一致 |
| 3 | 在同一份划分上训练 CustomCNN 和 ResNet-18 | 两个模型各完成 5 轮，日志与权重已保存 |
| 4 | 把两份 history.csv 发给刘军泽，注明模型、数据划分和轮数 | 已整理本地交接包，待你发送 |
| 5 | 审核组员 PR，检查曲线是否对应这两份日志 | 两人尚未提交 PR，修改要求见分支验收说明 |

## 你的代码范围

负责 src/train.py、自建 CNN、ResNet-18 和训练运行。已有 src/predict.py 可用于检查模型加载。无需再编写 prepare_data.py、visualize.py、evaluate.py 或 Grad-CAM；这些由组员负责。

## 本次训练采用的数据

使用肖玉键 feature/data 分支 3c82e4c9 的 prepare_data.py 对第一组原图生成的结果。本机路径为 data/day2_xiao，含 labels.csv、stats.csv 和 train/val/test 目录。程序按种子 42 得到 70/15/15 张；输出 RGB JPEG。原始交付包保持不变。

此前 data/day2_group1 与 checkpoints/day2_group1 保留为历史训练输入与记录，不能混用两次训练的日志或划分。此前代做的绘图和数据处理辅助脚本已清理。两位组员的程序仍由各自分支维护。

## 训练命令与交接

下面两条命令已用于本次运行。每次新实验要换新的 --run 目录；相同目录只用于 --resume 恢复。

```powershell
.\.venv\Scripts\python.exe -m src.train --device cuda --data data/day2_xiao --model custom_cnn --epochs 5 --batch-size 16 --run checkpoints/day2_xiao/custom_cnn
.\.venv\Scripts\python.exe -m src.train --device cuda --data data/day2_xiao --model resnet18 --epochs 5 --batch-size 16 --run checkpoints/day2_xiao/resnet18
```

两套输出各包含 history.csv、best.pth 和 last.pth。默认按验证准确率保存最佳权重，平局保留较早轮次。当前训练只读取 train、val，test 继续保留。

本次 CustomCNN 最佳验证准确率为 33.33%（第 1 轮），ResNet-18 为 80.00%（第 4 轮）。旧划分上的 86.67% 不适用于本次日志。由于划分及数据处理不同，两次结果不作直接模型优劣比较。

本地 outputs/day2_training_handoff/ 下的压缩包用于发给刘军泽，含两套日志、划分清单、统计表和训练参数说明。权重和照片留在本机，未上传 GitHub。Day 2 验收重点是流程运行正常，15 张验证图上的准确率仅作为联调记录。
