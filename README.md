# 民用船舶五分类 · boats_collection

Day 2 协作请查看 [郝嘉诚任务与交接](docs/Day2-郝嘉诚任务与交接.md) 和 [组员分支验收与修改说明](docs/Day2-组员分支验收与修改说明.md)。数据处理由肖玉键负责，训练由郝嘉诚负责，绘图与评估由刘军泽负责。

在仓库根目录用 PowerShell 执行。当前电脑已有 .venv，可直接从第二步开始。

## 1. 在另一台 Windows 电脑配置环境

使用 Python 3.12，依赖清单针对 NVIDIA CUDA 12.6 版 PyTorch。首次使用预训练 ResNet-18 需联网下载 ImageNet 权重。本机已缓存。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## 2. 不依赖船舶照片的自检

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

程序在临时目录生成 10 张训练图和 5 张验证图，分别用 CustomCNN 和预训练 ResNet-18 训练一轮，再恢复训练一轮。检查 CSV、最佳权重、五类预测概率和错误标签拦截。结束后自动清理模拟图片与权重。随机噪声图片的准确率没有实验意义。没有 GPU 时自动使用 CPU。

## 3. 用样板集训练

先由数据组按类别交图，肖玉键完成检查、去重与划分。训练入口直接读划分后的目录，不会自动拆分原始图。推荐样板集单独放在 data/sample 下，每类 20 张分成 14/3/3 张。正式集改用 data。每个 split 的五个目录都要有图片。

```text
data/sample/
  train/{bulk_carrier,container_ship,cruise_ship,tanker,tugboat}/
  val/{bulk_carrier,container_ship,cruise_ship,tanker,tugboat}/
  test/{bulk_carrier,container_ship,cruise_ship,tanker,tugboat}/
```

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.train --device cuda --data data/sample --model custom_cnn --epochs 2 --run checkpoints/sample-cnn
& $python -m src.train --device cuda --data data/sample --model resnet18 --epochs 2 --run checkpoints/sample-resnet
```

每次新实验请用新目录，避免覆盖权重。显存不足可加 `--batch-size 16`。默认训练 30 轮，批量 32，CUDA 开启 AMP，可用 `--no-amp` 关闭。ResNet-18 默认全网络微调，加 `--scratch` 从头训练。做单变量消融时用 `--lr` 显式指定相同学习率，默认微调为 0.0001，从头训练为 0.001。

中断时用原目录续训。使用 last.pth 中的原始路径、设置和总轮数，保持数据不变。预测示例请替换最后的图片路径。

```powershell
& $python -m src.train --run checkpoints/sample-resnet --resume
& $python -m src.predict checkpoints/sample-resnet/best.pth example.jpg
```

## 4. 组内接口

- 数据处理使用种子 42，先去重和处理连拍组，再按类别分层划分 70% / 15% / 15%。约定 labels.csv 字段为 filepath,class_name,class_cn,split。路径相对数据根目录。训练只读取 train 和 val，保留 test 用于最终评估。
- src.config 定义唯一类别表。编号 0 至 4 依次为散货船、集装箱船、客船、油轮、拖轮。src.dataset.make_loader 接受 Path 根目录、split 和 batch_size，每批返回归一化 RGB 张量 [N,3,224,224] 和类别编号 [N]。
- 新模型在 src.models 的 MODELS 和 build_model 注册。输出 [N,5] 原始分数，训练前不做 softmax。
- 每个 --run 目录的 history.csv 字段为 epoch,train_loss,train_acc,val_loss,val_acc,learning_rate。准确率为 0 到 1，损失按样本平均，学习率为当轮实际值。best.pth 按最高验证准确率保存，平局保留较早轮次。last.pth 另存优化器、调度器、混合精度和续训状态。
- 评估端可调用 src.predict.load_model(path, device) 获取模型及有序英文标签。约定批量预测表字段为 filepath,true_label,pred_label,confidence，标签用英文目录名，置信度取最高 softmax 概率。验证和测试加载器不打乱，文件顺序见 loader.dataset.samples。
- 训练由郝嘉诚负责。正式去重划分和另外两个对比模型由肖玉键接入，汇总评估与绘图由刘军泽接入。数据、权重和 outputs 下的结果单独归档，不随 Git 上传。
