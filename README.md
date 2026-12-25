# 民用船舶五分类 · boats_collection

基于卷积神经网络的 5 类民用船舶图像分类项目。输入一张船舶图片，输出其所属类别及置信度；项目包含数据检查与分层划分、4 个模型训练与消融实验、验证/测试评估、推理测速、300 DPI 实验图表与 Grad-CAM 可解释性热力图的全流程代码。

**5 个类别（固定编号 0–4）**

| 编号 | 英文目录名 `class_name` | 中文名 `class_cn` |
| :---: | :--- | :--- |
| 0 | `bulk_carrier` | 散货船 |
| 1 | `container_ship` | 集装箱船 |
| 2 | `cruise_ship` | 客船 |
| 3 | `tanker` | 油轮 |
| 4 | `tugboat` | 拖轮 |

## 代码组分工与文档导航

| 成员 | 负责内容 | 主要文件 |
| :--- | :--- | :--- |
| 郝嘉诚（组长） | 模型训练与单图预测、消融实验、PR 审核合并、定版后唯一一次 `test` 最终评估与 M2 交付 | `src/train.py`、`src/predict.py`、`src/models/` |
| 肖玉键 | 数据检查/去重/分层划分、错分样本核查、误差分析与终版总表核对 | `src/prepare_data.py`、`src/config.py`、`src/dataset.py` |
| 刘军泽 | 评估指标与混淆矩阵、推理测速、对比/消融/样例/曲线可视化、Grad-CAM | `src/evaluate.py`、`src/benchmark.py`、`src/visualize.py`、`src/gradcam.py` |

**最新文档入口**：完整文档索引见 [`docs/README.md`](docs/README.md)。核心终版材料（已切换至最新 900 张清洗均衡集 `data/full_v2`）：

- [代码组 `full_v2`（900 张清洗均衡版）终版总表与误差分析（当前正式最终稿）](docs/代码组-full_v2终版总表与误差分析.md)
- [代码组 Day 7 工作总结（`v1.0-final` 历史归档）](docs/代码组-Day7工作总结.md)
- [代码组 Day 5：M2 终版总表与错分误差分析（`full_v1` 908 张历史对照）](docs/代码组-Day5-M2终版总表与错分误差分析.md)

> 历史过程稿（如 `full_v1` 908 张阶段记录与 Day 2–Day 8 过程文档）均完整保留作追溯；当前最终提交与报告/PPT 统一以 `data/full_v2`（900 张清洗均衡集、`v2.0-final`）为准。

## 最终核心实验结果（`data/full_v2`，测试集 `test` n=135）

模型与超参数定版后，在数据收集组 12-25 返修清洗后的 900 张均衡集 `data/full_v2`（五类各 180 张：`train 630 / val 135 / test 135`）上，对 4 主模型 + 2 组消融执行**唯一一次** `test` 最终评估；`val` 用于选择 `best.pth`（偏乐观），不作为最终结论。统一配置：`epochs=40`、`batch_size=32`、`seed=42`、`AdamW(wd=1e-4)`、`CosineAnnealingLR`、`CrossEntropyLoss(label_smoothing=0.05)`；GPU 测速环境为 RTX 4060 Laptop，`--warmup 20 --repeats 100`、`batch=1`。

| 模型 | 初始化 / 学习率 | **Test Acc** | Macro-P | Macro-R | **Macro-F1** | 参数量 | 权重体积 | 单图耗时 | Val Acc（对照） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `custom_cnn` | 从头 / `1e-3` | 68.89% | 68.06% | 68.89% | 67.98% | 0.39 M | 1.50 MB | **0.53 ms** | 68.89% |
| `resnet18` | 预训练 / `1e-4` | 88.89% | 90.19% | 88.89% | 88.99% | 11.18 M | 42.71 MB | **2.47 ms** | 95.56% |
| `mobilenet_v2`（轻量优选） | 预训练 / `1e-4` | 91.11% | 91.13% | 91.11% | 91.03% | **2.23 M** | **8.73 MB** | 4.16 ms | 94.81% |
| **`efficientnet_b0`（精度最优推荐）** | 预训练 / `1e-4` | **94.07%** | **94.29%** | **94.07%** | **94.06%** | 4.01 M | 15.58 MB | 6.67 ms | **96.30%** |

**结论摘要**：① **综合精度最优推荐 `efficientnet_b0`**——Test Acc 达 **94.07%**（127/135 张正确，仅错 8 张）、Macro-F1 **94.06%**，参数量仅 4.01 M、权重 15.58 MB、单图 6.67 ms（约 150 FPS）；② **轻量化边缘端优选 `mobilenet_v2`**——Test Acc **91.11%**（123/135）、权重仅 8.73 MB、耗时 4.16 ms；③ **`resnet18`** 作为最低延迟预训练对照（2.47 ms，Test Acc 88.89%）。

**消融实验（基于 `resnet18`，同一 `lr=0.0001`，`test` n=135）**

| 实验组 | 配置 | Val Acc | Test Acc | ΔTest Acc | Test Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `resnet18`（基线） | ImageNet 预训练 + 数据增强 | 95.56% | 88.89% | — | 88.99% |
| `resnet18_noaug`（消融 B） | 预训练，关闭数据增强（`--no-aug`） | 92.59% | 92.59% | +3.70 pp | 92.49% |
| `resnet18_scratch`（消融 A） | 从头训练（`--scratch`）+ 增强 | 68.89% | 67.41% | -21.48 pp | 67.23% |

**核心发现**：① 迁移学习是核心增益来源——仅去除 ImageNet 预训练，ResNet-18 的 `test` 精度从 88.89% 暴跌至 **67.41%（-21.48 pp）**，与自建 `CustomCNN`（68.89%）持平；② 消融 B 关闭数据增强后 `val` 下降 -2.96 pp（95.56% → 92.59%），而 `test` 达 92.59%（+3.70 pp），反映在清洗规范的 900 张数据与单次 135 张测试划分上，较强随机增强未带来稳定 `test` 增益，报告如实并列两列；③ 逐张目检 `full_v2` 测试集全部 15 张多模型共同错误样本，**0 张标签错误（100% 为真实船型的罕见视角/背景干扰/类间相似误判）**，详见 [full_v2 终版总表与误差分析](docs/代码组-full_v2终版总表与误差分析.md)。

## 环境配置

Python 版本：**3.12**（本机 `.venv` 实测 3.12.10）。以下命令均在仓库根目录的 PowerShell 中执行。

### 方式一：NVIDIA GPU（CUDA 12.6）

适用于装有 NVIDIA 显卡、且驱动支持 CUDA 12.6 的机器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

- `requirements.txt` 通过 `--extra-index-url https://download.pytorch.org/whl/cu126` 安装 `torch==2.12.1+cu126`、`torchvision==0.27.1+cu126`，**不适用于无 NVIDIA GPU 的机器**。
- `pip check` 应输出 `No broken requirements found.`。
- 其余核心依赖：`numpy==2.5.5`、`pillow==13.0.0`、`ImageHash==5.0.3`、`scikit-learn==1.10.0`、`matplotlib==3.11.2`。`pandas`、`seaborn` 在 `src/` 与 `tests/` 中零引用，已从依赖清单移除（报告分析如需可自行安装）。
- **网络说明**：训练 `resnet18` / `mobilenet_v2` / `efficientnet_b0` 的默认预训练模式时，首次运行需要联网下载 ImageNet 权重（本机已缓存）；加载已有 `best.pth` 进行评估、测速、可视化、Grad-CAM 或单图预测时，`load_model` 使用 `pretrained=False`，**完全离线、不联网**。

### 方式二：无 GPU / 仅 CPU 机器

适用于没有 NVIDIA GPU 或 CUDA 环境不匹配的电脑。使用 `requirements-cpu.txt`（与 `requirements.txt` 版本一一对应，改用 PyTorch CPU 轮子）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m pip check
```

- `requirements-cpu.txt` 指向 `https://download.pytorch.org/whl/cpu`，安装 `torch==2.12.1+cpu` 与 `torchvision==0.27.1+cpu`，不包含 `cu126` 后缀。其中 `torchvision` 在清单中写作 `==0.27.1`（不写本地后缀 `+cpu`），pip 会从 CPU 索引优先匹配并安装 `0.27.1+cpu` 轮子，避免部分 pip/镜像环境下精确匹配 `+cpu` 解析失败。
- CPU 环境可正常完成数据划分、单元测试、评估、测速（CPU 耗时口径）、绘图与 Grad-CAM；**正式训练建议在 GPU 机器进行**，CPU 训练 40 轮会非常慢。

### 设备自动选择与中文字体

- **设备回退**：`src.train` 的 `--device` 默认按 `torch.cuda.is_available()` 选择，无 GPU 时**自动回退 CPU**；`src.evaluate`、`src.benchmark`、`src.gradcam`、`src.predict` 不传 `--device` 时同样自动检测。无 GPU 机器请保持默认或显式传 `--device cpu`；没有 CUDA 时不要强制传 `--device cuda`（会直接报错）。
- **中文字体**：生成中文 300 DPI 报告图需要本机安装中文字体。`src.visualize` / `src.evaluate` / `src.gradcam` 按顺序查找 `Microsoft YaHei`（微软雅黑）、`SimHei`（黑体）、`PingFang SC`、`Noto Sans CJK SC`、`WenQuanYi Zen Hei`；Windows 自带微软雅黑/黑体，Linux 可安装 `fonts-noto-cjk` 或文泉驿。若均未找到，绘图自动回退英文标题（不会乱码）。

## 不依赖船舶照片的自检

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- 当前共 **8 个测试文件、43 项测试**，CPU 本机约 30–40 秒全部通过（`Ran 43 tests ... OK`）：

| 测试文件 | 用例数 | 覆盖内容 |
| :--- | :---: | :--- |
| `tests/test_prepare_data.py` | 12 | 正常划分、固定种子复现、损坏图、完全重复、跨类别冲突、镜像近似、拒绝覆盖等 |
| `tests/test_visualize.py` | 8 | 训练曲线、对比图/权衡图、标签自动避让不重叠、消融图、预测样例图、CLI 兼容 |
| `tests/test_evaluate.py` | 6 | 指标计算、混淆矩阵、预测表/汇总更新、`val`/`test` 限制、CLI 输出 |
| `tests/test_dataset.py` | 5 | 训练/验证 transform、类别顺序、DataLoader、`--no-aug` 行为 |
| `tests/test_models.py` | 5 | 4 个模型输出形状、注册表、离线构建、自定义层配置 |
| `tests/test_gradcam.py` | 4 | 目标层定位、四模型输出形状、`Resize(256)+CenterCrop(224)` 对齐、批量+拼图 CLI |
| `tests/test_benchmark.py` | 2 | 参数量/权重/耗时测量、CSV 合并去重 |
| `tests/test_pipeline.py` | 1 | 小样本端到端训练→续训→评估流水线 |

- 自检不需要真实船舶照片：测试会在临时目录构造合成数据与模拟 CSV，运行结束后自动清理；随机/合成图上的准确率没有实验意义。

## 目录结构

```text
boats_collection/
├─ src/
│  ├─ config.py          # 类别表、随机种子、训练日志与预测表字段
│  ├─ dataset.py         # transform（训练增强 / 评估 Resize(256)+CenterCrop(224)）与 DataLoader
│  ├─ prepare_data.py    # 数据检查、MD5/pHash/镜像查重、待复核清单与 70/15/15 分层划分
│  ├─ train.py           # 训练入口（4 模型、AMP、消融开关、断点续训）
│  ├─ predict.py         # 离线加载 best.pth 与单图预测
│  ├─ evaluate.py        # 评估指标、逐图预测表、各类别指标、5×5 混淆矩阵
│  ├─ benchmark.py       # 参数量、权重体积、单张推理耗时测速
│  ├─ visualize.py       # 曲线图、模型对比/权衡/消融图、正确/错分样例拼图
│  ├─ visualize_data_figs.py # P5–P6 数据增强对比图与样本分布图（300 DPI）
│  ├─ gradcam.py         # 纯 PyTorch Grad-CAM 单图与批量汇总拼图
│  └─ models/            # custom_cnn / resnet18 / mobilenet_v2 / efficientnet_b0 注册与构建
├─ tests/                # 8 个测试文件，43 项 unittest
├─ docs/                 # 全部过程与终版总结文档，入口见 docs/README.md
├─ data/                 # 本地数据（.gitignore 忽略，不入 Git）
│  └─ full_v2/                 # 冻结终版 900 张清洗均衡集：train 630 / val 135 / test 135
│     ├─ train/{bulk_carrier,container_ship,cruise_ship,tanker,tugboat}/
│     ├─ val/{bulk_carrier,container_ship,cruise_ship,tanker,tugboat}/
│     ├─ test/{bulk_carrier,container_ship,cruise_ship,tanker,tugboat}/
│     ├─ labels.csv
│     ├─ stats.csv
│     └─ review.csv
├─ checkpoints/          # 本地训练输出（不入 Git）
│  └─ <run>/{best.pth,last.pth,history.csv}
├─ outputs/              # 本地评估、测速与图表结果（不入 Git）
│  ├─ metrics_summary.csv
│  ├─ benchmark_summary_{cpu|cuda_<设备>}.csv
│  ├─ predictions/
│  └─ figures/
├─ requirements.txt      # NVIDIA GPU / CUDA 12.6
├─ requirements-cpu.txt  # 无 GPU / 仅 CPU
└─ README.md
```

**数据与权重不进 Git**：`.gitignore` 已忽略 `data/*/`、`checkpoints/`、`outputs/`、`*.pth`、`*.pt`、`.venv/`、`__pycache__/`、`*.py[cod]`；交付压缩包、训练日志与临时文件也仅作本地归档，不提交到仓库。

## 数据说明（`data/full_v2` 终版 900 张清洗均衡集）

- **来源**：由数据收集组 2026-12-25 返修清洗版 900 张五类候选集经 `src.prepare_data` 检查、去重与分层划分得到并冻结为 `full_v2`（已剔除旧版 908 张 `full_v1` 中的水印、改装军舰、滚装汽车船、水泥船、AI 假游轮与陆地油罐车等硬伤，补充 85 张 Wikimedia Commons 清晰实拍图）。
- **规模**：**900 张**，五类完全均衡（每类 180 张：`train 126 / val 27 / test 27`），总计 `train 630 / val 135 / test 135`；0 损坏、0 完全重复；`labels.csv` 900 行、`stats.csv` 5 行、`review.csv` 11 行（涉及的近似/镜像组均已整组归入同一 split 防泄漏）。
- **划分规则**：固定 `SEED=42`；训练/验证/测试比例 `70% / 15% / 15%`；同类完全重复只保留第一张并剔除；同类 pHash/水平镜像近似组整组放入同一 split；跨类别近似只登记 `review.csv`、不删图不改标签，并尽量放在同一 split。
- **使用红线**：`test`（135 张）**只能由负责人在模型与超参数定版后执行唯一一次最终评估**，任何调参、消融对比、脚本调试一律只用 `val`。

## 7 个核心脚本用法

以下统一先设置：

```powershell
$python = ".\.venv\Scripts\python.exe"
```

### 1. 数据检查、去重与划分：`src.prepare_data`

输入目录要求：根目录下每个类别一个子目录，子目录名必须为 5 个英文类别名（`bulk_carrier`、`container_ship`、`cruise_ship`、`tanker`、`tugboat`），不读取其他无关目录。划分前先做 MD5 完全重复、pHash 近似与水平镜像 pHash 查重；随后按类别分层 70%/15%/15% 划分并拒绝覆盖已有输出目录。

**正式集 `full_v2` 验收命令：**

```powershell
& $python -m src.prepare_data --input <900张清洗版/01_Images> --output data/full_v2 `
  --min-per-class 180 --min-total 900 --min-train 630 --min-val 135 --min-test 135
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--input` | `data/raw_labeled_ships` | 原始标注数据根目录，每类一个子目录 |
| `--output` | `data/sample` | 输出目录；**已存在时直接拒绝覆盖（`FileExistsError`）**，且不能位于输入目录内部 |
| `--phash-threshold` | `8` | pHash 近似距离阈值（原方向与水平镜像取最小汉明距离） |
| `--min-per-class` | `20` | 每类最少有效图数；**默认 20 仅用于小样本测试，正式集请显式指定 180** |
| `--max-per-class` | 不启用 | 每类最多有效图数 |
| `--min-total` / `--max-total` | 不启用 | 总有效图数下限 / 上限 |
| `--min-train` / `--min-val` / `--min-test` | 不启用 | 各划分样本数下限 |

- 随机种子固定为 `SEED=42`（`src/config.py`），不提供命令行覆盖，保证划分可复现。
- 输出文件：`labels.csv`（908 行）、`stats.csv`（5 行分类统计）、`review.csv`（待复核清单，UTF-8-SIG，Excel 可直接打开）。`review.csv` 的 `冲突类型` 共 4 类：`跨类别完全重复`、`跨类别 pHash/镜像近似`、`同类近似组`、`镜像疑似组`。
- 输出目录结构：`<output>/{train,val,test}/<class_name>/*.jpg`，所有图片经 EXIF 校正、转 RGB 后以 JPEG 质量 95 重编码保存；`labels.csv` 中的 `filepath` 为相对输出根目录的路径。

### 2. 训练模型：`src.train`

训练只读取 `train/` 与 `val/`，绝不读取 `test/`。每个 epoch 保存验证集最高准确率的 `best.pth`（平局保留较早轮次）、最新 `last.pth`（含优化器、调度器、AMP 与续训状态）和 `history.csv`。

**4 个主模型 + 2 组消融（`full_v2` 终版命令，GPU 环境）：**

```powershell
$data = "data/full_v2"

& $python -m src.train --device cuda --data $data --model custom_cnn --scratch --epochs 40 --batch-size 32 --lr 0.001 --run checkpoints/v2_exp1_custom_cnn
& $python -m src.train --device cuda --data $data --model resnet18 --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v2_exp2_resnet18
& $python -m src.train --device cuda --data $data --model mobilenet_v2 --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v2_exp3_mobilenet_v2
& $python -m src.train --device cuda --data $data --model efficientnet_b0 --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v2_exp4_efficientnet_b0

# 消融 A：ResNet-18 无 ImageNet 预训练（--scratch）
& $python -m src.train --device cuda --data $data --model resnet18 --scratch --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v2_ablationA_resnet18_scratch

# 消融 B：ResNet-18 关闭数据增强（--no-aug）
& $python -m src.train --device cuda --data $data --model resnet18 --no-aug --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v2_ablationB_resnet18_noaug
```

**断点续训：**

```powershell
& $python -m src.train --run checkpoints/sample-resnet --resume
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--model` | `custom_cnn` | 4 个已注册模型：`custom_cnn` / `resnet18` / `mobilenet_v2` / `efficientnet_b0` |
| `--data` | `data` | 已划分数据集根目录（需含 `train/` 与 `val/`） |
| `--run` | 必填 | 实验输出目录；新实验必须为不存在的目录，避免覆盖旧权重；续训时配合 `--resume` 复用原目录 |
| `--epochs` | `30` | 训练总轮数（正式实验推荐 40） |
| `--batch-size` | `32` | 批大小（显存不足可改 16） |
| `--workers` | `0` | DataLoader 工作进程数（Windows 推荐 0） |
| `--lr` | 预训练微调 `1e-4`；从头训练 `1e-3` | 初始学习率；做单变量消融时务必显式指定相同学习率（M2 统一 `0.0001`） |
| `--scratch` | 关闭 | 关闭 ImageNet 预训练、随机初始化从头训练（消融 A） |
| `--no-amp` | 关闭 | 关闭 CUDA 自动混合精度（AMP） |
| `--no-aug` | 关闭 | 关闭训练集随机增强，训练集改用与验证集一致的 `Resize(256)+CenterCrop(224)`（消融 B）；旧 checkpoint 无 `augment` 键时按默认 `True` 兼容 |
| `--resume` | 关闭 | 从 `--run/last.pth` 恢复训练，沿用原配置、优化器、调度器与随机状态 |
| `--device` | 有 GPU 时 `cuda`，否则 `cpu` | 运行设备；无 GPU 时自动回退 CPU |

- 模型说明：`custom_cnn` 始终从头训练；其余 3 个模型默认加载 ImageNet 预训练权重，`--scratch` 关闭预训练；加载已有权重的推理/评估不联网。新增模型需在 `src/models/__init__.py` 的 `MODELS` 和 `build_model` 中注册，输出 `[N,5]` 原始 logits（训练前不 softmax）。
- 数据增强（`train` 且未关闭时）：`RandomResizedCrop(224, scale=(0.8,1.0))`、`RandomHorizontalFlip()`、`RandomRotation(15)`、`ColorJitter(0.2,0.2,0.2)`；评估/验证与 `--no-aug` 训练集使用 `Resize(256)` + `CenterCrop(224)`，随后 ImageNet 均值方差归一化。
- 优化配置：`AdamW(lr, weight_decay=1e-4)`、`CosineAnnealingLR`、`CrossEntropyLoss(label_smoothing=0.05)`；GPU 默认开启 AMP；随机种子固定 `SEED=42`。

### 3. 评估与混淆矩阵：`src.evaluate`

默认评估 `val`；**`test` 仅在模型定版后由负责人执行唯一一次最终评估**（不得用 `test` 调参、选模或反复评估）。

```powershell
# 日常验证/调参：默认 --split val
& $python -m src.evaluate --run checkpoints/v2_exp4_efficientnet_b0 --data data/full_v2 --split val --model efficientnet_b0 --data-name full_v2

# 定版后最终测试（仅由负责人执行一次）
& $python -m src.evaluate --run checkpoints/v2_exp4_efficientnet_b0 --data data/full_v2 --split test --model efficientnet_b0 --data-name full_v2
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--run` / `--checkpoint` | 必填 | 训练运行目录（含 `best.pth`），也可直接给 `best.pth` 路径 |
| `--data` | 权重内 `config.data` | 数据根目录（含 `val/` 或 `test/`） |
| `--data-name` | 数据根目录名 | 数据划分名，用于输出文件名（如 `full_v1`） |
| `--split` | `val` | 评估划分：`val` 或 `test`；`test` 只能定版后由负责人统一评估一次 |
| `--model` | 权重内 `config.model` | 模型名，用于输出文件名（如 `resnet18_scratch`、`resnet18_noaug`） |
| `--out` / `--output` | `outputs` | 输出根目录 |
| `--batch-size` | `32` | 评估批大小 |
| `--workers` | `0` | DataLoader 工作进程数 |
| `--device` | 自动选择 | `cpu` / `cuda`，默认自动检测，无 GPU 时回退 CPU |
| `--dpi` | `300` | 混淆矩阵图 DPI |

**输出文件：**

- `outputs/metrics_summary.csv`：按 `(model, data, split)` 原地更新（同一组合只保留最新一行）；
- `outputs/predictions/{model}_{data}_{split}_predictions.csv`：逐图预测表，按 `loader.dataset.samples` 顺序（验证/测试加载器不打乱），`confidence` 取最高 softmax 概率（保留 6 位小数）；
- `outputs/predictions/{model}_{data}_{split}_per_class_metrics.csv`：5 个类别的 Precision / Recall / F1 / support；
- `outputs/figures/{model}_{data}_{split}_confusion_matrix.png`：固定类别顺序 0–4（`bulk_carrier`、`container_ship`、`cruise_ship`、`tanker`、`tugboat`）的 5×5 混淆矩阵，格内为“样本数 + 行占比”，300 DPI。

### 4. 推理测速：`src.benchmark`

测量 `best.pth` 的参数量、权重文件体积和单张推理耗时，不访问任何数据划分或测试集。固定输入 `[1,3,224,224]`、`batch=1`，先 warmup 预热再正式计时；CUDA 下计时前后调用 `torch.cuda.synchronize`。

```powershell
# 终版测速口径：warmup=20, repeats=100
& $python -m src.benchmark --run checkpoints/v2_exp4_efficientnet_b0 --model efficientnet_b0 --device cuda --warmup 20 --repeats 100 --out outputs
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--run` / `--checkpoint` | 必填 | 训练运行目录（含 `best.pth`），也可直接给 `best.pth` 路径 |
| `--model` | 权重内 `config.model` | 模型名，用于输出记录 |
| `--device` | 自动选择 | `cpu` / `cuda`，无 GPU 时回退 CPU |
| `--warmup` | `5` | 预热次数；**M2 终版统一口径为 `20`** |
| `--repeats` | `30` | 正式计时次数；**M2 终版统一口径为 `100`** |
| `--out` / `--output` | `outputs` | 输出根目录 |

- 输出 `outputs/benchmark_summary_{cpu|cuda_<设备slug>}.csv`，按 `(model, device)` 去重合并；复现 `full_v2` 终版耗时（0.53 / 2.47 / 4.16 / 6.67 ms）必须显式传 `--warmup 20 --repeats 100`。
- `--device cuda` 且 CUDA 可用时，设备名写入 CSV 的 `device` 字段（如 `NVIDIA GeForce RTX 4060 Laptop GPU`），文件名 slug 形如 `cuda_nvidia_geforce_rtx_4060_laptop_gpu`。

### 5. 可视化图表：`src.visualize`

支持 3 种模式，每次调用必须提供 `--run`、`--summary` 或 `--predictions` 之一。默认输出目录 `outputs/figures`，默认 300 DPI。

**模式 ① 训练/验证曲线**

```powershell
& $python -m src.visualize --run checkpoints/v1_exp3_mobilenet_v2 --out outputs/figures
```

- 读取 `--run/history.csv`（也可直接把 csv 路径传给 `--run` / `--history`），输出 `{model}_{data}_loss.png` 与 `{model}_{data}_acc.png`；
- 自动标注最优验证点（最高 val_acc / 最低 val_loss）的数值与 epoch；`--model`、`--data` 可覆盖标题中的模型名/数据名，默认从权重 `config` 读取；`--mock` 仅用于测试水印（“模拟数据，仅测试，不用于报告”）。

**模式 ② 多模型对比图 / 精度-效率权衡图 / 消融图**

```powershell
# 4 主模型对比（Accuracy / Macro-F1 柱状图 + 精度-耗时/体积权衡散点图）
& $python -m src.visualize --summary outputs/metrics_summary.csv `
  --benchmark outputs/benchmark_summary_cuda_nvidia_geforce_rtx_4060_laptop_gpu.csv --out outputs/figures

# 消融实验对比（传入含 resnet18 / resnet18_scratch / resnet18_noaug 的汇总 CSV）
& $python -m src.visualize --summary outputs/ablation_metrics_summary.csv --ablation --out outputs/figures
```

- `--summary` 可传一个或多个 `metrics_summary.csv`；不带 `--ablation` 时默认输出 `compare_{data}_{split}_accuracy_f1.png`，若同时传 `--benchmark` 再追加 `compare_{data}_{split}_tradeoff.png`；
- 带 `--ablation` 时输出 `ablation_{data}_{split}_accuracy_f1.png`，将 `resnet18` / `resnet18_scratch` / `resnet18_noaug` 映射为“预训练+增强（基线）/ 从头训练（无预训练）/ 关闭数据增强”中文双行标签，且不生成权衡图；
- 排版已处理：图例置于坐标轴外上方、不遮挡柱顶 3 位小数；权衡图散点标签自动避让，保证不重叠、不越边框。

**模式 ③ 正确 / 错分样本展示图**

```powershell
& $python -m src.visualize --predictions outputs/predictions/mobilenet_v2_full_v1_test_predictions.csv `
  --data-root data/full_v1 --out outputs/figures
```

- 读取 `*_predictions.csv` 并用 `--data-root` 定位图片，默认 stem 去掉 `_predictions` 后缀；输出 `{stem}_correct_samples.png`（每类置信度最高的一张正确样例）与 `{stem}_wrong_samples.png`（错分样例按置信度从高到低取前 4 张，无错分时输出提示图）；
- `--correct-per-class` 默认 `1`（每类正确样例张数），`--wrong-max` 默认 `4`（错分样例最多展示张数）。

**公共参数**

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--run` / `--history` | 无 | 训练运行目录或 `history.csv`，生成曲线图 |
| `--summary` | 无 | 一个或多个 `metrics_summary.csv`，生成对比/消融图 |
| `--benchmark` | 无 | `benchmark_summary_*.csv`，配合 `--summary` 生成权衡图 |
| `--ablation` | 关闭 | 配合 `--summary`，按消融实验样式输出 |
| `--predictions` | 无 | `evaluate` 生成的逐图预测表，生成正确/错分样例图（需同时提供 `--data-root`） |
| `--data-root` | 无 | 数据集根目录（含 `val/` 或 `test/`），配合 `--predictions` 定位图片 |
| `--out` / `--output` | `outputs/figures` | 图片输出目录 |
| `--model` / `--data` | 读取权重 config | 曲线图标题中的模型名 / 数据名覆盖 |
| `--mock` | 关闭 | 仅测试用，在曲线上加水印 |
| `--dpi` | `300` | 输出图片 DPI |
| `--stem` | 自动生成 | 输出文件名前缀（如 `compare_full_v1_test`） |

### 6. Grad-CAM 可解释性热力图：`src.gradcam`

纯 PyTorch forward/backward hook 实现（不新增依赖），自动定位模型最后一个 `nn.Conv2d` 作为目标层；支持单张或多张图片批量生成，以及可选汇总拼图。

```powershell
# 单图/多图（开发调试用 train/val 图片；终版定型后可用 test 代表图，但不参与调参/选模）
& $python -m src.gradcam --run checkpoints/v1_exp3_mobilenet_v2 `
  --image data/full_v1/val/tanker/tanker_0002.jpg data/full_v1/val/tugboat/tugboat_0005.jpg `
  --out outputs/figures --device cuda --grid
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--run` / `--checkpoint` | 必填 | 训练运行目录（含 `best.pth`），也可直接给 `best.pth` 路径 |
| `--image` | 必填，可多张 | 待解释图片路径；**开发调试仅用 `train`/`val`；终版定型后可对 `test` 代表图生成可解释性热力图（不参与调参或选模）** |
| `--out` / `--output` | `outputs/figures` | 图片输出目录 |
| `--model` | 权重内 `config.model` | 模型名，用于输出文件名 |
| `--class-idx` | 不指定 | 目标类别 0–4；默认取预测置信度最高的类别 |
| `--device` | 自动选择 | `cpu` / `cuda`，无 GPU 时回退 CPU |
| `--dpi` | `300` | 输出图片 DPI |
| `--grid` | 关闭 | 将本批多张 Grad-CAM 叠加图拼成一张汇总图 |
| `--grid-cols` | `5` | 汇总图列数 |

- **视野对齐**：展示用原图与热力叠加底图统一先做 `Resize(256)` + `CenterCrop(224)`，与模型实际输入视野 1:1 严格对齐（输出 `224×224` 视图），避免长宽比悬殊的船舶图出现热区落点偏移。
- **输出文件**：单张为 `{model}_{image_stem}_gradcam.png`（左原图、右 Grad-CAM 叠加图，标题含预测类别/置信度与目标类别，300 DPI）；带 `--grid` 时额外输出 `{model}_gradcam_grid.png`（汇总拼图，每格标注文件名、预测与置信度）。
- **代表图口径**：`full_v2` 终版 Grad-CAM 使用最终精度最优的 **EfficientNet-B0** 在 `test` 上每类各 2 张代表图（共 10 张 + 1 张 2×5 汇总图，置信度 97.1%–99.9%，全部人工目检为清晰实拍船舶且热区精准覆盖船体关键结构），仅用于可解释性展示，不参与任何调参或模型选择。

### 7. 单图预测：`src.predict`

离线加载 `best.pth`（不联网下载预训练权重），对单张图片输出五类 softmax 概率（按概率从高到低打印中文名、英文目录名与百分比）。

```powershell
& $python -m src.predict checkpoints/v2_exp4_efficientnet_b0/best.pth data/full_v2/val/tanker/tanker_0001.jpg
```

- 第 1 个位置参数为 checkpoint 路径，第 2 个为图片路径；示例路径格式为 `data/full_v1/<split>/<类别目录>/<文件名>.jpg`（请替换为实际存在的文件，例如 `data/full_v1/val/tanker/tanker_0002.jpg`）。
- 自动选择设备（有 CUDA 用 GPU，否则 CPU）；预处理与验证集一致（`Resize(256)` + `CenterCrop(224)` + ImageNet 归一化）。

## CSV 字段字典

所有 CSV 均使用 UTF-8（`review.csv` 使用 UTF-8-SIG 便于 Excel 直接打开）；浮点字段在输出时按固定小数位格式化。

| 文件 | 字段 | 含义 |
| :--- | :--- | :--- |
| `data/full_v1/labels.csv` | `filepath` | 相对数据集根目录的图片路径，如 `train/bulk_carrier/xxx.jpg` |
| | `class_name` | 英文类别名（固定 5 类） |
| | `class_cn` | 中文类别名 |
| | `split` | 所属划分：`train` / `val` / `test` |
| `data/full_v1/stats.csv` | `class_name` / `class_cn` | 类别英文名 / 中文名 |
| | `raw` / `broken` | 原始图片数 / 无法读取的损坏图数 |
| | `exact_duplicate` | 同类完全重复被剔除张数 |
| | `near_group` / `near_image` | 同类近似组数 / 近似组涉及图片数 |
| | `valid` | 有效图片数 |
| | `train` / `val` / `test` | 各划分数量 |
| | `total` | 划分后合计数量（`train+val+test`） |
| `data/full_v1/review.csv` | `编号` | 复核项编号，如 `R001` |
| | `文件名A` / `类别A` | 冲突样本 A 的文件名 / 中文类别 |
| | `文件名B` / `类别B` | 冲突样本 B 的文件名 / 中文类别 |
| | `冲突类型` | `跨类别完全重复` / `跨类别 pHash/镜像近似` / `同类近似组` / `镜像疑似组` |
| | `pHash距离` / `镜像pHash距离` | 原方向 / 水平镜像最小 pHash 汉明距离 |
| | `处理建议` | 给数据组的复核与处理说明 |
| `checkpoints/<run>/history.csv` | `epoch` | 训练轮次（从 1 开始） |
| | `train_loss` / `val_loss` | 训练集 / 验证集平均损失 |
| | `train_acc` / `val_acc` | 训练集 / 验证集准确率（0–1） |
| | `learning_rate` | 当轮实际学习率 |
| `outputs/metrics_summary.csv` | `model` | 模型名（如 `resnet18_scratch`） |
| | `data` / `split` | 数据划分名 / 划分（`val` 或 `test`） |
| | `n_samples` | 评估样本数 |
| | `accuracy` | 准确率（0–1） |
| | `precision_macro` / `recall_macro` / `f1_macro` | 宏平均 Precision / Recall / F1（0–1） |
| `outputs/predictions/*_predictions.csv` | `filepath` | 相对数据根目录的图片路径 |
| | `true_label` / `pred_label` | 真实标签 / 预测标签（英文目录名） |
| | `confidence` | 最高 softmax 概率（0–1，6 位小数） |
| `outputs/predictions/*_per_class_metrics.csv` | `label` | 英文类别名 |
| | `precision` / `recall` / `f1` | 该类指标（0–1，6 位小数） |
| | `support` | 该类真实样本数 |
| `outputs/benchmark_summary_*.csv` | `model` / `device` | 模型名 / 设备名（CPU 或 GPU 名称） |
| | `n_params` / `params_m` | 参数总量（个）/ 参数总量（百万） |
| | `weight_mb` | `best.pth` 权重文件体积（MB） |
| | `latency_ms` | 单张推理平均耗时（ms） |
| | `warmup` / `repeats` | 预热次数 / 正式计时次数 |
| | `checkpoint` | 被测量的权重文件路径 |

## 输出图表命名速查

| 脚本 / 模式 | 输出文件 |
| :--- | :--- |
| `src.evaluate` | `figures/{model}_{data}_{split}_confusion_matrix.png` |
| `src.benchmark` | `benchmark_summary_{cpu|cuda_<设备>}.csv` |
| `src.visualize --run` | `figures/{model}_{data}_loss.png`、`figures/{model}_{data}_acc.png` |
| `src.visualize --summary` | `figures/compare_{data}_{split}_accuracy_f1.png`、`figures/compare_{data}_{split}_tradeoff.png` |
| `src.visualize --summary --ablation` | `figures/ablation_{data}_{split}_accuracy_f1.png` |
| `src.visualize --predictions` | `figures/{stem}_correct_samples.png`、`figures/{stem}_wrong_samples.png` |
| `src.gradcam` | `figures/{model}_{image_stem}_gradcam.png`、`figures/{model}_gradcam_grid.png`（带 `--grid`） |

## 数据来源、使用边界与许可提示

- 本数据集用于课程/科研中的民用船舶五分类实验，图片由小组成员按版本交付，并包含修复版清池基线、公开采集新补位与组长公开补采等批次；部分批次的来源与授权口径仍需数据收集组逐张确认。
- **仅限内部教学与科研使用**，不得用于商业用途或对外再分发；若需对外发布数据集、模型权重或图表，请先完成来源与授权核查。
- 数据集、训练权重、预测表、图表与压缩包均保留在本地 `data/`、`checkpoints/`、`outputs/`，**不进入 Git 仓库**，避免版权、隐私与仓库体积风险。

## 复现与提交注意事项

1. 正式实验前先同步 `main`，组员只向个人特性分支提交并通过 PR 合并，**严禁直接 `git push origin main`**。
2. `data/full_v2` 已冻结：不增删改图片、不重新划分；`test` 仅在最终定版后由负责人执行唯一一次评估。
3. 每次新实验使用新的 `--run` 目录，避免覆盖旧权重；单变量消融需显式统一 `--lr`、`--epochs`、`--batch-size` 与 `--seed`（固定 42）。
4. 复现 M2 测速结果需使用相同 GPU/驱动/环境与 `--warmup 20 --repeats 100`；不同设备或不同 `warmup`/`repeats` 下的耗时不可直接对比。
5. 提交前执行 `git status --short`、`pip check` 与 `python -m unittest discover -s tests -v`（43 项全过），确认 `git ls-files` 不含图片、CSV、权重、日志或压缩包。
