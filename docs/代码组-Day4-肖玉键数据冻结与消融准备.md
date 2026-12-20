# 代码组 Day 4｜肖玉键：冻结版数据集 `v1.0` 生成、统计交接与 Day 5 消融准备

日期：2026-12-20　｜　分支：`feature/data-day4`（基于 `main` 的 `589a4fe`）

## 一、`data/full_v1` 生成（本地，被 `.gitignore` 忽略，不进 Git）

- 输入目录：`data/raw_labeled_ships_v1/`。本机未出现第一组新的终稿包，故按 Day 3 送审 908 张原图原样复制（逐文件 SHA-256 与桌面送审包一致），**未删图、未改标签**；如第一组后续给出删改/补图终稿，替换该目录后重跑同一条命令即可（重跑前先移走或改名现有 `data/full_v1`）。
- 运行命令：

```powershell
.\.venv\Scripts\python.exe -m src.prepare_data `
  --input data/raw_labeled_ships_v1 `
  --output data/full_v1 `
  --min-per-class 180 --max-per-class 200 `
  --min-total 900 --max-total 1000 `
  --min-train 630 --min-val 135 --min-test 135
```

### `stats.csv`（`data/full_v1`）

| 类别（中文 / 英文） | raw | broken | exact_duplicate | near_group | near_image | valid | train | val | test | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 散货船 bulk_carrier | 180 | 0 | 0 | 4 | 9 | 180 | 126 | 27 | 27 | 180 |
| 集装箱船 container_ship | 180 | 0 | 0 | 1 | 2 | 180 | 126 | 27 | 27 | 180 |
| 客船 cruise_ship | 188 | 0 | 0 | 1 | 2 | 188 | 132 | 28 | 28 | 188 |
| 油轮 tanker | 180 | 0 | 0 | 0 | 0 | 180 | 126 | 27 | 27 | 180 |
| 拖轮 tugboat | 180 | 0 | 0 | 1 | 2 | 180 | 126 | 27 | 27 | 180 |
| **合计** | **908** | **0** | **0** | **7** | **15** | **908** | **636** | **136** | **136** | **908** |

各类比例：四类 70.0% / 15.0% / 15.0%（126/27/27），客船 188 张取整为 70.2% / 14.9% / 14.9%（132/28/28）；合计 train 70.04% / val 14.98% / test 14.98%。

### 5 项硬指标自检结果

| 检查项 | 结果 |
| --- | --- |
| 1. 总量 900–1000、每类 180–200、train ≥630 / val ≥135 / test ≥135 | 908 张；180/180/188/180/180；636 / 136 / 136，通过；缺口为空 |
| 2. 同命令重跑到临时目录逐字节一致（seed=42） | `labels.csv`、`stats.csv`、`review.csv` 及 908 张输出 JPEG 共 911 个文件逐字节一致 |
| 3. train/val/test 间 0 完全重复、0 近似组跨集合泄漏 | 源图 MD5 跨 split 重复 0；输出 JPEG MD5 跨 split 重复 0；pHash/镜像近似对跨 split 0（14 对近似/镜像对全部同 split） |
| 4. `review.csv` 跨类冲突记录 | 共 14 行：跨类别完全重复 0；跨类别 pHash/镜像近似 6；同类近似组 2；镜像疑似组 6（与 Day 3 候选完全一致）。**注：14 行仍待第一组书面确认，代码组未删图未改标签** |
| 5. 缺口检查 | 每类 180–200 全部达标，缺口为空 |

额外核对：`data/full_v1` 的 `labels.csv` / `stats.csv` / `review.csv` 与 Day 3 候选 `data/full_v1_candidate` 逐字节一致；`data/full_v1_candidate`、`data/raw_labeled_ships_day3`、`data/raw_labeled_ships`、`data/sample` 均未被覆盖或修改；`test` 目录未参与任何训练、调参或评估。

## 二、`v1.0` 数据集统计汇总表（供郝嘉诚转交报告组 / PPT 组）

- 五类：散货船 `bulk_carrier`、集装箱船 `container_ship`、客船 `cruise_ship`、油轮 `tanker`、拖轮 `tugboat`；类别编号 0–4 即此顺序。
- 规模：原始送审 908 张，损坏 0、同类完全重复剔除 0、有效 908 张；7 个同类近似组（15 张）整组不拆；待复核 14 行（6 跨类 + 8 同类）。
- 划分：train 636 / val 136 / test 136，按类分层约 70% / 15% / 15%；输出统一为 RGB JPEG（quality=95），`labels.csv` 908 行、`stats.csv` 5 行、`review.csv` 14 行。
- 数据格式：`data/full_v1/{train,val,test}/<class_name>/*.jpg`，`labels.csv` 字段 `filepath,class_name,class_cn,split`。

## 三、五类典型样例（已挑选，供「5 类船型样例拼图」）

桌面目录：`C:\Users\xiaoyujian\Desktop\肖玉键_Day4_v1.0五类船型样例_20261220\`（含 `样例清单.md`）。全部取自 `data/full_v1/train`，不在 `review.csv` 中，未动 `val` / `test`：

| 类别 | 样例文件（相对 `data/full_v1/train`） |
| --- | --- |
| 散货船 bulk_carrier | `bulk_carrier/bulk_carrier_0016.jpg`、`bulk_carrier/bulk_carrier_0131.jpg` |
| 集装箱船 container_ship | `container_ship/container_ship_0045.jpg`、`container_ship/container_ship_0073.jpg` |
| 客船 cruise_ship | `cruise_ship/cruise_ship_0075.jpg`、`cruise_ship/cruise_ship_0107.jpg` |
| 油轮 tanker | `tanker/tanker_0048.jpg`、`tanker/tanker_0127.jpg` |
| 拖轮 tugboat | `tugboat/tugboat_0047.jpg`、`tugboat/tugboat_0136.jpg` |

## 四、Day 5 消融实验准备

### 消融 A：ResNet-18 预训练微调 vs 从头训练（零改代码）

统一 `--data data/full_v1`、`--epochs 40 --batch-size 32`、显式 `--lr 0.0001`（控制单变量）、同一 `seed=42`：

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.train --device cuda --data data/full_v1 --model resnet18 --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_ablationA_resnet18_pretrained
& $python -m src.train --device cuda --data data/full_v1 --model resnet18 --scratch --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_ablationA_resnet18_scratch
```

### 消融 B：有 / 无数据增强对比（已提前写好 `--no-aug` 开关）

`--no-aug` 关闭训练集随机裁剪/翻转/旋转/抖动，训练集改用与验证集一致的 `Resize(256)+CenterCrop(224)`；默认（不带 `--no-aug`）行为与原来 100% 一致：

```powershell
& $python -m src.train --device cuda --data data/full_v1 --model resnet18 --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_ablationB_resnet18_aug
& $python -m src.train --device cuda --data data/full_v1 --model resnet18 --no-aug --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_ablationB_resnet18_noaug
```

### 本轮代码改动（`feature/data-day4`）

- `src/dataset.py`：`transform(training=False, augment=True)`、`make_loader(..., augment=True)`；`augment=False` 且 `training=True` 时使用确定性变换（Resize 256 → CenterCrop 224）；默认参数行为不变。
- `src/train.py`：`train()` 从 `config.get("augment", True)` 读取（兼容不含该键的旧 checkpoint）；CLI 新增 `--no-aug`，写入 `config["augment"]=False` 并随 checkpoint 保存。
- `tests/test_dataset.py`：新增 5 项测试（默认变换不变、`augment=False` 与验证集变换逐像素一致、`make_loader` 开关、`train()` 新旧 config 兼容、CLI `--no-aug` 写入 checkpoint）。
- 全量测试：`python -m unittest discover -s tests -v` → **Ran 32 tests in 43.539s — OK**。

## 五、遗留问题

1. **第一组终稿未到本机**：`data/full_v1` 目前基于 Day 3 送审 908 张原样生成；`review.csv` 14 行（6 跨类 + 8 同类）仍待第一组书面确认。冻结 `v1.0` 前需郝嘉诚确认这 14 行结论；若第一组删图/补图，替换 `data/raw_labeled_ships_v1` 后重跑同一条命令（先移走原 `data/full_v1`）。
2. Day 4 未运行任何正式训练（`checkpoints/v1_exp*` 由郝嘉诚执行），未用 `test` 做任何事。
3. `--no-aug` 只关闭随机增强，不改 DataLoader 的 `shuffle=True` 与模型/优化器设置，保证消融单变量。