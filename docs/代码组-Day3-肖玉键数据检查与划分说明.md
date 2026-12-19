# 代码组 Day 3｜肖玉键：完整数据检查、待复核清单与候选划分说明

日期：2026-12-19　｜　分支：`feature/data-day3`（基于 `main` 的 `8ceec23`）

## 一、本分支改了什么

- `src/prepare_data.py`
  - 新增待复核清单 `review.csv`（与 `labels.csv`、`stats.csv` 一起写在输出目录）。
  - 跨类别完全重复、跨类别 pHash/镜像近似不再报错中断，**不删除、不改标签**，逐行登记到 `review.csv` 交数据组确认。
  - 同类近似组沿用并查集“整组成组、绝不拆开”的策略；跨类别疑似对连同同类近似组在候选划分里保持同一个 split，避免疑似重复图跨 train/test 泄漏。
  - 新增正式验收口径检查参数：`--max-per-class`、`--min-total`、`--max-total`、`--min-train`、`--min-val`、`--min-test`。不达标时列出缺口/超限明细并报错，不生成半成品输出目录。
  - 注意：`--min-per-class` 默认值 20 只用于小样本自测，正式数据必须显式传 `180` 并用 `--max-per-class 200` 卡上限。
- `tests/test_prepare_data.py`：保留原有 9 项测试名称与场景（受损图、完全重复、跨类完全重复、跨类近似、镜像近似分组、同类近似分组、正常划分、固定种子复现、拒绝覆盖），其中跨类完全重复、跨类近似按新规则断言“写入 `review.csv`、不删图不改标签、冲突对同 split”；补充 `review.csv` 字段、四类冲突齐全、验收门槛、EXIF 方向校正与 RGBA→RGB 等用例。
- `src/models/mobilenet.py`、`src/models/efficientnet.py`、`src/models/__init__.py`：注册 `mobilenet_v2`、`efficientnet_b0`，支持 `pretrained=True/False`；`pretrained=False` 不联网；可直接从 `src.train` 入口启动。
- `tests/test_models.py`：新模型注册、离线构建与前向形状 `[N,5]`、`pretrained=True` 选中 ImageNet 默认权重、`src.train` 启动、checkpoint 回读测试。

## 二、`review.csv` 字段与冲突类型

字段：`编号, 文件名A, 类别A, 文件名B, 类别B, 冲突类型, pHash距离, 镜像pHash距离, 处理建议`（UTF-8 带 BOM，Excel 直接打开不乱码）。

| 冲突类型 | 判定条件 | 候选划分里的处理 |
| --- | --- | --- |
| 跨类别完全重复 | 两张图 MD5 相同但类别不同 | 不删除、不改标签；两张都保留在原类别，并放入同一个 split |
| 跨类别 pHash/镜像近似 | 类别不同，原方向或水平镜像 pHash 汉明距离 ≤ 阈值 8 | 同上，登记待数据组确认是否重复/错标 |
| 同类近似组 | 同类，原方向 pHash 距离 ≤ 阈值 8 | 整组放在同一个 split，清单注明同组全部文件供复核 |
| 镜像疑似组 | 同类，原方向距离 > 阈值 8、镜像距离 ≤ 阈值 8 | 整组放在同一个 split，提示疑似水平镜像 |

## 三、完整数据接收

- 来源：桌面 `数据收集组_致郝嘉诚_Day3送审交付包_20261219\01_raw_labeled_ships_五类送审908张`，复制到本地 `data/raw_labeled_ships_day3/`（被 `.gitignore` 的 `data/*/` 忽略，不进仓库）。
- 数量：共 908 张——`container_ship` 180、`bulk_carrier` 180、`cruise_ship` 188、`tugboat` 180、`tanker` 180；0 张损坏。
- 原图未修改、未删除：908 个文件与桌面交付包逐文件 SHA-256 一致。

## 四、908 张候选划分结果（本地 `data/full_v1_candidate`，不进 git）

运行命令：

```powershell
.\.venv\Scripts\python.exe -m src.prepare_data --input data/raw_labeled_ships_day3 --output data/full_v1_candidate --min-per-class 180 --max-per-class 200 --min-total 900 --max-total 1000 --min-train 630 --min-val 135 --min-test 135
```

| 类别 | raw | broken | 同类完全重复(剔除) | 同类近似组/张 | valid | train | val | test | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bulk_carrier 散货船 | 180 | 0 | 0 | 4 / 9 | 180 | 126 | 27 | 27 | 180 |
| container_ship 集装箱船 | 180 | 0 | 0 | 1 / 2 | 180 | 126 | 27 | 27 | 180 |
| cruise_ship 客船 | 188 | 0 | 0 | 1 / 2 | 188 | 132 | 28 | 28 | 188 |
| tanker 油轮 | 180 | 0 | 0 | 0 / 0 | 180 | 126 | 27 | 27 | 180 |
| tugboat 拖轮 | 180 | 0 | 0 | 1 / 2 | 180 | 126 | 27 | 27 | 180 |
| **合计** | **908** | **0** | **0** | **7 / 15** | **908** | **636** | **136** | **136** | **908** |

各类划分比例：四类 70.0% / 15.0% / 15.0%（126/27/27），客船因 188 张取整为 70.2% / 14.9% / 14.9%（132/28/28）。

### 待复核清单（review.csv，共 14 行）

- 跨类别完全重复：0 行（908 张送审图 MD5 互异）。
- 跨类别 pHash/镜像近似：6 行
  - `bulk_carrier_0135` × `tanker_0110`（原方向距离 4，镜像 6）
  - `bulk_carrier_0170` × `tanker_0110`（镜像 4）
  - `bulk_carrier_0171` × `tanker_0110`（镜像 8）
  - `container_ship_0151` × `tanker_0180`（原方向 8）
  - `container_ship_0136` × `tanker_0032`（镜像 8）
  - `container_ship_0168` × `tanker_0051`（镜像 8）
- 同类近似组：2 行（同组共 3 张：`bulk_carrier_0044/0110/0171`；同组共 2 张：`bulk_carrier_0065/0087`）
- 镜像疑似组：6 行
  - `bulk_carrier_0044` × `bulk_carrier_0171`（镜像 8）
  - `bulk_carrier_0092` × `bulk_carrier_0105`（镜像 8）
  - `bulk_carrier_0135` × `bulk_carrier_0170`（镜像 6）
  - `container_ship_0128` × `container_ship_0137`（镜像 8）
  - `cruise_ship_0023` × `cruise_ship_0177`（镜像 8）
  - `tugboat_0020` × `tugboat_0178`（镜像 4）

## 五、验收检查结果

| 检查项 | 结果 |
| --- | --- |
| 正式集门槛：总量 900–1000、每类 180–200 | 908 张；五类 180/180/188/180/180，全部通过 |
| 最终划分：train ≥630、val ≥135、test ≥135 | 636 / 136 / 136，通过 |
| 相同输入、相同 seed=42 多次划分一致 | 重跑一遍到临时目录：`labels.csv`、`stats.csv`、`review.csv` 及 908 张输出 JPEG 共 911 个文件逐字节一致 |
| train/val/test 之间无重复图片 | 源图 MD5、输出 JPEG MD5 均无跨 split 重复；pHash/镜像近似对 0 对跨 split |
| 各类 70/15/15 | 见上表，按 0.15 四舍五入后 train 补齐 |
| 测试集保留 | Day 3 未训练任何模型，测试集未参与训练/调参 |
| 产物齐全 | `labels.csv`（908 行）、`stats.csv`（5 行）、`review.csv`（14 行）、`train/val/test` 共 908 张 JPEG |
| 单元测试 | `python -m unittest discover -s tests -v`：Ran 21 tests，OK（含 test_prepare_data 12、test_models 5、test_pipeline 1、test_visualize 3） |
| `src.train` CLI 入口启动新模型 | `python -m src.train --model mobilenet_v2/efficientnet_b0 --scratch --epochs 1 ...`（合成小数据，`pretrained=False` 离线，非正式训练）均正常完成并写出 `best.pth` |

## 六、遗留问题（需数据组确认 / 后续处理）

1. `review.csv` 14 行需数据组逐行确认（尤其 `tanker_0110` 同时与散货船 3 张直接/镜像近似，并通过 `bulk_carrier_0171` 与 `bulk_carrier_0044` 同组；集装箱船与油轮还有 3 对近似）。确认前候选划分保留原类别、原图未删未改。
2. 数据组处理完（删图、改标签或确认无误）后，用同一命令重跑，得到正式划分候选；Day 4 再冻结 v1.0。
3. Day 3 未做正式训练；新模型的 `pretrained=True` 路径需要训练机确认 ImageNet 权重可下载或已缓存（本机只验证了 `pretrained=False` 离线构建/前向、`pretrained=True` 权重选择逻辑及 `src.train` CLI 启动）。

## 七、对照《代码组-Day3 详细验收标准》（肖玉键部分）自检

| 条款 | 状态 | 说明 |
| --- | --- | --- |
| A 分支与文件干净度 | 通过 | 基于 `main@8ceec23` 建 `feature/data-day3`；只推个人分支；分支内无图片/数据集/CSV/权重/日志/`outputs/`/压缩包 |
| B 待复核清单 | 通过 | `review.csv` 含文件名 A/B、类别 A/B、冲突类型（4 类全覆盖）、原方向与镜像最小 pHash 距离、处理建议；不删图不改标签；同类近似组整组同 split |
| B 既有功能 | 通过 | 损坏图检测、转 RGB、EXIF 方向校正、MD5 完全去重、pHash + 镜像 pHash 查重均有测试覆盖 |
| C 单元测试 | 通过 | 原 9 项测试名称保留并全过；新增 `review.csv`/验收/EXIF 等测试；临时文件 `TemporaryDirectory` 自动清理；全量 21 项 OK |
| D 完整数据实跑 | 通过 | 908 张送审包输入，显式 `--min-per-class 180`；`review.csv` 14 行 = 6 对跨类近似 + 8 对同类近似；候选目录 `data/full_v1_candidate` 含 train/val/test 五类子目录、`labels.csv`、`stats.csv`、`review.csv` |
| D 划分硬指标 | 通过 | 908 张、每类 180–200；636/136/136 ≥ 630/135/135；seed=42 重跑逐字节一致；0 完全重复、0 近似泄漏；测试集未动 |
| E 新模型接入 | 通过 | `mobilenet.py`/`efficientnet.py` + `MODELS`/`build_model` 注册；输出 `[N,5]` 原始 logits；`pretrained=False` 不联网（已 mock 下载入口断言）；`src.train` CLI 启动通过 |
| F 交接信息 | 通过 | 分支名、运行命令、测试结果、待复核/缺口汇总、遗留问题见本说明与汇报 |