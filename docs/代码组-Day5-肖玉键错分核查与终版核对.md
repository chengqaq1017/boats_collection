# 代码组 Day 5｜肖玉键：错分样本核查素材、终版总表核对与 Day 6 归档前置检查

日期：2026-12-21　｜　分支：`feature/data-day5`（已 fast-forward 到最新 `main@6886447`，含 PR #5、#6、#7、#8）　｜　数据：`data/full_v1`（已冻结，本日**未增删改任何图片、未重分数据、未跑训练、未用 test 调参**）

> 数据来源：郝嘉诚 12-21 的 M2 终版交付包 `M2_船舶分类_终版实验指标与高清图表交付包_20261221.zip`（解压到仓库 `outputs/m2_delivery_20261221/`，`outputs/` 已被 `.gitignore` 忽略，不进 Git）。终版数字一律取自该包 `01_核心指标与测速总表/` 与 `03_逐图预测表与训练日志/`，并由 `audit_day5.py` 逐图回算交叉核对。

---

## 一、完成情况总览

| Day 5 分工 / 收尾要求 | 完成度 | 本日实际产出 |
| :--- | :---: | :--- |
| 1. 协同第一组核查错分样本 | **已完成（代码组初判，待第一组书面确认 A/B/C）** | 已用 M2 终版 `val` / `test` 逐图预测表生成 `val错分样本核查表.csv/.md`（ResNet-18 ∪ MobileNetV2 并集 **11 张**）与 `test错分样本核查表.csv/.md`（**23 张**）；`val136` / `test136` 送审来源逐张溯源均 **136/136 命中总清单、0 未匹配**；生成《噪声与异常样本核查表.csv》（6 行）与《第一组核对单_致骆耀鸿.md》《报告组_第6章误差分析素材_含噪声样本.md》 |
| 2. 终版定量汇总表与结论校对 | **已完成** | 用 `audit_day5.py summary` 核对 M2 终版包：**PASS=34、FAIL=0、WARN=0、待补=0**；生成 `终版定量汇总表.csv/.md` 与 `一致性核对报告.md`；本节 4.1 与第五节全部替换为真实 `test` 数字、消融 Δ 与实际选型结论 |
| 3. 噪声样本记入错分核查素材 | **已完成（另新发现 1 张）** | 郝嘉诚提的 2 张：`val/tanker/tanker_0132.jpg`（满载集装箱船，原标 `tanker`）、`test/tanker/tanker_0172.jpg`（油罐半挂车，原标 `tanker`）；本次目检另发现 `val/container_ship/container_ship_0163.jpg`（OOCL 签约仪式合影，无船）；连同 `tanker_0112`、`tanker_0130`、`test/tanker_0051`（R006）共 6 行写入核查表与报告组素材 |
| 4. 复核 300 DPI 终版图 | **已完成** | 38 张 PNG 全部 300 DPI（PIL 实测 299.9994 DPI）；对比/消融/权衡图、6 张混淆矩阵、6 张样例图、12 张训练曲线、Grad-CAM 汇总与单图逐批核对，图面数值与 CSV 一致，中文无乱码、无遮挡；详见 `02_终版总表与核对/图表人工核对记录_20261221.md` |
| 5. Day 6 工程归档前置检查 | **已完成（已按最新 main 更新）** | 对照 `main@6886447` 复测：**43 tests OK（37.315 s）**、`pip check` 无冲突、`git ls-files` 41 个受控文件无图片/CSV/权重/日志/压缩包；PR #7 已关闭原 D4（图例遮挡与 Grad-CAM 视野对齐），D2（`gradcam.py --help` 口径）仍存在；见第六节 |

> 红线复核：`data/full_v1` 未改动；未运行任何训练、未用 `test` 调参或重训；未向 `main` 推送；`git ls-files` 无图片 / CSV / 权重 / 日志入库；`main@6886447` 全量测试实测 `Ran 43 tests in 37.315s — OK`。

---

## 二、`val` / `test` 136 张溯源与批次结构（已完成，可直接用于误差分析）

### 2.1 溯源结果

- 依据：`data/full_v1/labels.csv`（`val` 136 行、`test` 136 行）× `01_送审908张总清单.csv`（908 行）× `data/full_v1/review.csv`（14 行）。
- **`val` 136 / 136、`test` 136 / 136 文件名命中总清单，未匹配 0 张**；每张均有 `贡献人 / 批次 / 质量阶段 / 来源站点 / 来源页 / 原始标题 / 来源与使用提示`（来源页缺失 0 张）。
- 说明：`full_v1` 图片经 EXIF 校正 + RGB JPEG 重编码，SHA-256 与送审原图不同，溯源键为文件名（与总清单 `送审文件名` 一致），宽高/字节数取总清单原图字段。

`val` 批次构成（`test` 结构一致）：

| 类别 | 张数 | 来源批次构成 |
| :--- | ---: | :--- |
| 散货船 `bulk_carrier` | 27 | 修复版清池基线204：10；新补位156（公开采集）：17 |
| 集装箱船 `container_ship` | 27 | 修复版清池基线204：17；新补位156（公开采集）：10 |
| 客船 `cruise_ship` | 28 | v1.2最终集（成员交付）：28 |
| 油轮 `tanker` | 27 | 组长Day3公开补采（待技术组复核）：23；R1.2清池后合格候选：4 |
| 拖轮 `tugboat` | 27 | v1.2最终集（成员交付）：27 |
| **合计** | **136** | 成员最终集 55 / 修复基线 27 / 新补位 27 / 组长补采待复核 23 / 清池候选 4 |

质量阶段为**待复核**的样本共 **50 张（36.8%）**：新补位 156 公开采集 27 张 + 组长 Day3 公开补采 23 张。`test` 同为 136 张、同为 55 / 27 / 27 / 23 / 4 结构，待复核 **48 张**。

### 2.2 误差分析必须写明的数据侧事实

1. **类别与采集批次高度相关**：`cruise_ship`、`tugboat` 全部来自 v1.2 成员最终集；`tanker` 全部来自公开补采/待复核批次（其中 23 张属“仅初筛，技术组复核/许可未完成”）；`bulk_carrier` 与 `container_ship` 来自修复基线与新补位两批。因此 `tanker` 类错分不能只归因于“船型外观相近”，还要考虑采集来源/构图/分辨率/标注复核程度的差异；`val`、`test` 保持同类批次结构，该局限在两划分上口径一致。
2. **`review.csv` 待复核样本**：`val` 中 6 张（4.4%）落在 3 行（`R004`：`container_ship_0136` ↔ `tanker_0032` 跨类别近似；`R010`：`bulk_carrier_0092` ↔ `bulk_carrier_0105` 同类镜像疑似；`R014`：`tugboat_0020` ↔ `tugboat_0178` 同类镜像疑似），**这 6 张三个预训练模型全部判对、均不在 `val` 错分并集**；`test` 中 2 张落在 `R006`（`container_ship_0168` 三个预训练模型全对；`tanker_0051` 原标签 `tanker`，MobileNetV2/EfficientNet-B0 错分为 `bulk_carrier`，在 `test` 错分并集第 8 行）。
3. **标注/选图噪声已有实证**：本次核查确认 3 张强噪声（`val` 2 张 + `test` 1 张）与 3 张边界/复核异常样本，见 3.2 与 3.6；其中 `val/tanker/tanker_0132.jpg` 为满载集装箱船却被标 `tanker`，6 个模型（含 2 消融）全部判 `container_ship`，置信度 90.8%–98.4%。**全部不改冻结的 `data/full_v1`**，仅记录并在第一组确认后用于报告误差分析。

---

## 三、错分样本核查表与第 6 章误差分析素材

### 3.1 核查表字段（29 列，UTF-8-sig 可直接 Excel 打开）

以 ResNet-18 与 MobileNetV2 的错分样本**并集**为行（另附 `efficientnet_b0`、`custom_cnn` 的预测与置信度作对照），一行一张图：

- 样本定位：`序号`、`filepath`、`文件名`、`原标签(中文)`、`原标签(英文)`；
- 模型表现：`ResNet-18预测 / 置信度 / 错分方向`、`MobileNetV2预测 / 置信度 / 错分方向`、`EfficientNet-B0预测 / 置信度`、`CustomCNN预测 / 置信度`、`错分模型数`（4 主模型里错几个）、`是否重点模型共同错分`、`错分最高置信度`、`是否高置信错分`（≥0.80）；
- 来源与复核：`复核编号`、`复核冲突类型`、`贡献人`、`批次`、`质量阶段`、`来源版本原名`、`来源站点`、`来源页`、`原始标题`、`来源与使用提示`。

排序规则：高置信错分（≥0.80）优先，其次按错分最高置信度降序。`val`/`test` 136 行来源明细分别在 `val136_送审来源溯源表.csv` / `test136_送审来源溯源表.csv`；生成方式见 3.5。

### 3.2 `val` 重点错分并集 11 张（ResNet-18 7 错 / MobileNetV2 7 错 / 并集 11）

> 共同错分（R & M 都错）3 张；高置信错分（≥0.80）4 张。按核查表顺序，预测为“类别 置信度”，“对”表示与原标签一致。

| # | 文件名 | 原标签 | ResNet-18 | MobileNetV2 | EfficientNet-B0 | CustomCNN | 批次 | 建议初判 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `tanker_0132.jpg` | tanker | container_ship 0.908 | container_ship 0.935 | container_ship 0.984 | container_ship 0.935 | 组长补采·待复核 | **A 噪声**：满载集装箱船，6 模型全判 container_ship |
| 2 | `tanker_0069.jpg` | tanker | tanker 0.638 对 | bulk_carrier 0.966 | bulk_carrier 0.766 | bulk_carrier 0.908 | 组长补采·待复核 | 待第一组确认（C/B） |
| 3 | `bulk_carrier_0022.jpg` | bulk_carrier | tanker 0.870 | bulk_carrier 0.863 对 | bulk_carrier 0.831 对 | bulk_carrier 0.546 对 | 修复版清池基线204 | 待第一组确认（C） |
| 4 | `bulk_carrier_0100.jpg` | bulk_carrier | tanker 0.764 | tanker 0.865 | bulk_carrier 0.385 对 | tugboat 0.345 | 新补位156·待复核 | 待第一组确认（C/B） |
| 5 | `tanker_0018.jpg` | tanker | bulk_carrier 0.739 | tanker 0.849 对 | tanker 0.834 对 | bulk_carrier 0.363 | R1.2清池候选 | 待第一组确认（C） |
| 6 | `tanker_0141.jpg` | tanker | tanker 0.765 对 | bulk_carrier 0.709 | tanker 0.563 对 | bulk_carrier 0.331 | 组长补采·待复核 | 待第一组确认（C） |
| 7 | `tanker_0082.jpg` | tanker | bulk_carrier 0.643 | tanker 0.781 对 | tanker 0.724 对 | tanker 0.465 对 | 组长补采·待复核 | 待第一组确认（C） |
| 8 | `tanker_0112.jpg` | tanker | tugboat 0.546 | tanker 0.795 对 | tanker 0.569 对 | container_ship 0.617 | 组长补采·待复核 | **A/B 待确认**：CGTN 新闻海报（人物+文字条） |
| 9 | `tugboat_0028.jpg` | tugboat | tugboat 0.428 对 | cruise_ship 0.540 | cruise_ship 0.562 | cruise_ship 0.456 | 成员最终集 | 待第一组确认（C） |
| 10 | `tanker_0130.jpg` | tanker | tanker 0.469 对 | cruise_ship 0.369 | tanker 0.676 对 | bulk_carrier 0.520 | 组长补采·待复核 | **B 建议**：约 10 艘油轮航拍编队，非单船 |
| 11 | `container_ship_0163.jpg` | container_ship | bulk_carrier 0.337 | tanker 0.381 | tanker 0.299 | tugboat 0.493 | 新补位156·待复核 | **A 噪声**：OOCL 签约仪式合影（无船；2 消融模型判对） |

- 11 张中 **8 张（72.7%）来自待复核批次**（组长补采 6 + 新补位 2），其余 3 张为修复基线 / 清池候选 / 成员最终集各 1 张。
- ResNet-18 与 MobileNetV2 在 `val` 均错 7 张（94.85%）；两模型共同错分 3 张（#1、#4、#11）；val 错分方向以油轮 ↔ 散货船为主。

### 3.3 `test` 重点错分并集 23 张（ResNet-18 18 错 / MobileNetV2 14 错 / 并集 23）

> 共同错分（R & M 都错）9 张；高置信错分（≥0.80）7 张；三主模型（ResNet-18、MobileNetV2、EfficientNet-B0）**同时错分 6 张**（下表 #2、#5、#6、#8、#9、#15）；三主模型并集错分 **29 张**。ResNet-18 ∪ MobileNetV2 并集 23 张是本表口径。

| # | 文件名 | 原标签 | ResNet-18 | MobileNetV2 | EfficientNet-B0 | CustomCNN | 备注 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `bulk_carrier_0027.jpg` | bulk_carrier | tanker 0.917 | tanker 0.980 | bulk_carrier 0.537 对 | bulk_carrier 0.376 对 | R&M 共同；高置信 |
| 2 | `tanker_0135.jpg` | tanker | bulk_carrier 0.855 | bulk_carrier 0.917 | bulk_carrier 0.962 | bulk_carrier 0.476 | 三主共同；高置信；4 模型全错 |
| 3 | `tanker_0175.jpg` | tanker | tanker 0.525 对 | bulk_carrier 0.917 | bulk_carrier 0.958 | bulk_carrier 0.443 | 高置信 |
| 4 | `bulk_carrier_0083.jpg` | bulk_carrier | tanker 0.951 | bulk_carrier 0.713 对 | bulk_carrier 0.727 对 | bulk_carrier 0.573 对 | 高置信；仅 R 错 |
| 5 | `container_ship_0109.jpg` | container_ship | bulk_carrier 0.934 | bulk_carrier 0.728 | bulk_carrier 0.830 | bulk_carrier 0.468 | 三主共同；高置信；4 模型全错 |
| 6 | `tanker_0028.jpg` | tanker | bulk_carrier 0.622 | bulk_carrier 0.920 | bulk_carrier 0.851 | bulk_carrier 0.441 | 三主共同；高置信；4 模型全错 |
| 7 | `bulk_carrier_0007.jpg` | bulk_carrier | container_ship 0.855 | bulk_carrier 0.571 对 | bulk_carrier 0.608 对 | container_ship 0.357 | 高置信；R&M 共同 |
| 8 | `tanker_0051.jpg` | tanker | tanker 0.650 对 | bulk_carrier 0.371 | bulk_carrier 0.791 | tanker 0.447 对 | 三主共同；R006（与 `container_ship_0168` 跨类近似）；无增强 0.418 对 |
| 9 | `container_ship_0006.jpg` | container_ship | tanker 0.706 | bulk_carrier 0.376 | bulk_carrier 0.744 | container_ship 0.498 对 | 三主共同；R&M 共同 |
| 10 | `tugboat_0077.jpg` | tugboat | cruise_ship 0.506 | tugboat 0.954 对 | tugboat 0.662 对 | cruise_ship 0.714 | R&M 共同 |
| 11 | `bulk_carrier_0090.jpg` | bulk_carrier | bulk_carrier 0.885 对 | tanker 0.622 | bulk_carrier 0.977 对 | cruise_ship 0.695 | 仅 M 错（4 主模型） |
| 12 | `tanker_0109.jpg` | tanker | bulk_carrier 0.676 | tanker 0.675 对 | bulk_carrier 0.394 | bulk_carrier 0.383 | 仅 M 对（R/E/C 错） |
| 13 | `bulk_carrier_0086.jpg` | bulk_carrier | tanker 0.599 | tanker 0.650 | bulk_carrier 0.592 对 | bulk_carrier 0.327 对 | R&M 共同 |
| 14 | `bulk_carrier_0121.jpg` | bulk_carrier | bulk_carrier 0.582 对 | tanker 0.619 | bulk_carrier 0.761 对 | bulk_carrier 0.728 对 | 仅 M 错（4 主模型） |
| 15 | `tugboat_0144.jpg` | tugboat | cruise_ship 0.520 | bulk_carrier 0.561 | cruise_ship 0.371 | bulk_carrier 0.610 | 三主共同；R&M 共同；4 模型全错 |
| 16 | `bulk_carrier_0165.jpg` | bulk_carrier | tanker 0.561 | bulk_carrier 0.537 对 | bulk_carrier 0.978 对 | bulk_carrier 0.585 对 | 仅 R 错（4 主模型） |
| 17 | `bulk_carrier_0038.jpg` | bulk_carrier | tugboat 0.285 | bulk_carrier 0.395 对 | container_ship 0.446 | container_ship 0.541 | 仅 M 对（R/E/C 错） |
| 18 | `bulk_carrier_0084.jpg` | bulk_carrier | cruise_ship 0.482 | bulk_carrier 0.372 对 | bulk_carrier 0.567 对 | tugboat 0.540 | 仅 R 错（4 主模型） |
| 19 | `container_ship_0156.jpg` | container_ship | cruise_ship 0.352 | tanker 0.539 | container_ship 0.588 对 | bulk_carrier 0.403 | R&M 共同 |
| 20 | `container_ship_0132.jpg` | container_ship | tanker 0.536 | container_ship 0.813 对 | container_ship 0.863 对 | tanker 0.358 | 仅 R 错（4 主模型） |
| 21 | `cruise_ship_0120.jpg` | cruise_ship | tanker 0.473 | bulk_carrier 0.450 | bulk_carrier 0.513 | cruise_ship 0.424 对 | 三主共同；R&M 共同 |
| 22 | `tanker_0101.jpg` | tanker | tanker 0.829 对 | bulk_carrier 0.498 | tanker 0.831 对 | cruise_ship 0.320 | 仅 M 错（4 主模型） |
| 23 | `cruise_ship_0086.jpg` | cruise_ship | bulk_carrier 0.474 | cruise_ship 0.399 对 | cruise_ship 0.520 对 | bulk_carrier 0.441 | 仅 R 错（4 主模型） |

### 3.4 判定口径（三类，逐张判定时只选一类）

| 判定 | 判据（同时满足） | 报告表述 / 处理 |
| :--- | :--- | :--- |
| **A. 原始标注/选图误差** | 画面主体与标签明显不符（如满载集装箱却标 `tanker`、油罐车标 `tanker`、签约仪式现场无船等）；多个模型一致预测为另一类且置信度高（建议 ≥0.80）；第一组核对原图与来源页后确认 | 报告列为“原始标注/选图噪声”，给出文件名、置信度、来源页；**不改冻结数据 `data/full_v1`**，仅在台账/后续版本修订建议中记录 |
| **B. 船型边界模糊 / 存疑** | 画面存在多用途船、混装船、多船同框、远景小目标、遮挡、特殊涂装、新闻海报等；模型间预测不一致且置信度中等；第一组无法给出明确的原始类别依据 | 归为“类间边界模糊样本”，计入误差分析“类间相似/构图异常”而非标注错误；在报告中说明需更多同视角单船样本 |
| **C. 模型特征混淆** | 原标签经第一组确认无误；模型被相似视觉线索影响（如散货船与油轮共有的长甲板/管线/吊机/远景侧视轮廓、港口背景、水印） | 归为模型待改进方向；可用 Grad-CAM 核查是否关注船体关键部位而非海面/背景 |

判定顺序：先看模型一致性与置信度 → 再看原图与总清单来源页 → 再请第一组按 A/B/C 书面确认（涉及 `review.csv` 的样本同时核对其冲突类型）。目前文档中的 A/B/C 均为**代码组初判建议**，不写成已确认。

### 3.5 生成方式（M2 终版包到位后 2 条命令）

将 M2 zip 解压到仓库 `outputs/m2_delivery_20261221/`（或直接把该目录路径传给 `--handoff`），执行本地交付包 `tools/audit_day5.py`：

```powershell
.\.venv\Scripts\python.exe tools\audit_day5.py errors --split val  --handoff outputs/m2_delivery_20261221
.\.venv\Scripts\python.exe tools\audit_day5.py errors --split test --handoff outputs/m2_delivery_20261221
```

工具自动识别 `*_full_v1_{val,test}_predictions.csv`，输出 `{val,test}错分样本核查表.csv`（UTF-8-sig）与 `.md`，并生成对应 `{val,test}136_送审来源溯源表.csv` 与核对摘要；终端打印各模型错分数/错分方向、共同错分、高置信错分与批次分布。

### 3.6 噪声与异常样本核查表（6 行，详见交付包 `噪声与异常样本核查表.csv`）

| 划分 | 文件名 | 原标签 | 画面实际内容（目检） | 建议判定 | 6 模型表现 |
| :-: | :--- | :--- | :--- | :---: | :--- |
| val | `tanker_0132.jpg` | tanker | 满载彩色集装箱的大型集装箱船（蓝身红底，旁有两艘拖轮），不是油轮 | **A** | 6 模型**全判** container_ship：Custom 0.935 / ResNet 0.908 / Mobile 0.935 / Eff 0.984 / noaug 0.964 / scratch 0.944 |
| val | `container_ship_0163.jpg` | container_ship | OOCL 合作签约仪式合影：四位西装男士坐签约桌后，背景 OOCL/中远海运等 logo，**无船舶主体** | **A**（新发现） | ResNet bulk 0.337、Mobile tanker 0.381、Eff tanker 0.299、Custom tugboat 0.493 错；noaug container 0.295 对、scratch container 0.885 对 |
| val | `tanker_0112.jpg` | tanker | CGTN《Highlights》新闻海报：前景两名蓝工装船员 + 栏目文字条，背景船体局部 | A/B 待确认 | ResNet tug 0.546 错、Mobile tanker 0.795 对、Eff tanker 0.569 对、Custom container 0.617 错、noaug tug 0.471 错、scratch bulk 0.597 错 |
| val | `tanker_0130.jpg` | tanker | 航拍约 10 艘油轮编队同框，非单船主体 | **B** | ResNet tanker 0.469 对、Eff tanker 0.676 对、Mobile cruise 0.369 错、Custom bulk 0.520 错、noaug tanker 0.489 对、scratch bulk 0.856 错 |
| test | `tanker_0172.jpg` | tanker | 红色罐体的油罐半挂车（SA Truck Bodies，水泥筒仓背景，带水印），不是船 | **A** | Custom tugboat 0.921 错；其余 5 模型仍判 tanker 对（ResNet 0.959 / Mobile 0.989 / Eff 0.968 / noaug 0.793 / scratch 0.469）→ **未拉低 test 指标** |
| test | `tanker_0051.jpg` | tanker | 灰色船体油轮（船体标 44）海面侧视；落 `review.csv` **R006**（与 `container_ship_0168.jpg` 跨类别 pHash/镜像近似） | C / 待 review 确认 | ResNet tanker 0.650 对、Mobile bulk 0.371 错、Eff bulk 0.791 错、Custom tanker 0.447 对、noaug tanker 0.418 对、scratch bulk 0.828 错 |

- 来源批次：上述 6 张中 5 张为“组长Day3公开补采（待技术组复核）/ 补足候选·待复核”（`tanker_0132`、`tanker_0112`、`tanker_0130`、`tanker_0172`、`tanker_0051`，贡献人骆耀鸿），1 张为“新补位156（公开采集）/ 新补候选（待复核）”（`container_ship_0163`，贡献人孟令航）。
- 噪声敏感性（`val` 136→剔除）：剔 `tanker_0132` 或 `container_ship_0163` 任一：ResNet-18 129/135 = **95.56%**、MobileNetV2 129/135 = **95.56%**、EfficientNet-B0 128/135 = **94.81%**；两张同剔：ResNet-18 / MobileNetV2 129/134 = **96.27%**、EfficientNet-B0 128/134 = **95.52%**；CustomCNN 68.89% → 68.89% → 69.40%；noaug 92.59% → 91.85% → 92.54%；scratch 68.89% → 68.15% → 68.66%。排名不变。
- `test` 剔 `tanker_0172`（135 张）：MobileNetV2 121/135 = **89.63%**、EfficientNet-B0 119/135 = **88.15%**、ResNet-18 117/135 = **86.67%**、CustomCNN 94/135 = 69.63%、noaug 86.67%、scratch 69.63%。排名不变；该样本不影响模型结论，但必须写入数据质量说明。

### 3.7 对接第一组（骆耀鸿）核对单（已重写为实际清单：`第一组核对单_致骆耀鸿.md`）

1. 请第一组对 `val` 11 张 + `test` 23 张重点错分逐张给出 **A / B / C** 判定与一句话船型依据（甲板结构、货舱盖、管线、吊机、拍摄视角）。
2. 请重点确认 3 张强噪声是否同意判 **A**：`val/tanker/tanker_0132.jpg`（满载集装箱船）、`val/container_ship/container_ship_0163.jpg`（OOCL 签约仪式合影，**本次新发现**，郝嘉诚消息中未列出）、`test/tanker/tanker_0172.jpg`（油罐半挂车）；以及 `val/tanker/tanker_0112.jpg`（新闻海报，A 还是 B）、`val/tanker/tanker_0130.jpg`（多船航拍，建议 B）。
3. `review.csv` 14 行请一并给书面结论：`val` 涉及 `R004/R010/R014` 共 6 张（三个预训练模型全对），`test` 涉及 `R006` 的 `container_ship_0168`（三个预训练模型全对）与 `tanker_0051`（见 3.6）；其余 11 行在 `train`。
4. 是否同意报告按“原始标注/选图噪声（A 类）”表述，且**不修改已冻结的 `data/full_v1`**；若后续 v1.1 要删除/改标签，由第一组决定，代码组只做记录。
5. 请第一组在核查表上增加两列：`第一组判定（A/B/C）`、`确认人/日期`（或群内书面答复截图），作为报告第 6 章与附录的溯源依据。

### 3.8 报告第 6 章“误差分析”素材（完整版已写入交付包 `报告组_第6章误差分析素材_含噪声样本.md`）

**6.1 误差总体画像**（以 `test` 为准，`val` 作对照）：6 模型 test 错误数 / 错分率：CustomCNN 42 / 30.88%、ResNet-18 18 / 13.24%、MobileNetV2 14 / 10.29%、EfficientNet-B0 16 / 11.76%、noaug 18 / 13.24%、scratch 41 / 30.15%；`val` 对应 43 / 7 / 7 / 8 / 11 / 43。主要错分方向：
- **MobileNetV2（14 张）全部涉及散货船/油轮**：bulk→tanker 4、tanker→bulk 5（直接互误 9 张）、container→bulk 2、container→tanker 1、cruise→bulk 1、tugboat→bulk 1；
- **EfficientNet-B0（16 张）中 14 张被判为 `bulk_carrier`**（tanker→bulk 9、container→bulk 3、cruise→bulk 1、tugboat→bulk 1；另 bulk→container 1、tugboat→cruise 1），油轮 Recall 仅 **66.7%**；
- **ResNet-18（18 张）中 12 张与 bulk 相关**（bulk→tanker 4、tanker→bulk 3、bulk→其他 4、container→bulk 1、cruise→bulk 1）。

**每类 test Precision / Recall / F1（%）**：

| 类别 | CustomCNN | ResNet-18 | MobileNetV2 | EfficientNet-B0 |
| :--- | :---: | :---: | :---: | :---: |
| 散货船 bulk_carrier | 52.8 / 70.4 / 60.3 | 80.0 / 74.1 / 76.9 | 71.9 / 85.2 / 78.0 | 65.0 / 96.3 / 77.6 |
| 集装箱船 container_ship | 73.1 / 70.4 / 71.7 | 95.8 / 85.2 / 90.2 | 100 / 88.9 / 94.1 | 96.0 / 88.9 / 92.3 |
| 客船 cruise_ship | 83.3 / 89.3 / 86.2 | 86.7 / 92.9 / 89.7 | 100 / 96.4 / 98.2 | 96.4 / 96.4 / 96.4 |
| 油轮 tanker | 60.0 / 44.4 / 51.1 | 77.4 / 88.9 / 82.8 | 81.5 / 81.5 / 81.5 | 100 / 66.7 / 80.0 |
| 拖轮 tugboat | 79.2 / 70.4 / 74.5 | 96.2 / 92.6 / 94.3 | 100 / 96.3 / 98.1 | 100 / 92.6 / 96.2 |

**统计显著性提示（test，精确双侧 McNemar，n=136）**：ResNet-18 vs MobileNetV2 不一致 9 vs 5 张，p=0.424；EfficientNet-B0 vs MobileNetV2 8 vs 6，p=0.791；ResNet-18 vs EfficientNet-B0 10 vs 8，p=0.815；ResNet-18 vs noaug 4 vs 4，p=1.000（但 10 张预测不同）；CustomCNN vs ResNet-18 scratch 16 vs 15，p=1.000。→ **主模型间精度差异在 136 张样本量下均不显著，报告只写“更高/持平”，不写“显著优于”。**

**6.2 典型错分案例**（建议选 4–5 张，每张配小图 + 一行说明）：① `val/tanker/tanker_0132.jpg` 标注噪声（满载集装箱原标 tanker，6 模型全判 container_ship，Eff 98.4%）；② `test/tanker/tanker_0172.jpg` 选图噪声（油罐车原标 tanker，3 主模型仍判 tanker，说明噪声也能“蒙对”）；③ `test/tanker/tanker_0135.jpg` 4 模型全错（油轮被判散货船，Eff 96.2%）；④ `test/bulk_carrier_0027.jpg`（散货船被判油轮，Mobile 98.0%）；⑤ `test/container_ship_0109.jpg`（集装箱船被三主模型一致判散货船，ResNet 93.4%）。M2 `04_测试集预测样例图` 中 MobileNetV2 错分样例 4 图为 `bulk_carrier_0027`、`tanker_0028`、`tanker_0135`、`tanker_0175`；ResNet-18 为 `bulk_carrier_0083`、`container_ship_0109`、`bulk_carrier_0027`、`tanker_0135`；EfficientNet-B0 为 `tanker_0135`、`tanker_0175`、`tanker_0028`、`container_ship_0109`，均可直接引用。

**6.3 误差成因分类统计**：A/B/C 张数与占比待第一组书面确认后填入（分母=并集：`val` 11 张、`test` 23 张，另注明占该划分 136 张比例）；表述示例：“在 `val` 的 11 张重点错分样本中，经第一组核对，A 类 x 张（x.x%）、B 类 y 张、C 类 z 张……”。代码组当前初判仅作参考（`val` A 建议 2 张、A/B 待定 1 张、B 建议 1 张；其余为 C 待确认）。

**6.4 数据局限与反思**：写清第二节三条事实（类别-批次混杂、待复核批次 `val` 50/136 = 36.8% / `test` 48/136 = 35.3%、`review.csv` 14 行待确认且冻结数据不修改）；**噪声样本对模型排名影响很小但暴露了公开补采“按关键词配图”的选图风险**（`tanker_0132` 来源文章讲苏伊士运河油轮费、配图为集装箱船；`tanker_0172` 来源为卡车罐体网站）；`tanker` 全部来自公开补采待复核批次，其表现在解释上需谨慎。

**6.5 改进方向**：① 针对散货船/油轮补充远景侧视、甲板管线/吊机视角对比样本与困难样本挖掘（三主模型共同错分 6 张可优先复核）；② 标注环节引入双人复核 + 模型高置信错分回查（`tanker_0132` 6 模型一致高置信判 container_ship 即为可被模型辅助发现的反例）；③ 公开采集入库前强制核对“来源页图片与目标船型一致”，拒绝新闻海报/视频截图/多船航拍/非船类图片；④ Grad-CAM 用于核查模型是否关注船体关键部位；⑤ 下一版本 v1.1 按第一组确认结果统一修订，并保留修订日志。

---

## 四、终版定量汇总表与一致性核对

### 4.1 终版总表（M2 终版，CSV 保留 6 位原始值，正文百分比保留 2 位小数）

**表 1　主模型对比（`test`，n=136；测速 RTX 4060 Laptop，`--warmup 20 --repeats 100`，batch=1）**

| 显示名 | 代码名 | 设置 | Accuracy | Macro-P | Macro-R | Macro-F1 | 参数量(M) | 权重(MB) | 单图耗时(ms) | val Acc（对照） |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CustomCNN | `custom_cnn` | 从头训练，有增强 | 69.12% | 69.67% | 68.97% | 68.76% | 0.39 M | 1.50 MB | 0.48 ms（0.4750） | 68.38% |
| ResNet-18 | `resnet18` | ImageNet 预训练，有增强（消融基线） | 86.76% | 87.21% | 86.72% | 86.77% | 11.18 M | 42.71 MB | 1.95 ms（1.9509） | 94.85% |
| MobileNetV2 | `mobilenet_v2` | ImageNet 预训练，有增强 | **89.71%** | 90.67% | 89.66% | **89.97%** | 2.23 M | 8.73 MB | 5.08 ms（5.0771） | 94.85% |
| EfficientNet-B0 | `efficientnet_b0` | ImageNet 预训练，有增强 | 88.24% | **91.49%** | 88.17% | 88.50% | 4.01 M | 15.58 MB | 6.61 ms（6.6069） | 94.12% |

> 说明：`resnet18_noaug` / `resnet18_scratch` 与 `resnet18` 同架构，沿用 1.95 ms / 11.18 M / 42.71 MB；`custom_cnn` 实测 `0.3902 M / 1.5001 MB / 0.4750 ms`（总表 2 位小数 0.48 ms 与原始日志一致，benchmark CSV 截断显示 0.47 ms 属四舍五入差异，报告统一写约 0.48 ms 或 0.475 ms 均可，避免混用）。

**表 2　消融实验对比（`test`，n=136；相对基线 `resnet18` 预训练+增强）**

| 模型 | 设置 | Accuracy | ΔAcc (pp) | Macro-F1 | ΔF1 (pp) | 参数量 | 权重 | 耗时 | val Acc（对照） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18（基线） | 预训练 + 增强 | 86.76% | — | 86.77% | — | 11.18 M | 42.71 MB | 1.95 ms | 94.85% |
| `resnet18_noaug`（消融 B） | 预训练，关闭增强（`--no-aug`） | 86.76% | **0.00** | 86.76% | **−0.02** | 11.18 M | 42.71 MB | 1.95 ms | 91.91% |
| `resnet18_scratch`（消融 A） | 从头训练（`--scratch`），有增强 | 69.85% | **−16.91** | 69.69% | **−17.08** | 11.18 M | 42.71 MB | 1.95 ms | 68.38% |

> 三者统一 `data/full_v1`、`seed=42`、`epochs=40`、`batch_size=32`、`lr=0.0001`，仅单一变量变化；`resnet18_noaug` 与基线 Accuracy 均为 118/136，但两者有 10 张预测不同，`val` 上 noaug 比基线低 2.94 pp（91.91% vs 94.85%）。

**表 3　6 模型 `val` 对照（同 n=136；`val` 用于选 best.pth，偏乐观，不作为最终结论）**

| 模型 | val Accuracy | val Macro-P | val Macro-R | val Macro-F1 | val − test (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CustomCNN | 68.38% | 67.85% | 68.15% | 66.36% | −0.74 |
| ResNet-18 | 94.85% | 94.80% | 94.81% | 94.77% | +8.09 |
| MobileNetV2 | 94.85% | 94.90% | 94.81% | 94.79% | +5.15 |
| EfficientNet-B0 | 94.12% | 94.54% | 94.07% | 93.98% | +5.88 |
| `resnet18_noaug` | 91.91% | 92.02% | 91.88% | 91.90% | +5.15 |
| `resnet18_scratch` | 68.38% | 67.74% | 68.15% | 66.46% | −1.47 |

### 4.2 一致性核对规则与执行结果

**自动回算（`audit_day5.py summary --outputs outputs/m2_delivery_20261221`，实测 PASS=34 / FAIL=0 / WARN=0 / 待补=0）**

1. 汇总表接受 `metrics_summary*.csv`（兼容郝嘉诚终版包内的 `metrics_summary_val_and_test.csv`，优先行数最多者）；必须含 `full_v1` 下 6 个模型 × `val` / `test`，`n_samples=136`；
2. 每个模型 `val` / `test` 指标用 `*_full_v1_{val,test}_predictions.csv` 逐图重算 Accuracy、Macro-P/R/F1（sklearn，固定类别顺序 `bulk_carrier, container_ship, cruise_ship, tanker, tugboat`），与汇总表差值 ≤ 1e-5；
3. 逐图预测表必须 136 行且 `filepath` 归一后与该划分的样本集合（`labels.csv` 的 `split=val|test`）完全一致；
4. 交叉核对郝嘉诚派生汇总表：`main4_test_summary.csv`（4 主模型 test）、`ablation_test_summary.csv`（消融 test）、`final_test_models_with_benchmark.csv`（4 主模型 + 测速）、`benchmark_summary_cuda_nvidia_geforce_rtx_4060_laptop_gpu.csv`（RTX 4060 Laptop 测速），逐项一致；
5. 4 个主模型必须在 benchmark 表有测速行且 `checkpoint` 包含 `v1_exp1..4`；消融两模型与 `resnet18` 同架构（11.18 M / 42.71 MB / 1.95 ms），不单列测速，终版总表并入基线架构测速值；
6. 输出 `终版定量汇总表.csv`、`终版定量汇总表.md`、`一致性核对报告.md`（逐项 PASS/FAIL/待补），任何一项 FAIL 返回非零退出码。

**人工核对（图表与 CSV 一一对照，记录见 `图表人工核对记录_20261221.md`）**

7. 38 张 300 DPI PNG 全部经 PIL 读尺寸/DPI 检查；对比图/权衡图/消融图、6 张混淆矩阵、6 张样例图、12 张训练曲线、Grad-CAM 汇总与单图逐批目检：中文无乱码、无遮挡、无越界，`val`/`test` 未混用，图注写明 `full_v1 / test` 与样本数 136；
8. 图面数值与总表一致：对比图 `0.691/0.688、0.868/0.868、0.897/0.900、0.882/0.885`；消融图 `0.868/0.868、0.868/0.868、0.699/0.697`；6 张混淆矩阵主对角计数与预测表完全一致（custom 19/19/25/12/19，resnet 20/23/26/24/25，mobile 23/24/27/22/26，eff 26/24/27/18/25，noaug 20/23/26/23/26，scratch 19/16/26/13/21）；两张错分样例图的文件名/预测/置信度与 CSV 一致；
9. 引用注意：① M2 终版 Grad-CAM 是 **MobileNetV2** 的 10 张 `test` 图（97.6%–99.4%），不是 ResNet-18；② 消融图 3 位小数下 noaug 与基线都显示 0.868，消融 B 引用请用 2 位小数 Macro-F1（86.76% vs 86.77%）或“Accuracy 持平、Macro-F1 −0.02 pp”；③ `src/gradcam.py --help` 与 `src/evaluate.py` docstring 文案仍待 Day 6 统一（见 D1/D2）。

### 4.3 终版关键发现（已全部回填，无【待填】）

- **test 最优为 MobileNetV2**：Accuracy 89.71%（122/136）、Macro-F1 89.97%，同时在 6 个模型中参数量最小（2.23 M）、权重最小（8.73 MB）；比 EfficientNet-B0 高 1.47 pp（2 张）、比 ResNet-18 高 2.94 pp（4 张），但精确 McNemar p=0.791 / 0.424，差异不显著。推理耗时 5.08 ms/张（ResNet-18 1.95 ms 最快），均满足实时（≤10 ms）。
- **最终部署建议：MobileNetV2**（test 精度最高 + 体积/参数最小 + 5 ms 级）；ResNet-18 作为最低延迟对照（1.95 ms）；EfficientNet-B0 精度居中但速度慢（6.61 ms）、体积大（15.58 MB），保留对比；CustomCNN 仅作轻量对照。
- **消融 A（预训练价值）**：从头的 ResNet-18 69.85%（95/136）/69.69%，较基线 ΔAcc −16.91 pp、ΔF1 −17.08 pp，与 0.39 M 的 CustomCNN（69.12%/68.76%）持平 → 小样本（636 训练图）下 **ImageNet 预训练是精度提升的主要来源**。
- **消融 B（数据增强价值）**：关闭增强后 test 86.76%/86.76%，ΔAcc 0.00 pp、ΔF1 −0.02 pp（`val` 上 −2.94 pp，未在 test 复现；两模型 10 张预测不同）→ 报告如实并列 val/test，结论写“在本次数据与设置下，数据增强未带来可测的 test 增益，对 val 选模阶段有正向作用但未外推至 test”。
- **val → test 泛化差**：3 个预训练模型 val→test 下降 5.15–8.09 pp（`val` 参与 best.pth 选择，偏乐观；`test` 为一次性无偏估计），CustomCNN / scratch 略升 +0.74 / +1.47 pp；报告中同时呈现两列并说明原因，不用 test 回选模型。

---

## 五、技术结论要点（已按 test 定版重写，供报告组第 5–6 章、PPT 组 P10–P16 直接引用）

> 使用纪律：以下所有指标均为 `test` 一次性评估结果（n=136），并附 `val` 对照；报告/PPT 引用时写明划分与样本数（`val` 136 / `test` 136），不混用。

### 5.1 自建 CNN vs 迁移学习的精度差距成因（第 5 章 / PPT P10–P12）

- **事实（test）**：同划分、同种子（`seed=42`）、同 40 轮与同优化设置下，自建 `CustomCNN`（0.39 M 参数，随机初始化）Accuracy **69.12%**、Macro-F1 **68.76%**；3 个 ImageNet 预训练模型 ResNet-18 / MobileNetV2 / EfficientNet-B0 分别达到 **86.76% / 89.71% / 88.24%**，领先 **+17.64 / +20.59 / +19.12 个百分点**（Macro-F1 领先 +18.01 / +21.21 / +19.74 pp）。`val` 上对应 68.38% vs 94.85% / 94.85% / 94.12%（领先 +26.47 / +26.47 / +25.74 pp）——`val` 差距被高估，报告以 test 的 +17.64~+20.59 pp 为准。
- **成因解释（可直接引用的三点）**：
  1. **样本规模限制**：训练集仅 636 张，每类 126–132 张；从零训练的小模型需要同时学习低层边缘/纹理、中层部件（集装箱、吊机、驾驶室、管线甲板）与高层船型语义，小样本下泛化不足；`CustomCNN` 容量仅 0.39 M，特征表达上限也有限。
  2. **预训练提供通用视觉先验**：ImageNet 预训练权重已学到通用边缘/纹理/形状/部件表征，迁移时只需微调高层语义，等于把“通用视觉特征学习”从 636 张样本的预算里省掉；`val` 上预训练模型最佳轮次（ResNet-18 / EfficientNet-B0 / MobileNetV2 分别在第 14 / 25 / 39 轮）均早于或接近自建网络（第 35 轮），收敛更快。
  3. **代价与适用边界**：预训练模型参数量/权重更大（ResNet-18 11.18 M / 42.71 MB、EfficientNet-B0 4.01 M / 15.58 MB、MobileNetV2 2.23 M / 8.73 MB），单张耗时 1.95–6.61 ms，高于 CustomCNN 的 0.48 ms；但 +17.6~+20.6 pp 的精度提升远大于毫秒级耗时代价，`CustomCNN` 仅保留为轻量对照与极端资源受限时的备选，不作为最终部署模型。
  4. **与消融 A 互证**：ResNet-18 仅去掉预训练（架构、数据、轮次、学习率全同）就从 86.76% 跌到 69.85%（−16.91 pp），直接说明差距主要来自预训练权重而非网络结构或参数规模。

### 5.2 最终部署模型选型：MobileNetV2（第 5 章 / PPT P13–P14）

| 维度 | CustomCNN | ResNet-18 | MobileNetV2 | EfficientNet-B0 | 选型含义 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| test Accuracy | 69.12% | 86.76% | **89.71%** | 88.24% | MobileNetV2 最高（领先 2 张/4 张图，p>0.4 不显著） |
| test Macro-F1 | 68.76% | 86.77% | **89.97%** | 88.50% | 同上 |
| val Accuracy（对照） | 68.38% | **94.85%** | **94.85%** | 94.12% | val 上 R18/Mobile 并列最高 |
| 参数量 | **0.39 M** | 11.18 M | 2.23 M | 4.01 M | MobileNetV2 约为 ResNet-18 的 1/5 |
| 权重体积 | **1.50 MB** | 42.71 MB | 8.73 MB | 15.58 MB | MobileNetV2 不足 ResNet-18 的 1/4.9 |
| 单张耗时（RTX 4060 Laptop，batch=1） | **0.48 ms** | **1.95 ms** | 5.08 ms | 6.61 ms | R18 最快；四者均 ≤10 ms 满足实时 |
| 单类最低 Recall（test） | 44.4%（tanker） | 74.1%（bulk） | 81.5%（tanker） | 66.7%（tanker） | MobileNetV2 各类最均衡 |

- **工程选型结论**：**推荐 MobileNetV2 为最终部署模型**——`test` 精度最高（89.71% / Macro-F1 89.97%）、参数与权重在 6 个模型中最小（2.23 M / 8.73 MB）、推理 5.08 ms/张满足实时（约 197 FPS 级），且没有明显的单类短板（最低类 Recall 81.5%，高于 ResNet-18 的 74.1% 与 EfficientNet-B0 的 66.7%）。**ResNet-18** 作为最低延迟对照保留（1.95 ms/张，精度 86.76%，单类最低 Recall 74.1%）；**EfficientNet-B0** 精度居中（88.24%）、速度最慢（6.61 ms）、体积 15.58 MB，且 16 张错分有 14 张倒向 `bulk_carrier`（油轮 Recall 66.7%），无单项优势，保留为对比模型；**CustomCNN**（0.39 M / 1.50 MB / 0.48 ms / 69.12%）仅作轻量对照与极端资源受限备选。
- **报告表述注意**：MobileNetV2 领先幅度在 136 张测试集上不具统计显著性（McNemar p=0.791 / 0.424），表述为“精度最高、综合体积与速度更适合部署”，不要写“显著优于 ResNet-18 / EfficientNet-B0”。

### 5.3 消融 A（预训练价值）与消融 B（数据增强价值）定量结论（第 5 章 / PPT P15–P16）

全部以 `test` 一次性评估结果为准，基线为 `resnet18`（预训练 + 增强，`lr=1e-4`，40 轮，86.76% / Macro-F1 86.77%）：

- **消融 A（`resnet18_scratch`：无 ImageNet 预训练，`--scratch`、同 `lr=0.0001`）**
  - 结论：ResNet-18 从头训练的 `test` Accuracy 为 **69.85%**（95/136），较预训练基线 86.76% 变化 **−16.91 pp**，Macro-F1 从 86.77% 降至 69.69%（**−17.08 pp**）；`val` 对照基线 94.85% vs scratch 68.38%（−26.47 pp）。scratch 与 0.39 M 的 CustomCNN（69.12% / 68.76%）几乎完全相同（McNemar p=1.000）。
  - 机制解释：在小样本（636 训练图）条件下，**ImageNet 预训练带来的通用视觉表征是精度提升的主要来源**，而不是架构或容量差异；预训练权重提供低层纹理与部件先验，减少对 636 张训练图的过拟合；从头训练时训练集准确率很高、验证/测试偏低，是典型的小样本过拟合证据（可引用 `resnet18_scratch` 训练曲线）。
- **消融 B（`resnet18_noaug`：关闭训练集随机增强 `--no-aug`，保留预训练、同 `lr=0.0001`）**
  - 结论：关闭数据增强后 `test` Accuracy 为 **86.76%**（118/136），与基线持平（**ΔAcc 0.00 pp**）；Macro-F1 为 **86.76%**，较基线 86.77% 变化 **−0.02 pp**（2 位小数下持平，原始值 0.867553 vs 0.867745）；但 `val` 对照基线 94.85% vs noaug 91.91%（−2.94 pp），且 test 上两模型虽有相同错分数，却有 **10 张预测不同**。
  - 机制解释：`--no-aug` 仅关闭训练集的随机增强（训练集改为与验证集一致的 `Resize(256)+CenterCrop(224)`），不改模型、优化器、学习率与 `shuffle`，保证单变量；本次结果表明随机裁剪/翻转/旋转/颜色抖动**在 val 选模阶段有正向作用（−2.94 pp），但该增益未在 test 复现**（test 精度持平、Macro-F1 微降 0.02 pp）。报告中应如实并列 val/test，归因为“单次划分下增益不稳定/不显著”，不要单凭 val 断言增强有效，也不要单凭 test 断言增强无效；可补充“增强主要提升对视角/光照变化的鲁棒性假设在 136 张 test 上未获统计支持（p=1.000）”。
- **注意**：若报告中同时出现 val 与 test 消融数字，明确写“val 用于选 best.pth（基线 94.85%、noaug 91.91%、scratch 68.38%），test 为定版后一次性结论（86.76% / 86.76% / 69.85%）”；不回头用 test 调参或重训（Day 5 红线）。

---

## 六、Day 6 工程归档前置检查清单

检查基线：`main@6886447`（已含 PR #5、#6、#7、#8）；实测：`python -m unittest discover -s tests -v` → **43 tests OK（37.315 s）**；`pip check` → No broken requirements；`git ls-files` 41 个文件无图片/CSV/权重/日志/压缩包；依赖实测版本与 `requirements.txt` 完全一致（torch 2.12.1+cu126、torchvision 0.27.1+cu126、numpy 2.5.5、Pillow 13.0.0、ImageHash 5.0.3、pandas 3.1.2、scikit-learn 1.10.0、matplotlib 3.11.2、seaborn 0.13.2）；`docs/` 现有 15 个文档。

### A. `README.md` 需补齐的命令说明（当前仅覆盖训练/续训/预测环境，缺 7 个脚本中 5 个）

| 编号 | 优先级 | 现状缺口 | Day 6 动作 |
| :---: | :---: | :--- | :--- |
| A1 | P0 | 开头仍写“Day 2 协作请查看…”“数据处理由肖玉键负责，训练由郝嘉诚负责，绘图与评估由刘军泽负责”，已过时 | 改为项目简介 + 当前成员分工 + 最新文档索引（Day 4 总结、Day 5 文档），历史 Day 2 文档移入“历史过程稿” |
| A2 | P0 | 未说明 `requirements.txt` 是 CUDA 12.6 专用（`+cu126`），无 GPU 机器按此安装会失败（Day 2 已踩坑）；未说明 `--device cuda` 在无 GPU 时自动回退 cpu | 增加“有 NVIDIA GPU（驱动支持 CUDA 12.6）”与“仅 CPU（改用 CPU 版 torch/torchvision 安装命令）”两种环境说明；注明首次预训练联网缓存、离线加载 `best.pth` 不联网 |
| A3 | P0 | 完全未写 `python -m src.prepare_data` 用法 | 补完整命令（`--input data/raw_labeled_ships_v1 --output data/full_v1 --min-per-class 180 --max-per-class 200 --min-total 900 --max-total 1000 --min-train 630 --min-val 135 --min-test 135`）、参数表、输出 `labels.csv/stats.csv/review.csv` 文件与字段、`review.csv` 四类冲突类型、**输出目录已存在会拒绝覆盖（FileExistsError）**、输入每类一个子目录且固定 `SEED=42` |
| A4 | P0 | 未写正式数据集 `full_v1` 的来源与结构 | 补 `data/raw_labeled_ships_v1`（908 张送审原图）→ `data/full_v1`（908 张：train 636 / val 136 / test 136；5 类 180/180/188/180/180；`labels.csv` 908 行、`stats.csv` 5 行、`review.csv` 14 行）；注明数据目录被 `.gitignore` 忽略、不进 Git；注明 `test` 仅由负责人在定版后评估一次 |
| A5 | P0 | 只介绍 `custom_cnn`、`resnet18`，未列 `mobilenet_v2`、`efficientnet_b0`，也未写模型注册方式 | 列出 4 个模型（`MODELS`）、`pretrained` 含义（`custom_cnn` 始终从头；其余默认预训练，`--scratch` 关闭）、`load_model` 加载权重时不联网（`pretrained=False`）；补“新增模型在 `src/models/__init__.py` 的 `MODELS`/`build_model` 注册” |
| A6 | P0 | 训练参数缺 `--no-aug`、`--workers`，未写默认值（30 轮/32 批/lr 1e-4 微调、1e-3 从头）与 `--run` 目录必须为新建/`--resume` | 补参数表与消融命令：`--no-aug`（仅关闭训练集随机增强，训练集改 `Resize(256)+CenterCrop(224)`，默认仍增强；旧 checkpoint 无 `augment` 键按 True 兼容）、`--scratch`、统一 `--lr 0.0001` 的单变量要求 |
| A7 | P0 | 完全未写 `src.evaluate` 用法与输出 | 补命令（`--run --data --split val|test --model --data-name full_v1 [--out outputs --batch-size 32 --workers 0 --device --dpi 300]`）、红线（`test` 只由负责人在定版后跑一次）、输出：`outputs/metrics_summary.csv`（按 `model+data+split` 原地更新）、`outputs/predictions/{model}_{data}_{split}_predictions.csv`（`filepath,true_label,pred_label,confidence`）、`..._per_class_metrics.csv`、`outputs/figures/{stem}_confusion_matrix.png`（固定类别顺序 5×5） |
| A8 | P0 | 完全未写 `src.benchmark` 用法 | 补命令与参数 `--run --model --device --warmup 5 --repeats 30 --out outputs`；**特别注明 Day 4 测速口径为 `--warmup 20 --repeats 100`（batch=1、CUDA 同步）**，复现 1.95/5.08/6.61/0.48 ms 必须显式传这两个参数；输出 `outputs/benchmark_summary_{cpu|cuda_slug}.csv` 字段说明 |
| A9 | P0 | 完全未写 `src.visualize` 三种模式 | 补：① 训练曲线 `--run checkpoints/<run>` → `{model}_{data}_{loss,acc}.png`；② 对比图 `--summary outputs/metrics_summary.csv --benchmark outputs/benchmark_summary_cuda_*.csv` → `compare_{data}_{split}_accuracy_f1.png`、`_tradeoff.png`；③ 样例图 `--predictions outputs/predictions/<...>_predictions.csv --data-root data/full_v1` → `{stem}_correct_samples.png`、`{stem}_wrong_samples.png`（`--correct-per-class 1`、`--wrong-max 4`、`--mock` 水印仅测试用）；以及 `--out` 默认 `outputs/figures`、`--dpi` 默认 300、`--stem` 自定义前缀 |
| A10 | P0 | 完全未写 `src.gradcam` 用法 | 补命令 `--run checkpoints/<run> --image <1..N 张> --out outputs/figures [--class-idx 0-4] [--model] [--device] [--dpi]`（PR #7 后新增 `--grid` 汇总图、`--point-labels` 定位标签）；输出 `{model}_{image_stem}_gradcam.png`（单图 2520×1260）与 `{model}_gradcam_grid.png`（汇总 3600×1965）；写清输入代表图口径：**M2 终版 Grad-CAM 用的是 MobileNetV2 的 10 张 `test` 代表图**（5 类各 2 张，置信度 97.6–99.4%，不参与调参/选模），而 `src/gradcam.py --help` 仍写“只用 train/val，严禁用 test”，需在 Day 6 统一 help/README 文案（见 D2）；Day 5 刘军泽 PR #7 已做 `Resize(256)+CenterCrop(224)` 视野对齐，实测叠加热区与船体对齐 |
| A11 | P1 | 预测示例 `example.jpg` 不存在 | 换成仓库内不存在的说明：示例用 `data/full_v1/val/<类别>/<文件>.jpg`，并说明输出为五类概率降序 |
| A12 | P1 | 未给出 `outputs/` 目录结构与字段字典 | 列出 `outputs/metrics_summary.csv`、`outputs/predictions/`、`outputs/figures/`、`outputs/benchmark_summary_*.csv` 及各自字段表（`LOG_FIELDS`、`PRED_FIELDS`、`SUMMARY_FIELDS`、`BENCHMARK_FIELDS`） |
| A13 | P1 | 自检说明仍写“1 轮训练”的早期描述 | 更新为 `python -m unittest discover -s tests -v`，当前 **8 个测试文件 43 项**，本机实测约 37 s（37.315 s）；可列各模块用例数：`test_prepare_data` 12、`test_visualize` 8、`test_evaluate` 6、`test_dataset` 5、`test_models` 5、`test_gradcam` 4、`test_benchmark` 2、`test_pipeline` 1 |
| A14 | P1 | `docs/` 下 15 个文档无索引，多份 Day2 过程稿/总结并存 | 增加 `docs/README.md`（或 README“文档导航”）：按 Day1→Day5 列表并标注“最终稿 / 过程稿 / 个人说明”，将 `代码组-Day2汇报总结.md`、`代码组-Day2最终总结.md`、`Day2-郝嘉诚任务与交接.md`、`Day2-组员分支验收与修改说明.md`、`代码组-Day3工作流程.md` 标为历史过程稿 |
| A15 | P1 | 未写数据来源与许可提示 | 注明数据来源：成员交付 v1.2 最终集、修复清池基线、公开采集新补位、组长公开补采（待复核）；并写“部分批次来源/授权口径仍待数据收集组逐张确认，仅限内部教学与科研使用” |

### B. `requirements.txt` 与环境

| 编号 | 优先级 | 问题 | Day 6 动作 |
| :---: | :---: | :--- | :--- |
| B1 | P0 | 固定 `+cu126` 轮子，无 NVIDIA GPU / 非 CUDA 12.6 的机器装不上（Day 2 实测报错 `Could not find torch==2.12.1+cu126`） | README 写清 CPU 机器安装法（去掉 `--extra-index-url` 与 `+cu126` 后缀，按 PyTorch CPU 索引装同版本），可另存 `requirements-cpu.txt` 或注释说明；不要破坏现有 CUDA 环境 |
| B2 | P1 | `pandas==3.1.2`、`seaborn==0.13.2` 在 `src/`、`tests/` 中**零引用**（全仓库搜索 `pandas|seaborn` 仅出现在 requirements.txt） | 删除这两项，或在 README 注明“仅报告分析备用、非运行必需”；`pip check` 已通过 |
| B3 | P2 | 无 Python 版本声明 | 在 README 写明 Python 3.12（`.venv` 实测 3.12.10）及 `pip install -r requirements.txt && pip check` 校验步骤 |
| B4 | P2 | `.venv` 本机存在 torch 2.12.1+cu126 但 `torch.cuda.is_available()=False` | README 说明无 GPU 时 `--device cuda` 自动回退 CPU（训练很慢，自检/出图可用，正式训练在 GPU 机器进行） |

### C. 仓库卫生与分支清理

| 编号 | 优先级 | 问题 | Day 6 动作 |
| :---: | :---: | :--- | :--- |
| C1 | P1 | `.gitignore` 已忽略 `data/*/`、`checkpoints/`、`outputs/`、`*.pth`、`*.pt`、`.venv/`、`__pycache__/`、`*.py[cod]`，但**未忽略 `*.zip`、`*.log`、根目录 `*.csv`**；交接包 zip、训练日志、临时 CSV 若放仓库根目录有误提交风险 | 补充 `*.zip`、`*.log`（可选 `*.tmp`）；保留现有规则；若需忽略根目录 csv 要谨慎（当前测试不写仓库内 CSV，只有 `outputs/` 与 `data/*/` 下，已覆盖） |
| C2 | P0 | 核查 `git ls-files`：当前 41 个受控文件，无图片/CSV/权重/日志/压缩包入库，`main` 干净 | Day 6 合并所有 PR 后再执行一次 `git ls-files \| Select-String "\.(jpg\|jpeg\|png\|csv\|pth\|pt\|zip\|log)$\|^outputs/\|^checkpoints/\|^data/"` 应为空 |
| C3 | P1 | 本地 `src/__pycache__` 等未跟踪缓存存在（已被 ignore）；测试无残留输出 | 无需处理；确认 `git status --short` 干净即可 |
| C4 | P2 | 无 CI 工作流（`.github/` 仅 CODEOWNERS），测试靠本地手动跑 | 可选：加一个最小 GitHub Actions `python -m unittest discover -s tests -v`（CPU 安装 torch 耗时较长，需评估）；至少保证本地/合并前全量测试通过 |
| C5 | P1 | 历史分支较多（本地 + 远程：feature/data、feature/data-clean、feature/data-day3/day4/day5、feature/evaluation-day3/day4/day5 等） | Day 6 归档时确认已合并分支清单，由郝嘉诚决定是否删除远程已合并分支；**不 force push、不删未合并分支** |

### D. 脚本/文档口径一致性（非阻塞但评审会看）

| 编号 | 优先级 | 现状 | Day 6 动作 |
| :---: | :---: | :--- | :--- |
| D1 | P1 | `src/evaluate.py` 模块 docstring 与 argparse description 仍写“在验证集/val 上计算…”，实际支持 `--split test` | 更新措辞为“默认 val；test 仅在模型定版后由负责人评估一次” |
| D2 | P1 | `src/gradcam.py` 帮助文本仍写“只用 train/val，严禁用 test”，与 M2 终版“基于 MobileNetV2 的 10 张 `test` 代表图生成 Grad-CAM（不参与调参）”不一致 | 统一口径：常规/调试只用 train/val；终版 Grad-CAM 代表图如取 `test`，须在图中标注 `test` 且不参与任何调参/选模 |
| D3 | P2 | `src/prepare_data.py`、`src/train.py`、`src/predict.py`、`src/config.py`、`src/dataset.py` 无模块 docstring；`prepare_data.py` 的 argparse 无中文 help、参数默认值 `MIN_PER_CLASS=20` 未在 `--help` 显示 | 可补简短模块 docstring 与中文 help（不改逻辑、不动已有测试） |
| D4 | ✅ 已关闭（PR #7） | `main` 当前 `src/visualize.py` 柱状图图例仍遮挡最右柱数值、权衡图 `mobile_v2`/`efficientnet_b0` 标签重叠且贴边（Day 4 已知 2 处）；`src/gradcam.py` 叠加底图尚未与 `Resize(256)+CenterCrop(224)` 对齐 | **PR #7（`feature/evaluation-day5`，已合入 `main@6886447`）已修复**：M2 终版 38 张图中对比/权衡/消融图标签无重叠、Grad-CAM 视野对齐，测试新增 `test_place_point_labels_inside_and_no_overlap` 等；保留记录，无剩余动作 |
| D5 | P1 | 中文字体依赖 `Microsoft YaHei` / `SimHei` 等本机已装字体，跨机缺字体时 `setup_font()` 返回 False 并回退英文标题 | README 注明：生成中文报告图需安装中文字体（Windows 自带微软雅黑/黑体；Linux 装 Noto Sans CJK 或文泉驿） |

### E. Day 6 归档包内容与复核流程（建议）

| 编号 | 优先级 | 事项 |
| :---: | :---: | :--- |
| E1 | P0 | 归档目录建议：`交付包/01_数据集（full_v1 + labels/stats/review + 溯源表）/ 02_代码（main 快照）/ 03_实验产物（checkpoints 不随 Git，只留 outputs 表格与图）/ 04_报告与PPT素材（终版总表、误差分析、Grad-CAM、样例图）/ 05_交接说明（README + Day 文档 + 环境说明）` |
| E2 | P0 | 提交/归档前复核四连：`git status --short`（干净）→ `git ls-files` 二进制核查 → `python -m unittest discover -s tests -v`（全过）→ `audit_day5.py summary`（一致性核对报告无 FAIL） |
| E3 | P1 | 分支与 PR：肖玉键、刘军泽只推个人分支；郝嘉诚统一建 PR、审测试、合 `main`；最终 `main` 打 tag（如 `v1.0-m2`）并记录 commit |
| E4 | P1 | 文档冻结：把 Day 1–Day 5 文档按“最终稿/过程稿”归档，README 指向最新文档；报告组/PPT 组引用的表格文件加版本号与生成日期 |

---

## 七、本日遗留与交接

1. **待第一组（骆耀鸿）书面确认**：`val` 11 张 + `test` 23 张重点错分的 A/B/C 判定；6 张噪声/异常样本（重点 `val/tanker_0132.jpg`、`val/container_ship/container_ship_0163.jpg`、`test/tanker/tanker_0172.jpg`，以及 `tanker_0112`、`tanker_0130`、`test/tanker_0051` R006）；`review.csv` 14 行（`val` 6 张、`test` 2 张、`train` 11 行）。核对单与核查表已放交付包，待回复后在 6.3 填入分类统计。
2. **待郝嘉诚**：为 `feature/data-day5` 本次提交建 PR 合并到 `main`；Day 6 按第六节清单补齐 README 15 项、requirements/环境 4 项、仓库卫生 5 项、文案口径 D1/D2/D3/D5。
3. **本机交付包（不进 Git）**：`C:\Users\xiaoyujian\Desktop\肖玉键_Day5_错分核查与归档前置_20261221\`：`01_错分样本核查表/`（`val136`/`test136` 送审来源溯源表与摘要、`val错分样本核查表.csv/.md`、`test错分样本核查表.csv/.md`、`噪声与异常样本核查表.csv`、`报告组_第6章误差分析素材_含噪声样本.md`、`第一组核对单_致骆耀鸿.md`）、`02_终版总表与核对/`（`终版定量汇总表.csv/.md`、`一致性核对报告.md`、`图表人工核对记录_20261221.md`）、`03_Day6归档前置清单/Day6工程归档前置检查清单.md`、`tools/audit_day5.py`（兼容 `metrics_summary*.csv`、`--split val|test`、交叉核对派生汇总表、val 回算）、`README_肖玉键Day5_交付说明.md`（含给郝嘉诚/第一组的消息模板）。
4. **不改动事项**：`data/full_v1` 未增删改图、未重分；`test` 未参与训练/调参/重训；未跑训练；`main` 未推送，仅将本文件更新到 `feature/data-day5` 并继续推送个人分支。