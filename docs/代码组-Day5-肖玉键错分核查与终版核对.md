# 代码组 Day 5｜肖玉键：错分样本核查素材、终版总表核对与 Day 6 归档前置检查

日期：2026-12-21　｜　分支：`feature/data-day5`（基于 `main` 的 `441bd35`）　｜　数据：`data/full_v1`（已冻结，本日**未增删改任何图片、未重分数据、未跑训练**）

---

## 一、完成情况总览

| Day 5 分工 | 完成度 | 本日实际产出 / 阻塞原因 |
| :--- | :---: | :--- |
| 1. 协同第一组核查错分样本 | **部分完成（前置完成，待输入）** | 已完成 `val` 136 张送审来源/批次/贡献人/来源页逐张溯源（136/136 命中总清单，0 未匹配）；已完成核查表字段规范、判定口径、第一组核对单、报告第 6 章误差分析素材框架；已备好核查工具（可直接读取交接包 zip 生成核查表）。**阻塞**：截至本日 `outputs/day4_training_handoff/` 未同步到本机（无 `val` 逐图预测表、无 `resnet18_full_v1_val_wrong_samples.png`），逐图核查表需交接包到位后一键生成并请第一组书面确认 |
| 2. 终版定量汇总表与结论校对 | **部分完成（模板/规则/工具完成，待结果）** | 已给出 4 主模型 + 2 消融总表规范（字段、显示名、小数位）、自动回算一致性核对规则与工具、技术结论要点（可先引用的 `val` 首轮事实 + 待填 `test`/消融句式模板）。**阻塞**：郝嘉诚的消融 A/B 与定版后 `test` 一次性评估结果尚未同步到本机，`test` 数值与消融 Δ 不能在此时编造 |
| 3. Day 6 工程归档前置检查 | **已完成** | 对照 `main@441bd35` 全部 7 个脚本、`README.md`、`requirements.txt`、`.gitignore`、`docs/`、40 项测试实测结果，逐条列出 Day 6 需补齐的命令说明与清理项（见第六节） |

> 红线复核：`data/full_v1` 未改动；未运行任何训练、未碰 `test`；未向 `main` 推送；`git ls-files` 核查无图片 / CSV / 权重 / 日志入库；`main` 全量 40 项测试实测 `Ran 40 tests in 48.766s — OK`。

---

## 二、`val` 136 张溯源与批次结构（已完成，可直接用于误差分析）

### 2.1 溯源结果

- 依据：`data/full_v1/labels.csv`（`split=val` 136 行）× `01_送审908张总清单.csv`（908 行）× `data/full_v1/review.csv`（14 行）。
- **文件名匹配 136 / 136，未匹配 0 张**；每张均有 `贡献人 / 批次 / 质量阶段 / 来源站点 / 来源页 / 原始标题 / 来源与使用提示`（来源页缺失 0 张）。
- 说明：`full_v1` 图片经 EXIF 校正 + RGB JPEG 重编码，SHA-256 与送审原图不同，溯源键为文件名（与总清单 `送审文件名` 一致），宽高/字节数取总清单原图字段。

| 类别 | 张数 | 来源批次构成 |
| :--- | ---: | :--- |
| 散货船 `bulk_carrier` | 27 | 修复版清池基线204：10；新补位156（公开采集）：17 |
| 集装箱船 `container_ship` | 27 | 修复版清池基线204：17；新补位156（公开采集）：10 |
| 客船 `cruise_ship` | 28 | v1.2最终集（成员交付）：28 |
| 油轮 `tanker` | 27 | 组长Day3公开补采（待技术组复核）：23；R1.2清池后合格候选：4 |
| 拖轮 `tugboat` | 27 | v1.2最终集（成员交付）：27 |
| **合计** | **136** | 成员最终集 55 / 修复基线 27 / 公开补采补位 27 / 组长补采待复核 23 / 清池候选 4 |

质量阶段为**待复核**的样本共 **50 张（36.8%）**：新补位 156 公开采集 27 张 + 组长 Day3 公开补采 23 张。

### 2.2 误差分析必须写明的三条数据侧事实

1. **类别与采集批次高度相关**：`cruise_ship`、`tugboat` 全部来自 v1.2 成员最终集；`tanker` 全部来自公开补采/待复核批次（其中 23 张属“仅初筛，技术组复核/许可未完成”）；`bulk_carrier` 与 `container_ship` 来自修复基线与新补位两批。因此 `tanker` 类错分不能只归因于“船型外观相近”，还要考虑采集来源/构图/分辨率/标注复核程度的差异；`test` 划分也保持同类批次结构（客船、拖轮、油轮同样分别为 28 / 27 / 27 张同来源），该局限在 `val`、`test` 上口径一致。
2. **`val` 中 6 张（4.4%）落在 `review.csv` 待复核对里**，涉及 3 行：`R004`（`container_ship_0136` ↔ `tanker_0032`，跨类别近似）、`R010`（`bulk_carrier_0092` ↔ `bulk_carrier_0105`，同类镜像疑似）、`R014`（`tugboat_0020` ↔ `tugboat_0178`，同类镜像疑似）。如这些样本出现在错分清单中，应在核查表“复核编号”列标注并单独说明，不能简单算作模型视觉混淆；`review.csv` 其余 11 行对应样本都在 `train`。
3. **标注噪声并非假设，已有实证线索**：Day 4 工作总结记录，`resnet18_full_v1_val_wrong_samples.png` 第 1 张为满载彩色集装箱的集装箱船，原标注误归入 `tanker`，模型以 **90.8% 置信度**预测为 `container_ship`。该样本的文件名、来源批次需由交接包 `val` 预测表定位后写入核查表；在正式核查表生成前，报告正文引用时只写“val 错分样本中存在 1 张满载集装箱被标为油轮的典型标注噪声（模型置信度 90.8%）”，待锁定文件名后替换为具体文件名/来源页。

---

## 三、错分样本核查表与第 6 章误差分析素材

### 3.1 核查表字段（24 列 + 来源溯源列）

以 ResNet-18 与 MobileNetV2 在 `val` 上的错分样本**并集**为行（另附 `efficientnet_b0`、`custom_cnn` 的预测与置信度作对照），一行一张图，字段：

- 样本定位：`序号`、`filepath`、`文件名`、`原标签(中文)`、`原标签(英文)`；
- 模型表现：`ResNet-18预测 / 置信度 / 错分方向`、`MobileNetV2预测 / 置信度 / 错分方向`、`EfficientNet-B0预测 / 置信度`、`CustomCNN预测 / 置信度`、`错分模型数`、`是否重点模型共同错分`、`错分最高置信度`、`是否高置信错分（≥0.80）`；
- 来源与复核：`复核编号`、`复核冲突类型`、`贡献人`、`批次`、`质量阶段`、`来源版本原名`、`来源站点`、`来源页`、`原始标题`、`来源与使用提示`。

排序规则：高置信错分（≥0.80）优先，其次按错分最高置信度降序。`val` 回溯来源明细见本地交付包 `01_错分样本核查表/val136_送审来源溯源表.csv`（136 行，含上述来源列）；核查表实体在该目录的 `val错分样本核查表.csv / .md`，生成方式见 3.5。

### 3.2 已知/已记录的典型错分（来自 Day 4 工作总结，待逐图确认文件名）

| 类型 | 已知事实 | 核查要点 |
| :--- | :--- | :--- |
| 典型标注噪声（疑似原始标注误差） | 1 张：画面主体为满载彩色集装箱的集装箱船，原标签 `tanker`，ResNet-18 以 90.8% 置信度预测 `container_ship` | 锁定文件名 → 查来源页/批次 → 核对 MobileNetV2 与 EfficientNet-B0 是否同样判为 `container_ship`；请第一组书面确认后写入报告第 6 章 |
| 散货船 ↔ 油轮互误 | ResNet-18 `val` 错分中散货船→油轮 2 张、油轮→散货船 2 张（合计 4 张） | 核对置信度高低与模型间一致性；结合批次（散货船=修复基线+新补位；油轮=组长补采待复核）判断属于“船型边界模糊/远景侧视特征相近”还是批次标注问题 |
| 其余 ResNet-18 `val` 错分（94.85% 即 7 张错分，已记录 5 张，另 2 张待预测表确认） | 待交接包 `resnet18_full_v1_val_predictions.csv` 确认 | 不猜测、不预填；以预测表为准 |
| MobileNetV2 `val` 错分（94.85%，同为 7 张错分） | 与 ResNet-18 并列最高，错分集合是否重合待预测表确认 | 重点看“两模型共同错分”与“仅单模型错分”，前者更可能是标注/边界问题，后者更可能是模型特征偏好 |

### 3.3 判定口径（三类，逐张判定时只选一类）

| 判定 | 判据（同时满足） | 报告表述 / 处理 |
| :--- | :--- | :--- |
| **A. 原始标注误差** | 画面主体与标签明显不符（如满载集装箱却标 `tanker`、明显客船标成拖轮等）；多个模型一致预测为另一类且置信度高（建议 ≥0.80）；第一组核对原图与来源页后确认 | 报告列为“原始标注噪声”，给出文件名、置信度、来源页；**不改冻结数据 `data/full_v1`**，仅在台账/后续版本修订建议中记录 |
| **B. 船型边界模糊 / 存疑** | 画面存在多用途船、混装船、远景小目标、遮挡、特殊涂装等；模型间预测不一致且置信度中等；第一组无法给出明确的原始类别依据 | 归为“类间边界模糊样本”，计入误差分析“类间相似”而非标注错误；在报告中说明需更多同视角样本 |
| **C. 模型特征混淆** | 原标签经第一组确认无误；模型被相似视觉线索影响（如散货船与油轮共有的长甲板/管线/吊机/远景侧视轮廓、港口背景、水印） | 归为模型待改进方向；可用 Grad-CAM 核查是否关注船体关键部位而非海面/背景（与刘军泽 Day 5 Grad-CAM 图互证） |

判定顺序：先看模型一致性与置信度 → 再看原图与总清单来源页 → 再请第一组按 A/B/C 书面确认（涉及 `review.csv` 的样本同时核对其冲突类型）。

### 3.4 对接第一组（骆耀鸿）核对单

1. 是否需要我方提供 `val` 错分样本图片打包（按核查表文件名，原图取自 `data/raw_labeled_ships_v1` / `data/full_v1/val`）及对应的 `送审总清单` 来源页、批次？默认随核查表一并给。
2. 对典型标注噪声样本（原标签 `tanker`、满载集装箱）：是否同意判为 **A. 原始标注误差**？若确认，第一组是否同意报告按“原始标注误差”表述，且**不修改已冻结的 `data/full_v1`**？
3. 对散货船 ↔ 油轮互误的 4 张：请第一组逐张给出判定（A 标注误差 / B 船型边界模糊 / C 无问题-模型混淆）及一句话船型依据（甲板结构、货舱盖、管线、吊机、拍摄视角）。
4. 其余错分样本（待交接包预测表生成后再补入核对单）：同样逐张给出 A/B/C 判定。
5. `review.csv` 14 行（尤其 `val` 中的 `R004、R010、R014` 共 6 张图）仍待第一组书面确认；若无法逐行确认，请在报告第 6 章按“待复核”标注影响范围。
6. 若个别样本确认错标，后续 v1.1 数据集是否删除/改标签由第一组决定；代码组只做记录，不在 Day 5 改动 `data/full_v1`。
7. 请第一组在核查表上增加两列：`第一组判定（A/B/C）`、`确认人/日期`（或群内书面答复截图），作为报告第 6 章与附录的溯源依据。

### 3.5 生成方式（交接包到位后 1 条命令）

将 `day4-v1-first-round-handoff.zip` 放到 `outputs/day4_training_handoff/`（或直接把 zip 路径传给 `--handoff`），执行配套工具（位于本地交付包 `tools/audit_day5.py`）：

```powershell
.\.venv\Scripts\python.exe audit_day5.py errors --handoff outputs/day4_training_handoff/day4-v1-first-round-handoff.zip
```

工具自动识别 `*_full_v1_val_predictions.csv`，输出 `val错分样本核查表.csv`（UTF-8-sig，可直接 Excel 打开）与 `val错分样本核查表.md`，并在终端打印各模型错分数/错分方向、共同错分、高置信错分、错分样本批次/贡献人分布。`val` 预测表与拼图未到位时，不生成空表、不编造行。

### 3.6 报告第 6 章“误差分析”素材框架（可直接成节）

**6.1 误差总体画像**（表：模型 / val 错分数 / 错分率 / 主要错分方向；由核查表汇总，ResNet-18 已记录 7/136，主要方向为散货船↔油轮各 2 张 + 集装箱船 1 张 + 另 2 张待确认；最终以 `test` 一次性评估表与 `val` 对照表分别呈现，不混用）。

**6.2 典型错分案例**（建议选 3–4 张，每张配小图 + 一行说明）：至少包含 1 张典型标注噪声（满载集装箱原标 `tanker`、ResNet-18 置信度 90.8%）+ 2 张散货船↔油轮互误（1 张高置信、1 张两模型不一致）+ 如仍有高置信错分可补充 1 张；每张写明原标签、各模型预测与置信度、来源站点/贡献人/批次、第一组判定。

**6.3 误差成因分类统计**：A 原始标注误差 / B 船型边界模糊 / C 模型特征混淆的张数与占比（分母=ResNet-18∪MobileNetV2 错分并集，另注明占 `val` 136 张比例）；表述示例：“在 `val` 的 N 张重点错分样本中，经第一组核对，A 类 x 张（x.x%）、B 类 y 张、C 类 z 张……”。

**6.4 数据局限与反思**：写清第二节三条事实（类别-批次混杂、待复核批次 36.8%、`review.csv` 14 行待确认且冻结数据不修改）；说明模型在 `tanker` 上的表现在解释上需谨慎（所有 `tanker` 均来自公开补采待复核批次）。

**6.5 改进方向**：① 针对散货船/油轮添加远景侧视、甲板管线/吊机视角对比样本与困难样本挖掘；② 标注环节引入双人复核 + 模型高置信错分回查（本次 90.8% 置信度的错标即为可被模型辅助发现的反例）；③ 背景/水印干扰可用 Grad-CAM 检查后补充裁剪与增强；④ 下一版本数据集（v1.1）按第一组确认结果统一修订，并保留修订日志。

---

## 四、终版定量汇总表与一致性核对

### 4.1 总表结构（CSV 6 位小数，Markdown/PPT 百分比保留 2 位小数，参数/体积/耗时保留 2 位小数）

**表 1　主模型对比（`test`，136 张）**：`模型（显示名 + 英文代码）| 设置 | Accuracy | Macro-P | Macro-R | Macro-F1 | 参数量(M) | 权重(MB) | 单图耗时(ms)`。

| 显示名 | 代码名 | 设置 | 对应运行目录 |
| :--- | :--- | :--- | :--- |
| CustomCNN | `custom_cnn` | 从头训练，有增强 | `checkpoints/v1_exp1_custom_cnn` |
| ResNet-18 | `resnet18` | ImageNet 预训练，有增强（消融基线） | `checkpoints/v1_exp2_resnet18` |
| MobileNetV2 | `mobilenet_v2` | ImageNet 预训练，有增强 | `checkpoints/v1_exp3_mobilenet_v2` |
| EfficientNet-B0 | `efficientnet_b0` | ImageNet 预训练，有增强 | `checkpoints/v1_exp4_efficientnet_b0` |

**表 2　消融实验对比（`test`，136 张）**：以 `resnet18`（预训练+增强）为基线，另列 `resnet18_scratch`（`--scratch`，同 `--lr 0.0001`）与 `resnet18_noaug`（`--no-aug`，保留预训练、同 `--lr 0.0001`），并给出 ΔAccuracy（pp）、ΔMacro-F1（pp），相对基线计算；三者训练配置统一 `data/full_v1`、`seed=42`、`epochs=40`、`batch_size=32`，仅单一变量变化。

**表 3　参考：`val` 首轮结果（来自 Day 4 工作总结，仅供对照，不能当 `test` 引用）**

| 模型 | val Acc | val Macro-P | val Macro-R | val Macro-F1 | 参数量 | 权重 | 耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CustomCNN | 68.38% | 67.85% | 68.15% | 66.36% | 0.39 M | 1.50 MB | 0.48 ms |
| ResNet-18 | 94.85% | 94.80% | 94.81% | 94.77% | 11.18 M | 42.71 MB | 1.95 ms |
| MobileNetV2 | 94.85% | 94.90% | 94.81% | 94.79% | 2.23 M | 8.73 MB | 5.08 ms |
| EfficientNet-B0 | 94.12% | 94.54% | 94.07% | 93.98% | 4.01 M | 15.58 MB | 6.61 ms |

### 4.2 一致性核对规则（自动化 + 人工两段）

**自动回算（配套工具 `audit_day5.py summary`，以 `outputs/` 目录或其 zip 为输入）**

1. `metrics_summary.csv` 必须含 `full_v1` 下 6 个模型（4 主 + 2 消融）× `val` / `test`，`n_samples=136`；
2. 每个模型 `test` 指标用 `*_test_predictions.csv` 逐图重算 Accuracy、Macro-P/R/F1（sklearn，固定类别顺序 `bulk_carrier, container_ship, cruise_ship, tanker, tugboat`），四项与 `metrics_summary.csv` 差值 ≤ 1e-5 才通过；
3. 逐图预测表必须 136 行且 `filepath` 归一后全是 `test/...` 对应样本集合（`labels.csv` 的 `split=test`）；
4. 4 个主模型必须在 `benchmark_summary_cuda_*.csv` 有测速行，且 `checkpoint` 字段包含定版运行目录名（`v1_exp1..4`）；同一模型同时存在 CPU 与 CUDA 行时取 CUDA 行；`resnet18_scratch` / `resnet18_noaug` 与 `resnet18` 同架构（11.18 M / 42.71 MB），不单列测速；
5. 输出 `终版定量汇总表.csv`（含 6 位原始值列）、`终版定量汇总表.md`、`一致性核对报告.md`（逐项 PASS/FAIL/待补），任何一项 FAIL 返回非零退出码。

**人工核对（图表与 CSV 一一对照，刘军泽配合）**

6. 图上柱顶数值（3 位小数，如 `0.949`）与总表 2 位小数百分比（`94.85%`）换算一致：`0.9485` 四舍五入为 `94.85%`，图上为 `0.949`，三处（表/图/正文）不得出现 `94.8%` 与 `94.9%` 并存；
7. 模型名顺序与显示名一致（`custom_cnn / resnet18 / mobilenet_v2 / efficientnet_b0`；消融图顺序建议 `resnet18 / resnet18_scratch / resnet18_noaug`，图例用中文显示名 + 代码名）；
8. 每张终版图（8 张曲线 + 对比/权衡图 + 消融图 + 2 张 5×5 混淆矩阵 + 正确/错分样例图 + Grad-CAM）核对：300 DPI、中文无乱码、无遮挡、无越界；`val` 与 `test` 文件名/标题不得混用；图注写明数据划分与样本数 136。

### 4.3 待补数据（本机现状）

截至本日，本机 `outputs/` 无 `metrics_summary.csv`、`benchmark_summary_*.csv`、`predictions/*_test_predictions.csv`；`checkpoints/` 无 `v1_*` 目录。因此表 1 的 `test` 列、表 2 的消融 Δ 均为“待补”，**不使用 `val` 数字替代，也不预填任何消融结论数值**。待郝嘉诚把定版 `test` 结果与消融结果同步到 `outputs/`（或把整个 `outputs/` 目录 zip 给我）后，执行配套工具 `summary` 子命令即可生成完整总表与核对报告（工具已用模拟交接包自测：正常数据全 PASS、人为改错一个 `accuracy` 字段能被检出 FAIL、仅含 `val` 的 zip 给出“待补”且不崩溃）。

---

## 五、技术结论要点（供报告组第 5–6 章、PPT 组 P10–P16 直接引用）

> 使用纪律：以下标注 **【val 首轮】** 的数字来自 Day 4 工作总结的验证集结果，只能用于方法对比与趋势说明；报告/PPT 最终结论数字一律以第 4.2 节核对后的 **`test` 终版总表** 为准，引用时写明划分与样本数（`val` 136 / `test` 136）。带【待填】处待 `test` 结果到位后替换。

### 5.1 自建 CNN vs 迁移学习的精度差距成因（第 5 章 / PPT P10–P12）

- **事实**：在 `val` 首轮同划分、同种子（`seed=42`）、同 40 轮与同优化设置下，自建 `CustomCNN`（0.39 M 参数，随机初始化）Accuracy 为 **68.38%**，Macro-F1 **66.36%**；3 个 ImageNet 预训练模型（ResNet-18 / MobileNetV2 / EfficientNet-B0）分别达到 **94.85% / 94.85% / 94.12%**，提升 **+26.47 / +26.47 / +25.74 个百分点**【val 首轮】。
- **成因解释（可直接引用的三点）**：
  1. **样本规模限制**：训练集仅 636 张，且每类 126–132 张；从零训练需要模型同时学习低层边缘/纹理、中层部件（集装箱、吊机、驾驶室、管线甲板）与高层船型语义，小样本下泛化不足；`CustomCNN` 容量仅 0.39 M，特征表达上限也有限。
  2. **预训练提供了通用视觉先验**：ImageNet 预训练权重已经学到通用边缘/纹理/形状/部件表征，迁移时只需微调高层语义，等于把“通用视觉特征学习”从 636 张样本的预算里省掉，因而收敛更快、泛化更好（`ResNet-18` 最佳轮次为第 14 轮，早于自建网络的第 35 轮）【val 首轮】。
  3. **代价与适用边界**：预训练模型参数量/权重更大（`ResNet-18` 11.18 M / 42.71 MB、`EfficientNet-B0` 4.01 M / 15.58 MB、`MobileNetV2` 2.23 M / 8.73 MB），单张推理耗时 1.95–6.61 ms，高于 `CustomCNN` 的 0.48 ms；但 94%+ 的精度提升远大于毫秒级耗时代价，`CustomCNN` 仅保留为轻量对照与极端资源受限时的备选，不作为最终部署模型。
- **终版替换句式**：`test` 上差距为【待填】个百分点（见表 1），与 `val` 结论一致/存在差异（差异原因说明：`val` 与 `test` 同分布同批次结构，若差异>2 pp 需检查）。

### 5.2 ResNet-18 vs MobileNetV2 工程选型建议（第 5 章 / PPT P13–P14）

| 维度 | ResNet-18 | MobileNetV2 | 选型含义 |
| :--- | ---: | ---: | :--- |
| val Accuracy（首轮）【val】 | 94.85% | 94.85% | 精度并列最高（`test` 见总表） |
| val Macro-F1（首轮）【val】 | 94.77% | **94.79%** | MobileNetV2 略高 0.02 pp，可视为同级 |
| 参数量 | 11.18 M | **2.23 M** | MobileNetV2 约为 ResNet-18 的 1/5 |
| 权重体积 | 42.71 MB | **8.73 MB** | MobileNetV2 不足 ResNet-18 的 1/4.9 |
| 单张推理耗时（RTX 4060，batch=1） | **1.95 ms** | 5.08 ms | ResNet-18 最快；两者均满足实时（≤10 ms/张） |

- **工程选型结论**：**精度并列、算力/存储约束决定选型**。岸基/云端服务器、多路视频流批量分析、追求单张最低延迟 → 选 **ResNet-18**（1.95 ms/张最快、精度并列最高）；船载嵌入式终端、无人机/移动巡检、存储与功耗受限 → 选 **MobileNetV2**（8.73 MB、2.23 M，精度与 F1 同级，5.08 ms/张仍可满足实时）。`EfficientNet-B0`（4.01 M / 15.58 MB / 6.61 ms / val 94.12%）在三个预训练模型中精度、体积、速度均居中，相较 ResNet-18 与 MobileNetV2 无单项优势，保留为对比模型；`CustomCNN`（0.39 M / 1.50 MB / 0.48 ms）仅作轻量对照。
- `test` 定版后把上表两行 `test` 数值补入，若排序变化按总表更新选型建议。

### 5.3 消融 A（预训练价值）与消融 B（数据增强价值）定量结论模板（第 5 章 / PPT P15–P16）

全部以 `test` 一次性评估结果为准，基线为 `resnet18`（预训练 + 增强，`lr=1e-4`，40 轮）：

- **消融 A（`resnet18_scratch`：无 ImageNet 预训练，`--scratch`、同 `lr=0.0001`）**
  - 句式：`ResNet-18 从头训练的 test Accuracy 为【 】%（【 】/136），较预训练基线【 】% 变化【± 】pp，Macro-F1 变化【± 】pp【val 对照：基线 94.85%，scratch 为待填】；说明在小样本（636 训练图）条件下，ImageNet 预训练带来的通用视觉表征是精度提升的主要来源/贡献有限。`
  - 机制解释：预训练权重提供低层纹理与部件先验，减少对 636 张训练图的过拟合；若 scratch 明显偏低而训练集准确率很高、验证准确率低，即为典型的小样本过拟合证据（可引用曲线图）。
- **消融 B（`resnet18_noaug`：关闭训练集随机增强 `--no-aug`，保留预训练、同 `lr=0.0001`）**
  - 句式：`关闭数据增强后 test Accuracy 为【 】%，较基线【 】% 变化【± 】pp，Macro-F1 变化【± 】pp【val 对照：基线 94.85%，noaug 为待填】；表明随机裁剪/翻转/旋转/颜色抖动在该数据规模下对泛化【有/无明显】增益，尤其体现在【错分方向或易混类别】上。`
  - 机制解释：`--no-aug` 仅关闭训练集的随机增强（训练集改为与验证集一致的 `Resize(256)+CenterCrop(224)`），不改模型、优化器、学习率与 `shuffle`，保证单变量；若 noaug 明显下降，说明增强主要缓解了小样本过拟合与视角/光照变化。
- 注意：若 `test` 上消融趋势与 `val` 不一致，先在报告中如实呈现两者并注明 `val` 仅用于模型选择、`test` 为最终结论；不回头用 `test` 调参或重训（Day 5 红线）。

---

## 六、Day 6 工程归档前置检查清单

检查基线：`main@441bd35`（已含 PR #5、#6）；实测：`python -m unittest discover -s tests -v` → **40 tests OK（48.766 s）**；`pip check` → No broken requirements；`git ls-files` 无图片/CSV/权重/日志；依赖实测版本与 `requirements.txt` 完全一致（torch 2.12.1+cu126、torchvision 0.27.1+cu126、numpy 2.5.5、Pillow 13.0.0、ImageHash 5.0.3、pandas 3.1.2、scikit-learn 1.10.0、matplotlib 3.11.2、seaborn 0.13.2）。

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
| A10 | P0 | 完全未写 `src.gradcam` 用法 | 补命令 `--run checkpoints/<run> --image <1..N 张> --out outputs/figures [--class-idx 0-4] [--model] [--device] [--dpi]`，输出 `{model}_{image_stem}_gradcam.png`；写清输入代表图来源口径（当前 help 写“只用 train/val，严禁用 test”，而 M2 终版 Grad-CAM 选图口径需与郝嘉诚最终定版一致，DAY6 统一为：常规分析用 `train/val`，如终版图需用 `test` 代表图，在图注明 `test` 且不参与调参）；Day 5 刘军泽已做 `Resize(256)+CenterCrop(224)` 视野对齐，README 按合并后行为写 |
| A11 | P1 | 预测示例 `example.jpg` 不存在 | 换成仓库内不存在的说明：示例用 `data/full_v1/val/<类别>/<文件>.jpg`，并说明输出为五类概率降序 |
| A12 | P1 | 未给出 `outputs/` 目录结构与字段字典 | 列出 `outputs/metrics_summary.csv`、`outputs/predictions/`、`outputs/figures/`、`outputs/benchmark_summary_*.csv` 及各自字段表（`LOG_FIELDS`、`PRED_FIELDS`、`SUMMARY_FIELDS`、`BENCHMARK_FIELDS`） |
| A13 | P1 | 自检说明仍写“1 轮训练”的早期描述 | 更新为 `python -m unittest discover -s tests -v`，当前 **8 个测试文件 40 项**，本机实测约 49 s（48.766 s）；可列各模块用例数：`test_prepare_data` 12、`test_visualize` 6、`test_evaluate` 6、`test_dataset` 5、`test_models` 5、`test_gradcam` 3、`test_benchmark` 2、`test_pipeline` 1 |
| A14 | P1 | `docs/` 下 14 个文档无索引，多份 Day2 过程稿/总结并存 | 增加 `docs/README.md`（或 README“文档导航”）：按 Day1→Day5 列表并标注“最终稿 / 过程稿 / 个人说明”，将 `代码组-Day2汇报总结.md`、`代码组-Day2最终总结.md`、`Day2-郝嘉诚任务与交接.md`、`Day2-组员分支验收与修改说明.md`、`代码组-Day3工作流程.md` 标为历史过程稿 |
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
| C2 | P0 | 核查 `git ls-files`：当前无图片/CSV/权重/日志/压缩包入库，`main` 干净 | Day 6 合并所有 PR 后再执行一次 `git ls-files \| Select-String "\.(jpg\|jpeg\|png\|csv\|pth\|pt\|zip\|log)$\|^outputs/\|^checkpoints/\|^data/"` 应为空 |
| C3 | P1 | 本地 `src/__pycache__` 等未跟踪缓存存在（已被 ignore）；测试无残留输出 | 无需处理；确认 `git status --short` 干净即可 |
| C4 | P2 | 无 CI 工作流（`.github/` 仅 CODEOWNERS），测试靠本地手动跑 | 可选：加一个最小 GitHub Actions `python -m unittest discover -s tests -v`（CPU 安装 torch 耗时较长，需评估）；至少保证本地/合并前全量测试通过 |
| C5 | P1 | 历史分支较多（本地 + 远程：feature/data、feature/data-clean、feature/data-day3/day4、feature/evaluation-day3/day4 等） | Day 6 归档时确认已合并分支清单，由郝嘉诚决定是否删除远程已合并分支；**不 force push、不删未合并分支** |

### D. 脚本/文档口径一致性（非阻塞但评审会看）

| 编号 | 优先级 | 现状 | Day 6 动作 |
| :---: | :---: | :--- | :--- |
| D1 | P1 | `src/evaluate.py` 模块 docstring 与 argparse description 仍写“在验证集/val 上计算…”，实际支持 `--split test` | 更新措辞为“默认 val；test 仅在模型定版后由负责人评估一次” |
| D2 | P1 | `src/gradcam.py` 帮助文本“只用 train/val，严禁用 test”与 Day 5 M2“基于 `test` 预测表生成典型预测样例/Grad-CAM 代表图”表述易冲突 | 统一口径：常规/调试只用 train/val；终版 Grad-CAM 代表图如取 `test`，须在图中标注 `test` 且不参与任何调参/选模 |
| D3 | P2 | `src/prepare_data.py`、`src/train.py`、`src/predict.py`、`src/config.py`、`src/dataset.py` 无模块 docstring；`prepare_data.py` 的 argparse 无中文 help、参数默认值 `MIN_PER_CLASS=20` 未在 `--help` 显示 | 可补简短模块 docstring 与中文 help（不改逻辑、不动已有测试） |
| D4 | P0（依赖刘军泽 PR） | `main` 当前 `src/visualize.py` 柱状图图例仍遮挡最右柱数值、权衡图 `mobile_v2`/`efficientnet_b0` 标签重叠且贴边（Day 4 已知 2 处）；`src/gradcam.py` 叠加底图尚未与 `Resize(256)+CenterCrop(224)` 对齐 | Day 6 前确认刘军泽 `feature/evaluation-day5` 已合入 `main` 并复测；若未合，不得生成终版图 |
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

1. **待郝嘉诚同步**：`day4-v1-first-round-handoff.zip`（`val` 预测表 + 错分拼图）→ 生成逐图错分核查表 → 请第一组（骆耀鸿）按 3.4 核对单书面确认 A/B/C；定版后的 `test` 一次性评估结果 + 消融 A/B 结果 + `benchmark_summary_cuda_*.csv` → 生成终版总表与一致性核对报告，替换第 5 节所有【待填】。
2. **本机交付包（不进 Git）**：`C:\Users\xiaoyujian\Desktop\肖玉键_Day5_错分核查与归档前置_20261221\`，含 `01_错分样本核查表/`（`val136_送审来源溯源表.csv` 与核对摘要、字段模板、待交接包说明）、`02_终版总表与核对/`（总表占位与待补说明）、`03_Day6归档前置清单/`（本节清单副本）、`tools/audit_day5.py`（已用模拟交接包自测通过）、`README_肖玉键Day5_交付说明.md`。
3. **不改动事项**：`data/full_v1` 未增删改图、未重分；`test` 未动；未跑训练；`main` 未推送，仅新增本文件到 `feature/data-day5`。