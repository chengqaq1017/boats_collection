# 船舶图像分类｜代码组 Day 5 详细分工与验收标准

> **日期**：2026 年 12 月 21 日（Day 5 / **M2 关键里程碑**）  
> **核心目标**：**完成消融实验 → 模型最终定版 → 测试集 `test` 一次性最终评估 → 交付全套 300 DPI 终版高清实验图表与指标总表**  
> **当前基线**：最新 `main`（已合并 PR #5、PR #6；40 项测试全过；`data/full_v1` 已冻结；首轮 4 模型训练、`val` 评估与 RTX 4060 GPU 测速均已完成）  
> **分支规则**：肖玉键、刘军泽**严禁往 `origin main` 推送**，只在**个人新分支**提交并 push，把分支名发给郝嘉诚，由郝嘉诚统一建 PR、审测试、合进 `main`。

---

## 零、开工前共同动作（肖玉键、刘军泽必做）

先同步最新 `main`（已含 PR #5、PR #6），再建各自 Day 5 工作分支：

```powershell
git status
git switch main
git pull --ff-only origin main
```

- **刘军泽**：`git switch -c feature/evaluation-day5`
- **肖玉键**：如需提交文档/脚本再建 `git switch -c feature/data-day5`

> 铁律：**`data/full_v1` 已冻结，严禁增删改图或重分数据**；**测试集 `test`（136 张）只能由郝嘉诚在模型与超参彻底定版后跑唯一一次最终评估**，任何调参、消融对比、脚本调试一律只用 `val`。

---

## 一、刘军泽（上午最优先：修完 3 处出图/Grad-CAM 细节 + 补测试 + 配合出终版图）

> 你上午的 PR 合并后，郝嘉诚就能直接用最新脚本一次性生成 M2 交付的全部终版高清图，所以**上午优先把这 3 处精修推上来**。

### 1. 精修 `src/visualize.py`（解决 Day 4 实测发现的 2 处排版问题）
- [ ] **修复柱状图图例遮挡数值**（`plot_model_comparison` → `*_accuracy_f1.png`）：
  - 将图例移至坐标轴外上方（如 `bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2`）或调高 `ylim`（如 `0` 到 `1.18`），确保 4 个模型柱顶的 3 位小数**全部清晰无遮挡**。
- [ ] **修复权衡散点图标签重叠与贴边**（`plot_model_comparison` → `*_tradeoff.png`）：
  - 扩大 X/Y 轴留白（如右侧多留 15%–20% 空间），并针对靠近右边界或相邻较近的点（如 `mobilenet_v2` vs `efficientnet_b0`、`resnet18`）采用左右/上下交错偏移或自动避让，确保 4 个模型标签**0 重叠、0 越边框**。
- [ ] **支持消融实验对比图**（可选加分，推荐顺手支持）：
  - 利用现有 `--summary` 传入消融实验的 `metrics_summary`（如 `ResNet-18 预训练+增强` vs `从头训练` vs `无增强`），输出清晰直观的 300 DPI 消融对比柱状图。

### 2. 精修 `src/gradcam.py`（视野严格对齐 + 批量选图支持）
- [ ] **对齐叠加底图与模型实际视野**：
  - 将 `gradcam_overlay` 中用于展示的左图与热力叠加底图也统一先做 `Resize(256) + CenterCrop(224)`（与 `src.dataset.transform(training=False)` 裁剪区域 1:1 严格一致），彻底消除长宽比悬殊的船舶图热力落点偏移。
- [ ] **便于 M2 批量出图**：
  - 确认命令行可对 5 类船型每类 1–2 张（共 5–10 张）顺畅批量生成 300 DPI 对比图，或补充生成一张 5 类汇总拼图（可选，放入报告/PPT 极出彩）。

### 3. 测试、推送与终版核验
- [ ] 同步更新 `tests/test_visualize.py`、`tests/test_gradcam.py`（验证精修后的图正常生成、300 DPI、Grad-CAM 对齐后尺寸为 `224×224`），运行全量测试 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 全部 `OK`。
- [ ] push 到个人分支 `feature/evaluation-day5`（**不推 `main`**），将分支名、命令、测试结果发给郝嘉诚建 PR 合并。
- [ ] 收到郝嘉诚最终 `test` 评估结果与消融结果后，逐张核对全套 300 DPI 终版图表（文字无乱码、无遮挡、无越界、数值与 CSV 100% 一致）。

---

## 二、肖玉键（错分核查与误差分析素材 + 消融/终版数据核对 + Day 6 文档前置梳理）

### 1. 协同第一组核查错分样本（执行计划 Day 5 明确要求）
- [ ] 读取 Day 4 交接包 `outputs/day4_training_handoff/` 下的 `val` 逐图预测表（重点看 `resnet18` 与 `mobilenet_v2` 错分样本，以及 `resnet18_full_v1_val_wrong_samples.png`）。
- [ ] 整理一份**错分样本核查表**（含：`filepath`、原标签、各模型预测与置信度、对应送审总清单中的原图来源/批次），特别标出：
  - **已发现的典型标注噪声**：满载集装箱却被标为 `tanker`、模型以 90.8% 置信度预测为 `container_ship` 的样本；
  - **散货船 ↔ 油轮互误样本**（甲板结构/远景侧视特征相近）。
- [ ] 与第一组（骆耀鸿）核对确认哪些属于“原始标注误差”、哪些属于“船型边界模糊”，**严禁修改已冻结的 `data/full_v1`**，将核查结论整理成可直接写进测试报告第 6 章的**专业误差分析素材**。

### 2. 终版定量汇总表与结论校对
- [ ] 待郝嘉诚跑完 2 组消融实验和最终 `test` 一次性测试后，协助把 **4 主模型 + 2 组消融** 的全部指标整理成统一规范的 Markdown/CSV 总表，逐项核对 `metrics_summary.csv`、`benchmark_summary_*.csv` 与每张图上的数字 **100% 一致**（无小数位矛盾、无模型名错位）。
- [ ] 整理简明技术结论要点（供报告组第 5–6 章、PPT 组 P10–P16 直接引用）：
  - 自建 CNN vs 迁移学习的精度差距成因；
  - `ResNet-18`（1.95 ms 最快）vs `MobileNetV2`（8.73 MB 最小、同精度）的工程选型建议；
  - 消融 A（预训练价值）与消融 B（数据增强价值）的定量结论。

### 3. 为 Day 6 工程归档做前置检查（有余力即做）
- [ ] 对照当前 `main` 上全部脚本（`prepare_data.py`、`train.py`、`evaluate.py`、`benchmark.py`、`visualize.py`、`gradcam.py`、`predict.py`）与 `README.md`、`requirements.txt`，列出 Day 6 需要补齐的命令说明与清理项清单。

---

## 三、郝嘉诚（组长：消融实验 + PR 合并 + 定版后唯一一次 `test` 最终评估 + M2 全套交付）

### 1. 上午：跑完 2 组高说服力消融实验（统一在 `data/full_v1`、`seed=42`、只用 `val` 对比）
复用 Day 4 首轮的 `v1_exp2_resnet18`（预训练 + 有数据增强，`lr=1e-4`，40 轮，Val Acc **94.85%**）作为对照基准，补跑以下 2 组单变量消融：

```powershell
$python = ".\.venv\Scripts\python.exe"
$data = "data/full_v1"

# 消融 A：ResNet-18 从头训练（无 ImageNet 预训练，同 lr=0.0001 控制单变量）
& $python -m src.train --device cuda --data $data --model resnet18 --scratch --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_ablationA_resnet18_scratch

# 消融 B：ResNet-18 关闭数据增强（保留预训练，同 lr=0.0001 控制单变量）
& $python -m src.train --device cuda --data $data --model resnet18 --no-aug  --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_ablationB_resnet18_noaug
```

- [ ] 跑完后先在 **`val`** 上评估这两组消融（确认指标与趋势合理、无异常中断）：
  ```powershell
  & $python -m src.evaluate --run checkpoints/v1_ablationA_resnet18_scratch --data $data --split val --model resnet18_scratch --data-name full_v1
  & $python -m src.evaluate --run checkpoints/v1_ablationB_resnet18_noaug   --data $data --split val --model resnet18_noaug   --data-name full_v1
  ```
- [ ] *（可选微调判断）*：目前首轮 `ResNet-18`（94.85%）、`MobileNetV2`（94.85%）、`EfficientNet-B0`（94.12%）指标已经非常优异，若无明显提升必要，**可直接定版这 4 组主模型 + 2 组消融权重**，无需过度调参。

### 2. 中午/下午：审核合并刘军泽 Day 5 PR
- [ ] 审核刘军泽的 `feature/evaluation-day5`（检查 3 处图表/Grad-CAM 精修 + 全量测试通过 + 分支干净），建 PR 合并进 `main` 并 `git pull`。

### 3. 下午：模型最终定版 → **在 `test` 测试集执行唯一一次最终评估**
> **关键红线**：一旦开始执行以下 `test` 评估命令，**不得再回头改超参、改模型或重训**，保证测试集指标绝对公正可信。

- [ ] 对 4 个主模型 + 2 组消融模型的最终 `best.pth` 在 **`test`（136 张）** 上执行一次性评估：
  ```powershell
  foreach ($item in @(
      @{m="custom_cnn";       r="checkpoints/v1_exp1_custom_cnn"},
      @{m="resnet18";         r="checkpoints/v1_exp2_resnet18"},
      @{m="mobilenet_v2";     r="checkpoints/v1_exp3_mobilenet_v2"},
      @{m="efficientnet_b0";  r="checkpoints/v1_exp4_efficientnet_b0"},
      @{m="resnet18_scratch"; r="checkpoints/v1_ablationA_resnet18_scratch"},
      @{m="resnet18_noaug";   r="checkpoints/v1_ablationB_resnet18_noaug"}
  )) {
      & $python -m src.evaluate --run $item.r --data $data --split test --model $item.m --data-name full_v1
  }
  ```
- [ ] 确认 4 主模型的 GPU 测速表 `outputs/benchmark_summary_cuda_*.csv` 与最终定版权重一致（若定版权重未变则直接复用 Day 4 测速结果）。

### 4. 下午/晚上：一键生成全套 M2 终版 300 DPI 高清图表并正式交付
- [ ] **训练过程曲线**：4 主模型 + 2 组消融的 Loss & Accuracy 曲线（300 DPI）。
- [ ] **多模型对比柱状图 & 精度-效率权衡图**：基于最终 `test` 的 4 主模型指标 + GPU 测速表生成（验证图例不压字、标签不重叠）。
- [ ] **消融实验对比图**：`resnet18`（基线）vs `resnet18_scratch`（无预训练）vs `resnet18_noaug`（无增强）在 `test` 上的对比图。
- [ ] **5×5 混淆矩阵**：重点交付最优主力模型（`ResNet-18` 与 `MobileNetV2`）在 `test` 上的 300 DPI 混淆矩阵。
- [ ] **分类预测样例展示图**：基于最优模型 `test` 逐图预测表，生成「典型预测正确样例」+「2–4 张典型错分样例」高清拼图。
- [ ] **Grad-CAM 可解释性热力图（高分亮点）**：用最优模型（推荐 `ResNet-18`）对 **5 类船型各选 1–2 张代表图**生成对齐版 300 DPI Grad-CAM 原图+热力叠加图，验证模型聚焦于集装箱、货舱盖/吊机、邮轮多层舱室、拖轮驾驶室、油轮管线甲板而非海面背景。
- [ ] **M2 正式交付与中期对账**：
  - 打包整理最终交付包（`metrics_summary.csv`、GPU 测速表、消融汇总表、全套 300 DPI 终版图表目录、肖玉键整理好的误差分析与结论说明）；
  - 与总组长**黄建豪**完成 M2 中期对账审核结论逻辑；
  - 正式交付给**报告组（赵俊友）**和**PPT 组（刘思晴）**，确保他们今晚/明天 Day 6 直接进核心章节与结果页制作。

---

## 四、Day 5 推荐推进时间线

| 时段 | 郝嘉诚 | 刘军泽 | 肖玉键 |
| :--- | :--- | :--- | :--- |
| **上午** | 跑完消融 A（`--scratch`）+ 消融 B（`--no-aug`）并在 `val` 评估 | 拉最新 `main` 建分支 → 修完 `visualize.py` 2 处排版 + `gradcam.py` 视野对齐 + 跑测试 push | 整理 Day 4 `val` 错分样本核查表，对接第一组确认标注噪声与边界模糊案例 |
| **下午** | 审合并刘军泽 PR → 正式定版 → **在 `test` 上执行一次性最终评估** → 导出全套 300 DPI 终版图与 Grad-CAM | 配合核对终版全套图表质量（300 DPI、中文、排版、数值一致性） | 核对 4 主模型 + 2 消融终版总表与文字结论，汇总误差分析素材 |
| **晚上** | 联合黄建豪完成 M2 中期对账 → 正式向报告组与 PPT 组交付全套终版指标表与高清图表 | 收尾文档与分支状态确认 | 梳理 Day 6 `README.md` 与 `requirements.txt` 更新清单 |

---

## 五、Day 5（M2）验收标准与红线

### M2 过关清单（缺一不可）
- [ ] 4 个主模型 + 2 组消融实验全部跑完并留存完整 `best.pth` 与 `history.csv`；
- [ ] 最终模型仅在 **`test` 上做过唯一一次评估**，未用 `test` 反向调参；
- [ ] 交付给报告组/PPT 组的 **5 大必备产出物全部齐全且 300 DPI 中文无乱码无遮挡**：
  1. 模型横向对比总表（`Accuracy`、`Macro-P/R/F1`、参数量 M、权重 MB、单图耗时 ms）+ 消融对比表；
  2. 训练/验证 Loss & Accuracy 曲线；
  3. 最优模型 5×5 混淆矩阵热力图；
  4. 典型预测正确样例 + 2–4 张典型错分样例展示图；
  5. 5 类船型各 1–2 张 Grad-CAM 可解释性热力图。
- [ ] 所有表格数字、图片数值与 `outputs/` 原始 CSV **100% 一致**；
- [ ] 仓库 `main` 保持纯净（不提交图片、数据集、CSV、权重、日志、`outputs/`），全量测试全部通过。
