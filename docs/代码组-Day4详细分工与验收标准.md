# 船舶图像分类｜代码组 Day 4 详细分工与验收标准

> **日期**：2026 年 12 月 20 日（Day 4）  
> **核心里程碑**：**正式数据集冻结 `v1.0` + 四模型首轮对比实验完成**  
> **当前基线**：最新 `main`（已合并 PR #3、PR #4；27 项单元测试全过；4 个模型已全部注册；`resnet18`、`mobilenet_v2`、`efficientnet_b0` 预训练权重均已在本机缓存到位）  
> **分支规则**：肖玉键、刘军泽**严禁往 `origin main` 推送**，只在**个人新分支**提交并 push，把分支名发给郝嘉诚，由郝嘉诚统一建 PR、审测试、合进 `main`。

---

## 零、开工前共同动作（肖玉键、刘军泽必做）

Day 3 的两个 PR 已全部合进 `main`，两人开工前**必须先拉最新 `main`**，再建各自 Day 4 工作分支：

```powershell
git status
git switch main
git pull --ff-only origin main
```

确认已拉到最新 `main`（含 PR #3、PR #4）后再建分支：
- **肖玉键**：`git switch -c feature/data-day4`（如需改代码时再建；纯数据重跑不改代码则无需建分支）
- **刘军泽**：`git switch -c feature/evaluation-day4`

> 再次确认：**不要用旧 `feature/data`**；**不要 push `origin main`**；图片、数据集、CSV、权重（`.pth`）、日志、`outputs/`、压缩包**一律不进 Git**。

---

## 一、郝嘉诚（组长：数据冻结 `v1.0`、四模型首轮训练、`val` 评估、PR 管理）

### 1. 正式数据集终审与冻结 `v1.0`（上午优先）
- [ ] **确认第一组终版输入**：确认第一组对 307 张待复核图和 14 行冲突（尤其是跨类 6 对）的处理结论（删改/补图后是否仍保住每类 180–200 张、总量 900–1000 张）。
- [ ] **审核肖玉键重跑出的 `data/full_v1`**：
  - 核对 `stats.csv`：五类每类 **180–200 张**，总量 **900–1000 张**，`train ≥ 630`、`val ≥ 135`、`test ≥ 135`；
  - 核对 `review.csv`：跨类重复/错标冲突均已清零或已由第一组书面确认非同一艘船；
  - 核对 `labels.csv` 与磁盘数量一致、未覆盖 `data/day2_xiao`、`train/val/test` 之间 0 泄漏；
  - 正式宣布 **数据集 `v1.0` 冻结**：冻结后不再随意增删改图，**`test` 目录全程锁存，Day 4 不得用于任何训练、调参或评估**。

### 2. 跑完四模型首轮对比实验（同一 `data/full_v1`、同一 `seed=42`）
现有 `src/dataset.py`（增强）和 `src/train.py`（`CrossEntropyLoss(label_smoothing=0.05)` + `AdamW(wd=1e-4)` + `CosineAnnealingLR` + CUDA AMP + 自动保存 `best.pth`/`last.pth`/`history.csv`）已完全对齐执行计划，直接运行：

```powershell
$python = ".\.venv\Scripts\python.exe"
$data = "data/full_v1"

# Exp 1: 自建 4 层 CNN（从头训练，初始 lr=1e-3）
& $python -m src.train --device cuda --data $data --model custom_cnn      --epochs 40 --batch-size 32 --lr 0.001  --run checkpoints/v1_exp1_custom_cnn

# Exp 2: ResNet-18（ImageNet 预训练微调，初始 lr=1e-4）
& $python -m src.train --device cuda --data $data --model resnet18        --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_exp2_resnet18

# Exp 3: MobileNetV2（ImageNet 预训练微调，初始 lr=1e-4）
& $python -m src.train --device cuda --data $data --model mobilenet_v2    --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_exp3_mobilenet_v2

# Exp 4: EfficientNet-B0（ImageNet 预训练微调，初始 lr=1e-4）
& $python -m src.train --device cuda --data $data --model efficientnet_b0 --epochs 40 --batch-size 32 --lr 0.0001 --run checkpoints/v1_exp4_efficientnet_b0
```

- [ ] **显存/中断预案**：若显存吃紧，把 `--batch-size 32` 改成 `16`（四个模型保持同一 batch size 更公平）；意外中断用原目录加 `--resume` 续训；**新实验务必换新 `--run` 目录，防止覆盖**。
- [ ] **检查产物齐全**：每个实验目录下均有 `best.pth`、`last.pth`、`history.csv`（40 行，无 `NaN`/异常中断）。

### 3. 首轮验证集 `val` 统一评估与阶段对账
- [ ] 用 `src.evaluate` 对 4 个模型的 `best.pth` 在 **`val`** 上统一评估（**严禁把 `--split` 改成 `test`**）：
  ```powershell
  foreach ($item in @(
      @{m="custom_cnn";      r="checkpoints/v1_exp1_custom_cnn"},
      @{m="resnet18";        r="checkpoints/v1_exp2_resnet18"},
      @{m="mobilenet_v2";    r="checkpoints/v1_exp3_mobilenet_v2"},
      @{m="efficientnet_b0"; r="checkpoints/v1_exp4_efficientnet_b0"}
  )) {
      & $python -m src.evaluate --run $item.r --data $data --split val --model $item.m --data-name full_v1
  }
  ```
- [ ] **联合黄建豪核查首轮指标**：确认迁移学习模型（ResNet-18 / MobileNetV2 / EfficientNet-B0）验证集表现显著优于 CustomCNN（目标 85%–90%+），并共同确定 **Day 5 调参与消融实验清单**（例如：学习率 `1e-4` vs `3e-4`、ResNet-18 `--scratch` 从头训练 vs 预训练微调、或有/无数据增强对比）。
- [ ] **跨组同步与组内交接**：
  - 把 4 份 `history.csv`、4 份 `val` 评估预测表与 `metrics_summary.csv` 打包发给**刘军泽**出首轮图表；
  - 把 `v1.0` 数据集划分统计（`stats.csv`）与 4 个模型的结构/超参数信息发给**报告组（赵俊友）**和**PPT 组（刘思晴）**（对应执行计划 Day 4 上下游接口）。

### 4. PR 审核合并与统一测速
- [ ] 收到刘军泽（`feature/evaluation-day4`）及肖玉键（如有代码改动）push 后的分支名，统一由你**建 PR、核查文件纯净性、跑全量 `unittest` 全过后合并进 `main`**。
- [ ] 若刘军泽当天合入了 `src/benchmark.py`，按他提供的命令在**你这台统一训练机**上试跑一次测速验证。

---

## 二、肖玉键（冻结版数据集 `v1.0` 生成、数据统计交接、Day 5 消融准备）

> 说明：原计划 Day 4 首轮训练前必交的 `mobilenet_v2` 和 `efficientnet_b0` 你已在 Day 3 提前完成并合入 `main` ✅。明天重点转为**数据正式定版**与**消融实验支持**。

### 1. 生成正式冻结版数据集 `data/full_v1`（高优先级）
- [ ] 接收第一组确认 14 行冲突与 307 张待复核图（删图/改标签/补图）后的**终稿原始图目录**（不修改原图）。
- [ ] 在最新 `main` 上用完整正式验收门槛重跑，输出到**全新目录 `data/full_v1`**（**绝不覆盖** `data/day2_xiao` 或 `data/full_v1_candidate`）：
  ```powershell
  .\.venv\Scripts\python.exe -m src.prepare_data `
    --input data/raw_labeled_ships_v1 `
    --output data/full_v1 `
    --min-per-class 180 --max-per-class 200 `
    --min-total 900 --max-total 1000 `
    --min-train 630 --min-val 135 --min-test 135
  ```
- [ ] **重跑自检 5 项硬指标**后把 `data/full_v1`、`labels.csv`、`stats.csv`、`review.csv` 交给郝嘉诚验收冻结：
  1. 总量 900–1000、每类 180–200、`train ≥ 630`、`val ≥ 135`、`test ≥ 135`；
  2. 同一命令重跑一遍到临时目录，输出逐字节一致（`seed=42` 可复现）；
  3. `train`/`val`/`test` 间 0 完全重复、0 近似组跨集合泄漏；
  4. `review.csv` 中跨类冲突已清零或逐条记录第一组人工确认结论；
  5. 若删图导致某类不足 180，立即列明缺口清单反馈郝嘉诚和第一组补图。

### 2. 数据统计与跨组素材支持
- [ ] 整理一份清晰的 **`v1.0` 数据集统计汇总表**（5 类中文/英文名、原始数、清洗/去重数、最终 train/val/test 数量与比例），发给郝嘉诚转交报告组和 PPT 组。
- [ ] 如需要，协助第一组从 `v1.0` 正式集中挑选 5 类各 1–2 张清晰典型样本，供报告组/PPT 组制作“5 类船型样例拼图”。

### 3. 为 Day 5 消融实验做技术准备（可与首轮训练并行）
- [ ] 检查并准备 Day 5 消融实验方案（至少备选 2 组高说服力消融，供首轮结果出来后与郝嘉诚敲定）：
  - **消融 A（零改代码，直接可用）**：`ResNet-18` 预训练微调 vs `--scratch` 从头训练（显式统一 `--lr` 控制单变量，验证迁移学习收益）。
  - **消融 B（有/无数据增强对比，推荐提前把开关写好）**：在 `feature/data-day4` 分支给 `src/dataset.py` 和 `src/train.py` 增加可选参数 `--no-aug`（关闭随机裁剪/翻转/旋转/抖动，训练集改用与验证集一致的 `Resize(256)+CenterCrop(224)`），补对应单元测试确保默认行为 100% 不变且不影响已有测试。
- [ ] 若改动了代码：运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 全过 → push 到个人分支 `feature/data-day4`（**不推 `main`**）→ 把分支名、命令、测试结果发给郝嘉诚建 PR。

---

## 三、刘军泽（测速统计 `benchmark.py`、对比与错分可视化、`gradcam.py`、首轮图表）

> 说明：原计划 Day 3–4 的 `src/evaluate.py` 你已在 Day 3 提前高质量完成并合入 `main` ✅。明天按任务计划全面推进 **Day 4–5 的评估增强与可视化工具**。

### 1. 新建 `src/benchmark.py` + `tests/test_benchmark.py`（核心必交）
- [ ] 加载任意已注册模型的 `best.pth`（复用 `src.predict.load_model`，不重复造轮子），输出 3 项工程硬指标：
  - **参数量（M）**：总参数量（百万）
  - **权重文件大小（MB）**：`best.pth` 磁盘体积（MB）
  - **单张平均推理耗时（ms）**：固定 `batch_size=1`、输入 `[1, 3, 224, 224]`；**先预热（warmup）再正式计时**；在 CUDA 上计时前后必须执行 **`torch.cuda.synchronize()`**，保证 GPU 计时准确。
- [ ] 支持将结果保存/合并到 `outputs/`（例如 `outputs/benchmark_summary.csv` 或与 `metrics_summary.csv` 对齐的横向对比表，文件名带设备信息以防混用）。
- [ ] 写好 `tests/test_benchmark.py`（用合成权重在 CPU 上验证参数量 > 0、体积 > 0、耗时 > 0、输出字段完整，不联网、不碰 `test`）。
- [ ] **把统一测速命令发给郝嘉诚**：正式对比报告里的推理耗时必须由郝嘉诚在**同一台训练电脑**上跑完 4 个模型统一记录。

### 2. 完善 `src/visualize.py` + `tests/test_visualize.py`（核心必交）
- [ ] **多模型横向对比图 / 汇总表**：读取多个模型的 `metrics_summary.csv`（及可选 `benchmark` 结果），输出高清 **300 DPI** 对比柱状图/散点图（如 4 模型 Accuracy & Macro-F1 对比图、精度 vs 体积/耗时权衡图）。
- [ ] **分类预测样例展示图（正确案例 + 典型错分图）**：
  - 读取 `src.evaluate` 生成的逐图预测表 `*_predictions.csv`（**Day 4 仅用 `val` 预测表**）；
  - 拼出「典型预测正确样例（按高置信度或每类选代表）」+「典型错分样例（2–4 张或全部错分 top-k）」，每张子图清晰标注**真实类别、预测类别、置信度**，300 DPI、中文正常。
- [ ] **顺手优化单模型曲线标注（解决 Day 2 遗留小瑕疵）**：微调 `src/visualize.py` 最优验证点文字偏移与坐标留白，避免 `epoch 1` 文字压到曲线、`末轮` 文字超出右边框。
- [ ] 补充对应单元测试（用临时合成预测表和假图，自动清理，不碰真实 `test` 集）。

### 3. 启动 `src/gradcam.py`（Day 4 跑通原型，Day 5 随定版模型出终图）
- [ ] **依赖原则**：优先采用**纯 PyTorch 前向/反向 Hook 自写 Grad-CAM**（几十行代码、零新增依赖，最稳）；如确实想引入 `pytorch-grad-cam`，**必须先发包名与版本号给郝嘉诚确认**后再更新 `requirements.txt`。
- [ ] 支持 4 个模型自动定位最后一层卷积特征层（`custom_cnn`、`resnet18`、`mobilenet_v2`、`efficientnet_b0`），输入模型权重 + 图片，输出原图与 Grad-CAM 叠加对比图（300 DPI）。
- [ ] 先用 Day 2 权重或 Day 4 `val` 图像验证能正常出图、热力区域无明显异常（正式每类 1–2 张高清图在 Day 5 模型定版后生成）。

### 4. 首轮实验出图与分支提交
- [ ] 收到郝嘉诚发来的 Day 4 首轮 4 个模型 `history.csv` 后，批量生成首轮 4 组 Loss & Accuracy 曲线发回核对（仅作首轮分析参考）。
- [ ] 运行全量测试 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 全部 `OK` → push 到个人分支 `feature/evaluation-day4`（**不推 `main`**）→ 把**分支名、运行命令、测速命令、测试结果、样例输出图**发给郝嘉诚建 PR 合并。

---

## 四、明天推荐推进节奏（并行防空等）

| 时段 | 郝嘉诚 | 肖玉键 | 刘军泽 |
| :--- | :--- | :--- | :--- |
| **上午** | 确认第一组复核收尾 → 审核并正式冻结 `data/full_v1` | 重跑 `data/full_v1` + 5 项自检 → 整理 `v1.0` 统计表 | 拉最新 `main` 建分支 → 写 `src/benchmark.py` 与测试 |
| **下午** | 启动 4 模型首轮对比训练（40 epoch，CUDA AMP） | 准备 Day 5 消融方案 &（可选）实现 `--no-aug` 开关与测试 | 完善 `src/visualize.py`（对比图/错分图/标注重叠修复）+ 启动 `src/gradcam.py` |
| **晚上** | 跑 4 模型 `val` 评估 → 联手黄建豪定 Day 5 调参/消融 → 审核合并组员 PR、统一跑测速 | 提交 `feature/data-day4`（如有代码）并协助分析首轮结果 | 接收首轮 4 份日志出首轮曲线 → push `feature/evaluation-day4` 交郝嘉诚审合并 |

---

## 五、Day 4 一票否决红线（三人都要守）

1. **测试集 `test` 全程锁定**：Day 4 任何训练、调参、评估、错分图、Grad-CAM **只允许用 `train` / `val`**，**严禁碰 `test`**（`test` 留到 Day 5 模型完全定版后由郝嘉诚一次性最终测试）。
2. **冻结后不乱动数据**：`data/full_v1` 一经冻结，4 个模型对比实验与后续消融必须使用**完全相同的 `data/full_v1` 和 `seed=42`**，保证公平可比。
3. **分支与仓库红线**：肖玉键、刘军泽**不推 `origin main`**；PR 统一由郝嘉诚创建与合并；图片、数据集、CSV、权重、日志、`outputs/` 一律不进 Git。
4. **实验目录不覆盖**：每次新训练/调参必须换新 `--run` 目录，禁止覆盖已有 `best.pth` 与 `history.csv`。
