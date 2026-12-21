# 船舶图像分类｜代码组 Day 6 详细分工与验收标准

> **日期**：2026 年 12 月 22 日（Day 6）  
> **核心目标**：**代码清理、补齐注释与帮助文本、重写规范 `README.md`、完善 `requirements.txt` 与仓库卫生，为 Day 7 干净环境一键复现做好准备**  
> **当前基线**：最新 `main`（已合并 PR #7/#8/#9；43 项测试全过；M2 终版指标与全套 300 DPI 图表已交付）  
> **主要参考清单**：[代码组-Day5-M2终版总表与错分误差分析.md](代码组-Day5-M2终版总表与错分误差分析.md) 第六节（A1–A15、B1–B4、C1–C5、D1–D5）  
> **分支规则**：肖玉键、刘军泽**严禁往 `origin main` 推送**，只在**个人新分支**提交并 push，把分支名发给郝嘉诚，由郝嘉诚统一建 PR、审测试、合进 `main`。

---

## 零、开工前共同动作（肖玉键、刘军泽必做）

先同步最新 `main`（已含 PR #7/#8/#9 及 Day 5 总结），再建各自 Day 6 工作分支（**两人的文件修改完全错开、零冲突**）：

```powershell
git status
git switch main
git pull --ff-only origin main
```

- **刘军泽**：`git switch -c feature/evaluation-day6`
- **肖玉键**：`git switch -c feature/data-day6`

> **Day 6 铁律**：**不修改核心训练/评估/数据处理算法逻辑**（只做注释、帮助文案、文档、依赖清单与仓库卫生清理），确保所有 **43 项单元测试** 改动前后 100% 通过，已冻结数据集 `data/full_v1` 与 M2 最终权重保持原样不动。

---

## 一、刘军泽（`feature/evaluation-day6`：全面重写 `README.md` + 整理 `requirements.txt` + 统一评估/Grad-CAM 文案口径）

> 对应原任务说明「12 月 22–24 日协助更新 `README.md` 和 `requirements.txt`」，文件归属完全独立，不会和肖玉键冲突。

### 1. 重写仓库根目录 `README.md`（覆盖前置清单 A1–A15、D5）
- [ ] **项目简介、分工与最新文档导航（A1）**：删掉过时的“Day 2 协作请查看…”开头，清晰写明项目目标（5 类民用船舶 CNN 分类）、代码组三人分工、最终核心实验结果摘要表（引用 `full_v1` `test` 136 张结果：`MobileNetV2` 89.71% 最优）及 `docs/README.md` 链接。
- [ ] **环境配置双路径说明（A2、B1、B3、B4、D5）**：
  - 写明 Python 版本（3.12）及两种安装方式：**① NVIDIA GPU（CUDA 12.6，`requirements.txt`）**；**② 无 GPU / 仅 CPU 机器（`requirements-cpu.txt` 或 CPU 索引安装命令）**；
  - 注明 `pip check` 校验步骤、`--device cuda` 在无 GPU 时自动回退 CPU、首次预训练联网缓存与加载已有 `best.pth` 离线不联网；
  - 注明生成中文 300 DPI 图需本机具备中文字体（Windows 自带微软雅黑/黑体；Linux 装 Noto Sans CJK / 文泉驿）。
- [ ] **补齐全部 7 个核心脚本的一键运行命令与参数表（A3–A12）**：
  1. `python -m src.prepare_data`（完整正式集 `full_v1` 验收命令、参数说明、输出 `labels.csv`/`stats.csv`/`review.csv` 与拒绝覆盖机制、固定 `SEED=42`）
  2. `python -m src.train`（全部 4 个模型 `custom_cnn`/`resnet18`/`mobilenet_v2`/`efficientnet_b0`、默认参数、`--scratch`、`--no-aug`、`--resume`、独立 `--run` 目录防覆盖、消融 A/B 完整命令）
  3. `python -m src.evaluate`（默认 `--split val`、定版后负责人唯一一次 `--split test` 红线、输出文件与固定 0–4 混淆矩阵说明）
  4. `python -m src.benchmark`（参数与输出文件说明；**特别注明 M2 统一测速口径为 `--warmup 20 --repeats 100`**）
  5. `python -m src.visualize`（3 种完整模式：`--run` 训练曲线、`--summary` [+ `--benchmark` / `--ablation`] 对比与消融图、`--predictions` + `--data-root` 正确与错分样例拼图）
  6. `python -m src.gradcam`（单图与 `--grid` 汇总图命令；写清视野 `Resize(256)+CenterCrop(224)` 对齐与代表图口径）
  7. `python -m src.predict`（用实际目录格式示例 `data/full_v1/val/<类别>/<文件>.jpg`，去掉不存在的 `example.jpg`）
- [ ] **更新自检说明、目录与字段字典、数据来源许可提示（A4、A12、A13、A15）**：
  - 自检命令更新为 `python -m unittest discover -s tests -v`（8 个测试文件共 **43 项测试**，列出各模块用例数）；
  - 补全 `data/full_v1/`、`checkpoints/`、`outputs/` 标准目录结构与 CSV 字段字典；
  - 注明数据来源、内部教学科研使用边界与数据/权重不进 Git 约定。

### 2. 完善依赖清单（覆盖 B1–B2）
- [ ] **整理 `requirements.txt`**：清理 `src/` 与 `tests/` 中零引用的 `pandas==3.12` / `seaborn==0.13.2`（或在 README 明确标注为报告分析可选依赖），保持核心依赖版本精确且 `pip check` 无报错。
- [ ] **新增 `requirements-cpu.txt`**：去掉 `--extra-index-url` 与 `+cu126` 后缀（或指向 PyTorch CPU 轮子索引），让无 GPU 电脑在 Day 7 也能顺利一键复现自检与评估画图。

### 3. 统一两个评估/可视化脚本的文档与 `--help` 口径（覆盖 D1–D2）
- [ ] `src/evaluate.py`：将模块 docstring 与 `argparse` description 从“在验证集/val 上计算…”更新为“默认评估 `val`；`test` 仅在模型定版后由负责人执行唯一一次最终评估”。
- [ ] `src/gradcam.py`：将 `--image` help 文案从“只用 train/val，严禁用 test”统一为“开发调试仅用 `train`/`val`；终版定型后可对 `test` 代表图生成可解释性热力图（不参与调参或选模）”。

### 4. 自检与提交
- [ ] 运行 `.\.venv\Scripts\python.exe -m pip check` 与 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`（全部 43 项 `OK`）。
- [ ] 只提交改动的文档、依赖清单与 `src/{evaluate,gradcam}.py` 注释/help，push 到 **`feature/evaluation-day6`**（不推 `main`），把分支名与测试结果发给郝嘉诚建 PR。

---

## 二、肖玉键（`feature/data-day6`：文档导航索引 + 数据/模型代码注释 + `.gitignore` 加固 + 第一组复核跟进）

> 修改文件与刘军泽零重叠，并行推进无冲突。

### 1. 建立 `docs/README.md` 文档总导航（覆盖 A14、E4）
- [ ] 新建 `docs/README.md`，按 **Day 1 → Day 5** 梳理 `docs/` 下全部文档，清晰标注每篇的性质：
  - **正式最终稿 / 里程碑结论**：如 Day 1/2/3/4/5 工作总结、Day 5 错分核查与终版核对、任务说明；
  - **历史过程稿 / 合并前快照**：如 `Day2-郝嘉诚任务与交接.md`、`Day2-组员分支验收与修改说明.md`、`代码组-Day2汇报总结.md`、`代码组-Day3工作流程.md` 等（写明“历史过程记录，最新结论以对应 Day 最终总结为准”）。

### 2. 补齐数据与模型模块注释及 `--help`（覆盖 D3）
- [ ] 为以下文件补充简洁清晰的模块 docstring、关键函数注释与中文 `--help`（**仅补注释/help，绝不改动任何逻辑或默认参数值**）：
  - `src/config.py`
  - `src/dataset.py`
  - `src/prepare_data.py`（补全 `argparse` 中文 help，并在 `--min-per-class` help 中注明“默认 20 仅用于小样本测试，正式集请显式指定 180”）
  - `src/models/__init__.py`、`src/models/custom_cnn.py`（`mobilenet.py` 与 `efficientnet.py` 已有良好 docstring，复核一致即可）

### 3. 加固仓库卫生 `.gitignore`（覆盖 C1）
- [ ] 在 `.gitignore` 补充忽略 `*.zip`、`*.log`、`*.tmp`，避免交付压缩包、训练日志或临时文件被误提交到仓库。

### 4. 跨组跟进（与第一组 / 报告组衔接）
- [ ] 跟进第一组（骆耀鸿）对 Day 5 错分核对单与 6 张噪声/异常样本的书面回复，将最终确认结论同步给报告组（赵俊友）用于完善第 6 章误差分析（仍不改动已冻结的 `data/full_v1`）。

### 5. 自检与提交
- [ ] 运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`（全部 43 项 `OK`）并确认 `git status` 干净无脏文件。
- [ ] push 到 **`feature/data-day6`**（不推 `main`），把分支名与测试结果发给郝嘉诚建 PR。

---

## 三、郝嘉诚（组长：训练/预测模块注释 + PR 合并与仓库体检 + 分支清理 + Day 7 复现准备 + 跨组答辩对齐）

### 1. 补齐自己负责模块的注释（D3 收尾）
- [ ] 检查并补齐 `src/train.py`、`src/predict.py` 的简短模块 docstring 与 `--help` 说明（不改核心逻辑，保持全部测试通过）。

### 2. 审核合并 Day 6 两个 PR 并执行仓库四连体检（C2、E2）
- [ ] 分别审核刘军泽（`feature/evaluation-day6`）与肖玉键（`feature/data-day6`）的改动，确认零逻辑破坏、无数据/权重/CSV 混入，建 PR 合并进 `main` 并 `git pull`。
- [ ] 合并后在 `main` 执行 **归档前四连体检**：
  1. `git status --short` → 为空（工作区干净）；
  2. `git ls-files | Select-String "\.(jpg|jpeg|png|csv|pth|pt|zip|log)$|^outputs/|^checkpoints/|^data/"` → 为空（仓库 0 二进制/结果污染）；
  3. `.\.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`；
  4. `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` → **43 项测试全部 OK**。

### 3. 清理历史废弃远程分支（C5）
- [ ] 确认 `origin/feature/data`（Day 2 含旧 `labels.csv` 的废弃分支）及其他已合并的 Day 2–Day 5 历史特性分支已不再需要后，按需清理远程废弃分支（不 force push `main`，保持 GitHub 仓库整洁），并为 `main` 准备 Day 7 复现通过后的归档 Tag（如 `v1.0-final`）。

### 4. 对接报告组、PPT 组与主讲人黄建豪
- [ ] 核对报告组（赵俊友）与 PPT 组（刘思晴）对 M2 终版数据与图表的引用是否 100% 准确（重点确认：测试集最优模型为 **`MobileNetV2` 89.71%** 而非验证集的 94.85%，不要把 `val` 和 `test` 数字混写）。
- [ ] 提前与总组长**黄建豪**对齐核心技术结论，准备 Day 8 要用的技术答辩高频 Q&A 要点。
- [ ] 规划好明天 **Day 7 干净新虚拟环境一键复现验收** 与最终「代码 + 数据集 + 最优权重 + 全套高清图」工程归档包目录结构（参照 E1）。

---

## 四、Day 6 验收标准（全组过关清单）

- [ ] `README.md` 完整覆盖环境安装（GPU + CPU 双路径）、7 个脚本的一键命令、目录与 CSV 字段字典、43 项自检说明及 M2 最终结果摘要；
- [ ] `requirements.txt` 与 `requirements-cpu.txt` 干净准确，`pip check` 无冲突；
- [ ] `src/` 下全部模块具备清晰 docstring 与一致的 `--help` 文案（无逻辑改动、无口径冲突）；
- [ ] `docs/README.md` 完成全部文档归类导航，`.gitignore` 已补齐 `*.zip`/`*.log`/`*.tmp`；
- [ ] `main` 通过四连体检（`git status` 干净、`git ls-files` 无二进制/结果文件、`pip check` 通过、**43 项测试全过**），历史废弃分支清理完毕；
- [ ] 已冻结数据集 `data/full_v1`、M2 最终权重与全部终版图表原封未动。
