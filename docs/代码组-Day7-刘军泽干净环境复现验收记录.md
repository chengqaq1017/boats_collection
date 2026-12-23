# 代码组 Day 7｜刘军泽干净环境复现验收记录

**日期**：2026-12-23　｜　**承担人**：刘军泽　｜　**分支**：`feature/evaluation-day7`　｜　**复现基线**：`main@85a986b`

---

## 一、复现环境

- **机器**：Windows 11 家庭版 中文版（10.0.26200，Build 26200），无 NVIDIA GPU（`torch.cuda.is_available() == False`）
- **复现目录**：`D:\temp\repro_check\boats_collection`（仓库外临时目录，全新 `git clone`，不复用旧 `.venv`）
- **Python**：3.12.10（`py -3.12 -m venv .venv_clean`）
- **pip**：25.0.1
- **安装清单**：`requirements-cpu.txt`（无 GPU / CPU 路径）

## 二、执行步骤与结果

```powershell
git clone https://github.com/chengqaq1017/boats_collection.git
cd boats_collection
py -3.12 -m venv .venv_clean
.\.venv_clean\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv_clean\Scripts\python.exe -m pip check
.\.venv_clean\Scripts\python.exe -m unittest discover -s tests -v
```

| 检查项 | 实际结果 |
| :--- | :--- |
| `git clone` + `main` 基线 | 成功，`HEAD = 85a986b` |
| 干净虚拟环境 | `.venv_clean`，Python 3.12.10，pip 25.0.1 |
| 依赖安装 | 成功（`PIP_EXIT=0`） |
| 实际安装版本 | `torch 2.12.1+cpu`、`torchvision 0.27.1+cpu`、`numpy 2.5.5`、`pillow 13.0.0`、`ImageHash 5.0.3`、`scikit-learn 1.10.0`、`matplotlib 3.11.2`；`cuda=False` |
| `pip check` | `No broken requirements found.` |
| 全量单元测试 | **`Ran 43 tests in 28.964s — OK`**（总墙钟约 34.68 s） |
| 7 个脚本 `--help` | `src.prepare_data` / `src.train` / `src.evaluate` / `src.benchmark` / `src.visualize` / `src.gradcam` / `src.predict` 全部 `exit=0` |

## 三、干净环境发现并修复的问题

**问题**：首次按 `requirements-cpu.txt` 原内容安装失败：

```text
Collecting torch==2.12.1+cpu ...   # 成功匹配
ERROR: Could not find a version that satisfies the requirement torchvision==0.27.1+cpu
ERROR: No matching distribution found for torchvision==0.27.1+cpu
```

原因：当前 pip 25.0.1 + 本机镜像配置下，`torchvision==0.27.1+cpu` 的本地版本后缀无法被索引解析；将清单改为 `torchvision==0.27.1` 后，pip 从 PyTorch CPU 索引正确解析并安装 `torchvision-0.27.1+cpu` 轮子。

**修复**：
- `requirements-cpu.txt`：`torchvision==0.27.1+cpu` → `torchvision==0.27.1`，并补充注释说明；
- `README.md`：同步说明 CPU 依赖安装后的版本仍为 `torchvision 0.27.1+cpu`；
- 修复后在同一干净 `.venv_clean` 中重新执行 `pip install -r requirements-cpu.txt`、`pip check`、43 项测试全部通过（见上表）。

## 四、README 关键示例命令冒烟验证

> 本机没有 `data/full_v1` 与 `checkpoints/v1_exp*`（数据/权重大文件不进 Git，且不在本机），因此使用本机已有的 `data/sample`（100 张：70/15/15）、`data/raw_labeled_ships`（100 张）与 `checkpoints/sample-cnn` 在干净环境中冒烟验证命令本身可运行；`full_v1` 正式指标复现由郝嘉诚在 GPU 干净环境执行。

| 脚本 | 冒烟命令（要点） | 结果 |
| :--- | :--- | :---: |
| `src.prepare_data` | `--input data/raw_labeled_ships --output data/smoke_split --min-per-class 20` | `exit=0`，100 张 → 70/15/15 |
| `src.train` | CPU `custom_cnn --epochs 1 --batch-size 8 --data data/sample` | `exit=0`，保存 `best.pth`/`last.pth`/`history.csv` |
| `src.evaluate` | `--run checkpoints/sample-cnn --data data/sample --split val --model custom_cnn --data-name sample --device cpu` | `exit=0`，15 张，生成汇总/预测表/混淆矩阵 |
| `src.benchmark` | `--run checkpoints/sample-cnn --model custom_cnn --device cpu --warmup 1 --repeats 2` | `exit=0`，0.3902 M / 1.4996 MB / 9.3953 ms |
| `src.visualize` | `--run` 曲线、`--summary + --benchmark` 对比/权衡图、`--predictions + --data-root` 样例图 | 3 种模式全部 `exit=0` |
| `src.gradcam` | `--run checkpoints/sample-cnn --image ... --device cpu --grid` | `exit=0`，单图 + 汇总拼图 |
| `src.predict` | `checkpoints/sample-cnn/best.pth data/sample/val/bulk_carrier/bulk_carrier_0001.jpg` | `exit=0`，输出五类概率降序 |

冒烟运行后 `git status --short` 仅显示 `requirements-cpu.txt` 修改与 `.venv_clean/`（测试临时 venv，验收后已清理，均不入库）。

## 五、最终工程归档包结构核验

截至本记录生成时，本机（`D:\`、`Downloads`、`Desktop`、`Documents`、`outputs/`）未收到郝嘉诚打包的 `ship-classification-cnn-final-v1.0/` 或对应 zip，**该部分待归档包生成后复核**。已准备一键核验脚本：`outputs/day7_archive_check.ps1`（运行：`pwsh -File outputs\day7_archive_check.ps1 -Root <解压后的归档包目录>`）。

归档包复核清单：

- [ ] 必含：`README.md`、`requirements.txt`、`requirements-cpu.txt`、`docs/`（含 `docs/README.md`）、`src/`、`tests/`；
- [ ] 数据：`data/labels.csv` 908 行、`stats.csv` 5 行、`review.csv` 14 行；`train 636 / val 136 / test 136` 共 908 张，5 类各 `180/180/188/180/180`；
- [ ] 权重：6 个 `best.pth` + `history.csv`（custom_cnn 1.50 MB、resnet18 42.71 MB、mobilenet_v2 8.73 MB、efficientnet_b0 15.58 MB、ablation A/B 与 resnet18 同架构约 42.71 MB），**不含 `last.pth`**；
- [ ] 结果：`outputs/metrics_summary.csv`、`benchmark_summary_cuda_*.csv`、`m2_final_tables/`、`predictions/`、`figures/`（全套 300 DPI 终版图，含 5 类 Grad-CAM）；
- [ ] 卫生：无 `.git/`、`.venv*/`、`__pycache__/`、`*.pyc`、`.tmp`、临时日志或残缺文件；
- [ ] 压缩包：`ship-classification-cnn-final-v1.0_20261223.zip` 及同名 `.sha256` 校验值存在；解压到临时路径后可运行 `src.predict`（`best.pth` 离线加载）；
- [ ] 归档包内 `requirements-cpu.txt` 已包含本次 `torchvision==0.27.1` 修复（若打包早于本 PR，请同步替换该文件与 `README.md`）。