# 船舶图像分类｜代码组 Day 7 详细分工与验收标准

> **日期**：2026 年 12 月 23 日（Day 7）  
> **核心目标**：**在全新干净虚拟环境完成一键复现验收 + 打包最终「代码 + 数据集 + 最优权重 + 全套 300 DPI 图表」工程归档包 + 协同报告/PPT/主讲对齐技术细节**  
> **当前基线**：最新 `main`（已合并 PR #10/#11；43 项测试全过；`README.md`、`requirements.txt`、`requirements-cpu.txt`、`docs/README.md` 全部就绪）  
> **分支规则**：如复现验收中发现文档或小瑕疵需修补，肖玉键、刘军泽只在**个人新分支**提交并 push（**严禁推 `origin main`**），由郝嘉诚统一建 PR 审核合并。

---

## 一、刘军泽（干净环境 CPU/复现验证 + 最终工程包目录核验）

> 对应原任务说明「在干净的新虚拟环境复现，记录完整命令，协助整理最终工程包」。

### 1. 干净新虚拟环境复现验收（重点验证 `requirements-cpu.txt` 或本地环境）
- [ ] 在仓库外临时目录（如 `C:\temp\repro_check\`）或全新虚拟环境（**不要复用旧 `.venv`**）严格按照最新 `README.md` 步骤从零操作：
  1. `git clone https://github.com/chengqaq1017/boats_collection.git`（或拉取最新 `main`）；
  2. `py -3.12 -m venv .venv_clean`；
  3. 按电脑硬件选择 `requirements-cpu.txt`（无 GPU）或 `requirements.txt`（NVIDIA CUDA 12.6）执行安装并运行 `pip check`；
  4. 运行全量自检：`.\.venv_clean\Scripts\python.exe -m unittest discover -s tests -v`，确认 **43 项测试全部 OK**；
  5. 确认 `README.md` 中全部 7 个脚本的 `--help` 与关键示例命令都能无报错运行（如发现 `README.md` 或 `requirements-cpu.txt` 有任何笔误、漏写参数或路径坑，立即在 `feature/evaluation-day7` 分支修正并提报郝嘉诚合并）。
- [ ] 记录一份简短的**干净环境复现验收记录**（系统版本、Python 版本、安装命令、`pip check` 结果、43 项测试耗时与通过截图/输出），供归档与答辩佐证。

### 2. 协助核对最终工程归档包结构
- [ ] 对照执行计划 4.5 节标准目录结构与 `README.md`，复核最终工程归档包里的文件完整性与命名规范（确认无 `.venv`、`__pycache__`、临时缓存或残缺文件）。

---

## 二、肖玉键（跨组数字一致性终审 + 错分/噪声确认收尾 + 报告/PPT 核对）

### 1. 报告初稿与 PPT 初稿技术数字核对（防口径打架）
- [ ] 协同报告组（赵俊友）与 PPT 组（刘思晴），核对初稿中引用的所有核心数据是否与 [代码组-Day5-M2终版总表与错分误差分析.md](代码组-Day5-M2终版总表与错分误差分析.md) **100% 一致**：
  - 数据集规模：`908` 张（`train 636 / val 136 / test 136`），5 类 `180/180/188/180/180`；
  - 最终部署推荐模型为 **`MobileNetV2`（Test Acc 89.71%、Macro-F1 89.97%、2.23 M、8.73 MB、5.08 ms）**，不把 `val`（94.85%）误写成最终测试集结果；
  - 消融 A（`resnet18_scratch`：Test Acc 69.85%，-16.91 pp）与消融 B（`resnet18_noaug`：Val 91.91% -2.94 pp / Test 86.76% 持平）表述客观严谨；
  - 300 DPI 图表编号、标题与正文文字一一对应。

### 2. 第一组错分/噪声书面回复收尾
- [ ] 如第一组（骆耀鸿）已回复 6 张噪声/异常样本与重点错分的书面确认，将确认结果整理发给报告组补充第 6 章误差分析；如仍在确认中，确保报告组按已有溯源事实（含 3 张典型公开采集噪声）如实表述。

---

## 三、郝嘉诚（组长：GPU 干净环境一键复现 + 打包最终工程归档包 + 准备答辩 Q&A + 打 Release Tag）

### 1. 在训练机执行 GPU 干净虚拟环境一键复现验收（核心必做）
- [ ] 新建独立临时虚拟环境（如 `.venv_repro_gpu`，**验收完删除，不覆盖现有 `.venv`，不进 Git**）：
  ```powershell
  py -3.12 -m venv .venv_repro_gpu
  .\.venv_repro_gpu\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv_repro_gpu\Scripts\python.exe -m pip check
  .\.venv_repro_gpu\Scripts\python.exe -m unittest discover -s tests -v
  ```
- [ ] 额外用新环境离线加载最终最优权重 `checkpoints/v1_exp3_mobilenet_v2/best.pth` 跑一次单图预测 `src.predict`（取 `data/full_v1/val/` 任一图）和一次 `val` 验证评估，确认在全新环境 **100% 一键可复现**。

### 2. 打包最终「代码 + 数据集 + 最优权重 + 终版图表」工程归档包（Day 8 M3 交付物）
按执行计划 4.5 节标准结构整理最终提交工程包（存放于 `outputs/` 或桌面归档目录，**不提交 Git**）：

```text
ship-classification-cnn-final-v1.0/
├── README.md                      # 终版完整运行与复现指南
├── requirements.txt               # CUDA 12.6 精确依赖清单
├── requirements-cpu.txt           # 无 GPU 环境 CPU 依赖清单
├── docs/                          # 完整文档与 docs/README.md 导航
├── src/                           # 全部 7 个模块及 models/ 源码（含完整注释）
├── tests/                         # 全部 8 个测试文件（43 项测试）
├── data/
│   ├── labels.csv                 # 908 行完整划分索引表
│   ├── stats.csv                  # 5 类清洗划分统计表
│   ├── review.csv                 # 14 行冲突复核清单
│   ├── train/                     # 636 张（5 类子目录）
│   ├── val/                       # 136 张（5 类子目录）
│   └── test/                      # 136 张（5 类子目录）
├── checkpoints/                   # 按体积要求保留核心最优权重 best.pth（剔除体积巨大的 last.pth）
│   ├── v1_exp1_custom_cnn/        # best.pth (1.50 MB) + history.csv
│   ├── v1_exp2_resnet18/          # best.pth (42.71 MB) + history.csv
│   ├── v1_exp3_mobilenet_v2/      # best.pth (8.73 MB, 推荐最优) + history.csv
│   ├── v1_exp4_efficientnet_b0/   # best.pth (15.58 MB) + history.csv
│   ├── v1_ablationA_resnet18_scratch/ # best.pth + history.csv
│   └── v1_ablationB_resnet18_noaug/   # best.pth + history.csv
└── outputs/
    ├── metrics_summary.csv        # 完整 val + test 汇总表
    ├── benchmark_summary_cuda_*.csv # RTX 4060 GPU 测速表
    ├── m2_final_tables/           # final_test_models_with_benchmark.csv 等
    ├── predictions/               # 全部逐图预测表与逐类指标
    └── figures/                   # 全部 300 DPI 终版高清图表（含 5 类 Grad-CAM）
```

- [ ] **打包体积与完整性核验**：
  - 剔除 `.git/`、`.venv/`、`__pycache__/`、`last.pth`（仅保留 `best.pth` + `history.csv`，大幅减小压缩包体积，同时保持 100% 可评估/可推理/可出图）；
  - 压缩为规范归档包（如 `ship-classification-cnn-final-v1.0_20261223.zip`）并生成 `.sha256` 校验值；
  - 随便解压到临时路径测试一次 `src.predict` 确认压缩包未损坏、文件无缺失。

### 3. 代码仓库打正式归档 Tag & 与主讲黄建豪技术对齐
- [ ] 合并完 Day 7 如有的小修补 PR 后，确认 `main` 通过四连体检，为最终归档版本打 Git Tag（如 `v1.0-final`）并推到 GitHub。
- [ ] 与总组长/主讲人**黄建豪**沟通技术细节，协助审校演讲稿组准备的 **6–8 个答辩高频技术 Q&A**（重点涵盖：5 类民用船型选型与 908 张小样本防泄漏方案、为什么 MobileNetV2 在测试集最优且仅 8.73 MB、为什么消融 A 证明显著依赖预训练、消融 B 在 val/test 差异如何客观回答、Grad-CAM 如何证明未依赖海面背景、公开采集噪声样本的客观分析与未来 YOLO 检测+分类展望）。

---

## 四、Day 7 验收标准（全组过关清单）

- [ ] **双环境复现通过**：郝嘉诚（GPU `requirements.txt`）与刘军泽（干净新环境 / CPU `requirements-cpu.txt`）均完成 `pip check` + **43 项测试全部 OK**，并留存复现验收记录；
- [ ] **最终工程归档包已打包且解压可跑**：目录严格符合规范、无 `.venv`/`__pycache__`/`last.pth` 垃圾文件、含完整冻结数据集 `full_v1` + 6 组 `best.pth`/`history.csv` + 全部 300 DPI 终版图表与 CSV 总表；
- [ ] **仓库已打归档 Tag**，工作区与远程 `main` 干净同步；
- [ ] **技术口径与答辩 Q&A 对齐**：报告初稿、PPT 初稿与演讲稿中的全部数字、图表、选型结论与代码输出 **100% 一致**，为明天 **Day 8（M3）全组集中评审**做好准备。
