# 船舶图像分类｜代码组 Day 7 工作总结

**日期**　2026 年 12 月 23 日（Day 7）　｜　**负责人**　郝嘉诚　｜　**组员**　肖玉键、刘军泽

---

## 一、核心结论

**代码组 Day 7 双环境一键复现验收、跨组数字终审基准锁定与最终工程归档打包已全部完成，仓库正式打上 `v1.0-final` 归档标签。**

- **双环境干净复现全部通过**：
  - **GPU 路径（郝嘉诚）**：在仓库外新建独立虚拟环境（Python `3.12.14` + `requirements.txt` CUDA 12.6），`pip check` 零冲突、**43 项单元测试全过（40.582 s）**，并离线加载 `checkpoints/v1_exp3_mobilenet_v2/best.pth` 完整复现单图推理 `src.predict` 与验证集评估 `src.evaluate --split val`（Acc `94.85%` / Macro-F1 `94.79%`）；
  - **CPU 路径（刘军泽）**：在仓库外全新 `git clone` 目录使用 Python `3.12.10` + `requirements-cpu.txt` 复现，**实测定位并修复** `torchvision==0.27.1+cpu` 在部分 pip/镜像下的解析失败问题（改为 `torchvision==0.27.1` 并同步说明至 `README.md`），修复后 `pip check` 通过、**43 项单元测试全过（28.964 s）**，全部 7 个脚本 `--help` 与冒烟命令均 `exit=0`。
- **数字终审基准与第 6 章口径就绪（肖玉键）**：复核 `audit_day5.py` 34 项回算全部 PASS 与 43 项测试通过，整理 98 项报告/PPT 终审基准表、自动核对工具与第 6 章误差分析现行版文字（在收到报告/PPT 初稿与第一组书面回复后可直接闭环核验）。
- **分支合并与正式封版**：已审核并合并 [PR #12](https://github.com/chengqaq1017/boats_collection/pull/12)（`feature/data-day7`）与 [PR #13](https://github.com/chengqaq1017/boats_collection/pull/13)（`feature/evaluation-day7`），在最新 `main` 通过四连体检并打上正式归档标签 **`v1.0-final`**；同步按最新 `v1.0-final` 基线打包最终工程归档包 `ship-classification-cnn-final-v1.0_20261223.zip` 与配套 `.sha256.txt` 校验文件，解压实测推理通过。

---

## 二、今日验收清单

| 验收项 | 实际结果 | 状态 |
| :--- | :--- | :---: |
| **GPU 干净环境一键复现** | 仓库外临时 venv（Python `3.12.14` + `requirements.txt`）：`pip check` 通过、**43 项测试 OK（40.582 s）**、离线 `src.predict` 与 `src.evaluate --split val`（94.85% / 94.79%）完全复现；临时环境已清理 | 已完成 |
| **CPU 干净环境一键复现与修复** | 仓库外全新 clone（Python `3.12.10` + `requirements-cpu.txt`）：修复 `torchvision==0.27.1` 解析问题并更新 `README.md`；`pip check` 通过、**43 项测试 OK（28.964 s）**、7 脚本 `--help` 与冒烟命令全过 | 已完成 |
| **跨组数字终审与第 6 章口径** | 锁定 98 项终审基准表、第 6 章误差分析现行版口径与自动核对工具；34 项 M2 原始回算 PASS，43 项测试通过；待报告/PPT 初稿与第一组书面确认到位后闭环 | 已完成 |
| **最终工程归档包打包与实测** | 基于 `v1.0-final` 打包 `outputs/final_archive/ship-classification-cnn-final-v1.0_20261223.zip`（含源码、测试、文档、冻结 `data/full_v1`、6 组 `best.pth`+`history.csv`、全套终版指标与 300 DPI 图表，已剔除 `.git`/`.venv`/`__pycache__`/`last.pth`），生成 `.sha256.txt` 并解压实测 `src.predict` 通过 | 已完成 |
| **本地旧联调缓存清理** | 清理 Day 2/Day 4 过时联调产物与空目录共 18 项，释放本地空间约 409 MB；冻结数据 `data/full_v1` 与 M2 终版产出原封未动 | 已完成 |
| **合并后四连体检与打 Tag** | PR #12/#13 均已合并，解决 `docs/README.md` 索引行冲突；`main` 跟踪文件禁用二进制 `0`、`pip check` 通过、43 项单元测试全过；已打并推送 `v1.0-final` 标签 | 已完成 |

---

## 三、提交与 PR 合并记录

| 提交 / PR | 来源 | 最新提交 | 合并提交 | 主要内容 |
| :---: | :--- | :---: | :---: | :--- |
| **PR #12** | `feature/data-day7`（肖玉键） | `b521d6cf` | `db69b3ea` | 新增 `docs/代码组-Day7-肖玉键数字终审与第6章口径.md`，更新 `docs/README.md` |
| **PR #13** | `feature/evaluation-day7`（刘军泽） | `e4de0945` | `c8d22414` | 修复 `requirements-cpu.txt` 中 `torchvision==0.27.1` 版本写法并同步 `README.md`，新增 `docs/代码组-Day7-刘军泽干净环境复现验收记录.md` 并更新 `docs/README.md` |
| **封版总结 & Tag** | `main`（郝嘉诚） | `v1.0-final` | — | 新增本 Day 7 工作总结、更新 `docs/README.md`，四连体检通过后打 `v1.0-final` 归档标签 |

---

## 四、成员完成情况

- **刘军泽**：完成 Windows 11 无 GPU 环境的全新 `git clone` + `requirements-cpu.txt` 一键复现，定位并修复 `torchvision` CPU 轮子版本解析坑，完成 43 项测试与 7 脚本冒烟验证并沉淀验收记录与归档包核验清单（PR #13 已合并）。
- **肖玉键**：完成 `main@85a986b` 终审基准回算（34 项 PASS + 43 项测试 OK），交付 98 项数字终审基准、自动核对工具与第 6 章现行版口径说明并如实记录外部输入待收尾项（PR #12 已合并）。
- **郝嘉诚**：完成 GPU 干净虚拟环境一键复现验收、审核并合并 PR #12/#13、清理 409 MB 本地过时联调产物、基于 `v1.0-final` 打包最终工程归档包并完成 SHA-256 校验与解压推理实测、推送归档标签 `v1.0-final`。

---

## 五、后续（Day 8–Day 10）收尾说明

- 课程汇报安排已调整为**不进行现场上台 PPT 汇报与现场技术 Q&A**，代码组核心工程与复现归档已全部封版；
- Day 8–Day 10 按需配合总组长黄建豪及报告组/PPT 组：交付最终归档包 `ship-classification-cnn-final-v1.0_20261223.zip` 与 `.sha256.txt`，并在收到报告/PPT 终稿或第一组书面回复后协助完成最后一轮数字口径核对。

[项目仓库](https://github.com/chengqaq1017/boats_collection) · [文档总导航](README.md) · [M2 终版总表与误差分析](代码组-Day5-M2终版总表与错分误差分析.md)
