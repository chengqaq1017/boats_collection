# 船舶图像分类｜代码组 Day 3 工作总结

**日期**　2026 年 12 月 19 日（Day 3 / M1 节点）　｜　**负责人**　郝嘉诚　｜　**组员**　肖玉键、刘军泽

---

## 一、核心结论

**代码组 Day 3 任务已全部完成，并提前完成了两项 Day 4 前置工作**（`MobileNetV2` / `EfficientNet-B0` 模型接入及本机预训练权重缓存）。

- 第一组 908 张送审交付包已完成格式、分辨率与哈希核验，过程截图（12 张）已补交，已发接收回执并将待复核项退回第一组确认。
- 肖玉键与刘军泽的 Day 3 分支均已审核通过并由郝嘉诚建 PR 合并进 `main`（[PR #3](https://github.com/chengqaq1017/boats_collection/pull/3)、[PR #4](https://github.com/chengqaq1017/boats_collection/pull/4)），合并后 `main`（`73085990`）**27 项自动化测试全部通过**。
- 全程严守红线：**未冻结正式版 `v1.0`、未开跑正式训练、测试集 `test` 保持锁定未动**。

---

## 二、今日验收清单

| 验收项 | 实际结果 | 状态 |
| :--- | :--- | :---: |
| **第一组 908 张包格式验收** | 5 类英文目录齐全（`bulk_carrier` 180 / `container_ship` 180 / `cruise_ship` 188 / `tanker` 180 / `tugboat` 180）；全为可解码 RGB JPEG，短边均 ≥224 px（最小 399×262），0 损坏、0 完全重复，`SHA-256` 908/908 匹配；已发回执 | 已完成 |
| **过程截图核查** | 收到 4 环节（搜图、清洗、标注、复核）× 3 张共 12 张高清图及索引，整体可用；已排查出 4 处小笔误/排版问题供微调后转交报告与 PPT 组 | 已完成 |
| **待复核清单与候选划分** | `src/prepare_data.py` 新增 `review.csv`（4 类冲突，UTF-8 BOM，不删图不改标签，冲突簇同 split 防泄漏）与正式门槛参数；908 张候选划分 `636/136/136`、检出 14 行冲突、同 `seed=42` 复跑 911 个文件逐字节一致 | 已完成 |
| **新模型提前接入** | 注册 `mobilenet_v2`（2.23M 参数）与 `efficientnet_b0`（4.01M 参数），输出 `[N, 5]` logits，`pretrained=False` 离线不触网，可从 `src.train` 启动 | 提前完成 |
| **验证集评估模块** | 新增 `src/evaluate.py` 与 `tests/test_evaluate.py`，默认仅评估 `val`，输出 `metrics_summary.csv`、逐图预测表、逐类指标及固定 0–4 顺序 300 DPI 5×5 混淆矩阵；Day 2 `val` 试跑结果与日志完全一致 | 已完成 |
| **训练准备与权重缓存** | 本机已下载缓存 `resnet18`（44.66 MB）、`mobilenet_v2`（13.60 MB）、`efficientnet_b0`（20.45 MB）ImageNet 预训练权重；Day 4 四模型统一训练命令已就绪 | 已完成 |
| **PR 合并与全量测试** | PR #3、PR #4 零冲突合入 `main`（`73085990`）；仓库干净无数据/权重/日志；合并后 **27 项测试全部通过**（11.831s，RTX 4060 Laptop GPU CUDA AMP） | 已完成 |

---

## 三、分支与 PR 合并记录

| PR | 来源分支 | 最新提交 | 合并提交 | 主要内容 | 测试情况 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **PR #3** | `feature/data-day3` | `7787383a` | `73085990` | `src/prepare_data.py`（`review.csv` + 验收门槛）、`src/models/{mobilenet,efficientnet,__init__}.py`、`tests/test_{prepare_data,models}.py`、肖玉键 Day 3 说明文档 | 合并前 21 项全过 |
| **PR #4** | `feature/evaluation-day3` | `6842ed7f` | `d8feb4da` | `src/evaluate.py`、`tests/test_evaluate.py` | 合并前 19 项全过 |
| — | `main`（合并后） | `73085990` | — | 整合全部 Day 3 代码、测试与文档；工作区干净 | **27 项全过** |

> 附：`src/evaluate.py` 使用 Day 2 `data/day2_xiao` 验证集（15 张）试跑核对结果（仅作开发调试验证）：  
> - `custom_cnn`：Accuracy `0.3333`、Macro-P `0.2250`、Macro-R `0.3333`、Macro-F1 `0.2462`（与 Day 2 epoch 1 日志一致）  
> - `resnet18`：Accuracy `0.8000`、Macro-P `0.8700`、Macro-R `0.8000`、Macro-F1 `0.8014`（与 Day 2 epoch 4 日志一致）

---

## 四、成员完成情况

- **肖玉键**：完成 `src/prepare_data.py` 的 `review.csv` 待复核清单与正式集验收门槛改造、补齐 12 项数据处理测试（含 EXIF 方向校正、RGBA→RGB、四类冲突与门槛校验），完成 908 张送审包候选划分与说明文档；**提前完成** `mobilenet_v2` 和 `efficientnet_b0` 模型注册与 5 项模型测试。
- **刘军泽**：完成 `src/evaluate.py` 和 `tests/test_evaluate.py`（6 项测试覆盖手算指标、缺类零除、固定 0–4 顺序、预测字段与置信度、仅用 `val` 与汇总幂等更新、非法 split 拦截），并通过 Day 2 验证集试跑与 300 DPI 混淆矩阵可视化核验。
- **郝嘉诚**：完成第一组 908 张送审包格式/分辨率/哈希/近似重复核验与 12 张过程截图审查，向骆耀鸿发出接收回执与复核反馈；完成组员两份分支独立审查、测试验收及 PR #3/#4 合并；完成本机 `mobilenet_v2` / `efficientnet_b0` 预训练权重下载缓存与 Day 4 批量训练准备。

---

## 五、遗留事项与风险提示

1. **第一组内容与冲突复核进行中**（非代码组阻塞）：
   - 908 张送审包中有 **307 张**第一组自标“待复核”（油轮 151、散货 93、集装箱 63），且三类刚好卡在 180 张下限；
   - `review.csv` 检出 **14 行近似/镜像冲突**（6 对跨类近似 + 2 对同类近似 + 6 对镜像疑似）；已通知第一组人工确认与补位。
2. **过程截图 4 处小瑕疵**（不影响先收，转交报告/PPT 前建议微调）：`cruise_ship_0180→0188` 笔误、`02_搜图_03` 文件名与角标错位及文字压表、联系表底行轻微裁切、`tanker_0001–0008` 批次说明偏差。
3. **旧分支清理（低优先级）**：远程 `origin/feature/data` 仍保留（含旧 `labels.csv`），不影响 `main`，后续顺手清理。

---

## 六、明日（Day 4）重点计划

1. **郝嘉诚**：确认数据终稿并正式冻结 `data/full_v1`（v1.0）→ 跑完 `CustomCNN` / `ResNet-18` / `MobileNetV2` / `EfficientNet-B0` 四模型首轮对比实验 → 在 `val` 统一评估并联合黄建豪确定 Day 5 调参与消融方向 → 审核合并 Day 4 PR 并统一本机测速。
2. **肖玉键**：用第一组复核后的终稿重跑 `data/full_v1` 并做 5 项自检 → 输出 `v1.0` 数据集统计表配合报告/PPT 组 → 准备 Day 5 消融实验支持（含可选 `--no-aug` 数据增强开关）。
3. **刘军泽**：拉最新 `main` 建 `feature/evaluation-day4` → 开发 `src/benchmark.py`（参数量/体积/GPU 同步单图测速）、完善 `src/visualize.py`（多模型对比图、预测正确与错分样例拼图、曲线标注位置微调）、启动 `src/gradcam.py`（优先纯 PyTorch Hook）并出首轮 4 模型训练曲线。

[项目仓库](https://github.com/chengqaq1017/boats_collection)
