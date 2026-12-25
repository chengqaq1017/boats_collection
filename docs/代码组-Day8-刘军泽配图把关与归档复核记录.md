# 代码组 Day 8｜刘军泽配图把关与归档复核记录

**日期**：2026-12-24　｜　**承担人**：刘军泽　｜　**分支**：`feature/evaluation-day8`　｜　**基线**：`main@24c423e`（`v1.0-final` → `2c30ab0f`）

---

## 一、基线复核（本机实测）

| 检查项 | 实际结果 | 证据 |
| :--- | :--- | :--- |
| `main` HEAD | `24c423e`（含 PR #12/#13、`src/visualize_data_figs.py`、Day 8 分工） | `git log --oneline -1` |
| `v1.0-final` | annotated tag → `2c30ab0f4d05a154d1a04d62cce695ef7c5df165` | `git rev-parse "v1.0-final^{commit}"` |
| 自动化测试 | **`Ran 43 tests in 31.027s — OK`**（exit=0） | `outputs/day8_precheck_logs/unittest_main_24c423e.log` |
| 脚本 `--help`（8 个） | `prepare_data / train / evaluate / benchmark / visualize / gradcam / predict / visualize_data_figs` 全部 `exit=0` | `outputs/day8_precheck_logs/help_summary.txt` |
| 语法编译 | `python -m compileall -q src tests` exit=0 | 本机执行 |
| 冻结数据 `data/full_v1` | 本机不存在该目录（数据/权重大文件不入库），未做任何增删改 | `git status` 干净 |

## 二、外部输入状态（截至 2026-12-24 15:38）

| 输入 | 状态 | 核查范围 |
| :--- | :---: | :--- |
| 赵俊友报告初稿（`.docx`/`.md`） | **未收到** | `Downloads / Desktop / Documents / D:\boats_collection / D:\temp / 豆包会话目录` 均未找到；与肖玉键《Day8 初稿终审与第6章截口》记录一致 |
| 刘思晴 PPT 初稿（`.pptx`） | **未收到** | 同上（Downloads 中仅有一份 12-18 的旧版 `【v1.0】…船舶图像分类.pptx`，不是初稿） |
| M2 终版交付包 zip | **本机未收到** | `outputs/` 仅有 local sample 图（10 张），无 `m2_final_delivery/` 与 `full_v1` 图 |
| 最终工程归档包（更新版） | **本机未收到** | 无 `ship-classification-cnn-final-v1.0_20261223.zip` 及 `.sha256.txt` |

> 因报告初稿、PPT 初稿尚未到位，**“逐页核查初稿内嵌配图”尚不能下结论**；本记录先完成基线体检、配图清单固化与自动核查工具自测，拿到初稿/归档包后按第四、五节命令立即执行，不提前宣称“配图把关通过”。

## 三、配图把关准备（P5–P6 + P10–P16）

### 3.1 应有配图清单与红线口径（已固化为 `outputs/day8_manifest.md`）

- **P5–P6（2 张精修 300 DPI 图，`src/visualize_data_figs.py` 生成）**
  - `outputs/figures/augmentation_compare_full_v1.png`（P5 数据增强对比）：下排消融 B 须为 Val Acc 94.85% → 91.91%（−2.94 pp）、Test Acc 86.76% → 86.76%（持平，Δ ±0.00 pp）、Test Macro-F1 86.77% → 86.76%（−0.02 pp）；Val Macro-F1 及各最优点 epoch 以 `outputs/metrics_summary.csv` / `checkpoints/v1_*/history.csv` 为准；
  - `outputs/figures/sample_distribution_full_v1.png`（P6 样本分布）：总计 **908 张**，train **636** / val **136** / test **136**，五类 **180 / 180 / 188 / 180 / 180**，与 P6 柱状图一致。
- **P10–P16（M2 终版 38 张 300 DPI 图，全为 `test`，n=136）**
  - 对比/消融 **3** 张：`compare_full_v1_test_accuracy_f1.png`、`compare_full_v1_test_tradeoff.png`、`ablation_full_v1_test_accuracy_f1.png`；
  - 训练曲线 **12** 张：`{custom_cnn, resnet18, mobilenet_v2, efficientnet_b0, resnet18_scratch, resnet18_noaug}_full_v1_{loss,acc}.png`；
  - 混淆矩阵 **6** 张：`{6 模型}_full_v1_test_confusion_matrix.png`；
  - 预测样例 **6** 张：`*_full_v1_test_{correct,wrong}_samples.png`；
  - Grad-CAM **11** 张：MobileNetV2 的 10 张 `test` 代表图（5 类 × 2，置信度 97.6%–99.4%，`tanker` 用 `tanker_0038` 而非检索噪声 `tanker_0172`）+ `mobilenet_v2_gradcam_grid.png` 汇总图。
  - **合计 2 + 38 = 40 张**（M2 交付包 `02_高清图表_300DPI/` 为 38 张 PNG + 38 个 CSV）。

关键数字红线（与肖玉键 98 项基准一致）：MobileNetV2 Test Acc **89.71%** / Macro-F1 **89.97%** / 2.23 M / 8.73 MB / 5.08 ms；ResNet-18 86.76% / 86.77% / 11.18 M / 42.71 MB / 1.95 ms（最低延迟对照）；EfficientNet-B0 88.24% / 88.50% / 4.01 M / 15.58 MB / 6.61 ms；CustomCNN 69.12% / 68.76% / 0.39 M / 1.50 MB / 0.48 ms；消融 A `resnet18_scratch` Test 69.85%（−16.91 pp）；消融 B `resnet18_noaug` Val 91.91%（−2.94 pp）、Test 86.76% 持平；**不写“显著优于”**，不把 Val 94.85% 当最终测试成绩。

### 3.2 P5–P6 生成脚本静态把关（`src/visualize_data_figs.py`，main@24c423e 新纳入）

- 输出文件名固定为 `augmentation_compare_full_v1.png` / `sample_distribution_full_v1.png`，默认 `--dpi 300`（`DPI=300`），`--out` 默认 `outputs/figures`，支持 `--only aug|dist`；
- 依赖 `data/full_v1/labels.csv`（及 `stats.csv`）、`checkpoints/v1_exp2_resnet18`、`checkpoints/v1_ablationB_resnet18_noaug`、`outputs/metrics_summary.csv`，路径与 M2 交付结构一致；
- `--help` 实测 exit=0；**本机无 `data/full_v1` 与 `v1_exp*` 权重，无法本地重跑出图**，实际两张 PNG 的 300 DPI / 数值核对待 M2 包或归档包到位后用 `day8_check.py figures` / `archive` 复核。

### 3.3 自动核查工具 `outputs/day8_check.py`（本次新建，已自测）

| 子命令 | 作用 | 自测结果 |
| :--- | :--- | :--- |
| `draft --draft 初稿.docx/pptx --ref-dir 终版图目录 [--blacklist-dir 黑名单目录] --out 报告.md` | 解析 docx/pptx 每个内嵌图所在页/顺序，读取格式、像素、DPI、展示宽高比；与终版参考库做 SHA256（exact）与 pHash（near，≤26）匹配；命中黑名单、DPI 明显偏离 300、相对原图降采样 <60%、非等比拉伸 >3% 判 **FAIL**；近匹配/非 PNG/无 DPI 元数据/未匹配判 **WARN**；长边 <300 px 视为图标 SKIP | 合成 docx 自测 **4/4 通过**（exact=OK、50% 降采样=FAIL、黑名单=FAIL、+10% 拉伸=FAIL），见 `outputs/day8_selftest_report.md`；旧版 `【v1.0】…pptx` 解析出第 4 页 5 张内嵌 JPEG（与 slide4.xml `<p:pic>` 计数一致） |
| `figures --dir 图片目录 --out 报告.md` | 扫描目录全部 PNG：DPI 是否 300±3、SHA256 重复图 | 本机 `outputs/figures` 10 张 sample PNG 全部实测 299.9994×299.9994 DPI，0 重复（`outputs/day8_figures_scan_local_sample.md`） |
| `archive --root 解压目录 --out 报告.md` | 按 Day 7 清单 + Day 8 新增项复核归档包：`src/visualize_data_figs.py`、P5–P6 两张 PNG、40 张 300 DPI、数据 908/636/136/136、6 `best.pth`、无 `.git/.venv*/__pycache__/last.pth/*.pyc`、`requirements-cpu.txt` 已含 `torchvision==0.27.1` 修复 | 空目录冒烟正常返回 FAIL 清单，脚本不崩溃 |
| `manifest --out 清单.md` | 打印 P5–P6 + P10–P16 应有图与判定要点 | 已生成 `outputs/day8_manifest.md` |

> 工具能自动拦住“误贴 val/旧版/截图/压缩/拉伸”这类硬问题；**图题、图号、正文数字与图内数值一一对应、裁切/遮挡、中文清晰度**仍需拿到初稿后按 3.4 人工逐页目检。

### 3.4 初稿到位后的把关步骤（待执行）

1. 解压 M2 交付包，把 `02_高清图表_300DPI/` 全部 PNG 作为 `--ref-dir`；把已知 val 对比图/混淆矩阵、Day 2 图（如 `custom_cnn_day2_xiao_*`、`resnet18_day2_xiao_*`）与旧版 P5–P6 放入黑名单目录 `outputs/day8_blacklist/` 作为 `--blacklist-dir`；
2. 对报告初稿、PPT 初稿分别运行：
   ```powershell
   .venv\Scripts\python.exe outputs\day8_check.py draft --draft "报告初稿.docx" --ref-dir "M2_交付包\02_高清图表_300DPI" --blacklist-dir outputs\day8_blacklist --out outputs\day8_报告初稿_配图核查.md
   .venv\Scripts\python.exe outputs\day8_check.py draft --draft "PPT初稿.pptx" --ref-dir "M2_交付包\02_高清图表_300DPI" --blacklist-dir outputs\day8_blacklist --out outputs\day8_PPT初稿_配图核查.md
   ```
3. 人工逐页目检重点：① P5 消融 B 三个 Δ 与 Val/Test 不写串；② P6 数值 908 / 636·136·136 / 180·180·188·180·180；③ 对比图/权衡图/消融图图内数字与 M2 总表一致、图例不遮挡；④ MobileNetV2 混淆矩阵错分 14 张（9 张散货↔油轮互误）、不误贴 val 混淆矩阵；⑤ 错分样例图与 Grad-CAM 5 类汇总（2×5、热区在船体、`tanker_0038` 非 `0172`）；⑥ 无裁切、无非等比拉伸、图号/图题/正文引用一一对应；
4. 输出“页码/图号 — 问题 — 修改建议”清单反馈报告组/PPT 组；若需补图或微调，仅在个人分支用 `src/visualize.py` / `src/gradcam.py` / `src/visualize_data_figs.py` 重出 300 DPI PNG 并提 PR，不直推 `main`。

## 四、最终工程归档包复核准备（待归档包到位）

- Day 7 交付的 `outputs/day7_archive_check.ps1` 仍可用；Day 8 新增 `outputs/day8_check.py archive` 已把 **`src/visualize_data_figs.py` 存在性、P5–P6 两张 300 DPI PNG、`outputs/figures` 全部 PNG 的 300 DPI、重复图、`.venv*`/`__pycache__`/`*.pyc`/`last.pth` 冗余** 纳入自动核验；
- 归档包到位后执行：
  ```powershell
  .venv\Scripts\python.exe outputs\day8_check.py archive --root "解压后的ship-classification-cnn-final-v1.0目录" --out outputs\day8_归档包核验结果.md
  ```
- 人工补核：配套 `.sha256.txt` 用 `Get-FileHash -Algorithm SHA256` 比对；解压后 `src.predict` 抽检（`best.pth` 离线加载）；核对 `outputs/figures` 图数是否为 40 张（M2 38 + P5–P6 2）。截至 15:38 本机未收到更新后的归档包 zip 与 `.sha256.txt`，该项**待执行**。

## 五、待闭项与交付

| 待闭项 | 触发条件 | 动作 |
| :--- | :--- | :--- |
| 报告/PPT 初稿配图逐页把关 | 收到赵俊友报告初稿、刘思晴 PPT 初稿 | 运行 3.4 两步自动核查 + 人工目检，回填本记录并把问题清单反馈对应小组 |
| 评审补图/图号微调 | 评审反馈字号偏小/宽高比不适配/需补预测样例图 | 个人分支调用 `visualize.py` / `gradcam.py` / `visualize_data_figs.py` 重出 300 DPI PNG，更新本记录并提 PR |
| P5–P6 两张终版图 300 DPI 实测 | 收到 M2 交付包或归档包 | `day8_check.py figures` 扫描，核对两张图 DPI=300 与图内数值 |
| 更新版归档包结构复核 | 收到 `ship-classification-cnn-final-v1.0_20261223.zip` | 按第四节 `archive` 子命令 + `.sha256` 人工补核，结论写入本记录 |
| 修订后二次复核 | 报告组/PPT 组返回修订稿 | 重跑 `draft` 子命令确认 FAIL=0，再登记“通过” |

**Git 与红线**：本记录随个人分支 `feature/evaluation-day8` 提交并推送，**未推 `origin main`**，待郝嘉诚建 PR 审核合并；未触碰 `data/full_v1`，未提交图片/权重/数据 CSV/日志/zip（`outputs/` 在 `.gitignore` 内，工具脚本与自测报告仅保留本地）。

—— 刘军泽 2026-12-24