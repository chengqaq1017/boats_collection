# Day 2 组员分支验收与修改说明

本次检查基于肖玉键 feature/data 的 3c82e4c9 和刘军泽 feature/evaluation 的 aa4635b6。两位均已提交核心代码，但检查时均无 Pull Request。

## 肖玉键

**数据处理核心功能已完成。** 实测第一组 100 张照片，成功生成 70/15/15 划分、labels.csv、stats.csv；再次运行得到相同划分，与分支里的清单一致。输出目录已存在时会拒绝覆盖，原图不变。

合并前需要处理的事项如下。

1. 分支误上传了 data/sample 下的 100 张照片。请整理为仅包含代码和必要测试的 PR。直接删除最新版本中的图片不会消除旧提交中的图片记录。可从最新 main 新建修正分支，只取程序文件，再推送 PR，避免合并图片提交历史。原 feature/data 分支的旧图片历史需另行协调清理，不要自行对 main 强推。

```powershell
git status
# 确认工作区改动已保存，再执行后续命令
git fetch origin
git switch -c feature/data-clean origin/main
git restore --source=origin/feature/data -- src/prepare_data.py
git add -- src/prepare_data.py
git commit -m "提交样板数据处理程序"
git push -u origin feature/data-clean
```

2. 尚未提交 tests/test_prepare_data.py。请补正常划分、固定种子复现、损坏图、完全重复、跨类别冲突和拒绝覆盖等测试，并确保测试临时图片自动清理。真实样板集上的功能已通过，异常输入还需覆盖。
3. 当前 pHash 只比较原方向，镜像重复可能漏检。正式数据定版前建议增加水平镜像检查或输出人工复核清单。同类近似图目前保留在同一集合，需在说明中写清处理方式。

MobileNetV2 和 EfficientNet-B0 属于后续模型对比任务，本次不计入 Day 2 未完成项。

## 刘军泽

**Day 2 绘图核心功能已完成。** visualize.py 和 test_visualize.py 已提交。两项自动测试通过；使用郝嘉诚已有的两份真实日志，能正确生成四张 PNG 图，中文正常，图片元数据为 300 DPI。

合并前请补清楚接口说明并创建 PR。

- 现有参数是 --run 和 --out，与先前约定的 --history、--output 不同。可添加别名，或在 README 写清当前实际命令。现有程序按自己的参数可以正常运行。
- --model 目前只影响文件名，图标题未显示模型名。建议将模型名和数据划分名加入标题，方便单独转发图片。
- 收到此次 day2_xiao 的两份日志后，分别生成两个模型的 Loss 和 Accuracy 图。之前发来的截图最佳验证准确率为 20%，来源日志尚未提供，不能与其他运行的结果混在一起；请同时注明运行目录。

```powershell
.\.venv\Scripts\python.exe -m src.visualize --run checkpoints/day2_xiao/custom_cnn --out outputs/figures --model custom_cnn --data day2_xiao
.\.venv\Scripts\python.exe -m src.visualize --run checkpoints/day2_xiao/resnet18 --out outputs/figures --model resnet18 --data day2_xiao
```

本机接收交接包后，将 --run 改成包内相应日志目录即可。指定 --model 和 --data 后无需模型权重。

evaluate.py、混淆矩阵和 Grad-CAM 尚未提交，但按原任务说明安排在 Day 3–5，本次不计为 Day 2 必须补交项。

## 提交方式

组员在自己的分支提交、推送后，在 GitHub 创建以 main 为目标的 PR，附运行命令、测试结果和输出示例。郝嘉诚审核通过后再合并。代码组 Day 2 联调完成的判据是数据、训练日志和图表可相互对应；图片与权重通过本地文件交接。
