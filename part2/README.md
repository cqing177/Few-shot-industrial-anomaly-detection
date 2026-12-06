# Part 2：官方评估版本

Part 1 保持不变。Part 2 使用官方指标定义：图像指标采用官方 mean_top1p 和 sklearn，像素指标采用已验证的磁盘辅助全像素排序。
这不是未经修改的官方评估程序；原官方评估保留用于小型一致性对照。
旧 results/part2 保留；新版默认输出 results/part2_external_eval。

## 首次单组运行

在 VS Code PowerShell 执行：

```powershell
Set-Location 'D:\cv project2'
& '.\.venv-part2\Scripts\python.exe' -u part2\run.py --eval_segm --categories candle --shots 1 --seeds 0
```

验收单组后运行全部 72 组：

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part2\run.py --eval_segm --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --resume
```

正式实验必须指定 --eval_segm。入口固定 VisA、agnostic、CUDA 特征提取、FAISS CPU 检索。
继续复用 Part 1 参考清单，20 张校准图不进入特征库或测试评估。
utils.py 已限制为指定六类。post_eval.py 仅修复 Windows 大小写不敏感导致同一个 TIFF
被当成两个文件的问题（samefile 去重）；指标计算函数不改。两文件备份于 part2/vendor。

## 产物和评估

- maps/*.npz 保存连续原始 patch 图；不逐图归一化。
- 像素评估保持原图尺寸及 float64 分数；临时排序记录写入磁盘，结束后清理，保留 NPZ。
- inference_metrics.json 和 inference_complete.json 在评估前保存真实效率记录及预测产物校验，避免评估失败导致效率记录丢失。
- 只有评估、样例、汇总所需产物生成后才写 complete.json；推理完成不等于整组完成。
- metrics.json 保存 image_auroc、image_ap、image_f1_max、pixel_auroc、pixel_f1_max、pixel_aupro_030 和效率记录。
- per_run.csv、summary.csv 汇总三 seed 均值和总体标准差，六类等权平均；未齐全标记 incomplete。
- manifest、source、calibration、predictions、config、examples、complete 保持原用途。

最大 F1 使用测试集阈值扫描，仅用于最终评价，不是校准阈值下的 F1；阈值仍由正常校准图确定。
不再输出 Pixel AP。AUPRO FPR 上限固定 0.30。所有正常测试图以全零掩码参与评估。
分块排序默认每块 250000 像素；每组预检磁盘空间。candle 约需 13.7 GiB 临时空间。
会打印预检、分块排序、合并和指标扫描进度。磁盘映射页由操作系统管理，仍会使用内存缓存。
推理计时不含导出、评估和绘图；GPU 峰值不代表 CPU 内存。
Part 1 原计时不包含最终原图映射，Part 2 包含，速度比较需披露差异。

## 不加载模型的检查

```powershell
$env:TEMP = 'D:\cv project2\tmp\part2-env'
$env:TMP = $env:TEMP
& '.\.venv-part2\Scripts\python.exe' part2\run.py --check-only
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part2 -p 'test_*.py' -v
```

旧 environment.json 是环境配置快照；新实验的实际源码和权重哈希由 experiment.json 记录。
正式单组由用户运行，验证真实数据资源需求后再开始全量。校验不会将旧目录当作新版续跑结果。

## 新流程验收

先运行单组，核对 metrics.json、examples 和 complete.json 后再运行上面的全量命令。
新目录与旧官方评估/单独恢复结果隔离，不复用不完整效率记录。
--resume 仅跳过产物校验通过的完整组；未完成组仍会重新推理。
磁盘排序一致性测试：`python tools/test_external_pixel_metrics.py`。

## 可选 GPU 评估（先完成完整数据对照）

Part 1 不变。tools/gpu_part2_metrics.py 是独立的 Part 2 指标实现，保留 float64，补齐图像/像素最大 F1。
使用正像素分数的精确排名统计避免保存全部负像素，不做分箱或采样；连通区域仍由 CPU SciPy 计算。
目前小型 CUDA 对照已通过，完整 candle 数据验证由用户运行：

```powershell
& '.\.venv-part2\Scripts\python.exe' -u tools\validate_gpu_part2.py
```

报告 results/part2_gpu_validation/candle_1shot_seed0.json 必须 PASS，才开始 GPU 正式实验。
该验证直接复用已成功的磁盘评估输入，并记录与其指标的差异、评估时间及显存；不加载 DINOv2。
最大 F1 和 AUROC/AP 容差 1e-10，AUPRO 容差 1e-7。不承诺逐位一致。

通过后正式入口可选 `--eval-backend gpu --eval_segm`，默认新目录 results/part2_gpu_eval。
不指定 backend 仍为磁盘版本；不同 backend 不混用结果目录。
推理显存与包含评估的显存分别记录。模型驻留的正式实验显存需求仍需单组验收。
