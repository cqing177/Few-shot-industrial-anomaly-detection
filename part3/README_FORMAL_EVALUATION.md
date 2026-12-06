# Part 3：正式对照实验

正常图验证 v2 已完成 18 组；六类 448 校准分数误差为 0，每类 20 张图的 672/fused PCA mask 一致。
新正式入口和新增测试尚未执行，由用户在 VS Code PowerShell 运行。

## 1. CPU 检查（总计 9 项）

```powershell
Set-Location 'D:\cv project2'
$env:PYTHONIOENCODING='utf-8'
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_*scale*.py' -v
```

包括前 6 项几何/FAISS 检查以及 3 项新增检查：中断恢复拒绝被改动的文件、六类等权后按三个参考选择计算总体标准差、面积区间边界与实际决策指标。

## 2. 单组完整试跑

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\evaluate_multiscale.py --categories candle --shots 1 --seeds 0 --resume
```

会运行 448、672、448+672 三种方法，使用 candle 的全部测试图和原图像素标注。复用已验证的 Part 2 GPU 指标实现，报告 Image/Pixel AUROC、AUPRO(0.30)、实际校准 FPR/FNR、面积分组召回与资源开销。

448 还会核对原始校准分数、每张测试图异常图与分数，以及主指标。672 与融合组会核对校准与测试的 PCA mask 一致。无 feature cache，单 GPU 串行运行。

试跑用于检查完整流程，不用于挑选融合权重、分辨率、类别或是否报告某一方法。即使某个方法在 candle 上效果较差，也按预先固定计划继续完整比较。

输出在 `results/part3_multiscale_v1/`。结束后发给助手：

```powershell
Import-Csv results\part3_multiscale_v1\per_run.csv | Format-Table variant,category,shots,seed,image_auroc,pixel_auroc,pixel_aupro_030,fpr_calibrated,fnr_calibrated,tiny_recall -AutoSize
```

只有一个参考选择时，`summary.csv` 中三参考选择均值故意留空；请先看 `per_run.csv`。

## 3. 全量运行（试跑完成并检查后）

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\evaluate_multiscale.py --resume
```

默认六类 × 1/2/4/8-shot × seeds 0/1/2 × 三方法，共 216 组。会跳过已通过校验的完整组，试跑 3 组直接保留。为保持同一当前实现与计时协议，448 也重新测量，并与原 Part 2 结果核对。

## 中断与恢复

推理输出先写入独立完成记录，再做像素指标；若指标阶段中断，重跑同一命令可复用推理结果。若推理中断，会重做当前未完成组。代码、设置或完成文件校验失败时会停止，不会把不同协议混为一组。不要在运行中修改代码。

## 指标与资源解释

- 主指标按类别计算，六类等权平均，再对三个参考选择取均值和总体标准差。
- Tiny 总缺陷面积占原图 ≤0.1%；Small >0.1% 且 ≤1%；Larger >1%。空组记 null；某指标缺少类别时不制造六类总体值。
- 每方法、类别、shot、seed 使用相同的 20 张正常图重新计算 95th percentile 阈值。阈值不使用测试标签。
- `fnr_at_fpr05_test_roc` 仅为测试 ROC 的描述性工作点：在 FPR≤5% 的实际点中取最高 TPR，不插值。它不等于正常校准阈值能达到的实际 FPR。
- `image_f1_max`/`pixel_f1_max` 使用测试阈值扫描，只作描述指标。
- GPU 推理峰值与包含像素评估的峰值分开记录。bank MiB 仅计向量载荷，不代表整个 CPU 进程内存。
- 完整高分辨率 FAISS 搜索及原图像素评估可能比正常图试跑慢很多；不从 1-shot 校准耗时承诺完整 216 组耗时。
- cashew 正常校准中的部分几何有约 1.923% 高网格中心超出低尺度裁剪范围，使用已预先固定的 border replication；此行为作为方法边界处理披露，不按测试结果改变。

保留 Part 2 结果不变。每组保存参考/校准清单、异常 patch 图、PCA mask、预测、阈值、效率、面积明细和完成校验。当前阶段不自动制作论文图；待完整结果产生后统一比较固定案例。
