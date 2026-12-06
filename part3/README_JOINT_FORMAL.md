# 联合实验：正式评估入口

日期：2026-11-24。正常验证已由用户运行：1-shot 36 组 + 24 次旧路径回归通过；8-shot 两个新方法共 12 组通过。
本阶段新增入口与 CPU 测试已编写；助手未执行测试或 GPU 实验，等待用户在 VS Code 运行。

## 固定实验范围

- 新方法：ml6912_672（M672）、ml6912_448_672（J）。
- 六类 × 1/2/4/8-shot × seeds 0/1/2 × 两方法 = 144 组。先导组属于该完整计划，不另计。
- 沿用现有 JointExtractor、原 memory bank/旋转增强、FAISS、PCA、top-1%、正常图校准与原图像素评价。
- 每组全测试图：Image AUROC、Pixel AUROC、AUPRO@0.30、正常校准 FPR/FNR、tiny/small/larger 召回等。
- 复用原参考文件与 20 张校准图。每组独立阈值，不按测试成绩调整层、尺度、权重或阈值。
- 与已有 S（fused448_672）逐文件核对 calibration/test PCA masks 及 bank 大小。只读旧结果，不重算旧方法。
- 对 1/8-shot seed 0，额外检查正式入口的校准分数、阈值、mask、决策与已通过的正常验证一致。
- 不启用特征缓存，因此不存在缓存/非缓存混用。完整运行时间还取决于 FAISS 与像素指标，不能只按正常图推理估计。
- 本次资源记录是运行诊断，不替代同设备六方法正式 benchmark。已有其他 GPU 结果的绝对时间不直接混比。

## 1. 本地 CPU 检查

```powershell
Set-Location 'D:\cv project2'
$env:PYTHONIOENCODING = 'utf-8'
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_evaluate_joint.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Formal runner CPU tests failed' }
```

预期 7 个测试 OK，包括 144 组固定清单、契约篡改、推理恢复、损坏/漏封存文件、mask/bank 配对和六类宏平均。尚未实际运行，OK 是预期结果。

## 2. 两组完整先导评估

关闭其他 GPU 实验，避免计时与显存干扰。

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\evaluate_joint.py --categories candle --shots 1 --seeds 0 --resume
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed; keep output and inspect the first error' }
Get-Content -Encoding utf8 results/part3_joint_v1/progress.json
Import-Csv results/part3_joint_v1/per_run.csv |
    Format-List variant,category,shots,seed,image_auroc,pixel_auroc,pixel_aupro_030,fpr_calibrated,fnr_calibrated,tiny_recall,mean_inference_ms,memory_bank_mib,evaluation_peak_gpu_allocated_mib,inference_stage_wall_seconds,evaluation_wall_seconds,paired_scale_mask_and_bank_check
```

预期完成 2/144，`progress.json` 中 `status` 为 `PARTIAL`，这是正确状态。先导期间会执行两次逐图 pixel pass，不是重复执行整个实验。
正常验证未读异常图；这两组会首次运行新方法的全测试/GT 评价。检查技术与资源问题，不凭 candle 成绩挑方法或取消其余组。

## 3. 技术检查通过后全量运行

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\evaluate_joint.py --resume
```

默认按 shot、类别、seed、方法顺序执行全部 144 组，已有完整两组核验后跳过。不需要删除或移动先导结果。
也可分 shot 执行，例如 `--shots 1 --resume`；范围仍固定为全部 shots，子集参数只影响本次调度。
全量结束预期 `progress.json` 为 `COMPLETE`、`completed_runs: 144`。

## 保存与恢复

- 默认输出 `results/part3_joint_v1`，不写入原基线/多尺度/多层结果。
- 每组保存 manifest、calibration.csv、独立 threshold、正常校准 patch maps、test patch maps/keep masks、逐图预测、面积分组、指标和 SHA256 完成记录。
- 保存几何相关字段：原图尺寸、patch 网格、插值边界比例；预处理由冻结代码、448/672 尺度与原图尺寸确定。
- `inference_complete.json` 允许指标阶段失败后跳过已完成推理；`complete.json` 允许整组恢复。未完成推理从该组重做。
- `--resume` 校验所有已封存输出；损坏文件、改动后的代码/环境或协议不兼容会停止。不得自动放宽容差或混用输出。
- `per_run.csv` 是已完成组；`summary.csv` 按每 shot、每类/六类宏平均、三个 seeds 的均值及总体标准差。未齐三 seed 留空，不把部分结果当总结果。
- 推理、建库、校准与像素评估耗时/显存分开；RSS 是 25 ms 采样值，不是准确的 OS 峰值。峰值包含当时进程中的常驻模型，不能当模型纯增量开销。

保持电脑供电并避免自动睡眠。若 pixel 评价显存不足或源 mask 不一致，保留完整报错和现有输出；不要删测试图或改评价分辨率绕过。

全部完成后再生成六配置对照、按 shot/seed 配对差值、固定五例与误报转移分析。同设备效率补测单独进行。
