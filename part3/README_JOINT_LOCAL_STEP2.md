# 联合实验第二步：正常图建库和校准验证

日期：2026-11-24。状态：入口已编写，等待用户在 VS Code 执行；本次未运行测试或 GPU 验证，不表示验证已通过。

## 范围

- 只读 train/good 图片，不读测试图或 GT，不训练模型。
- 原有 20 张正常校准图，独立计算 95th percentile 阈值；原参考选择、旋转增强、PCA、FAISS L2/2、top-1% 与原图平滑流程不变。
- 1-shot seed 0：六类 × 六方法 = 36 组。其中 12 组是两个新方法，24 组是旧方法；另外调用旧提取路径重新建库和校准，完成 24 次独立路径回归。
- 旧路径回归检查 score、threshold、mask、bank 大小和阈值决策；single448 额外对照已保存的 Part 2 校准结果。绝对容差 1e-5；容差内的决策翻转也报错。
- 8-shot seed 0：六类 × 两个新方法 = 12 组，检查 bank 大小、配对 mask、CPU RSS、GPU allocated/reserved、建库与查询耗时。
- 8-shot 必须使用已通过且来源、代码、环境一致的 1-shot 验证。现有实验文件不修改。
- 无特征缓存。CPU RSS 每 25 ms 采样，是进程驻留内存观测下界，不是精确峰值；包括模型、分配器保留和其他进程内数据。bank MiB 只表示特征载荷。GPU 建库和校准峰值分开记录；时间仅用于资源诊断，不作为正式六方法 benchmark。

## 本地 PowerShell：先执行 CPU 检查

```powershell
Set-Location 'D:\cv project2'
$env:PYTHONIOENCODING = 'utf-8'
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_joint*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Feature tests failed' }
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_validate_joint.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Validation guard tests failed' }
```

## 再执行 1-shot

关闭其他 GPU 任务后执行。首次运行没有结果时使用下方命令；不要先跑 8-shot。

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\validate_joint.py --shots 1 --output results/part3_joint_validation_1shot_v1
if ($LASTEXITCODE -ne 0) { throw '1-shot validation failed; inspect the first error' }
Get-Content -Encoding utf8 results/part3_joint_validation_1shot_v1/validation.json
Import-Csv results/part3_joint_validation_1shot_v1/summary.csv | Format-Table category,variant,mean_normal_inference_ms,memory_bank_mib,bank_sampled_peak_rss_mib,bank_gpu_allocated_mib,calibration_gpu_allocated_mib -AutoSize
```

预期 `status: PASS`、`completed_runs: 36`、`old_path_regressions: 24`、`test_images_read: 0`。这只是预期，不是已执行结果。

先审查此阶段资源与回归结果，再进入 8-shot。

## 后续 8-shot 指令

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\validate_joint.py --shots 8 --prerequisite results/part3_joint_validation_1shot_v1 --output results/part3_joint_validation_8shot_v1
if ($LASTEXITCODE -ne 0) { throw '8-shot validation failed; inspect the first error' }
Get-Content -Encoding utf8 results/part3_joint_validation_8shot_v1/validation.json
Import-Csv results/part3_joint_validation_8shot_v1/summary.csv | Format-Table category,variant,mean_normal_inference_ms,memory_bank_mib,bank_sampled_peak_rss_mib,bank_gpu_allocated_mib,calibration_gpu_allocated_mib -AutoSize
```

预期 12 组 PASS；不得从正常图验证推断 AUROC、tiny 召回、FPR 或正式像素评价显存。

## 中断与故障

无代码/数据/环境变化时，在原命令后加 `--resume`。完整组先核对 SHA256 后跳过，未完成组重新执行。不要删除旧结果。源码、模型、数据或环境改变会拒绝续跑，需选择新的输出目录；受影响的 1-shot 必须重验，8-shot 的 prerequisite 也要指向新目录。

发生 score、mask、decision 或指纹错误时保留第一段完整报错，不要扩大容差。若显存不足、内存不足或运行明显过慢，保留已完成组和资源输出，先定位资源瓶颈。

正式 144 组实验、缓存一致性和正式 benchmark 仍待后续实现，本文件不提供尚不存在的正式评估命令。
