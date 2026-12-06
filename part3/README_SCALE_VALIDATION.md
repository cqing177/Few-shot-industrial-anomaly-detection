# Part 3：多尺度实现验证

当前只准备代码，尚未运行本阶段单元检查或模型实验。由用户在 VS Code PowerShell 执行。

## 第一条：CPU 几何与融合检查

```powershell
Set-Location 'D:\cv project2'
$env:PYTHONIOENCODING = 'utf-8'
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_multiscale.py' -v
```

共 6 个测试，覆盖非方形输入的 resize/crop、同网格恒等映射、原图坐标线性场的跨尺度映射、融合归一化、非法输入，以及非连续特征经过组装后能被 FAISS 归一化、建库和检索。测试不加载模型或数据、不使用 GPU。看到 `OK` 后再运行下一条；若失败，保留完整错误。

2026-11-23 修复：对齐输出、融合输出与最终记忆库显式转成 C-contiguous float32，解决融合分支 `faiss.normalize_L2` 报错。只修正内存布局，不改变等权融合定义。已失败的 v1 目录保留，使用下方 v2 命令重跑。本次修复后的测试与推理由用户执行，尚未由助手验证通过。

## 第二条：正常图验证

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\validate_multiscale.py
```

六类 × 3 种方法，共 18 组；仅 1-shot、seed 0，每组使用原来的 1 张参考图（8 个旋转）与 20 张正常校准图。不读取测试图或 GT。不训练 backbone，不加载第二份模型权重。单独运行，避免同时启动其他 GPU 实验影响资源测量。

- `single448`：原尺度基线，全部正常校准分数必须在 1e-6 绝对容差内复现 Part 2。
- `single672`：672 单尺度。
- `fused448_672`：448 特征按原图坐标插值到 672 patch 中心，两个分支分别归一化、等权平均后再归一化。
- 672 与融合组的每张校准图必须具有相同 PCA 掩膜。

预处理保持原来的短边 resize 与右/下裁剪。跨尺度对齐使用裁剪前的 resize 尺寸计算原图坐标，不直接拉伸网格。低分辨率特征中心覆盖范围外使用边界复制；`geometry.json` 记录使用边界复制的比例，以及高分辨率 patch 中心超出低分辨率裁剪区域的比例。边界复制规则固定，不按测试图调参。

PCA 使用未融合、未做逐 patch L2 归一化的最后层原始特征。参考图不做 masking。FAISS CPU 搜索、top 1% 聚合、20 张正常校准图的 95th percentile 协议均沿用原定义。

## 输出与通过标准

默认输出 `results/part3_scale_validation_v1/`：

- `protocol.json`：本阶段完整设置、参考/校准清单、代码校验和。
- `summary.csv`：18 组正常图推理时间、bank 大小、GPU 峰值和阈值。
- `validation.json`：只有全部完成并通过复现与掩膜检查，才生成 `status: PASS`。
- 各类别/方法子目录：校准 CSV、patch/mask 数组、几何信息及单组结果。

计时包含图像读取、预处理、特征提取、融合、PCA、FAISS、聚合及原图异常图生成；不含保存和建库。先用参考图预热 5 次。bank 大小为实际向量载荷，不等于整个进程 CPU 内存。此阶段耗时来自正常校准图，不是最终测试集性能。

不会自动覆盖已有非空输出。需要重跑时保留旧结果，指定新目录：

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\validate_multiscale.py --output results\part3_scale_validation_v2
```

运行后发送终端末尾的 `COMPLETE` 行，以及以下输出：

```powershell
Get-Content -Encoding UTF8 results\part3_scale_validation_v1\validation.json
Import-Csv results\part3_scale_validation_v1\summary.csv | Format-Table category,variant,mean_normal_inference_ms,memory_bank_mib,peak_gpu_allocated_mib -AutoSize
```

若报错或显存不足，停止并发送完整报错，不要自行改精度、分辨率、掩膜或模型。当前尚无本阶段实测结果，不应声称提升了 AUROC、召回率或误报率；也不能把 1-shot 资源测量推广到 8-shot。
