# 联合实验：本地第一步

日期：2026-11-24。第一步已完成：环境/源文件检查、联合特征实现、CPU 测试和真实 GPU 特征回归。

## 已完成检查

- 使用项目现有 `.venv-part2`；PyTorch 2.13.0+cu126，RTX 4060 Laptop GPU，约 8 GiB 显存。
- 六类原参考/校准 manifest、正常图内容、DINOv2 权重和原始代码指纹检查通过。
- `test_joint_features.py` 的 8 项 CPU 测试通过。
- 六类各使用 1-shot seed 0 的首张参考图和首张正常校准图，共 12 张正常训练图。
- 六种配置共 72 次真实特征检查通过；四个旧配置的特征与原始末层输出回归最大绝对差异均为 0。
- 对应高尺度方法使用相同 672 原始末层和相同 PCA keep mask；448 两法的 mask 也一致。
- 没有读取测试图、缺陷标签或 ground-truth masks，没有建 bank、计算校准阈值或评价 AUROC。
- 诊断过程 GPU allocated 峰值约 173.41 MiB，只适用于当前特征检查，不能作为正式推理/建库/像素评价峰值。

## 新增代码

- `joint_features.py`：支持 single448、single672、fused448_672、ml6912、ml6912_672、ml6912_448_672；共享一个冻结模型。
- `test_joint_features.py`：旧方法回归、层索引、前向次数、掩膜来源、归一化、内存格式、异常输入检查。
- `check_joint_local.py`：默认仅做正常源文件预检；加 `--feature-smoke` 才加载模型进行真实特征检查。
- 报告：`results/part3_joint_feature_check_v1/check.json`。

已有实验代码与结果未改动。联合正式评估入口、完整正常校准验证、特征缓存和效率 benchmark 尚未实现。

## 复现命令（本次已执行，无需立即重复）

```powershell
Set-Location 'D:\cv project2'
$env:PYTHONIOENCODING = 'utf-8'
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_joint_features.py' -v
& '.\.venv-part2\Scripts\python.exe' part3\check_joint_local.py
```

复查真实模型时可不写报告，避免覆盖现有结果：

```powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\check_joint_local.py --feature-smoke
```

需要另存报告则增加新的空目录，例如 `--output results/part3_joint_feature_check_v2`。程序拒绝覆盖非空目录。不下载模型或安装依赖。

## 下一步：正常图建库和校准验证

先为新方法接入原 memory bank、原参考旋转增强、CPU FAISS、top-1% 聚合、正常校准和原图热图流程，再进行：

1. 六类 × 1-shot × seed 0 × 两个新方法 = 12 组；每组用原参考及全部 20 张正常校准图。
2. 对旧配置复现保存的正常分数和阈值，检查 mask 一致性；预设 1e-5 容差不因结果自动放宽。
3. 六类 × 8-shot × seed 0 × 两个新方法，再验证 12 组正常流程，检查建库 RAM、查询时间和 GPU 峰值。
4. 上述验证通过后再准备 144 组正式入口与可恢复执行。

全部在本地顺序运行，避免多个 GPU 进程干扰计时或显存测量。D 盘预检时约 46.8 GiB 可用；当前阶段没有建立特征缓存。正式缓存方案须先估算容量，不预先保存全部尺度/层特征。

特征一致不代表异常图分数、校准阈值或准确率已经验证。第一步通过也不保证 8-shot、完整像素评价的资源需求。
