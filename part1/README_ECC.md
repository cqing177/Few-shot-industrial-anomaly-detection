# Part 1 可选扩展：ECC 全局对齐

保留 `baseline.py`、`experiment.py` 和原始 `results/part1_gpu` 不变。
新增 `baseline_ecc.py`、`experiment_ecc.py`、`alignment.py`。原始指标代码 `gpu_metrics.py` 共用。

## 方法

对每张正常模板估计从待测图坐标到模板坐标的 ECC 欧氏变换，用 inverse warp 将模板映射到待测图。
仅允许全局平移/旋转；不改变待测图片与真实掩码的坐标，不做局部形变。
每个参考图先对齐，再按全图平均 RGB 绝对差选择最近模板，后续差分/平滑/top-1% 聚合与原始版本相同。

固定参数（正式测试前确定，不根据测试成绩挑选）：

- 输入空间变换与原版本相同，短边 448。
- ECC 在半分辨率灰度图上估计；100 次迭代上限，epsilon=1e-5，gaussFiltSize=5。
- 最大旋转 15 度；x/y 平移不超过各边长的 15%；有效重叠至少 80%。
- ECC 报错、不收敛、非有限变换、超出上述范围，或全图 RGB MAE 没有下降时，回退到原模板。
- 变换后无有效来源的边界像素使用未对齐模板的像素；不删去这些测试像素，也不将其异常分数归零。
- 每组重新使用同一批 20 张正常校准图确定第 95 百分位阈值；不复用无对齐版本的阈值数值。

ECC/warp 由 OpenCV CPU 实现，CPU 线程固定 2；差分与指标计算保持 GPU。计时包含 ECC 和传输开销。
因此这是同一台机器/同一 GPU 上的 CPU+GPU 混合方法，不声称 ECC 全程在 GPU 执行。
官方 API 文档：https://docs.opencv.org/4.x/dc/d6b/group__video__track.html

## 运行

在项目根目录运行：

```powershell
python -u part1/baseline_ecc.py --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --device cuda:0 --output results/part1_ecc --resume
```

此版本会逐组核对与 `results/part1_gpu` 的参考/校准清单完全相同。不允许覆盖原始结果目录。
结果中的 `predictions.csv` 附带各模板的 ECC 状态、变换、重叠率、变换前后差异及失败原因。
`metrics.json` 汇总对齐成功/回退次数。失败图仍参与所有指标计算。

完成后运行：

```powershell
python part1/compare_alignment.py
```

输出 `results/part1_ecc_comparison`，包含全部 72 组成对结果、每类及六类均值/标准差、百分点差值、速度及校验报告。

## 解释范围

这是观察无对齐基线失败后提出的独立消融实验，报告需披露这一点；不是通过反复观察测试成绩调参。
全局对齐无法纠正每个独立物体的不同位移，也可能在明显缺陷或弱纹理情况下失败。
不能预先保证指标提高；无论结果如何都保留并报告固定版本结果。
它属于 Part 1 的可选扩展，不替代 Part 3 对 AnomalyDINO 的改进。
