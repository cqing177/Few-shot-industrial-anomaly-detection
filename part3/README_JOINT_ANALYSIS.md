# 联合实验：离线分析与固定案例

状态：已编写，等待用户执行。助手本轮未启动 CPU 测试、分析脚本或模型推理。

本脚本只读现有完成结果，使用 CPU 核对并生成派生分析，不训练或加载 DINOv2，不更改阈值、参数、原始结果。

## 运行

```powershell
Set-Location 'D:\cv project2'
$env:PYTHONIOENCODING = 'utf-8'
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_analyze_joint.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic geometry checks failed' }
& '.\.venv-part2\Scripts\python.exe' -u part3\analyze_joint_results.py --normal-gallery
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed; preserve output and send the full error' }
Get-Content -Encoding utf8 results/part3_joint_analysis_v1/audit.json
```

预期 3 个 CPU 测试 OK；分析成功时 audit.status 为 PASS、runs 为 432、new_joint_runs 为 144、fixed_case_rows 为 90。

432 指六方法 × 六类 × 四 shots × 三 seeds，是现有结果核对数量，不是新跑 432 组实验。旧 L6/L9 单层消融不包含在六方法矩阵中。

`--normal-gallery` 渲染所有 1-shot、三 seed 的正常误报并集；图册生成可能比 CSV 汇总慢。省略此参数仍生成完整误报清单、固定五例和汇总图，但不生成误报图册。

## 产物

- REPORT_CN.md：六方法每 shot 均值 ± 总体标准差、配对比较和解释边界。
- six_methods_per_run.csv、macro_by_seed.csv、macro_mean_std.csv：全部 432 组及汇总。
- paired_changes_pp.csv、paired_macro_by_seed_pp.csv、category_changes_pp.csv：逐组、逐 seed、逐类别每 shot 差值。
- descriptive_interaction_pp.csv：(J−S)−(M672−B672)，仅描述性交互，不是显著性检验。
- six_method_overview.png：Image AUROC、Pixel AUROC、tiny 召回、正常 FPR 随 shot 的变化。
- fixed_cases.pdf 与 fixed_cases/*.png：预先固定五例，原图、GT、448/672 mask、B448/S/M672/J 热图与同位置局部放大。
- fixed_case_diagnostics.csv：五例 × 六方法 × 三 seed = 90 行，包括分数、阈值、margin、GT 保留比例、最佳 GT patch 排名、top-k 相交数。
- normal_transitions.csv、normal_union.csv：J 相对 S/M672 的纠正、新增、共同误报；包括六类与三个 seeds，区域标签为 unannotated。
- normal_gallery.html、normal_union/*.jpg：启用选项时生成全部正常误报并集图册，原图与 S/M672/J 同一色标显示。
- audit.json：结果与数据身份、核对范围、脚本指纹和限制。

## 核对范围与解释

核验六方法各组完成文件的哈希、共同源协议、参考/校准清单、阈值和 mask；在 CPU 重算 Image AUROC、FPR/FNR、真实 GT 面积分组和组内召回。Pixel AUROC/AUPRO 使用哈希核验后的既有指标，不再次计算原图像素指标。

同 shot 内先六类等权再三个 seeds 平均，ddof=0。三 seed 共用测试图，不能视为独立样本。时间不跨设备比较；同设备效率补测尚待完成。

热图统一 0–0.5 色标；距离不是异常概率，跨特征空间的绝对颜色不能单独用来证明优劣。GT 与 patch 相交不是像素定位正确率。

完整误报图册供后续人工审查，脚本不自动断言背景/产品/边界原因；正常 FPR 不等于背景 FPR。不能将 PCA mask 或缺陷 GT 补集当作物体背景标注。

如目录已存在且非空，脚本会停止以保护结果。重跑时使用新的 `--output results/part3_joint_analysis_v2`，不删除旧结果。

完成后把 audit.json 输出发回；随后可读取报告和图像进行类别/案例解释，不需要再次执行模型。
