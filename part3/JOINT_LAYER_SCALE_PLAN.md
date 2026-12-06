# Part 3 Direction A：多层与多尺度联合实验方案

日期：2026-11-24。状态：方案；尚未实现或运行联合实验。

## 1. 研究问题与现有证据

研究问题：冻结 DINOv2、复用相同正常参考与校准协议时，第 6/9/12 层融合与 448/672 双尺度融合的结合，能否改善异常排序、提高微小缺陷图像召回，并避免增加正常图误报？相比高分辨率多层方案，额外的 448 分支是否有价值？

把本轮作为 Direction A 的后续探索，围绕“微小缺陷局部响应未转化为可靠的图像级报警”这一失败模式。多层、多尺度和联合方案是同一特征融合研究的组件对照。本轮不同时修改掩膜、图像评分、阈值规则，也不添加合成缺陷、可学习 head 或 bank 压缩。

已核对本地汇总与既有审计记录。下表为 1-shot、六类等权宏平均再对三个参考选择取均值，单位 %；正式报告仍覆盖全部 shots。

| 方法 | Image AUROC | tiny 图像召回 | 正常图 FPR |
|---|---:|---:|---:|
| B448：末层，448 | 94.608 | 70.452 | 13.556 |
| M448：6/9/12 层，448 | 94.180 | 69.412 | 12.167 |
| B672：末层，672 | 94.968 | 75.762 | 16.296 |
| S：末层，448+672 | 95.418 | 68.871 | 13.204 |

全部 1/2/4/8-shot 的既有结果中，B672 相比 B448 提高 tiny 召回，但 FPR 同时增加；S 提高 Image AUROC，但 tiny 召回未提高；M448 没有稳定收益。因此不能预设组合必然更好。

已有 fryum/test/bad/031.JPG 案例中，B448/M448 的最高分 patch 均与缺陷重叠，PCA 保留缺陷，但 top-1% 图像分数低于阈值。不能把所有漏检归因为分辨率或掩膜，也不能由此断言只改聚合就能解决问题。本轮保持聚合不变。

## 2. 教师要求与公平比较

依据项目 PDF 第 2–4 页。

| 要求 | 本轮执行 |
|---|---|
| ONE justified improvement，冻结 backbone | 延续 Direction A 特征融合；其他方向不并入 |
| 与 unchanged Part 2 比较 | 保留官方 dinov2_vits14、448、agnostic 的 B448；课程总表保留 Part 1 模板基线 |
| 相同分辨率、预处理、数据划分、评估代码 | B448 vs M448、B672 vs M672、S vs J 分别使用相同输入尺度；跨尺度结果单列为分辨率/额外计算消融 |
| 六类 VisA official 1cls；全部测试图与 GT | candle、capsules、cashew、chewinggum、fryum、pipe_fryum；不删类、不删图 |
| 1/2/4/8-shot，seeds 0/1/2，复用参考文件名 | 读取原 manifest，不重新抽样 |
| 排序前 20 张正常训练图只供 demo 校准 | 排除出参考选择，不入 bank、不拟合模型；每个 variant/category/shot/seed 重算 95th percentile |
| Image AUROC 主指标；Pixel AUROC 必报 | 使用原始分数；像素评价包含正常图全零 GT；类别内计算再六类等权 |
| 三 seeds 均值与标准差 | 每个 shot 单列；沿用 ddof=0 并注明，另给逐 seed 配对差值 |
| 同设备时延和 GPU 峰值，五个困难案例 | 统一补测六配置，保留五例并解释实际失败 |
| 测试标签仅作最终评价 | 层、尺度、权重、评分、阈值规则先固定，不按首批测试成绩改方案 |

PDF 同时允许尺度方向并要求相同分辨率比较。最保守的报告方式：保留已有 448 同分辨率比较作为严格课程对照，把联合方法作为具有匹配尺度对照的扩展。J vs B448 只能说明系统总体收益和资源代价，不能称为相同分辨率、相同计算预算下的纯算法收益。

## 3. 六配置矩阵，只新增两个方法

| 特征 | 448 | 672 | 448+672，输出至 672 网格 |
|---|---|---|---|
| 第 12 层 | B448，已完成 | B672，已完成 | S，已完成 |
| 第 6/9/12 层等权融合 | M448，已完成 | **M672，新增** | **J，新增** |

对应旧 ID：B448=single448/b12；B672=single672；S=fused448_672；M448=ml6912。新 ID 建议 ml6912_672、ml6912_448_672。

每种新增方法 6 类 × 4 shots × 3 seeds = 72 组，合计 **144 组新增正式实验**。完整矩阵 432 组，已有 288 组在核对协议后可复用。此前 L6/L9 的 36 组 1-shot 保留为补充，不再扩展到 672。

| 对照 | 回答的问题 |
|---|---|
| J − S（首要组件比较） | 相同双尺度输入，加入多层有无收益？ |
| J − M672 | 高分辨率多层之外，额外 448 分支是否值得？ |
| M672 − B672 | 相同 672 输入，多层是否有效？ |
| J − B448 | 相对原课程系统的总体收益和成本？ |

辅助对照 M448−B448 与 M672−M448 分别描述 448 下层融合及多层条件下分辨率变化的影响。

若讨论协同，在每个 category/shot/seed 上计算描述性交互：I=(J−S)−(M672−B672)。AUROC/召回的正值表示观测到正向交互，FPR 则负值更好。分别给各 shot 均值与三个 seed 值，不凭 n=3 宣称显著或普遍协同。J 超过 B448 本身不能证明协同。

## 4. 固定融合方法

模型、权重和源码版本沿用旧实验：ViT-S/14，eval、所有参数冻结、float32，同 attention/TF32 设置。层 6/9/12 对应索引 [5,8,11]。每个尺度调用一次 get_intermediate_layers(x,n=[5,8,11],norm=True)。norm=True 为模型 LayerNorm，不是下面另行执行的 L2 归一化。参考官方接口，但不升级实际运行的本地版本。

令 N(v)=v/max(||v||₂,ε)，F(s,l,p) 是尺度 s、层 l、位置 p 的特征。

尺度内：G_s(p)=N([N(F(s,6,p))+N(F(s,9,p))+N(F(s,12,p))]/3)。

M672 用 G_672。J 先对齐低尺度，再执行：Z(p)=N([N(Align(G_448)(p))+G_672(p)]/2)。

固定层权重各 1/3、尺度权重各 1/2；最终 384 维，一个融合 bank，不试多 bank、分数融合或可学习权重。

实现必须固定：

- agnostic 为等比例短边 resize，按旧实现裁剪至 patch 整数倍；448/672 不是强制正方形。
- 复用现有 align_features 的原图坐标映射、bilinear、align_corners=False、border replication，记录超出低尺度裁剪范围的比例；不能简单按网格大小 resize。
- 插值与 L2 顺序不可交换。单层双尺度回归必须维持旧 S 的 raw low 先插值再归一化；新多层分支严格按上述公式。不能为了统一代码悄悄改变旧方法。
- 参考及原有 8 个旋转增强、校准、测试使用完全一致的提取流程；CPU FAISS、2 线程、最近邻距离、top-1% 聚合、平滑和原图评价不变。
- 448 方法 PCA 来自 448 原始末层；B672/M672/S/J 的 PCA 均来自 672 原始末层，逐图 keep mask 应一致。raw 指未经新增 L2 或融合的模型输出。
- 保留 reference masking 关闭、原类别 mask 开关与 PCA 处理；不把融合特征传给 PCA。
- 每个新方法独立建库、校准；不可继承旧阈值。输出 finite、C-contiguous float32，退化向量显式报错。

J 每张查询两次 backbone 前向，每次提取三层，不是六次。相同高尺度网格和参考增强下，J/M672/S/B672 的最终 bank patch 数和特征载荷一致；中间张量显存和耗时不保证一致。

## 5. 评价与判读

正式表覆盖六类、四 shots、三个 seeds：Image AUROC、Pixel AUROC、AUPRO@0.30、正常校准下 FPR/FNR、tiny 图像召回，以及成本。原始分数不能逐图 min–max 后计算 AUROC。

Tiny 为 GT 缺陷总面积/原图面积 ≤0.001，Small 为 (0.001,0.01]，Larger 为 >0.01；这是按图分组，不是单个缺陷连通区域尺寸。tiny 样本数依上述类别顺序为 37/39/38/6/36/39，共 195 张不同图。主结果是六类宏平均，pooled 计数另外列；chewinggum 仅 6 张，给出原始命中数。三 seeds 重复使用测试图，不是独立测试集。

| 结果 | 应如何解释 |
|---|---|
| AUROC 升，tiny 召回未升 | 排序改善，目标漏检模式未解决 |
| tiny 升，FPR 也升 | 召回与误报的取舍 |
| J 优于 B448，不优于 M672 | 未证明额外双尺度分支有价值，需报告多出的成本 |
| J 相比 S 提高 tiny、FPR 不增、AUROC 不降 | 支持该比较/协议下的联合收益，仍检查类别和 seed 一致性 |
| J 相比 S 和 M672 均有上述方向，且多数 shot/seed 一致 | 更有力的组合证据；仍非独立未见测试集确认 |
| 无提升或变差 | 完整报告受控负结果和失败分析，符合课程要求 |

20 张校准图的 95th percentile 不保证实际测试 FPR=5%。旧实验实际 FPR 约 12%–19%，必须报告实际值。test-ROC FNR@FPR≤5% 可作为描述性补充，不是部署阈值保证，不用来选阈值。

## 6. 背景误报与固定五例

正常图 FPR 不是背景区域 FPR；缺陷 GT 的补集也不是物体背景。默认报告完整正常 FPR + 背景响应定性审查，没有独立背景标注时不宣称严格背景误报率下降。

固定 1-shot、seed 0 展示五例，并给全部 seeds 的决策表：

1. fryum/test/bad/031.JPG
2. candle/test/bad/051.JPG
3. cashew/test/bad/055.JPG
4. capsules/test/bad/066.JPG（非 tiny，其他困难模式）
5. candle/test/good/0306.JPG

图中包含原图、GT、各尺度 keep mask、B448/S/M672/J 热图、同位置局部放大、score、threshold、OK/NG。使用固定色标；颜色和绝对分数不能跨特征空间直接当异常概率。

诊断 GT 对应 patch 是否保留、最佳 GT patch 排名、top-k 中 GT 相交数量/占比、实际 k、score−threshold。分辨率上升时 top-1% 的 k 也增加，不能仅凭缺陷占更多 patch 推定召回提高。

对 J vs S 和 J vs M672，分别汇总全六类、1-shot、三个 seeds 的纠正/新增/共同误报，审查完整误报并集中的背景/产品/边界/不确定位置，不只展示成功图。审查只用于最终分析，不回调方法。

如要严格背景 FPR，须在运行前另定独立物体背景标注与像素阈值协议；不从 PCA mask 或缺陷 GT 补集伪造背景真值。本轮默认不加这项标注工程。

## 7. 执行顺序

### A. 实现和回归

新增独立联合提取、正常图验证、正式评价、分析模块，输出 results/part3_joint_v1；旧代码与结果不覆盖。这些入口尚未实现，因此本方案不提供虚构可运行命令。

回归四种旧配置 B448/B672/S/M448：原 manifest 一致；正常图特征、分数、阈值预设数值容差 1e-5；mask 一致；决策差异必须定位，不静默通过。检查层索引、插值归一化顺序、reference/query 一致性、bank 大小、恢复执行契约、缓存/非缓存等价性。

### B. 正常图验证

六类 × 1-shot × seed 0 × 两新法 = 12 组，用原参考及各 20 张校准图，不读异常测试标签。再用六类 × 8-shot × seed 0 × 两新法 = 12 组，检查高 shot 的建库 RAM、查询时间与 GPU 峰值。四种旧配置的正常图回归额外计数。

只因实现错误、资源不足、数据损坏停止；技术修复后更新契约并重复受影响检查。不因某类别成绩差删类、调层或调权重。

### C. 正式实验

完成全部 144 组，可按 shot 分批但事先固定全范围。中间成绩不用于挑方案或决定是否报告。每组全部测试图和 GT。

可缓存冻结特征以减少跨 shot/seed 重复前向；key 包含图像内容、增强、预处理几何、层、模型/代码指纹、精度；先验证与直接推理一致。缓存只用于准确率流水线，计时关闭缓存。

保留 manifest、校准分数/阈值、predictions、patch maps、keep masks、几何、metrics、建库/校准/推理/评价分项时间、bank 载荷、GPU 峰值、完成文件 SHA256。不同特征空间不能混用 bank 或阈值。

### D. 同设备效率补测

旧多尺度在 RTX 4060 Laptop，多层在 RTX A6000，历史绝对耗时不能直接比较。选择同一设备统一补测六配置。

默认 benchmark：六类 × 四 shots，seed 0，每类固定文件名排序前 20 张正常测试图；5 次预热、3 次重复、交替方法顺序。仅测资源，不按其标签调方法。标明固定子集范围，不冒充全测试平均；也可用全测试图统一计时替代。

计时包括读图、预处理、backbone、融合、PCA、CPU FAISS、原图热图和平滑，GPU 同步；排除 bank、校准、保存和指标评价。建库与峰值另报；CPU bank MiB 不等于总 RAM；推理和指标评价 GPU 峰值分开。CPU/FAISS 线程沿用 2。

不训练。144 是正式效果组数，验证和 benchmark 另计。先用正常图验证测时间与资源，再给运行时长范围；高分辨率增加 query 与 bank patch 数，CPU 最近邻可能占主导，不能只按多一次前向估时。

## 8. 报告和透明性

六方法总表、配对消融、五例与误报转移表形成统一故事。保留每类/seed 结果，不能仅报告跨 shots 一个平均数。遵守整体 CVPR 6–8 页，详表放仓库或补充材料。

旧测试结果已看过，本轮应标为后续探索；预先固定本轮参数并不使该测试集成为独立验证。不得遍历层、权重、top-k 后只报告测试最佳版本。负结果也满足 Part 3，研究目的不是保证获得提升。

最终仍需 Part 1 模板、unchanged AnomalyDINO、Direction A 对比，公开 GitHub/README、规定参考文献、score/OK-NG/heatmap demo 和 anomaly_demo.zip。新法若不好，不强行替换 demo。

## 9. 核对来源

- D:/cv project2/Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf，全文 5 页，重点第 2–4 页。
- results/part3_multilayer_analysis_v1/layer_vs_scale_accuracy.csv、audit.json。
- results/part3_multilayer_visual_v1/VISUAL_FINDINGS.md。
- results/part3_multiscale_v1/experiment.json。
- server_backup_multilayer/results/part3_multilayer_v1/experiment.json。
- part3/multilayer.py、part3/multiscale.py 及既有实验计划/评估说明。
- 官方接口：https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py 。

本次只制定方案并核对文件与汇总，未重新执行旧审计器、GPU 实验或全量像素指标计算。
