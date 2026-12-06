# Part 1：模板差分基线（Windows）

从项目根目录 `D:\cv project2` 运行下列命令。当前电脑已有 CUDA 版 PyTorch 及依赖，不需要重装。默认使用 cuda:0（RTX 4060 Laptop GPU），没有可用 CUDA 时直接报错，不自动退回 CPU。
新环境可用 `python -m pip install -r part1/requirements.txt`。

## 1. 数据准备

数据来源：https://github.com/amazon-science/spot-diff （VisA / ECCV 2022）。
官方压缩包：https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar

原始数据解压到 `data/VisA` 后，使用官方脚本：

```powershell
python external/spot-diff-main/utils/prepare_data.py --split-type 1cls --data-folder data/VisA --save-folder data/VisA_pytorch --split-file external/spot-diff-main/split_csv/1cls.csv
```

官方脚本整理 12 类；本项目只评估要求的六类。

## 2. 先跑一次

```powershell
python part1/baseline.py --categories candle --shots 1 --seeds 0
```

该命令使用 candle 的全部测试图，非仅几个样例。结果写入 `results/part1/candle/1shot_seed0`。

- `manifest.json`：20 张校准图及参考图片路径。
- `config.json`：图像判定阈值、显示阈值、算法与评估约定。
- `calibration.csv`：仅正常校准图片的分数。
- `predictions.csv`：每张测试图的分数、判定、最近模板、时间。
- `metrics.json`：image AUROC/AP、pixel AUROC/AP/AUPRO@0.30、耗时、实测显存、误报和漏报数量。
- `complete.json`：完成标记及所有产物的 SHA256 校验值。
- `maps/*.npz`：float32 连续异常图，未经逐图归一化。
- `examples/`：五张复合图（两个最高分正常样例、两个最低分异常样例、一个最高分异常样例）。选择仅用于事后分析，不用于调参，不代表五个样例都预测错误。

## 3. 全部实验

```powershell
python part1/baseline.py --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --resume
```

总计 72 个类别/shot/seed 组合。`--resume` 只跳过完成标记存在且产物校验通过的实验；中断的实验会重跑。
启动时将算法参数、代码 SHA256、依赖版本、GPU 型号、六类数据文件清单及每个文件的 SHA256 保存到 `experiment.json`。代码、参数、设备或数据变化会拒绝复用输出目录；请换一个 `--output`，旧结果会保留。已完成产物丢失或修改同样报错。
输出 `results/part1/per_run.csv` 和 `summary.csv`。每个类别/shot 都有状态行；缺少 seed 时明确标注 `incomplete`，均值/标准差留空，只有三次 seed 齐全时才报告正式均值和标准差（ddof=0）。
六类宏平均先按 seed 对六类等权平均，再统计三个 seed，不混合所有类别的图像。

## 4. 单图演示

先完成对应类别的实验，再运行（替换为实际图片路径）：

```powershell
python part1/baseline.py --categories candle --shots 1 --seeds 0 --image "data/VisA_pytorch/1cls/candle/test/bad/000.JPG"
```

终端打印分数、阈值和 OK/NG，生成该实验目录下的 `demo.png`。先检查文件存在，例示文件名不保证存在。
单图演示不读取真实标签；没有真实掩码的面板会明确标为 No ground truth。

## 方法与协议

1. 正常训练文件名排序，前 20 张仅用于校准，完全排除在模板库之外。
2. 对剩余列表选 `[seed*shots:(seed+1)*shots]`。这是下载时官方 AnomalyDINO 的确定性选择方式，seed 是选择块编号，并非真正随机抽样。保存每次清单，Part 2 必须复用。
3. PIL bicubic 将短边缩放至 448，保持比例；右侧/底部裁到 14 的倍数，匹配官方 DINOv2 空间变换。模板差分使用 RGB/255；DINOv2 自身需要额外的 ImageNet 通道标准化。
4. 选择全图平均 RGB 绝对差最小的单张模板。对其通道平均差分做 sigma=2 高斯平滑。
5. 图像分数是最高 ceil(1% 像素数) 个异常分数的均值。图像阈值为 20 个正常校准分数的第 95 百分位（NumPy 默认 linear 插值）。
6. 展示区域使用校准图全部像素的第 99 百分位，之后做 3×3 开闭运算。该规则只生成展示区域，不参与 AUROC。所有热图采用同一实验的固定色标。
7. Pixel AUROC：将连续图双线性上采样到原图/原始掩码尺寸，包含全部正常测试像素；按每类计算。使用精确秩统计并计入同分值的 0.5 权重，不进行直方图近似。输入端裁掉的边缘会随整张图上采样，这是官方映射约定带来的边缘几何限制。
8. 基线核心推理在 GPU 上运行：参考图常驻显存，RGB 差分、最近模板选择、17×17 可分离高斯平滑、top-1% 聚合均由 PyTorch CUDA 完成。先预热 5 次，计时前后同步 GPU。时间包括 CPU 读图/空间预处理、CPU↔GPU 传输及核心推理，不含保存、绘图、评估和参考库构建；没有神经网络特征提取阶段。记录实际输入高宽、GPU 型号、推理峰值 allocated/reserved 显存，以及包括评估阶段的 allocated 峰值（单位 MiB，字段历史后缀为 mb）。这些是 PyTorch 管理的显存，不是整台 GPU 所有程序的占用。Part 2 应沿用同一 GPU 和计时范围。
9. 所有超参数在测试前固定。对测试错误的分析不能用来反复选择 Part 1 最优设置。

## Part 2 的衔接

官方代码：https://github.com/dammsi/AnomalyDINO （AnomalyDINO / WACV 2025）。
已下载的原始代码在 `external/AnomalyDINO-main`，保留其许可证。**不要直接用它的默认参考选择运行正式比较**：默认会选中前 20 张校准图。后续须接入本项目 manifest，或创建排除校准图的参考训练目录。
`agnostic` 还控制官方算法的旋转增强/前景处理，这些是 AnomalyDINO 自身方法步骤，不是简单地把模板基线设一个同名参数。保持输入几何、划分、参考原图和评估相同，披露方法特有处理。

## 自检

```powershell
python -m unittest discover -s part1 -p 'test_*.py' -v
```

检查校准排除、最近模板/局部异常，以及含同分值和正常图的像素 AUROC。

## 需要自己理解并讲清楚

- 正常产品位置或光照变化，为什么也会让 RGB 差分很大？
- 为什么 image AUROC 好，不代表缺陷位置一定找得准？
- 为什么阈值只能从正常训练校准图确定？
- 更多模板是否一定提升结果？需要用 1/2/4/8-shot 实测回答。
- 真实错误的下一步改进是什么？Part 2 先换成冻结的 DINOv2 特征。

## 新增 AP / AUPRO 指标

- `image_ap`：图像级 Average Precision。
- `pixel_ap`：全部测试像素的 Average Precision，包括正常图片；按召回增量加权 precision，不采用梯形 PR 面积替代 AP。
- `pixel_aupro_030`：真实掩码按 8 邻域分连通区域，每个区域等权；对 PRO–FPR 曲线在 [0, 0.30] 积分并除以 0.30。上界作线性插值，相同分数同时纳入。
- 所有像素指标在原始图像/掩码尺寸计算，不逐图归一化；按类别计算再等权汇总。
- GPU 指标实现保留真实正像素的分数，以分批统计负像素的秩避免将全数据集一次放入显存；没有阈值分箱近似。
- CPU 仍负责文件读写、PIL 解码/预处理、绘图、形态学显示、连通区域标注和小规模汇总；“GPU 运行”不等于不使用 CPU。CUDA 负责主要推理与 AUROC/AP/AUPRO 的分数排序和统计。
- 测试覆盖 GPU/CPU 差分一致性、与 scikit-learn 的 AUROC/AP 一致性、与已下载官方代码的 AUPRO 一致性（随机/同分/完美/反向预测）、汇总、配置/数据变化和输出损坏。
