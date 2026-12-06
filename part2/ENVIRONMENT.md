# Part 2 运行环境（Windows）

环境配置已完成；本阶段仅安装依赖、检查导入和识别 CUDA 设备，没有加载模型、运行推理、执行测试或计算实验指标。

## 使用方式

从项目根目录 `D:\cv project2` 使用下面的 Python 路径即可，无须激活环境：

```powershell
& '.\.venv-part2\Scripts\python.exe' --version
```

后续运行 Part 2 时使用此解释器。项目专用入口及清单适配现已编写，步骤见 `README.md`；不要直接运行官方默认实验命令，它仍采用官方默认选图，可能选中预留的校准图。

## 环境结构

- Python 3.12.6，环境目录为 `.venv-part2`。
- 通过 `venv --system-site-packages` 复用本机原有的 CUDA PyTorch 和科学计算依赖，避免重复安装大体积的 PyTorch。
- 这不是完全独立于基础 Python 的环境；基础依赖后续变化时，应重新检查并记录版本。
- 新增的 FAISS CPU、tifffile 和固定版本的 OpenCV 安装在 `.venv-part2` 内，未替换基础 Python 的包。
- Part 2 使用 OpenCV 4.11.0.86，遵循已下载官方源码的版本要求。基础环境的 OpenCV 5.0.0.93 保持不变。
- DINOv2 在 CUDA GPU 上提取特征，FAISS 在 CPU 上检索；后续实验需要设置 `--faiss_on_cpu`。
- 本项目要求 DINOv2，不安装仅用于可选 DINOv3 的 timm。

## 已确认的关键版本

| 组件 | 版本 / 设备 |
| --- | --- |
| Python | 3.12.6 |
| PyTorch | 2.13.0+cu126 |
| torchvision | 0.28.0+cu126 |
| PyTorch CUDA 构建版本 | 12.6 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，约 8 GiB |
| OpenCV | 4.11.0.86 |
| FAISS CPU | 1.16.0 |
| tifffile | 2026.11.12 |

`requirements-windows.txt` 是适用于本机的安装清单；`requirements-resolved.txt` 记录当前实际解析的直接依赖版本，CUDA PyTorch 来自基础环境，并非新机器上一键安装 CUDA 环境的完整锁文件。

`environment.json` 记录解释器、包来源路径、GPU 信息、官方 Python 源文件 SHA256 及本次检查范围。

## 本次验收

- 所有直接依赖均能导入。
- 官方 `src.utils`、`src.backbones`、`src.detection`、`src.post_eval`、`src.visualize` 均能导入。
- CUDA 可用，设备型号可识别。
- Part 2 的 `pip check` 返回 `No broken requirements found`。
- 基础环境重新检查仍为 OpenCV 5.0.0 / PyTorch 2.13.0+cu126。
- 未构造 DINOv2 模型、未下载模型权重、未提取特征、未运行任何实验或测试。

## 重建本机环境

以下命令只配置环境，不运行实验。前提是本机原有的 CUDA PyTorch 和基础依赖仍可用。

```powershell
Set-Location 'D:\cv project2'
New-Item -ItemType Directory -Force -Path 'tmp\part2-env' | Out-Null
$env:TEMP = 'D:\cv project2\tmp\part2-env'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = 'D:\cv project2\tmp\part2-env\pip-cache'
python -m venv --system-site-packages .venv-part2
& '.\.venv-part2\Scripts\python.exe' -m pip install -r part2\requirements-resolved.txt
& '.\.venv-part2\Scripts\python.exe' -m pip check
```

模型权重及 `facebookresearch/dinov2` 的 Torch Hub 源码缓存留到下一阶段准备；默认首次加载模型时需要联网下载。AnomalyDINO 的项目源码位于 `external/AnomalyDINO-main`；环境配置阶段未修改，后续运行入口适配的变化见 `README.md`。
