# Few-shot Industrial Anomaly Detection

Training-free industrial inspection with frozen DINOv2 features: template differencing, an adapted official AnomalyDINO baseline, and controlled multi-scale / multi-layer fusion experiments.

Repository: https://github.com/cqing177/Few-shot-industrial-anomaly-detection

## Main finding

Aligning and fusing features from 448- and 672-pixel input scales improves image-level anomaly ranking over the 448 baseline. This does **not** consistently improve calibrated tiny-defect recall. Equal-weight intermediate-layer fusion also introduces recall–false-alarm trade-offs rather than a consistent improvement. We report the negative results and predefined difficult cases alongside the gains.

| References per category | B448 Image AUROC | B672 Image AUROC | S: 448+672 Image AUROC |
|---|---:|---:|---:|
| 1 | 94.61% | 94.97% | 95.42% |
| 2 | 95.33% | 95.76% | 95.92% |
| 4 | 96.15% | 96.29% | 96.63% |
| 8 | 96.62% | 96.82% | 97.15% |

Values are six-category macro means, averaged over three reference selections. Full category results, mean/std, Pixel AUROC, AUPRO@0.30, calibrated FPR/FNR, and tiny-defect recall are in [published_results](published_results/README.md). These are recorded experiments, not results regenerated during repository packaging.

![Method overview](assets/figures/report/fig1_pipeline.png)

## Methods and protocol

| Label | Features | Short-edge input size |
|---|---|---|
| Template | Closest normal RGB template difference | 448 |
| B448 | DINOv2 layer 12 / original AnomalyDINO representation | 448 |
| B672 | Layer 12, higher-resolution control | 672 |
| S | Coordinate-aligned equal-weight fusion of layer-12 features | 448 + 672 |
| M448 | Normalized equal-weight mean of layers 6, 9 and 12 | 448 |
| M672 | Same layer fusion at higher resolution | 672 |
| J | Layer and input-scale fusion together | 448 + 672 |

The optional ECC template baseline and single-layer L6/L9 ablations are also included; L6/L9 were evaluated at **1-shot only**.

- Dataset: official VisA `1cls` split; `candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `pipe_fryum`.
- References: 1/2/4/8 images per category; selections 0/1/2 share identical filenames across methods.
- First 20 sorted normal training images per category are reserved for calibration and excluded from the memory bank. From the remaining sorted list, selection `seed` takes `[seed*shots:(seed+1)*shots]`. These are deterministic reference selections, not three independent test datasets.
- Per-run OK/NG threshold: the 95th percentile of the same 20 normal calibration scores. This does not guarantee 5% test FPR.
- Frozen float32 DINOv2 ViT-S/14; aspect ratio preserved, cropped to the patch grid; CPU FAISS nearest-neighbor search. Layers and fusion weights are fixed, not tuned on final test labels.
- Every normal and anomalous test image is included in image/pixel evaluation. Scores are not normalized separately per test image for AUROC. Tiny means total defect-mask area / original image area <= 0.1%.
- Standard deviation is population std (`ddof=0`) across the three reference selections after averaging categories equally.

**Training:** no task-specific gradient training is performed. Building a normal feature bank and computing calibration thresholds replace a training command. No project-trained checkpoint is required.

## Installation

The recorded local environment is Windows, Python 3.12, CUDA PyTorch 2.13.0+cu126 / torchvision 0.28.0+cu126, with CPU FAISS. The layer study was also run on Linux with an RTX A6000. Main evaluation entry points require an NVIDIA CUDA GPU; there is no automatic CPU-inference fallback. Pure feature/protocol unit tests can run on CPU.

Run from the repository root, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
$env:PYTHONIOENCODING = 'utf-8'
$env:TORCH_HOME = Join-Path $PWD 'assets/torch'
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Install a PyTorch build supported by your GPU/driver if the recorded pair is unavailable; see [PyTorch's installer](https://pytorch.org/get-started/locally/). A changed environment creates a new reproduction, not permission to resume an old sealed run. On Linux, create/activate a Python 3.12 virtual environment, use the same pip commands, and set `export TORCH_HOME="$PWD/assets/torch"` and `export PYTHONIOENCODING=utf-8`.

The pinned requirements record the environment that produced the results. They are not a claim that every OS/Python combination has been tested. Optional xFormers and DINOv3 dependencies are not required.

## Data preparation

Download the [official VisA archive](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) (approximately 1.9 GB) and extract it under `data/VisA`. Confirm, for example, that `data/VisA/candle/Data/Images/Normal/` exists; do not leave an extra nested `VisA/VisA/` directory.

```powershell
python external/spot-diff-main/utils/prepare_data.py --split-type 1cls --data-folder data/VisA --save-folder data/VisA_pytorch --split-file external/spot-diff-main/split_csv/1cls.csv
```

The official utility prepares 12 categories; this project evaluates only the six listed above. The expected root is `data/VisA_pytorch/1cls/`, with each category containing `train/good`, `test/good`, `test/bad`, and `ground_truth/bad`. Images and weights are not stored in Git. See [dataset attribution](THIRD_PARTY_NOTICES.md).

## Model weights

Keep `TORCH_HOME` set as above in each new terminal, then run:

```powershell
python tools/prepare_model.py --check-only
python tools/prepare_model.py
```

This installs the exact recorded DINOv2 Python source into the isolated Torch Hub cache, downloads the original ViT-S/14 weights from Meta's official URL, and checks SHA256. It performs no inference. Source/weight hashes and the download URL are in [model_provenance.json](docs/model_provenance.json). Existing mismatched caches are rejected rather than overwritten.

## Evaluation commands

Use a fresh checkout with an empty generated `results/` directory. The supplied `published_results/` is a metadata/table export, **not** a resumable run directory. The scripts deliberately verify earlier stages, so run them in this order. These commands are for reproducing the experiments; the authors do not need to rerun their already completed local studies merely to upload this repository.

**1. Template baseline: all 72 category/shot/selection combinations.**

```powershell
python -u part1/baseline.py --output results/part1_gpu --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --resume
```

**2. AnomalyDINO: all 72 combinations with full pixel evaluation.** Part 2 checks all 72 Part 1 source lists even when only one category is scheduled.

```powershell
python -u part2/run.py --baseline results/part1_gpu --eval-backend gpu --eval_segm --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --resume
```

**3. Input scales: normal-only validation, followed by 216 full runs (B448, B672, S).** The validation directory name below is required by the evaluator.

```powershell
python -u part3/validate_multiscale.py --output results/part3_scale_validation_v2
python -u part3/evaluate_multiscale.py --resume
```

**4. Layers: normal-only validation, then 180 runs (72 B448 controls, 72 M448, 18 L6, 18 L9).** Explicit cache paths ensure these scripts use the same isolated model source as the preceding stages.

```powershell
python -u part3/validate_multilayer.py --hub-source assets/torch/hub/facebookresearch_dinov2_main --checkpoint assets/torch/hub/checkpoints/dinov2_vits14_pretrain.pth
python -u part3/evaluate_multilayer.py --hub-source assets/torch/hub/facebookresearch_dinov2_main --checkpoint assets/torch/hub/checkpoints/dinov2_vits14_pretrain.pth --resume
```

**5. Joint experiment: two normal validation stages, then 144 runs (M672 and J).**

```powershell
python -u part3/validate_joint.py --shots 1 --output results/part3_joint_validation_1shot_v1
python -u part3/validate_joint.py --shots 8 --output results/part3_joint_validation_8shot_v1
python -u part3/evaluate_joint.py --resume
```

**Optional ECC baseline:**

```powershell
python -u part1/baseline_ecc.py --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --resume
```

Runs save reference/calibration manifests, calibrated thresholds, image predictions, continuous maps, pixel metrics, and hash-checked completion records. `--resume` requires unchanged code, data and environment; do not weaken a failed check or copy partial published metadata into generated results. Keep enough disk space for datasets, anomaly maps, and full-resolution pixel evaluation. The optional external-sort evaluator can require tens of GiB of temporary disk space per category.

Stage-specific READMEs and study plans are retained as historical implementation notes. Some describe work as pending at the time they were written; this root README, the published result tables and [release verification](docs/RELEASE_CHECKS.md) describe the release state.

## Interactive demo

After installation, data preparation and model setup, run the following command. The demo reads calibration metadata from `published_results`, so you can skip the full experiments.

```powershell
python demo/app.py
```

Open **http://127.0.0.1:7860**. Choose a category and upload a JPG/PNG or select a VisA example. The default method is **S**. Template, B448, B672, M448, M672 and J are also available. Each runs live at 1-shot, seed 0. Inspect the score, calibrated OK/NG decision, pixel heatmap and overlay, then download images or JSON. See the [demo guide](demo/README.md) for comparisons, limitations and validation.

For course submission, package the recorded video and representative outputs separately as `anomaly_demo.zip`; this code repository does not replace that Canvas deliverable. A final report PDF and its Overleaf source are maintained separately.

## Representative visual results

![Template versus AnomalyDINO](assets/figures/part1_vs_part2/five_examples.png)

![Six-method comparison](assets/figures/six_method_overview.png)

![Predefined tiny-defect failure](assets/figures/joint_cases/fryum_test_bad_031.png)

Additional fixed examples are in [joint_cases](assets/figures/joint_cases). A local high response can still yield an image score below the normal-calibrated threshold. Normal-image FPR is not a measured background-region FPR: no independent foreground/background annotation is claimed. Intermediate-layer/scale experiments are exploratory studies on the same test split, not independent confirmatory datasets.

## Efficiency and reproducibility limits

Use same-device timing comparisons. Most experiments use the RTX 4060 Laptop GPU; the original M448/L6/L9 study uses an RTX A6000. The subsequent M448 local efficiency supplement contains 72/72 completed cross-device comparison checks, all PASS. It does not establish corresponding local L6/L9 timing. See `published_results/part3_m448_local_efficiency_v1/`.

DINO inference timing includes feature extraction, CPU FAISS and native-map postprocessing, with documented exclusions for setup, export and metric computation. Original Part 1 timing excludes native-size map upsampling; disclose this scope difference. Bank MiB measures CPU vector payload, not GPU memory or total process RAM. CUDA peak fields and timing outliers should be interpreted using the original per-run metadata, not presented as hardware-independent speed claims.

The release preserves original algorithms. It adds setup/documentation and source-modification comments in the adapted vendor files, which change source hashes. Reproduce into fresh generated outputs. Old analysis scripts may expect the original research directory layout and saved maps not bundled here; published CSV tables are available without those analysis dependencies. No new full GPU experiment is claimed as part of packaging.

## Tests

```powershell
python -m unittest discover -s part3 -p 'test_*.py' -v
python tools/prepare_model.py --check-only
```

See [release checks](docs/RELEASE_CHECKS.md) for what was actually run. The unit tests are not substitutes for data/model validation or full evaluation.

## Acknowledgements and citations

We use [AnomalyDINO](https://github.com/dammsi/AnomalyDINO), [DINOv2](https://github.com/facebookresearch/dinov2), and the [VisA dataset / official split preparation](https://github.com/amazon-science/spot-diff). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for references, modifications, licenses, and figure attribution.
