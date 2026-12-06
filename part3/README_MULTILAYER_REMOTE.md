# 448-only DINOv2 multilayer study: local implementation, remote execution

No new GPU validation or detection experiment has been executed by the implementation author.
Run the commands below yourself in VS Code. Do not run two experiments on the same GPU while timing.

## Fixed research protocol

- Frozen original dinov2_vits14 checkpoint, 448 short-edge resize, original agnostic preprocessing.
- Main method ml6912: blocks [5,8,11] (one-based layers 6/9/12), per-layer L2, equal mean, final L2.
- All PCA masks explicitly use the same image's raw block-11 output, with unchanged settings.
- b12 is the original last-block representation.
- l6/l9 are single-layer controls, scheduled only at 1-shot.
- Identical six categories, saved references, first 20 normal calibration files excluded from banks,
  per-run 95th percentile thresholds, complete official test split and unchanged GPU pixel evaluator.
- No test-label tuning. No 672 branch. No adapter or head training.
- This implementation does NOT enable feature caching. Every reported time includes backbone extraction.
  The plan's optional cached offline ablation route is deferred; accuracy and timing use direct extraction.
- Source files and original results are never edited. Old Windows paths inside provenance JSON remain
  historical metadata; relocated CLI paths are used for actual reads. Content hashes must match.

## Why the remote total is 180 instead of 108

The research plan introduces 108 new-method jobs (72 ml6912 + 18 l6 + 18 l9).
Remote execution additionally runs 72 b12 controls on the SAME device/environment for paired masks,
scores and honest timing/memory comparison. Full schedule = 180 jobs. This is a device-comparison
control, not a new research method. Historical local baseline scores remain available for comparison.

Default all stage:
- b12: 6 categories x 4 shots x 3 selections = 72.
- ml6912: same = 72.
- l6/l9: each 6 categories x 1 shot x 3 selections = 18.

## Local CPU checks (no model/data inference)

PowerShell at D:\cv project2:

~~~powershell
& '.\.venv-part2\Scripts\python.exe' -m unittest discover -s part3 -p 'test_multilayer.py' -v
& '.\.venv-part2\Scripts\python.exe' part3\validate_multilayer.py --help
& '.\.venv-part2\Scripts\python.exe' part3\evaluate_multilayer.py --help
~~~

Optional local normal-only validation (you run it; not needed if validating directly on the server):

~~~powershell
& '.\.venv-part2\Scripts\python.exe' -u part3\validate_multilayer.py
~~~

The same command has Linux-compatible paths. No hard-coded user home is used.
After moving to another GPU/environment, perform normal-only validation again on that server.

## Transfer package

The lightweight code archive includes new code, unchanged dependencies, source contracts and all 72
small Part 2 run manifests/calibration/predictions/metrics/completion records. It excludes old NPZ maps,
virtual environments, model weights and dataset by default.

~~~powershell
& '.\.venv-part2\Scripts\python.exe' part3\package_multilayer.py --output dist\part3_multilayer_code.tar.gz
~~~

For a new server without the exact source/model/data, create a self-contained asset package:

~~~powershell
& '.\.venv-part2\Scripts\python.exe' part3\package_multilayer.py --include-model --include-data --output dist\part3_multilayer_full.tar.gz
~~~

This can be large and takes time to compress. The checkpoint and local Torch Hub source are verified
before packaging. Prepared data are checked by the evaluation script on the server. Transfer via VS Code
or scp using YOUR actual SSH host, port and directory. No credentials or server address are embedded.

Do not overwrite a running checkout. On the server, extract into an empty directory:

~~~bash
mkdir -p ~/cv_multilayer_workspace
cd ~/cv_multilayer_workspace
tar -xzf /path/to/part3_multilayer_full.tar.gz
cd cv-part3-multilayer
~~~

## Environment

Use a dedicated Python 3.12 environment with working CUDA PyTorch and matching torchvision.
Do not blindly reinstall the server's CUDA driver or reuse the unrelated NLP experiment environment.
Check the chosen interpreter explicitly:

~~~bash
python -c "import sys,torch,torchvision; print(sys.executable); print(torch.__version__,torchvision.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
python -m pip install -r part3/requirements-multilayer.txt
python -m unittest discover -s part3 -p 'test_multilayer.py' -v
~~~

The exact local library versions are in results/part2_gpu_eval/experiment.json. The server's actual versions
are fingerprinted. Original source/weight/data identity must match; a predeclared absolute score
tolerance 1e-5 checks cross-device baseline reproduction. This is NOT a guarantee of bitwise equivalence.
If this fails, diagnose versions/attention/masks before proceeding; no automatic tolerance relaxation.
XFORMERS_DISABLED=1 and TF32 disabled preserve the intended attention/precision path.

## 1. Server normal-only validation

For the full asset package:

~~~bash
export CUDA_VISIBLE_DEVICES=0
python -u part3/validate_multilayer.py \
  --hub-source assets/dinov2 \
  --checkpoint assets/dinov2_vits14_pretrain.pth \
  --data-root data/VisA_pytorch/1cls
~~~

If using existing assets, substitute their actual paths. --source can similarly relocate Part 2 metadata.
Successful completion gives 24 PASS rows (six classes x four variants), sealed validation.json/protocol.json,
same-mask checks, calibration-score checks and normal-only resource measurements. No test image or GT is opened.

A one-category --categories candle check is allowed, but the final evaluation requires successful normal
validation covering every requested category. Use a fresh output for the later six-category validation:
existing nonempty validation directories are never overwritten.

## 2. One complete technical pilot on the server

Use the SAME asset arguments for every command. Default validation is results/part3_layer_validation_v1.

~~~bash
python -u part3/evaluate_multilayer.py \
  --hub-source assets/dinov2 \
  --checkpoint assets/dinov2_vits14_pretrain.pth \
  --data-root data/VisA_pytorch/1cls \
  --categories candle --shots 1 --seeds 0 --stage all --resume
~~~

This completes b12/ml6912/l6/l9 for the same candle selection. The pilot tests the complete machinery;
do not choose layers or cancel reporting other classes based on its test accuracy.

## 3. Full fixed schedule

~~~bash
python -u part3/evaluate_multilayer.py \
  --hub-source assets/dinov2 \
  --checkpoint assets/dinov2_vits14_pretrain.pth \
  --data-root data/VisA_pytorch/1cls --stage all --resume
~~~

Alternatively --stage main runs 144 baseline/main-method jobs first; --stage ablation then runs the 36
additional 1-shot controls and verifies/skips the corresponding 18 baseline jobs.
The schedule is fixed independently of stage/subset CLI flags; --resume can extend the same contract.

## Outputs and resumption

- results/part3_multilayer_v1/per_run.csv: completed jobs only.
- summary.csv: class results and six-category macro, mean/population std across the three reference selections.
  Missing selections stay incomplete. l6/l9 rows at shots 2/4/8 are not scheduled or reported.
- Each run: source manifest, calibration, threshold/config, raw patch maps and keep masks, predictions,
  bank/time/GPU statistics, pixel/image metrics, area groups, sealed completion hashes.
- Mask equality is checked for every calibration AND test image against the server's same-run b12.
- Fully complete runs are verified then skipped. If inference is complete, metrics resume from saved maps.
  If interrupted during inference, that one run is recomputed; earlier complete runs remain intact.
- Changing source/code/model/device/library settings requires new validation and a new output directory.
- Defaults use CUDA device 0. Select a physical GPU with CUDA_VISIBLE_DEVICES.
- Pixel evaluation reads ALL tests, normal GT treated as all-zero, no per-image rescaling for AUROC.
- FPR/FNR/tiny recall use normal-calibrated thresholds. Test-ROC FNR@5% is descriptive only.
- Bank MiB is CPU vector payload, not total CPU RAM. Inference, construction and pixel-evaluation GPU
  peaks are recorded separately.
- Runtime includes decoding, preprocessing, backbone, PCA, FAISS and native-map smoothing; excludes
  warmups, file saving, bank/calibration and offline metrics. Cache is off.
- No qualitative image selection/plotting or manual background-error annotation is implemented here;
  those follow the frozen five-case plan after the numerical evaluation.

