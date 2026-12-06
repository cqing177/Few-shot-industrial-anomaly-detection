# Part 1 unified GPU reevaluation

Run a single group first:

```powershell
& '.\.venv-part2\Scripts\python.exe' -u tools\reevaluate_part1.py --categories candle --shots 1 --seeds 0
```

After inspecting the single-group result:

```powershell
& '.\.venv-part2\Scripts\python.exe' -u tools\reevaluate_part1.py --categories candle capsules cashew chewinggum fryum pipe_fryum --shots 1 2 4 8 --seeds 0 1 2 --resume
```

Source: results/part1_gpu (read-only). Output: results/part1_reevaluated.
The script verifies source completion hashes and dataset fingerprints. It uses existing image scores verbatim and interpolates original float32 anomaly maps exactly as baseline.py did (bilinear, align_corners=False). Only then are scores passed to the same float64 GPU metric functions used by Part 2. No DINOv2, template selection, smoothing or inference is run.

Output includes image AUROC/AP/max F1 and pixel AUROC/max F1/AUPRO@0.30. Pixel AP is omitted. Original inference efficiency fields are copied with source provenance; reevaluation runtime and GPU peak are separate fields. Source.json records differences against original common metrics. Original examples/maps remain in the source folder and are not duplicated. Summaries use the same six-category equal weighting and three-seed population standard deviation as Part 2.

--check-only validates selected source groups without evaluating. --resume skips only verified completed reevaluations. Part 1 and Part 2 algorithm/evaluator files are unchanged by this addition.
