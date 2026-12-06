# Part 2 external-sort reevaluation

Run from the project root:

```powershell
& '.\.venv-part2\Scripts\python.exe' -u tools\reevaluate_part2.py
```

Inputs: existing results/part2_official_eval/candle/1shot_seed0 predictions and NPZ maps.
Output: results/part2_reevaluation/candle/1shot_seed0_external.
Existing outputs are never overwritten; use --output with a new run directory under results/part2_reevaluation for another attempt.

This is accuracy-only recovery; no DINOv2 loading or inference. It does not mark the original experiment complete or fabricate missing efficiency statistics. Main part2/run.py remains on the original official evaluator until this full-size trial succeeds.

The pixel evaluator retains every pixel, native map resolution and float64 scores. Sorted 250,000-pixel runs are merged using disk-backed arrays; ties are grouped across block boundaries. AUROC and maximum F1 use all pixels; AUPRO uses eight-connected regions with equal region weights, linear interpolation at FPR 0.30 and division by 0.30. Image metrics use the official mean_top1p score and the same sklearn functions as the official evaluator.

Disk preflight reserves two full 24-byte-per-pixel record sets plus 256 MiB. Candle needs approximately 13.7 GiB free temporary disk space. Memory-mapped pages are managed by Windows and can appear as working-set/cache usage; this avoids full-size private NumPy allocations, not all memory usage. Temporary sort files are cleaned on normal completion or a handled exception; forced process termination may leave them behind.

Tests: tools/test_external_pixel_metrics.py compares continuous and tied scores, normal images, multiple regions, cross-block ties, odd run counts and all-equal scores with the official compute_pro/trapezoid and sklearn. AUROC/F1 tolerance 1e-12; AUPRO tolerance 1e-7 (official FPR accumulation uses float32). This does not promise bitwise equality. The implementation is an external-sort adaptation of official metric definitions, not the unchanged official evaluator.
