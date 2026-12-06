# Live industrial inspection

Run from the project root after preparing the Python environment, VisA 1cls split and frozen DINOv2 ViT-S/14 source and checkpoint as described in the repository README. Use the same torch cache in the demo terminal. CUDA is required.

```powershell
python demo/app.py
```

Open http://127.0.0.1:7860 and keep the terminal open. Stop with Ctrl+C. If the dataset is elsewhere, set `VISA_ROOT` to the directory containing the six category folders. In the original Windows workspace, use `.\.venv-part2\Scripts\python.exe demo/app.py` with the populated default torch cache.

The release reads reference filenames and calibrated thresholds from `published_results`. You can skip the full evaluation runs. In the original workspace the app also supports completed local runs under `results` and the adjacent `github-release/published_results` export. The app builds reference banks on demand and retains up to four in memory. It computes each query from the supplied pixels. It does not read test predictions or defect masks.

## Inspect an image

1. Choose the category. Upload a JPEG or PNG, or choose a VisA example to fill the category automatically.
2. Start with **S** (aligned 448 + 672 fusion). Other options are Template, B448, B672, M448, M672 and J. Pair views show B448 vs S, S vs J or Template vs B448.
3. Click **Run detection**. Read the image score and threshold alongside the decision. Inspect the full-resolution heatmap and overlay. Save either PNG or the JSON record. A preset's dataset label appears after inference.
4. Try capsules 011 (normal), capsules 047 (defect), fryum 031 (missed tiny defect) and candle 051 (compare S and J).

Inputs are limited to 20 megapixels, aspect ratios from 1:4 to 4:1 and a 20 MiB request. Template requires matching processed dimensions. Use upright images with framing similar to the reference.

## Interpretation and checks

All methods use one normal reference, selection 0. The threshold is the 95th percentile of the first 20 sorted normal training scores for that category and method. These images are excluded from the bank. NG means score strictly above threshold. The decision uses full precision. The displayed score is rounded. An OK result can miss a defect.

DINO methods use the report's patch retrieval, foreground masking and full-grid top-1% pooling. Heatmaps use the report's fixed display ranges (0 to 0.5 for DINO, 0 to 0.65 for Template). Values above the range saturate visually. This has no effect on the score. The overlay blends 55% heatmap with 45% input. Neither color nor score is a defect probability.

For independent uploads the PCA random seed resets to zero. The batch experiment advances a random stream, so small differences are possible. JSON seconds exclude bank construction and output encoding. Use the report for benchmarking.

Run `python demo/validate.py` to recompute all 42 thresholds from calibration records and check 32 live uploads against recorded scores (absolute tolerance 1e-6) and decisions. It writes `demo/validation.json` after passing. This check uses selected examples and requires the full six-category data preparation.
