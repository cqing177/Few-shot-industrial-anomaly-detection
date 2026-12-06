# Recorded experiment results

These are curated copies of the completed research runs. They are **metadata-only exports** for inspecting the evidence, not resumable experiment directories. Large anomaly maps, feature caches, datasets and weights are omitted; completion seals that refer to omitted files are not exported. Regenerate full outputs using the ordered commands in the root README.

| Directory | Purpose |
|---|---|
| `part1_gpu` | Original template predictions, reference/calibration manifests, metrics and timing |
| `part1_reevaluated` | Template metrics under the shared evaluation definitions |
| `part1_ecc`, `part1_ecc_comparison` | Optional ECC template alignment and comparison |
| `part2_gpu_eval` | Authoritative AnomalyDINO baseline results |
| `part3_multiscale_v1` | B448, B672, S at 1/2/4/8-shot |
| `part3_multilayer_v1` | Original A6000 B448/M448 study; L6/L9 at 1-shot only |
| `part3_joint_v1` | M672 and J at all four shot counts |
| `part3_joint_analysis_v1` | Six-method accuracy table, paired comparisons and fixed-case/false-positive analyses |
| `part3_multilayer_analysis_v1` | Original layer-study analysis and baseline-reproduction checks |
| `part3_m448_local_efficiency_v1` | 72-run M448 local efficiency supplement; compare only with same-device measurements |

Start with `part3_joint_analysis_v1/macro_mean_std.csv`. Image/Pixel AUROC and AUPRO are fractions in CSV; multiply by 100 for percentage presentation. Three reference selections share the same test images. The macro is computed over categories with equal weight inside each selection, then averaged across selections with population std (`ddof=0`). FPR/FNR use the independently normal-calibrated threshold, while maximum F1 / test-ROC working points are descriptive test sweeps.

Reference filenames are saved in the run-level `manifest.json` files. Per-image CSVs preserve original scores and decisions. Historical `experiment.json` files contain original environment/source paths and hashes for provenance; these paths are not installation instructions for a fresh checkout. `docs/export_inventory.json` maps copied files to the research workspace and their hashes. Adapted source-file comments added for release are explicitly identified there.

The root README uses the main input-scale result as the project finding, while retaining all layer/joint ablations and negative results. Original figures are provided under `assets/figures/`. Normal-image false-positive counts do not establish background-region false-positive rates.
