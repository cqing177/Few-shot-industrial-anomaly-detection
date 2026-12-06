# Third-party sources and attribution

This project builds on the following research implementations. Their licenses remain applicable to their respective files.

| Component | Source | Included license / use |
|---|---|---|
| AnomalyDINO | https://github.com/dammsi/AnomalyDINO | Apache-2.0, `external/AnomalyDINO-main/LICENSE`; backbone, augmentation, PCA masks, nearest-neighbor scoring and evaluation definitions |
| DINOv2 | https://github.com/facebookresearch/dinov2 | Licenses and model card retained in `external/dinov2/`; the experiment uses the original ViT-S/14 pretrained model, not Cell-DINO or X-ray variants |
| VisA / SPot-the-Difference | https://github.com/amazon-science/spot-diff | Preparation utility: Apache-2.0; dataset: CC BY 4.0. See `external/spot-diff-main/LICENSE`, `LICENSE-DATASET`, and `NOTICE` |

The Python source snapshot in `external/dinov2/` is checked against the recorded experiment hashes in `docs/model_provenance.json`. An upstream commit hash was not recorded and is not invented here. Download the checkpoint from the official URL in that file; no pretrained weights are included in this repository.

## Changes to AnomalyDINO

Relative to the downloaded original archive, project adaptations affect three files:

- `src/detection.py`: hooks for saved reference/calibration manifests, exclusion of the reserved normal calibration images from the memory bank, prediction callbacks, and optional synchronized full-pipeline timing / resource logging. The calibration stage preserves the test PCA random stream.
- `src/utils.py`: the required six-category VisA subset.
- `src/post_eval.py`: Windows case-insensitive TIFF path deduplication; original scoring and metric definitions are retained as reference implementations.

Copies under `part2/vendor/` support source-consistency checks. These six distributed files carry a prominent project modification notice. The release adds these comments to both copies without changing algorithm behavior. Their release hashes therefore differ from the archived experiment hashes. Fresh reproduction generates new contracts; metadata exports are not old-run resume directories.

The project-specific entry points, feature-fusion code, GPU/memory-assisted metric implementations, calibration checks, analysis and demo are in `part1/`, `part2/`, `part3/`, `tools/`, and `demo/`. The root README describes these adaptations; this is not an unmodified official AnomalyDINO release.

## Dataset figures

Input images and defect masks shown in `assets/figures/` originate from VisA by Zou et al., *SPot-the-Difference Self-Supervised Pre-Training for Anomaly Detection and Segmentation*, ECCV 2022 (Amazon). They are reproduced as annotated comparisons, heatmaps, crops or overlays under the dataset's CC BY 4.0 terms. Preserve this attribution and the dataset license when reusing them.

## Research references

- Damm et al., *AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2*, WACV 2025. https://arxiv.org/abs/2405.14529
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024. https://arxiv.org/abs/2304.07193
- Zou et al., *SPot-the-Difference Self-Supervised Pre-Training for Anomaly Detection and Segmentation*, ECCV 2022. https://github.com/amazon-science/spot-diff

No new blanket license has been assigned to all project-authored material by this export. Public visibility does not override the third-party licenses above.
