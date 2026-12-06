# Release preparation checks

Checked on 2026-12-06 using the existing recorded Python 3.12 environment. These checks validate the publication package, not a new full-data GPU reproduction.

| Check | Result |
|---|---|
| GitHub repository access | `cqing177/Few-shot-industrial-anomaly-detection` is public; API reported `private: false`, size 0 before first publication |
| Part 3 existing unit tests | 43 tests passed: geometry, layer/scale fusion, mask pairing, calibration, resume/integrity guards, schedules and summaries |
| Python source syntax | All exported `.py` files parsed successfully |
| DINOv2 source provenance | Every recorded Python-source SHA256 matches the vendored snapshot |
| Offline model source setup | `tools/prepare_model.py --source-only` populated the isolated cache successfully |
| Model architecture import | CPU construction with `pretrained=False` succeeded; 12 blocks, width 384, patch size 14; no weight download or image inference |
| Adapted vendor copies | `detection.py`, `utils.py`, and `post_eval.py` exactly match their `part2/vendor/` copies after release notices |
| Publication inventory | About 78 MiB; largest file about 3.8 MiB; no dataset, checkpoint, virtual environment, raw anomaly maps or recording included in Git candidates |
| Common credential patterns | No GitHub token, AWS access-key-id, private-key header or URL-embedded credential patterns found in exported text files; this is a limited pattern scan, not a formal security audit |
| Existing result-table counts | Template 72, ECC 72, Part 2 72, scales 216, layers 180, joint 144, local M448 efficiency 72; re-evaluation tables are derived views, not additional experiments |

No dependency installation into a fresh environment, full GPU experiment, checkpoint re-download, interactive browser demo test, Git commit or GitHub push was performed during these packaging checks. Published accuracy/timing values come from the original completed runs. A fresh setup must follow the ordered README commands and regenerate run contracts; metadata-only published exports cannot be resumed.

The repository's `.gitattributes` disables line-ending conversion because the experimental protocol hashes source and result files. The root README is the current release guide; stage READMEs retain their historical dates/status notes.
