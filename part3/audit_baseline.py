"""Read-only 1-shot baseline audit. No model inference or parameter selection.

Run from project root: .venv-part2/Scripts/python.exe part3/audit_baseline.py
"""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/part2_gpu_eval'
DATA = ROOT / 'data/VisA_pytorch/1cls'
OUT = ROOT / 'results/part3_diagnostic'
CATEGORIES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']
BINS = ['Tiny', 'Small', 'Larger']


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csv_rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def area_bin(r):
    return 'Tiny' if r <= .001 else 'Small' if r <= .01 else 'Larger'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contract = read_json(SOURCE / 'experiment.json')
    identity = contract['id']
    assert hashlib.sha256(json.dumps({k: v for k, v in contract.items() if k != 'id'}, sort_keys=True).encode()).hexdigest() == identity
    data_hashes = {r['file']: r['sha256'] for r in contract['data_files']}
    gt_cache, all_rows, runs, consumed = {}, [], [], {}
    for category in CATEGORIES:
        expected_files = None
        for seed in range(3):
            folder = SOURCE / category / f'1shot_seed{seed}'
            stamp = read_json(folder / 'complete.json')
            assert stamp['contract_id'] == identity
            def check(name):
                digest = sha(folder / name)
                assert stamp['artifacts'][name] == digest, str(folder / name)
                consumed[(folder / name).relative_to(ROOT).as_posix()] = digest
            for name in ['predictions.csv', 'config.json', 'calibration.csv', 'manifest.json', 'metrics.json']:
                check(name)
            rows = csv_rows(folder / 'predictions.csv')
            names = [(r['file'], r['label']) for r in rows]
            assert len(set(n for n, _ in names)) == len(names)
            if expected_files is None:
                expected_files = names
            assert names == expected_files
            calibration = csv_rows(folder / 'calibration.csv')
            manifest = read_json(folder / 'manifest.json')
            assert len(calibration) == 20
            assert [r['file'] for r in calibration] == manifest['calibration']
            assert not set(manifest['references']) & set(manifest['calibration'])
            threshold = float(np.percentile([float(r['score']) for r in calibration], 95))
            assert np.isclose(threshold, read_json(folder / 'config.json')['threshold'], atol=1e-12, rtol=0)
            for r in rows:
                label, score = int(r['label']), float(r['score'])
                assert np.isfinite(score) and np.isclose(float(r['threshold']), threshold, atol=1e-12, rtol=0)
                pred = int(score > threshold)
                assert r['decision'] == ('NG' if pred else 'OK')
                h, w = int(r['original_height']), int(r['original_width'])
                gh, gw = int(r['grid_height']), int(r['grid_width'])
                # Reconstruct torchvision integer short-edge resize and patch crop.
                rh = 448 if h <= w else int(448 * h / w)
                rw = 448 if w <= h else int(448 * w / h)
                assert (rh // 14, rw // 14) == (gh, gw)
                check(r['map'])
                with np.load(folder / r['map']) as z:
                    patch = z['patch_distances'].copy()
                assert patch.shape == (gh, gw) and np.isfinite(patch).all()
                flat = patch.ravel()
                k = max(1, int(flat.size * .01))
                top = np.argsort(-flat, kind='stable')[:k]
                assert np.isclose(flat[top].mean(), score, atol=1e-9, rtol=0)
                out = dict(category=category, seed=seed, file=r['file'], label=label,
                           score=score, threshold=threshold, decision=r['decision'],
                           error=int(pred != label), area_pixels=0, area_ratio=0., area_bin='Normal',
                           top_k=k, patch_max=float(flat.max()), gt_patch_max='',
                           gt_best_rank='', gt_topk_count='', gt_topk_score_share='',
                           gt_retained_pixel_fraction='')
                if label:
                    if r['mask'] not in gt_cache:
                        maskpath = DATA / r['mask']
                        assert sha(maskpath) == data_hashes[r['mask']]
                        consumed[maskpath.relative_to(ROOT).as_posix()] = data_hashes[r['mask']]
                        mask = np.asarray(Image.open(maskpath).convert('L')) > 0
                        assert mask.shape == (h, w) and mask.any()
                        y, x = np.where(mask)
                        # Pixel-center projection, not a claim of exact bicubic receptive fields.
                        py = np.floor((y + .5) * rh / h / 14).astype(int)
                        px = np.floor((x + .5) * rw / w / 14).astype(int)
                        kept = (py < gh) & (px < gw)
                        indices = np.unique(py[kept] * gw + px[kept])
                        gt_cache[r['mask']] = (int(mask.sum()), indices, float(kept.mean()))
                    count, indices, retained = gt_cache[r['mask']]
                    ratio = count / (h * w)
                    hit = np.isin(top, indices)
                    out.update(area_pixels=count, area_ratio=ratio, area_bin=area_bin(ratio),
                               gt_patch_max=float(flat[indices].max()) if len(indices) else '',
                               gt_best_rank=int((flat > flat[indices].max()).sum() + 1) if len(indices) else '',
                               gt_topk_count=int(hit.sum()),
                               gt_topk_score_share=float(flat[top[hit]].sum() / flat[top].sum()) if flat[top].sum() else 0.,
                               gt_retained_pixel_fraction=retained)
                all_rows.append(out)
            normal = [r for r in all_rows if r['category'] == category and r['seed'] == seed and not r['label']]
            bad = [r for r in all_rows if r['category'] == category and r['seed'] == seed and r['label']]
            runs.append(dict(category=category, seed=seed, normal_n=len(normal), abnormal_n=len(bad),
                             fp=sum(r['error'] for r in normal), fn=sum(r['error'] for r in bad),
                             fpr=np.mean([r['error'] for r in normal]), fnr=np.mean([r['error'] for r in bad]), threshold=threshold))
            metrics = read_json(folder / 'metrics.json')
            assert runs[-1]['fp'] == metrics['false_positives'] and runs[-1]['fn'] == metrics['false_negatives']
        print('Audited', category, flush=True)
    groups = []
    for c in CATEGORIES + ['ALL_POOLED']:
        for b in BINS:
            subset = [r for r in all_rows if r['label'] and r['area_bin'] == b and (c == 'ALL_POOLED' or r['category'] == c)]
            n = len({r['file'] for r in subset})
            fn = sum(r['error'] for r in subset)
            recall = [np.mean([1-r['error'] for r in subset if r['seed'] == s]) for s in range(3)] if n else []
            groups.append(dict(category=c, area_bin=b, unique_images=n, image_selection_pairs=len(subset),
                               false_negative_pairs=fn, recall_mean=float(np.mean(recall)) if n else '',
                               recall_std_population=float(np.std(recall)) if n else ''))
    by_file = defaultdict(list)
    for r in all_rows:
        by_file[r['file']].append(r)
    stability = []
    for name, rr in sorted(by_file.items()):
        assert len(rr) == 3
        stability.append(dict(file=name, category=rr[0]['category'], label=rr[0]['label'],
                              area_bin=rr[0]['area_bin'], area_ratio=rr[0]['area_ratio'],
                              error_selections=sum(r['error'] for r in rr),
                              seed0_decision=rr[0]['decision'], seed1_decision=rr[1]['decision'], seed2_decision=rr[2]['decision']))
    # Explanatory selection, not a held-out validation set or hyperparameter search.
    cases = []
    roles = [
        ('presentation_case', lambda r: r['file'] == 'fryum/test/bad/031.JPG'),
        ('stable_tiny_miss', lambda r: r['area_bin'] == 'Tiny' and r['error_selections'] == 3),
        ('reference_sensitive_tiny', lambda r: r['area_bin'] == 'Tiny' and r['error_selections'] in (1, 2)),
        ('stable_tiny_success', lambda r: r['area_bin'] == 'Tiny' and r['error_selections'] == 0),
        ('stable_normal_false_alarm', lambda r: r['label'] == 0 and r['error_selections'] == 3),
        ('larger_defect_miss', lambda r: r['area_bin'] == 'Larger' and r['error_selections'] > 0),
        ('cashew_stable_tiny_miss', lambda r: r['category'] == 'cashew' and r['area_bin'] == 'Tiny' and r['error_selections'] == 3),
        ('cashew_stable_tiny_success', lambda r: r['category'] == 'cashew' and r['area_bin'] == 'Tiny' and r['error_selections'] == 0),
    ]
    for role, predicate in roles:
        candidates = sorted([r for r in stability if predicate(r) and r['file'] not in {q['file'] for q in cases}], key=lambda r: (r['area_ratio'], r['file']))
        if candidates:
            cases.append(dict(role=role, **candidates[0]))
    write_csv('per_image_selection.csv', all_rows)
    write_csv('per_run.csv', runs)
    write_csv('area_groups.csv', groups)
    write_csv('reference_stability.csv', stability)
    write_csv('diagnostic_cases.csv', cases)
    (OUT / 'provenance.json').write_text(json.dumps(dict(source_contract=identity, script_sha256=sha(Path(__file__)),
        checks='Source contract, consumed artifact hashes, GT hashes, calibration thresholds, decisions, patch score reproduction, FP/FN totals, and identical test lists across selections.',
        consumed_files=consumed), indent=2), encoding='utf-8')
    report(all_rows, runs, groups, stability, cases)


def report(rows, runs, groups, stability, cases):
    text = ['# Part 3：第一阶段基线失败诊断', '',
        '范围：六类 VisA，1-shot，三个固定参考选择（seed 0/1/2）。读取 results/part2_gpu_eval 的既有结果；未重新推理、训练或修改模型。', '',
        '同一测试图在三个参考选择下被重复评估，不能把三次评估当作三个独立样本。seed 对应既定文件顺序的参考选择，并非三次随机抽样。', '',
        '## 面积定义与解释边界', '',
        '按原图所有缺陷像素的总面积占比：Tiny ≤ 0.1%；Small > 0.1% 且 ≤ 1%；Larger > 1%。这些是预先约定的项目分组，不是通用标准。',
        '以下总体面积组采用样本汇总（micro），不是六类等权主指标；类别与缺陷大小可能混杂。逐类别结果见 area_groups.csv。', '',
        '| 面积组 | 独立异常图 | 三次评估漏检数 / 总数 | 召回率均值 ± 总体标准差 |', '|---|---:|---:|---:|']
    for r in groups:
        if r['category'] == 'ALL_POOLED':
            text.append(f"| {r['area_bin']} | {r['unique_images']} | {r['false_negative_pairs']} / {r['image_selection_pairs']} | {r['recall_mean']:.2%} ± {r['recall_std_population']:.2%} |")
    text += ['', '## 各类别实际决策', '', '| 类别 | 正常 / 异常图 | 正常误报率均值 | 异常漏检率均值 | Tiny 图数 | Tiny 召回率均值 |', '|---|---:|---:|---:|---:|---:|']
    for c in CATEGORIES:
        rr = [r for r in runs if r['category'] == c]
        tiny = next(r for r in groups if r['category'] == c and r['area_bin'] == 'Tiny')
        rec = f"{tiny['recall_mean']:.2%}" if tiny['unique_images'] else 'N/A'
        text.append(f"| {c} | {rr[0]['normal_n']} / {rr[0]['abnormal_n']} | {np.mean([r['fpr'] for r in rr]):.2%} | {np.mean([r['fnr'] for r in rr]):.2%} | {tiny['unique_images']} | {rec} |")
    text += ['', '## 参考选择稳定性', '']
    for b in BINS:
        rr = [r for r in stability if r['area_bin'] == b]
        text.append(f"- {b}：{len(rr)} 张；始终漏检 {sum(r['error_selections']==3 for r in rr)}；部分参考选择漏检 {sum(r['error_selections'] in (1,2) for r in rr)}；始终检出 {sum(r['error_selections']==0 for r in rr)}。")
    misses = [r for r in rows if r['label'] and r['error']]
    text += ['', f"全部 {len(misses)} 次异常漏检中，{sum(r['gt_best_rank']==1 and r['gt_patch_max'] > 0 for r in misses)} 次的缺陷重叠 patch 达到非零的全图最高分。局部高分与图像级漏检可以并存；这不能证明更换聚合器后性能必然改善。", '',
        'GT 与 patch 的对应采用原图缺陷像素中心，经实际短边 resize 尺寸与右/下裁剪投影。该几何对应不等于网络感受野，也不是精确的 bicubic 支持范围。零距离不能单独证明被掩膜删除。', '',
        '## 下一步可视化候选', '',
        '固定规则：保留 presentation 案例；每种角色选缺陷面积最小、文件名靠前且未重复的图。候选只是解释性样本，不代表总体，也不能用于调参。', '',
        '| 角色 | 图像 | 三次错误数 |', '|---|---|---:|']
    for r in cases:
        text.append(f"| {r['role']} | {r['file']} | {r['error_selections']} |")
    text += ['', '## 后续工作', '',
        '1. 对候选图补存 PCA mask、掩膜前距离、缩放后局部图和 top 1% patch。保持 Part 2 方法不变。',
        '2. 使用正常训练/校准图验证 672 与等权双尺度实现；不按上述测试案例调参。',
        '3. 固定设置后评估 448、672、448+672，并覆盖 1/2/4/8-shot 和三个相同参考选择。每种方法重新进行正常图阈值校准。', '',
        '该统计仅说明基线失败的分布，不能证明低分辨率是原因，不能证明融合有效，也不能把正常图误报直接称作背景误报。', '',
        '复现：在项目根目录运行 `.venv-part2/Scripts/python.exe part3/audit_baseline.py`。输出目录为 `results/part3_diagnostic`。代码仅依赖 NumPy、Pillow。']
    (OUT / 'REPORT.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print('\n'.join(text), flush=True)


if __name__ == '__main__':
    main()
