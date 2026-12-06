"""Replay PCA RNG order and diagnose eight fixed baseline cases (all 3 selections).

No baseline files modified. Cached frozen features are shared across selections,
but PCA is recomputed in the original calibration/test order for each selection.
This diagnostic run is not a latency benchmark or a new method evaluation.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from audit_baseline import ROOT, SOURCE, DATA, sha, read_json, csv_rows

sys.path.insert(0, str(ROOT / 'external/AnomalyDINO-main'))
from src.backbones import DINOv2Wrapper
from src.utils import augment_image, get_dataset_info, list_images, limit_cpu_threads
from src.post_eval import mean_top1p

OUT = ROOT / 'results/part3_case_diagnostic'
TOL = 1e-6


class LocalDINO(DINOv2Wrapper):
    def load_model(self):
        repo = Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_main'
        model = torch.hub.load(str(repo), self.model_name, source='local')
        model.eval()
        model.requires_grad_(False)
        self.patch_size = model.patch_size
        self.transform = self._dino_transform()
        return model.to(self.device)


def rgb(name):
    a = cv2.imread(str(DATA / name), cv2.IMREAD_COLOR)
    assert a is not None, name
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def search(index, features):
    f = np.ascontiguousarray(features, dtype=np.float32).copy()
    if not len(f):
        return np.empty(0, dtype=np.float32)
    faiss.normalize_L2(f)
    return index.search(f, 1)[0][:, 0] / 2


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'arrays').mkdir(exist_ok=True)
    (OUT / 'figures').mkdir(exist_ok=True)
    contract = read_json(SOURCE / 'experiment.json')
    cfg = contract['configuration']
    # Fail before running if baseline code, checkpoint, or model source has changed.
    for name in ['src/backbones.py', 'src/utils.py', 'src/post_eval.py']:
        rel = 'external/AnomalyDINO-main/' + name
        assert sha(ROOT / rel) == cfg['code_sha256'][rel], rel
    mp = cfg['model_provenance']
    assert sha(Path(mp['checkpoint'])) == mp['checkpoint_sha256']
    for name, expected in mp['source_sha256'].items():
        assert sha(Path(mp['torch_hub_source']) / name) == expected, name
    hashes = {r['file']: r['sha256'] for r in contract['data_files']}
    cases = csv_rows(ROOT / 'results/part3_diagnostic/diagnostic_cases.csv')
    assert len(cases) == 8
    for case in cases:
        if int(case['label']):
            maskname = case['category'] + '/ground_truth/bad/' + Path(case['file']).stem + '.png'
            assert sha(DATA / maskname) == hashes[maskname]
    torch.cuda.set_device('cuda:0')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    limit_cpu_threads(2)
    model = LocalDINO('dinov2_vits14', 'cuda:0', 448)
    _, _, masking, rotation = get_dataset_info('VisA', 'agnostic')
    details, checks = [], []
    for category in sorted({r['category'] for r in cases}):
        selected = {r['file']: r for r in cases if r['category'] == category}
        cache = {}
        def features(name):
            if name not in cache:
                assert sha(DATA / name) == hashes[name], name
                tensor, grid = model.prepare_image(rgb(name))
                cache[name] = (model.extract_features(tensor), grid)
            return cache[name]
        for seed in range(3):
            np.random.seed(seed); torch.manual_seed(seed)
            folder = SOURCE / category / f'1shot_seed{seed}'
            stamp = read_json(folder / 'complete.json')
            assert stamp['contract_id'] == contract['id']
            for name in ['manifest.json', 'config.json', 'predictions.csv', 'calibration.csv']:
                assert sha(folder / name) == stamp['artifacts'][name]
            manifest = read_json(folder / 'manifest.json')
            config = read_json(folder / 'config.json')
            predictions = {r['file']: r for r in csv_rows(folder / 'predictions.csv')}
            reference = []
            for name in manifest['references']:
                assert sha(DATA / name) == hashes[name]
                im = rgb(name)
                for augmented in augment_image(im) if rotation[category] else [im]:
                    t, grid = model.prepare_image(augmented)
                    reference.append(model.extract_features(t))
            bank = np.concatenate(reference).astype('float32')
            faiss.normalize_L2(bank)
            index = faiss.IndexFlatL2(bank.shape[1]); index.add(bank)
            test_rng = np.random.get_state()
            cal_scores = []
            cal_old = {r['file']: float(r['score']) for r in csv_rows(folder / 'calibration.csv')}
            for name in manifest['calibration']:
                f, grid = features(name)
                keep = model.compute_background_mask(f, grid, threshold=10, masking_type=masking[category])
                a = np.zeros(len(f), dtype=float); a[keep] = search(index, f[keep])
                score = float(mean_top1p(a)); cal_scores.append(score)
                assert abs(score-cal_old[name]) <= TOL, (name, score, cal_old[name])
            threshold = float(np.percentile(cal_scores, 95))
            assert abs(threshold-config['threshold']) <= TOL
            np.random.set_state(test_rng)
            # Advance PCA on every preceding test image, just as the baseline did.
            targets_remaining = set(selected)
            for group in ['bad', 'good']:
                for filename in list_images(DATA / category / 'test' / group):
                    name = f'{category}/test/{group}/{filename}'
                    f, grid = features(name)
                    keep = model.compute_background_mask(f, grid, threshold=10, masking_type=masking[category])
                    if name not in selected:
                        continue
                    old = predictions[name]
                    assert sha(folder / old['map']) == stamp['artifacts'][old['map']]
                    raw = search(index, f).astype(float)
                    masked = np.zeros(len(f), dtype=float)
                    masked[keep] = search(index, f[keep])
                    # Full-query vs subset-query FAISS arithmetic can differ slightly.
                    assert np.allclose(raw[keep], masked[keep], atol=TOL, rtol=0)
                    with np.load(folder / old['map']) as z:
                        saved = z['patch_distances']
                    map_error = float(np.max(np.abs(masked.reshape(grid)-saved)))
                    score = float(mean_top1p(masked))
                    assert map_error <= TOL and abs(score-float(old['score'])) <= TOL, (name, seed, map_error)
                    assert int(keep.sum()) == int(old['foreground_patches'])
                    assert (score > threshold) == (old['decision'] == 'NG')
                    summary = analyze(name, seed, selected[name], old, raw.reshape(grid), masked.reshape(grid), keep.reshape(grid), threshold)
                    details.append(summary)
                    checks.append(dict(file=name, seed=seed, map_max_abs_error=map_error, score_abs_error=abs(score-float(old['score'])),
                                       calibration_max_abs_error=max(abs(v-cal_old[n]) for n,v in zip(manifest['calibration'],cal_scores)),
                                       threshold_abs_error=abs(threshold-config['threshold'])))
                    stem = f'{category}_{group}_{Path(name).stem}_seed{seed}'
                    np.savez_compressed(OUT / 'arrays' / (stem+'.npz'), raw=raw.reshape(grid), masked=masked.reshape(grid), keep=keep.reshape(grid), calibration_scores=cal_scores)
                    if seed == 0 or selected[name]['role'] == 'reference_sensitive_tiny':
                        plot_rng = np.random.get_state()
                        plot_case(name, stem, model, summary, raw.reshape(grid), masked.reshape(grid), keep.reshape(grid), cal_scores, config['pixel_display_threshold'])
                        np.random.set_state(plot_rng)
                    targets_remaining.remove(name)
                if not targets_remaining:
                    break
            assert not targets_remaining
            print(f'PASS {category} seed {seed}: calibrated threshold and {len(selected)} target maps reproduced', flush=True)
        del cache
    write_csv('case_metrics.csv', details)
    write_csv('reproduction_checks.csv', checks)
    build_report(details, checks)
    (OUT / 'provenance.json').write_text(json.dumps(dict(source_contract=contract['id'], checkpoint_sha256=mp['checkpoint_sha256'],
        tolerance=TOL, source_code_verified=True, source_data_hashes_verified=True, script_sha256=sha(Path(__file__)),
        device=torch.cuda.get_device_name(), notes='Feature cache used across seeds; PCA stream replayed; not a performance benchmark.'), indent=2), encoding='utf-8')


def ground_truth(name, shape):
    if '/good/' in name:
        return np.zeros(shape[:2], dtype=bool)
    path = DATA / name.split('/')[0] / 'ground_truth/bad' / (Path(name).stem+'.png')
    return np.asarray(Image.open(path).convert('L')) > 0


def analyze(name, seed, case, old, raw, masked, keep, threshold):
    im = rgb(name); h,w = im.shape[:2]; gh,gw = raw.shape
    rh = 448 if h <= w else int(448*h/w)
    rw = 448 if w <= h else int(448*w/h)
    gt = ground_truth(name, im.shape)
    y,x = np.where(gt)
    py = np.floor((y+.5)*rh/h/14).astype(int); px = np.floor((x+.5)*rw/w/14).astype(int)
    valid = (py<gh)&(px<gw)
    hit = np.zeros(raw.shape, bool); hit[py[valid],px[valid]] = True
    retained = float(keep[py[valid],px[valid]].sum()/len(y)) if len(y) else ''
    k = max(1,int(masked.size*.01)); top=np.argsort(-masked.ravel(),kind='stable')[:k]
    return dict(file=name, seed=seed, role=case['role'], label=int(case['label']), decision=old['decision'],
        score=float(mean_top1p(masked.ravel())), threshold=threshold, raw_score=float(mean_top1p(raw.ravel())),
        gt_pixel_keep_fraction=retained, gt_overlap_patches=int(hit.sum()), gt_kept_patches=int((hit&keep).sum()),
        gt_raw_max=float(raw[hit].max()) if hit.any() else '', gt_masked_max=float(masked[hit].max()) if hit.any() else '',
        gt_best_rank=int((masked > masked[hit].max()).sum()+1) if hit.any() else '',
        gt_topk_count=int(hit.ravel()[top].sum()), top_k=k, patch_max=float(masked.max()), foreground_patches=int(keep.sum()))


def plot_case(name, stem, model, s, raw, masked, keep, cal, display_max):
    im=rgb(name); h,w=im.shape[:2]; gt=ground_truth(name,im.shape)
    tensor,grid=model.prepare_image(im)
    resized=np.clip(tensor.permute(1,2,0).numpy()*np.array([.229,.224,.225])+np.array([.485,.456,.406]),0,1)
    rh=448 if h<=w else int(448*h/w); rw=448 if w<=h else int(448*w/h)
    gt_small=cv2.resize(gt.astype('uint8'),(rw,rh),interpolation=cv2.INTER_NEAREST)[:resized.shape[0],:resized.shape[1]]
    if gt.any():
        y,x=np.where(gt); cx=(x.min()+x.max())/2; cy=(y.min()+y.max())/2
        half=max(35,(x.max()-x.min()+1)*.7,(y.max()-y.min()+1)*.7)
    else:
        yy,xx=np.unravel_index(masked.argmax(),masked.shape)
        cx=(xx+.5)*14*w/rw; cy=(yy+.5)*14*h/rh; half=80
    x0,x1=max(0,int(cx-half)),min(w,int(cx+half+1)); y0,y1=max(0,int(cy-half)),min(h,int(cy+half+1))
    sx0,sx1=int(x0*rw/w),min(resized.shape[1],int(np.ceil(x1*rw/w)))
    sy0,sy1=int(y0*rh/h),min(resized.shape[0],int(np.ceil(y1*rh/h)))
    fig,axes=plt.subplots(2,4,figsize=(18,9),layout='constrained')
    ax=axes.ravel()
    ax[0].imshow(im); ax[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='cyan',lw=2)); ax[0].set_title('Input and inspected region')
    ax[1].imshow(im[y0:y1,x0:x1]); local=gt[y0:y1,x0:x1]
    if local.any(): ax[1].contour(local,levels=[.5],colors=['red'],linewidths=.8)
    ax[1].set_title('Original crop (red: defect GT)')
    ax[2].imshow(resized[sy0:sy1,sx0:sx1],interpolation='nearest')
    small=gt_small[sy0:sy1,sx0:sx1]
    if small.any() and not small.all(): ax[2].contour(small,levels=[.5],colors=['red'],linewidths=.8)
    ax[2].set_title('448 input crop (nearest GT projection)')
    ax[3].imshow(resized)
    overlay=np.zeros((*keep.shape,4)); overlay[~keep]=[0,0,0,.75]
    ax[3].imshow(overlay,extent=(0,resized.shape[1],resized.shape[0],0),interpolation='nearest')
    if gt_small.any(): ax[3].contour(gt_small,levels=[.5],colors=['red'],linewidths=.7)
    ax[3].set_title('PCA mask (dark = suppressed)')
    for a,arr,title in [(ax[4],raw,'Distances before mask'),(ax[5],masked,'Distances after mask + top patches')]:
        heat=a.imshow(arr,cmap='magma',vmin=0,vmax=display_max,interpolation='nearest')
        a.set_title(title); fig.colorbar(heat,ax=a,shrink=.7,extend='max')
    hit=np.zeros(raw.shape,bool)
    if gt.any():
        gy,gx=np.where(gt)
        py=np.floor((gy+.5)*rh/h/14).astype(int); px=np.floor((gx+.5)*rw/w/14).astype(int)
        valid=(py<raw.shape[0])&(px<raw.shape[1]); hit[py[valid],px[valid]]=True
        hy,hx=np.where(hit)
        for a in [ax[4],ax[5]]:
            a.scatter(hx,hy,marker='s',facecolors='none',edgecolors='#00ff60',s=70,linewidths=1.2)
        ax[4].set_title('Before mask (green squares = GT patches)')
    top=np.argsort(-masked.ravel(),kind='stable')[:s['top_k']]; ty,tx=np.unravel_index(top,masked.shape)
    ax[5].scatter(tx,ty,facecolors='none',edgecolors='cyan',s=40,linewidths=.8)
    ax[6].bar(np.arange(1,len(top)+1),masked.ravel()[top],color=['#269e52' if hit.ravel()[i] else '#336e91' for i in top])
    ax[6].axhline(s['score'],color='#e09624',label='Top-1% mean')
    ax[6].axhline(s['threshold'],color='#c52f45',ls='--',label='Image threshold')
    ax[6].set_title('Top patches (green bars overlap GT)'); ax[6].set_xlabel('Patch rank'); ax[6].legend(fontsize=7)
    ax[7].scatter(np.arange(1,21),sorted(cal),s=24,color='#336e91',label='Normal calibration')
    ax[7].axhline(s['score'],color='#e09624',label='Test image score')
    ax[7].axhline(s['threshold'],color='#c52f45',ls='--',label='95th percentile')
    ax[7].set_title('20 normal calibration image scores'); ax[7].set_xlabel('Sorted image rank'); ax[7].legend(fontsize=8)
    for a in ax[:6]: a.axis('off')
    fig.suptitle(f"{name} | seed {s['seed']} | {s['decision']} | score {s['score']:.5f} / threshold {s['threshold']:.5f}",fontsize=15)
    fig.savefig(OUT/'figures'/(stem+'.png'),dpi=140); plt.close(fig)


def build_report(details,checks):
    lines=['# Part 3：八张代表图的深入诊断','',
        '全部 8 张图 × 3 个参考选择均重新推理。每组 20 张正常校准图重新计算分数；按原顺序推进 PCA 随机状态。冻结特征在参考选择间缓存，运行时间不用于效率比较。','',
        f"24 个缓存异常图和分数均在绝对容差 {TOL} 内复现；最大 patch 差异 {max(r['map_max_abs_error'] for r in checks):.3g}。",'',
        '## seed 0 结果','',
        '| 图像 | 判断 | 分数 / 阈值 | GT 像素落在保留 patch 的比例 | GT patch 最佳排名 | top 1% 中 GT patch 数 |',
        '|---|---|---|---|---|---|']
    for s in details:
        if s['seed'] != 0: continue
        retained=f"{s['gt_pixel_keep_fraction']:.3%}" if s['label'] else 'N/A'
        lines.append(f"| {s['file']} | {s['decision']} | {s['score']:.5f} / {s['threshold']:.5f} | {retained} | {s['gt_best_rank']} | {s['gt_topk_count']} / {s['top_k']} |")
    lines += ['', '## 主要发现与研究决定','',
        '1. 所选 6 张 Tiny 图在三个参考选择下，GT 像素投影到的 patch 全部被保留。这批案例不支持“微小缺陷被 PCA 删除”为主要解释，不能推广到全部测试图。capsules/066 的对应比例约为 99.980%，也不存在大面积删除。',
        '2. fryum/031 的三个参考选择中，GT patch 都包含全图最高分，但 top 1% 中仅 1/15 个 patch 与 GT 重叠；最终三个选择都漏检。cashew/055 在 seed 0/1 也有全图最高的 GT patch，但 top 1% 中仅 1/10 个 patch 与 GT 重叠。',
        '3. 不能只看图像判断是否正确：candle/056 在 seed 1 判为 NG，但 GT patch 的最高排名为 16，没有进入 top 11。这提示图像级正确检出与准确定位应分开评价。',
        '4. candle/059 在 seed 0 漏检、seed 1 检出，然而分数从 0.22853 降至 0.20539；阈值同时从 0.25081 降至 0.20501。结果变化不能直接解释为特征变好，必须同时看分数和校准阈值。',
        '5. capsules/066 的 GT patch 最高排名为 13/22/13，说明较大缺陷同样可能没有突出的局部异常响应。面积不是唯一决定因素。',
        '继续方向 A，但把动机写成“微小缺陷的局部异常响应未必转化为可靠的图像级检出”。保持掩膜、聚合规则与校准协议固定，比较 448、672、等权双尺度；不根据这些测试案例搜索聚合器或权重。',
        '下一阶段先用正常训练/校准图验证高分辨率和融合实现、几何对齐及资源成本，再进行完整对照实验。诊断本身尚未证明多尺度能够改善这些错误。',
        '', '## 解释边界','',
        '- GT 保留比例是原图缺陷像素中心投影到 patch 网格后，被 PCA 保留的比例。它不是物体前景分割精度，也不等于像素级定位召回率。',
        '- 若 GT patch 已保留且局部高分，图像仍被判 OK，只能确认现有聚合与阈值下漏检；不能证明改变聚合器就会改善整体性能。',
        '- raw_score 仅表示掩膜前距离的 top 1% 均值。去掉掩膜会改变正常校准分数，不能沿用原阈值宣称检测改善。',
        '- 热图颜色范围使用各组正常校准 patch 的既有 99th percentile；超过范围的分数饱和显示。掩膜前后使用同一颜色范围。不同类别/seed 的色条不一定相同。',
        '- patch 图展示原始网格，不是平滑后的像素评估图。局部放大图的 GT 用最近邻投影，极小 GT 可能在显示时消失；定量保留比例使用原图像素中心投影。',
        '- 正常误报图没有物体前景真值，不能仅凭 PCA 掩膜就宣称错误来自背景。',
        '- 案例由基线错误选择，仅用于解释机制，不用于模型或权重调参。','',
        '## 文件','',
        '- case_metrics.csv：全部 24 次诊断，包括掩膜前分数、GT 保留率、GT patch 排名。',
        '- reproduction_checks.csv：逐案例复现误差与正常校准复现误差。',
        '- arrays/：掩膜前距离 raw、掩膜后距离 masked、布尔掩膜 keep、正常校准分数。',
        '- figures/：8 张 seed 0 诊断图，以及参考选择敏感案例的 seed 1/2 对照图。','',
        '运行：`.venv-part2/Scripts/python.exe part3/diagnose_cases.py`。需要项目数据、Part 2 结果、原缓存 DINOv2 源码与权重，以及 CUDA 环境。',
        '仅重绘：追加 `--render-only`；读取已保存数组，不加载模型权重。', '', '## 诊断图', '']
    for p in sorted((OUT/'figures').glob('*.png')):
        lines += [f'### {p.stem}', '', f'![{p.stem}](figures/{p.name})', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:18]),flush=True)


def render_existing():
    """Regenerate figures from verified arrays without loading model weights."""
    wrapper = DINOv2Wrapper.__new__(DINOv2Wrapper)
    wrapper.smaller_edge_size = 448
    wrapper.patch_size = 14
    wrapper.transform = wrapper._dino_transform()
    for row in csv_rows(OUT/'case_metrics.csv'):
        seed = int(row['seed'])
        if seed != 0 and row['role'] != 'reference_sensitive_tiny':
            continue
        for key in ['seed', 'label', 'top_k']:
            row[key] = int(row[key])
        for key in ['score', 'threshold']:
            row[key] = float(row[key])
        name=row['file']; category,_,group,filename=name.split('/')
        stem=f'{category}_{group}_{Path(filename).stem}_seed{seed}'
        with np.load(OUT/'arrays'/(stem+'.npz')) as z:
            display=read_json(SOURCE/category/f'1shot_seed{seed}'/'config.json')['pixel_display_threshold']
            plot_case(name,stem,wrapper,row,z['raw'],z['masked'],z['keep'],z['calibration_scores'],display)
    print('Rendered 10 figures from verified arrays.',flush=True)


if __name__=='__main__':
    if '--render-only' in sys.argv:
        render_existing()
    else:
        main()
