"""Exact external-sort pixel metrics; full-resolution float64 scores, no bins."""
import tempfile
import shutil
from pathlib import Path
import numpy as np
from scipy.ndimage import label

DT = np.dtype([('score', '<f8'), ('positive', '<i8'), ('weight', '<f8')])


def pixel_metrics(pairs, workdir, chunk_size=250_000):
    """pairs is a callable yielding scores and masks; bounded RAM, disk-backed merge."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    positives = negatives = regions = total = 0
    # Preflight requires only masks and one reconstructed map at a time.
    print('Scanning full-resolution maps for disk-space preflight...', flush=True)
    images = 0
    for scores, mask in pairs():
        total += mask.size
        images += 1
        if images % 20 == 0:
            print(f'Preflight: {images} images scanned', flush=True)
    required = total * DT.itemsize * 2 + 256 * 1024**2
    if shutil.disk_usage(workdir).free < required:
        raise ValueError(f'Need at least {required / 1024**3:.1f} GiB free temporary disk space')
    with tempfile.TemporaryDirectory(prefix='external_sort_', dir=workdir) as tmp:
        paths = []
        print(f'Sorting {images} images / {total:,} pixels; temporary disk budget {required/1024**3:.1f} GiB', flush=True)
        for image_index, (scores, mask) in enumerate(pairs(), 1):
            scores = np.asarray(scores, dtype=np.float64)
            mask = np.asarray(mask, dtype=bool)
            if scores.shape != mask.shape or not np.isfinite(scores).all():
                raise ValueError('Invalid map')
            cc, count = label(mask, np.ones((3, 3), int))
            regions += count
            sizes = np.bincount(cc.ravel())
            positives += int(mask.sum()); negatives += int(mask.size - mask.sum())
            flat, labels = scores.ravel(), cc.ravel()
            for start in range(0, flat.size, chunk_size):
                ids = labels[start:start+chunk_size]
                rec = np.empty(len(ids), DT)
                rec['score'] = flat[start:start+chunk_size]
                rec['positive'] = ids != 0
                rec['weight'] = np.where(ids != 0, 1.0 / sizes[ids], 0.0)
                rec.sort(order='score')
                path = Path(tmp) / f'run_{len(paths)}.bin'
                rec.tofile(path); paths.append((path, len(rec)))
            if image_index % 10 == 0 or image_index == images:
                print(f'Sorted images: {image_index}/{images}; disk runs: {len(paths)}', flush=True)
        if not positives or not negatives or not regions:
            raise ValueError('Both pixel classes and defect regions are required')
        level = 0
        while len(paths) > 1:
            print(f'External merge level {level}: {len(paths)} runs', flush=True)
            merged = []
            for pair in range(0, len(paths), 2):
                if pair + 1 == len(paths):
                    merged.append(paths[pair]); continue
                pa, na = paths[pair]; pb, nb = paths[pair+1]
                a = np.memmap(pa, dtype=DT, mode='r', shape=(na,))
                b = np.memmap(pb, dtype=DT, mode='r', shape=(nb,))
                target = Path(tmp) / f'merge_{level}_{pair}.bin'
                out = np.memmap(target, dtype=DT, mode='w+', shape=(na+nb,))
                # Rank-based merge: left ties precede right ties, no collisions.
                for src, other, side in [(a,b,'left'), (b,a,'right')]:
                    for start in range(0, len(src), chunk_size):
                        block = src[start:start+chunk_size]
                        rank = np.arange(start,start+len(block)) + np.searchsorted(other['score'],block['score'],side=side)
                        out[rank] = block
                if pair % 20 == 0:
                    print(f'Merge level {level}: pair {pair//2+1}/{len(paths)//2}', flush=True)
                out.flush(); del out, a, b, src, other, block
                pa.unlink(); pb.unlink(); merged.append((target, na+nb))
            paths = merged; level += 1
        path, size = paths[0]
        records = np.memmap(path, dtype=DT, mode='r', shape=(size,))
        tp = fp = 0; pro_sum = 0.0; auc = area = max_f1 = 0.0
        pending_score = None; pending_p = pending_n = 0; pending_w = 0.0

        def consume_batch(ps, ns, ws):
            nonlocal tp, fp, pro_sum, auc, area, max_f1
            if not len(ps):
                return
            tps = tp + np.cumsum(ps, dtype=np.int64)
            fps = fp + np.cumsum(ns, dtype=np.int64)
            pros = np.minimum((pro_sum + np.cumsum(ws, dtype=np.float64))/regions, 1.0)
            x = np.r_[fp/negatives, fps/negatives]
            recall = np.r_[tp/positives, tps/positives]
            pro = np.r_[min(pro_sum/regions,1.0), pros]
            dx = np.diff(x)
            auc += np.sum(dx*(recall[1:]+recall[:-1])/2)
            width = np.maximum(0, np.minimum(x[1:],.30)-x[:-1])
            ratio = np.divide(width, dx, out=np.zeros_like(width), where=dx>0)
            endpoint = pro[:-1]+np.diff(pro)*ratio
            area += np.sum(width*(pro[:-1]+endpoint)/2)
            max_f1 = max(max_f1,float(np.max(2*tps/(positives+tps+fps))))
            tp=int(tps[-1]); fp=int(fps[-1]); pro_sum+=float(np.sum(ws))

        print('Accumulating globally ranked pixel metrics...', flush=True)
        for block_index, end in enumerate(range(size, 0, -chunk_size), 1):
            block = records[max(0,end-chunk_size):end][::-1]
            starts = np.r_[0, np.flatnonzero(block['score'][1:] != block['score'][:-1])+1]
            ps = np.add.reduceat(block['positive'],starts)
            ns = np.diff(np.r_[starts,len(block)])-ps
            ws = np.add.reduceat(block['weight'],starts)
            values = block['score'][starts]
            if pending_score is not None:
                if values[0] == pending_score:
                    ps[0]+=pending_p; ns[0]+=pending_n; ws[0]+=pending_w
                else:
                    consume_batch(np.array([pending_p]),np.array([pending_n]),np.array([pending_w]))
            consume_batch(ps[:-1],ns[:-1],ws[:-1])
            if block_index % 100 == 0:
                print(f'Metric scan: {min(block_index*chunk_size,size):,}/{size:,} pixels', flush=True)
            pending_score=values[-1]; pending_p=int(ps[-1]); pending_n=int(ns[-1]); pending_w=float(ws[-1])
        consume_batch(np.array([pending_p]),np.array([pending_n]),np.array([pending_w]))
        del records, block
    return dict(pixel_auroc=float(auc), pixel_f1_max=float(max_f1), pixel_aupro_030=float(area/0.30))


def evaluate_saved(data, folder, rows, category, seed):
    from PIL import Image
    from src.utils import dists2map
    from src.post_eval import mean_top1p
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
    def pairs():
        for row in rows:
            with np.load(folder / row['map']) as archive:
                patches = archive['patch_distances']
            scores = dists2map(patches,(row['original_height'],row['original_width'],3))
            if int(row['label']):
                with Image.open(data / row['mask']) as image:
                    mask = np.asarray(image) > 0
            else:
                mask = np.zeros(scores.shape,bool)
            yield scores,mask
    result = pixel_metrics(pairs,folder)
    scores=[]
    for row in rows:
        with np.load(folder / row['map']) as archive:
            scores.append(mean_top1p(archive['patch_distances'].flatten()))
    labels=[int(r['label']) for r in rows]
    p,r,_=precision_recall_curve(labels,scores)
    f=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=(p+r)!=0)
    result.update(image_auroc=float(roc_auc_score(labels,scores)), image_ap=float(average_precision_score(labels,scores)),image_f1_max=float(f.max()))
    return result
