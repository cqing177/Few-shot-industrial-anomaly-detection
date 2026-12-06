"""Exact GPU rank metrics. No binning or per-image score normalization.

AUPRO uses 8-connected GT regions, equal region weights, linear interpolation
at FPR=0.30, and area / 0.30, matching the official AnomalyDINO protocol.
Connected-component labeling uses scipy on CPU; score ranking uses torch.
"""
import numpy as np
import torch
from scipy.ndimage import label


def bounded_area(x, y, limit=0.30):
    # Preserve vertical segments (duplicate x). Clip each segment at limit.
    x0, x1 = x[:-1], x[1:]
    width = (torch.minimum(x1, x1.new_tensor(limit))-x0).clamp(min=0)
    width = torch.minimum(width, x1-x0)
    end_y = y[:-1] + (y[1:]-y[:-1])*width/(x1-x0).clamp(min=1e-30)
    return ((y[:-1]+end_y)*width/2).sum()/limit


@torch.inference_mode()
def pixel_metrics(pairs, device='cuda:0'):
    """pairs() can be reread and yields (2D float scores, 2D bool masks).

    Only positive scores/region weights are kept, plus one image at a time.
    Negative-only threshold intervals have constant recall/PRO, so endpoints
    immediately before/after each distinct positive score give exact integrals.
    """
    scores_list, weights_list = [], []
    regions, positives, negatives = 0, 0, 0
    for scores, mask in pairs():
        scores = torch.as_tensor(scores, device=device, dtype=torch.float64)
        mask = np.asarray(mask, dtype=bool)
        if scores.shape != mask.shape or not torch.isfinite(scores).all():
            raise ValueError('Invalid map shape or nonfinite scores')
        cc, n = label(mask, np.ones((3, 3), dtype=int))
        regions += n
        positives += int(mask.sum()); negatives += int(mask.size-mask.sum())
        if n:
            indices = torch.as_tensor(mask, device=device)
            scores_list.append(scores[indices])
            sizes = np.bincount(cc.ravel())
            weights_list.append(torch.as_tensor(1.0/sizes[cc[mask]], device=device, dtype=torch.float64))
    if not positives or not negatives or not regions:
        raise ValueError('Metrics require both positive and negative pixels')
    positive = torch.cat(scores_list); weights = torch.cat(weights_list)
    del scores_list, weights_list
    values, inverse, counts = torch.unique(positive, sorted=True, return_inverse=True, return_counts=True)
    weighted = torch.zeros(values.numel(), dtype=torch.float64, device=device)
    weighted.scatter_add_(0, inverse, weights)
    del positive, inverse, weights
    # left index counts positive thresholds strictly below each negative score;
    # right index counts thresholds <= each negative score. Keep ties exact.
    hist_left = torch.zeros(values.numel()+1, device=device, dtype=torch.int64)
    hist_right = torch.zeros_like(hist_left)
    for scores, mask in pairs():
        scores = torch.as_tensor(scores, device=device, dtype=torch.float64)
        neg = scores[~torch.as_tensor(mask, device=device, dtype=torch.bool)]
        for chunk in neg.split(1_000_000):
            hist_left += torch.bincount(torch.searchsorted(values, chunk, right=False), minlength=hist_left.numel())
            hist_right += torch.bincount(torch.searchsorted(values, chunk, right=True), minlength=hist_right.numel())
    greater = hist_left.flip(0).cumsum(0).flip(0)[1:].double()
    greater_equal = hist_right.flip(0).cumsum(0).flip(0)[1:].double()
    count = counts.double()
    auc = (count*(negatives-greater_equal+0.5*(greater_equal-greater))).sum()/(positives*negatives)
    tp = count.flip(0).cumsum(0)
    fp = greater_equal.flip(0)
    ap = (count.flip(0)/positives * tp/(tp+fp)).sum()
    pro_after = weighted.flip(0).cumsum(0)/regions
    pro_before = torch.cat([pro_after.new_zeros(1), pro_after[:-1]])
    x = torch.stack([greater.flip(0)/negatives, greater_equal.flip(0)/negatives], dim=1).flatten()
    y = torch.stack([pro_before, pro_after], dim=1).flatten()
    x = torch.cat([x.new_zeros(1), x, x.new_ones(1)])
    y = torch.cat([y.new_zeros(1), y, y.new_ones(1)])
    return {'pixel_auroc': auc.item(), 'pixel_f1_max': (2*tp/(positives+tp+fp)).max().item(),
            'pixel_aupro_030': bounded_area(x, y).item()}


@torch.inference_mode()
def image_metrics(labels, scores, device='cuda:0'):
    y = torch.as_tensor(labels, device=device, dtype=torch.bool)
    s = torch.as_tensor(scores, device=device, dtype=torch.float64)
    if y.shape != s.shape or not torch.isfinite(s).all() or not y.any() or y.all():
        raise ValueError('Image metrics require finite scores and both labels')
    order = torch.argsort(s, descending=True)
    s, y = s[order], y[order]
    tp, fp = y.long().cumsum(0).double(), (~y).long().cumsum(0).double()
    end = torch.cat([s[1:] != s[:-1], torch.ones(1, device=device, dtype=torch.bool)])
    tp, fp = tp[end], fp[end]
    recall = torch.cat([tp.new_zeros(1), tp/tp[-1]])
    fpr = torch.cat([fp.new_zeros(1), fp/fp[-1]])
    return {'image_auroc': torch.trapezoid(recall, fpr).item(),
            'image_ap': ((recall[1:]-recall[:-1])*tp/(tp+fp)).sum().item(),
            'image_f1_max': (2*tp/(tp[-1]+tp+fp)).max().item()}


def evaluate_saved(data, folder, rows, category, seed, device='cuda:0'):
    from PIL import Image
    from src.utils import dists2map
    from src.post_eval import mean_top1p
    def pairs():
        for index, row in enumerate(rows, 1):
            with np.load(folder / row['map']) as archive:
                patches = archive['patch_distances']
            scores = dists2map(patches, (row['original_height'], row['original_width'], 3))
            if int(row['label']):
                with Image.open(data / row['mask']) as image:
                    mask = np.asarray(image) > 0
            else:
                mask = np.zeros(scores.shape, bool)
            if index % 20 == 0:
                print(f'GPU pixel pass: {index}/{len(rows)} images', flush=True)
            yield scores, mask
    result = pixel_metrics(pairs, device)
    scores = []
    for row in rows:
        with np.load(folder / row['map']) as archive:
            scores.append(mean_top1p(archive['patch_distances'].flatten()))
    result.update(image_metrics([int(r['label']) for r in rows], scores, device))
    return result
