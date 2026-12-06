"""Frozen DINOv2 scale variants. No model is loaded on import."""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external/AnomalyDINO-main'))
from src.backbones import DINOv2Wrapper

VARIANTS = ('single448', 'single672', 'fused448_672')


def resize_hw(h, w, edge):
    """Match torchvision's integer short-edge resize BEFORE patch cropping."""
    if min(h, w) <= 0:
        raise ValueError('Image dimensions must be positive')
    return (edge, int(edge*w/h)) if h <= w else (int(edge*h/w), edge)


def align_features(low, low_grid, high_grid, low_resize, high_resize):
    """Bilinearly sample low features at high patch centers in original coordinates.

    A patch center in the high resized image maps to low resized coordinates by
    the ratio of the uncropped resize dimensions. grid_sample uses edge-based
    coordinates with align_corners=False. Outside the low center lattice we use
    border replication (explicitly fixed, never tuned on test images).
    """
    lh, lw = low_grid
    hh, hw = high_grid
    if low.shape[0] != lh*lw:
        raise ValueError('Feature count does not match low grid')
    dtype = torch.float32
    y = (torch.arange(hh, dtype=dtype)+.5)*14*low_resize[0]/high_resize[0]
    x = (torch.arange(hw, dtype=dtype)+.5)*14*low_resize[1]/high_resize[1]
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    grid = torch.stack((2*xx/(lw*14)-1, 2*yy/(lh*14)-1), dim=-1)[None]
    source = torch.as_tensor(low, dtype=dtype).reshape(lh,lw,-1).permute(2,0,1)[None]
    sampled = F.grid_sample(source,grid,mode='bilinear',padding_mode='border',align_corners=False)
    result = sampled[0].permute(1,2,0).reshape(hh*hw,-1).numpy()
    result = np.ascontiguousarray(result, dtype=np.float32)
    stats = {
        'border_replication_fraction': float(((xx<7)|(xx>(lw-.5)*14)|(yy<7)|(yy>(lh-.5)*14)).float().mean()),
        'outside_low_crop_fraction': float(((xx>lw*14)|(yy>lh*14)).float().mean()),
    }
    return result, stats


def fuse_features(aligned_low, high):
    if aligned_low.shape != high.shape:
        raise ValueError('Both branches must have matching aligned shapes')
    lo=F.normalize(torch.as_tensor(aligned_low,dtype=torch.float32),dim=-1)
    hi=F.normalize(torch.as_tensor(high,dtype=torch.float32),dim=-1)
    mixed=(lo+hi)*.5
    if torch.any(torch.linalg.vector_norm(mixed,dim=-1)<1e-8):
        raise ValueError('Degenerate fused vector')
    return np.ascontiguousarray(F.normalize(mixed,dim=-1).numpy(), dtype=np.float32)


def pack_memory_bank(parts):
    """FAISS requires float32 in row-major (C-contiguous) memory.

    astype alone can preserve the non-C strides of concatenated feature views.
    Enforce the layout explicitly at the external-library boundary.
    """
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


class LocalDINO(DINOv2Wrapper):
    def load_model(self):
        repo=Path(torch.hub.get_dir())/'facebookresearch_dinov2_main'
        checkpoint=Path(torch.hub.get_dir())/'checkpoints/dinov2_vits14_pretrain.pth'
        if not repo.is_dir() or not checkpoint.is_file():
            raise FileNotFoundError('Expected existing Part 2 Torch Hub source and checkpoint')
        model=torch.hub.load(str(repo),self.model_name,source='local')
        model.eval().requires_grad_(False)
        self.patch_size=model.patch_size
        self.transform=self._dino_transform()
        return model.to(self.device)


class ScaleExtractor:
    def __init__(self, device='cuda:0'):
        low=LocalDINO('dinov2_vits14',device,448)
        high=copy.copy(low)
        high.smaller_edge_size=672
        high.transform=high._dino_transform()
        self.views={448:low,672:high}
        assert low.model is high.model
        assert not any(p.requires_grad for p in low.model.parameters())

    def extract(self, image, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        h,w=image.shape[:2]
        selected=(448,672) if variant=='fused448_672' else ((448,) if variant=='single448' else (672,))
        values={}
        for edge in selected:
            tensor,grid=self.views[edge].prepare_image(image)
            rh,rw=resize_hw(h,w,edge)
            assert grid==(rh//14,rw//14)
            values[edge]=(self.views[edge].extract_features(tensor),grid)
        edge=selected[-1]; raw,grid=values[edge]
        meta={'low_resize_hw':resize_hw(h,w,448),'high_resize_hw':resize_hw(h,w,672),
              'grid_hw':grid,'border_replication_fraction':0.,'outside_low_crop_fraction':0.}
        if variant=='fused448_672':
            aligned,stats=align_features(values[448][0],values[448][1],grid,meta['low_resize_hw'],meta['high_resize_hw'])
            features=fuse_features(aligned,raw)
            meta.update(stats)
        else:
            features=raw
        if not np.isfinite(features).all():
            raise ValueError('Non-finite features')
        return features,raw,grid,meta

    def mask(self, raw, grid, variant, enabled=True):
        # PCA always sees RAW single-scale last-layer features; A1/A2 share 672.
        edge=448 if variant=='single448' else 672
        return self.views[edge].compute_background_mask(raw,grid,threshold=10,masking_type=enabled)
