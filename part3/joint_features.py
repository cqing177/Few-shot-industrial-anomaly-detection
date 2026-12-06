"""Frozen layer/scale fusion; reuse the old numerical operations unchanged."""
import copy
from pathlib import Path

# Import first: this module fixes the existing no-xFormers/BLAS environment.
from multilayer import PortableDINO, combine
from multiscale import align_features, fuse_features, resize_hw
import numpy as np
import torch

SPECS = {
    "single448": ((448,), (11,)),
    "single672": ((672,), (11,)),
    "fused448_672": ((448, 672), (11,)),
    "ml6912": ((448,), (5, 8, 11)),
    "ml6912_672": ((672,), (5, 8, 11)),
    "ml6912_448_672": ((448, 672), (5, 8, 11)),
}
VARIANTS = tuple(SPECS)
NEW_VARIANTS = VARIANTS[-2:]


def check_features(value, grid):
    if value.shape != (grid[0] * grid[1], 384):
        raise ValueError("Unexpected patch feature shape")
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite patch features")
    if np.any(np.linalg.norm(value, axis=1) < 1e-8):
        raise ValueError("Degenerate patch vector")


class JointExtractor:
    def __init__(self, hub_source=None, checkpoint=None, device="cuda:0"):
        hub = Path(torch.hub.get_dir())
        low = PortableDINO(
            hub_source or hub / "facebookresearch_dinov2_main",
            checkpoint or hub / "checkpoints/dinov2_vits14_pretrain.pth", device)
        high = copy.copy(low)
        high.smaller_edge_size = 672
        high.transform = high._dino_transform()
        self.views = {448: low, 672: high}
        if low.model is not high.model or any(p.requires_grad for p in low.model.parameters()):
            raise RuntimeError("Expected one shared frozen model")

    @torch.inference_mode()
    def extract(self, image, variant):
        if variant not in SPECS:
            raise ValueError("Unknown joint variant: " + str(variant))
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an RGB H x W x 3 numpy image")
        scales, layers = SPECS[variant]
        h, w = image.shape[:2]
        values = {}
        for edge in scales:
            view = self.views[edge]
            tensor, grid = view.prepare_image(image)
            rh, rw = resize_hw(h, w, edge)
            if grid != (rh // 14, rw // 14):
                raise ValueError("Preprocessing differs from existing resize/crop geometry")
            outputs = view.model.get_intermediate_layers(
                tensor.unsqueeze(0).to(view.device), n=list(layers), norm=True)
            if len(outputs) != len(layers):
                raise ValueError("Missing requested intermediate layer")
            by_layer = {i: out[0] for i, out in zip(layers, outputs)}
            raw = np.ascontiguousarray(by_layer[11].float().cpu().numpy())
            features = combine(by_layer, layers)
            check_features(raw, grid)
            check_features(features, grid)
            values[edge] = features, raw, grid
        features, raw, grid = values[scales[-1]]
        geometry = dict(low_resize_hw=resize_hw(h, w, 448),
                        high_resize_hw=resize_hw(h, w, 672), grid_hw=grid,
                        border_replication_fraction=0., outside_low_crop_fraction=0.)
        if len(scales) == 2:
            # Single-layer combine deliberately retains raw norms before interpolation.
            aligned, stats = align_features(values[448][0], values[448][2], grid,
                                            geometry["low_resize_hw"], geometry["high_resize_hw"])
            check_features(aligned, grid)
            features = fuse_features(aligned, features)
            geometry.update(stats)
        check_features(features, grid)
        return features, raw, grid, geometry

    def mask(self, raw, grid, variant, enabled=True):
        edge = SPECS[variant][0][-1]
        return self.views[edge].compute_background_mask(
            raw, grid, threshold=10, masking_type=enabled)
