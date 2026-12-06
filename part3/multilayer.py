"""448-only frozen DINOv2 features. Explicit last-block features for PCA."""
import os
import sys
from pathlib import Path

# Keep the original no-xFormers attention backend on local and remote machines.
os.environ["XFORMERS_DISABLED"] = "1"
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/AnomalyDINO-main"))
from src.backbones import DINOv2Wrapper

LAYERS = {"b12": (11,), "ml6912": (5, 8, 11), "l6": (5,), "l9": (8,)}
VARIANTS = tuple(LAYERS)


def combine(outputs, indices):
    selected = [outputs[i].float() for i in indices]
    if not selected or any(x.shape != selected[0].shape for x in selected):
        raise ValueError("Missing or mismatched layer features")
    if not all(torch.isfinite(x).all() for x in selected):
        raise ValueError("Nonfinite layer feature")
    # Single layer preserves the original representation; FAISS normalizes later.
    if len(selected) == 1:
        mixed = selected[0]
    else:
        if any(torch.any(torch.linalg.vector_norm(x, dim=-1) < 1e-8) for x in selected):
            raise ValueError("Degenerate input vector")
        mixed = torch.stack([F.normalize(x, dim=-1) for x in selected]).mean(0)
        if torch.any(torch.linalg.vector_norm(mixed, dim=-1) < 1e-8):
            raise ValueError("Degenerate fused vector")
        mixed = F.normalize(mixed, dim=-1)
    return np.ascontiguousarray(mixed.cpu().numpy(), dtype=np.float32)


class PortableDINO(DINOv2Wrapper):
    def __init__(self, hub_source, checkpoint, device="cuda:0"):
        self.hub_source = Path(hub_source)
        self.checkpoint = Path(checkpoint)
        super().__init__("dinov2_vits14", device, smaller_edge_size=448)

    def load_model(self):
        if not (self.hub_source / "hubconf.py").is_file() or not self.checkpoint.is_file():
            raise FileNotFoundError("Supply local --hub-source and --checkpoint; no downloads are performed")
        model = torch.hub.load(str(self.hub_source), "dinov2_vits14",
                               source="local", pretrained=False)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
        self.patch_size = model.patch_size
        self.transform = self._dino_transform()
        if len(model.blocks) != 12 or model.embed_dim != 384 or self.patch_size != 14:
            raise ValueError("Expected original ViT-S/14, 12 blocks, 384 dimensions")
        return model.to(self.device)


class LayerExtractor:
    def __init__(self, hub_source, checkpoint, device="cuda:0"):
        self.view = PortableDINO(hub_source, checkpoint, device)

    @torch.inference_mode()
    def extract(self, image, variant):
        indices = LAYERS[variant]
        tensor, grid = self.view.prepare_image(image)
        take = sorted(set(indices) | {11})
        outputs = self.view.model.get_intermediate_layers(
            tensor.unsqueeze(0).to(self.view.device), n=take, norm=True)
        features = {i: out[0] for i, out in zip(take, outputs)}
        raw = np.ascontiguousarray(features[11].float().cpu().numpy())
        fused = combine(features, indices)
        if fused.shape != (grid[0] * grid[1], 384):
            raise ValueError("Unexpected patch grid")
        return fused, raw, grid, {"border_replication_fraction": 0.,
                                  "outside_low_crop_fraction": 0.}

    def mask(self, raw, grid, variant, enabled=True):
        # Wrapper.layers remains None: it uses exactly the supplied raw last layer.
        return self.view.compute_background_mask(raw, grid, threshold=10, masking_type=enabled)

