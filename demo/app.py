"""Live VisA inspection using the report's fixed 1-shot, seed-0 protocol."""
import base64
import io
import json
import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("part3", "part1", "external/AnomalyDINO-main")]
from joint_features import JointExtractor, SPECS
from multiscale import pack_memory_bank
from baseline import GPUDetector, load_image, CATEGORIES
from src.utils import augment_image, dists2map, get_dataset_info, limit_cpu_threads
from src.post_eval import mean_top1p
import cv2
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from matplotlib import colormaps
from PIL import Image

DATA = Path(os.environ.get("VISA_ROOT", ROOT / "data/VisA_pytorch/1cls"))
METHODS = {
    "S": ("Dual-scale fusion", "part3_multiscale_v1/fused448_672", "fused448_672"),
    "part2": ("AnomalyDINO", "part2_gpu_eval", "single448"),
    "B672": ("High-resolution control", "part3_multiscale_v1/single672", "single672"),
    "M448": ("Layer fusion", "part3_multilayer_v1/ml6912", "ml6912"),
    "M672": ("Layer fusion", "part3_joint_v1/ml6912_672", "ml6912_672"),
    "J": ("Joint fusion", "part3_joint_v1/ml6912_448_672", "ml6912_448_672"),
    "part1": ("RGB differencing", "part1_gpu", None),
}
COMPARE = {"compare": ["part2", "S"], "both": ["part1", "part2"], "joint": ["S", "J"]}
PRESETS = [
    "capsules/test/good/011.JPG", "capsules/test/bad/047.JPG",
    "fryum/test/bad/031.JPG", "candle/test/bad/051.JPG",
    "candle/test/bad/068.JPG", "cashew/test/good/467.JPG",
    "candle/test/good/0363.JPG", "chewinggum/test/bad/000.JPG",
    "pipe_fryum/test/bad/000.JPG",
]
_, _, MASK, ROTATE = get_dataset_info("VisA", "agnostic")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
lock = threading.Lock()


def label(method):
    return {"part1": "Template", "part2": "B448"}.get(method, method)


def description(method):
    title, _, variant = METHODS[method]
    sizes, layers = SPECS[variant] if variant else ((448,), ())
    detail = " + ".join(map(str, sizes)) + " px"
    if layers:
        detail += " / layers " + ", ".join(str(i + 1) for i in layers)
    return f"{label(method)} · {title} · {detail}"


def folder(category, method):
    rel = Path(METHODS[method][1]) / category / "1shot_seed0"
    for base in [ROOT / "published_results", ROOT / "results", ROOT / "github-release/published_results"]:
        path = base / rel
        if (path / "config.json").is_file() and (base.name != "results" or (path / "complete.json").is_file()):
            return path
    raise ValueError(f"Missing calibration metadata for {rel}. See demo/README.md.")


def metadata(category, method):
    path = folder(category, method)
    cfg, manifest = [json.loads((path / name).read_text(encoding="utf-8"))
                     for name in ("config.json", "manifest.json")]
    refs, cal = manifest["references"], manifest["calibration"]
    if (manifest["category"], manifest["shots"], manifest["seed"]) != (category, 1, 0) or (
            len(refs) != 1 or len(set(cal)) != 20 or set(refs).intersection(cal)):
        raise ValueError("Inconsistent reference or calibration split")
    if cfg.get("variant", METHODS[method][2]) != METHODS[method][2]:
        raise ValueError("Wrong calibration variant")
    return refs, float(cfg["threshold"])


def png(array):
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def decode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in ("JPEG", "PNG") or im.width * im.height > 20_000_000:
            raise ValueError("Use a JPEG or PNG up to 20 megapixels.")
        if max(im.size) > 4 * min(im.size):
            raise ValueError("Use a product crop with aspect ratio between 1:4 and 4:1.")
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode this image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=1)
def extractor():
    return JointExtractor()


@lru_cache(maxsize=4)
def initialize(category, method):
    refs, threshold = metadata(category, method)
    variant = METHODS[method][2]
    if variant is None:
        return GPUDetector([load_image(DATA / p) for p in refs]), refs, threshold
    features = []
    for p in refs:
        rgb = decode((DATA / p).read_bytes())
        for aug in augment_image(rgb) if ROTATE[category] else [rgb]:
            features.append(extractor().extract(aug, variant)[0])
    bank = pack_memory_bank(features)
    faiss.normalize_L2(bank)
    index = faiss.IndexFlatL2(bank.shape[1])
    index.add(bank)
    return index, refs, threshold


@torch.inference_mode()
def predict(raw, category, method, rgb=None):
    rgb = decode(raw) if rgb is None else rgb
    engine, refs, threshold = initialize(category, method)
    variant = METHODS[method][2]
    torch.cuda.synchronize()
    start = time.perf_counter()
    if variant is None:
        processed = load_image(io.BytesIO(raw))
        if tuple(processed.shape) != tuple(engine.references.shape[1:]):
            raise ValueError("Template requires the reference aspect ratio. Try S for this image.")
        amap, score, _ = engine(processed)
        native = F.interpolate(torch.as_tensor(amap, device="cuda")[None, None],
                               size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        display = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        if display.shape != rgb.shape:
            raise ValueError("Save the image upright without EXIF rotation before using Template.")
        scale = 0.65
    else:
        features, last, grid, _ = extractor().extract(rgb, variant)
        state = np.random.get_state()
        try:
            np.random.seed(0)
            keep = extractor().mask(last, grid, variant, MASK[category])
        finally:
            np.random.set_state(state)
        if not keep.any():
            raise ValueError("No foreground patches. Check the category and product framing.")
        query = np.ascontiguousarray(features[keep], dtype=np.float32)
        faiss.normalize_L2(query)
        patch = np.zeros(len(features), dtype=float)
        patch[keep] = engine.search(query, 1)[0][:, 0] / 2
        score = float(mean_top1p(patch))
        native = dists2map(patch.reshape(grid), rgb.shape)
        display, scale = rgb, 0.5
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not np.isfinite([score, threshold]).all() or not np.isfinite(native).all():
        raise ValueError("Non-finite prediction")
    heat = (colormaps["turbo"](np.clip(native / scale, 0, 1))[:, :, :3] * 255).astype("uint8")
    return dict(method=method, label=label(method), description=description(method),
                score=float(score), threshold=threshold, decision="NG" if score > threshold else "OK",
                heatmap=png(heat), overlay=png((display * .45 + heat * .55).astype("uint8")),
                seconds=elapsed, reference=refs, display_max=scale)


@app.get("/")
def home():
    return render_template("index.html", categories=CATEGORIES, presets=PRESETS,
                           methods={m: description(m) for m in METHODS})


@app.post("/predict")
def api():
    try:
        category = request.form.get("category")
        method = request.form.get("method", "S")
        preset = request.form.get("preset", "")
        if category not in CATEGORIES or method not in (*METHODS, *COMPARE):
            raise ValueError("Invalid category or method.")
        if preset:
            if preset not in PRESETS or preset.split("/")[0] != category:
                raise ValueError("Select an example from the chosen category.")
            raw = (DATA / preset).read_bytes()
        else:
            upload = request.files.get("image")
            if not upload:
                raise ValueError("Choose an image or a VisA example.")
            raw = upload.read()
        rgb = decode(raw)
        with lock:
            results = [predict(raw, category, m, rgb) for m in COMPARE.get(method, [method])]
        return jsonify(input=png(rgb), results=results)
    except (ValueError, OSError, RuntimeError, cv2.error) as ex:
        return jsonify(error=str(ex)), 400


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    limit_cpu_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False


if __name__ == "__main__":
    setup()
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=False)
