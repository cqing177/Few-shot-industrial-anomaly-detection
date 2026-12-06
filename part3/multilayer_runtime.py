"""Shared numerical pipeline, isolated from the frozen experiment files."""
import importlib.metadata
import os
import platform
import time
import numpy as np
import torch
import faiss
from multilayer import LayerExtractor
from multilayer_protocol import *
import evaluate_multiscale as shared
from src.utils import augment_image, limit_cpu_threads, get_dataset_info
from experiment import atomic_json, seal_run, verified_complete

def setup(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. Select the intended Python environment and GPU.")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    limit_cpu_threads(2)
    # Reuse unchanged scorer/metrics with explicit relocated data bindings.
    shared.DATA = args.data_root
    shared.VARIANTS = VARIANTS
    _, _, masking, rotation = get_dataset_info("VisA", "agnostic")
    return masking, rotation

def environment():
    libs = {n:importlib.metadata.version(n) for n in
            ("torch","torchvision","numpy","Pillow","scipy","opencv-python","faiss-cpu","scikit-learn")}
    return dict(python=platform.python_version(),platform=platform.platform(),
                gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
                cuda=torch.version.cuda,libraries=libs,xformers_disabled=os.environ.get("XFORMERS_DISABLED"),
                tf32=False,cpu_threads=2)

def build_bank(extractor, manifest, variant, rotation):
    torch.cuda.synchronize()
    start=time.perf_counter()
    parts=[]
    for name in manifest["references"]:
        im=shared.image(name)
        for aug in augment_image(im) if rotation else [im]:
            f,_,_,_=extractor.extract(aug,variant);parts.append(f)
    bank=shared.pack_memory_bank(parts)
    faiss.normalize_L2(bank)
    index=faiss.IndexFlatL2(bank.shape[1]);index.add(bank)
    size=bank.nbytes
    torch.cuda.synchronize()
    return index,size,time.perf_counter()-start

def calibrate(extractor,index,manifest,variant,masking,normal_only=False):
    rows=[]
    for name in manifest["calibration"]:
        if normal_only: safe_file(shared.DATA,name,True)
        row,_,_=shared.predict(extractor,index,name,variant,masking)
        rows.append(row)
    return rows,float(np.percentile([r["score"] for r in rows],95))

def baseline_error(rows,source_folder):
    old={r["file"]:float(r["score"]) for r in read_csv(source_folder/"calibration.csv")}
    if set(old)!={r["file"] for r in rows}: raise ValueError("Calibration file set mismatch")
    error=max(abs(r["score"]-old[r["file"]]) for r in rows)
    if error>TOL:
        raise ValueError(f"Cross-device baseline calibration error {error:.3g} exceeds {TOL}; inspect environment, do not auto-relax tolerance.")
    return error

def check_masks(a,b):
    if {r["file"]:r["mask_sha256"] for r in a}!={r["file"]:r["mask_sha256"] for r in b}:
        raise ValueError("Last-layer PCA masks differ between paired methods")

def summarize(output,contract_id):
    shared.summarize(output,contract_id)
    p=output/"summary.csv"
    if p.exists():
        rows=read_csv(p)
        rows=[r for r in rows if r["variant"] not in ("l6","l9") or r["shots"]=="1"]
        shared.write_csv(p,rows)

