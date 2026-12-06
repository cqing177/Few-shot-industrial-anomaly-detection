"""Portable source verification and fixed schedule; does not load a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
VARIANTS = ("b12", "ml6912", "l6", "l9")
TOL = 1e-5  # Predeclared cross-device absolute score tolerance; never auto-relaxed.
SMALL_FILES = ("manifest.json", "calibration.csv", "config.json", "predictions.csv", "metrics.json")

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""): h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def safe_file(root, name, normal_only=False):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name:
        raise ValueError("Unsafe relative data path: " + name)
    if normal_only and (len(rel.parts) != 4 or rel.parts[1:3] != ("train", "good")):
        raise ValueError("Normal validation may only read train/good images: " + name)
    target = (Path(root) / name).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError("Path escapes data root")
    return target

def schedule(categories=CATEGORIES, shots=(1,2,4,8), seeds=(0,1,2), stage="all"):
    for c in categories:
        for k in shots:
            for s in seeds:
                variants = ["b12"]
                if stage in ("all", "main"): variants.append("ml6912")
                if k == 1 and stage in ("all", "ablation"): variants += ["l6", "l9"]
                if stage == "ablation" and k != 1: continue
                for v in variants: yield c, k, s, v

def arguments(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", type=Path, default=ROOT/"data/VisA_pytorch/1cls")
    p.add_argument("--source", type=Path, default=ROOT/"results/part2_gpu_eval")
    p.add_argument("--hub-source", type=Path, default=Path.home()/".cache/torch/hub/facebookresearch_dinov2_main")
    p.add_argument("--checkpoint", type=Path, default=Path.home()/".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    return p

def check_args(args):
    for name in ("categories", "shots", "seeds"):
        if hasattr(args, name) and len(set(getattr(args, name))) != len(getattr(args, name)):
            raise ValueError("Duplicate " + name)
    for name in ("data_root","source","hub_source","checkpoint"):
        setattr(args, name, getattr(args, name).resolve())

def verify_sources(args, normal_only=False):
    contract = read_json(args.source/"experiment.json")
    if identity({k:v for k,v in contract.items() if k!="id"}) != contract["id"]:
        raise ValueError("Source contract checksum mismatch")
    cfg = contract["configuration"]
    for name in ("backbones","utils","post_eval"):
        key = f"external/AnomalyDINO-main/src/{name}.py"
        if digest(ROOT/key) != cfg["code_sha256"][key]:
            raise ValueError("Changed original code: " + key)
    key = "tools/gpu_part2_metrics.py"
    if digest(ROOT/key) != cfg["code_sha256"][key]: raise ValueError("Changed evaluator")
    model = cfg["model_provenance"]
    if digest(args.checkpoint) != model["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from Part 2")
    for name, sha in model["source_sha256"].items():
        if digest(safe_file(args.hub_source, name)) != sha:
            raise ValueError("DINO source differs: " + name)
    expected = {r["file"]:r for r in contract["data_files"]}
    runs = []
    for c in args.categories:
        train = sorted(p.name for p in (args.data_root/c/"train/good").iterdir()
                       if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp",".tif",".tiff"))
        for k in ((1,) if normal_only else (1,2,4,8)):
            for s in ((0,) if normal_only else (0,1,2)):
                folder = args.source/c/f"{k}shot_seed{s}"
                stamp = read_json(folder/"complete.json")
                if stamp["contract_id"] != contract["id"]: raise ValueError("Source run identity mismatch")
                names = SMALL_FILES[:3] if normal_only else SMALL_FILES
                for name in names:
                    if digest(folder/name) != stamp["artifacts"][name]:
                        raise ValueError("Modified source artifact: " + str(folder/name))
                m = read_json(folder/"manifest.json")
                if (m["category"],m["shots"],m["seed"],m["short_edge"]) != (c,k,s,448):
                    raise ValueError("Manifest settings mismatch")
                if m["calibration"] != [f"{c}/train/good/{n}" for n in train[:20]]:
                    raise ValueError("Calibration must be the first 20 sorted training files")
                refs = [f"{c}/train/good/{n}" for n in train[20:][s*k:(s+1)*k]]
                if len(m["calibration"]) != 20 or len(refs) != k or m["references"] != refs:
                    raise ValueError("Reference selection differs from original protocol")
                if set(m["references"]) & set(m["calibration"]): raise ValueError("Calibration leakage")
                runs.append(dict(category=c, shots=k, seed=s, manifest=m, source_folder=folder))
    if normal_only:
        names = sorted({n for r in runs for n in r["manifest"]["references"]+r["manifest"]["calibration"]})
    else:
        names = sorted(n for n in expected if n.split("/")[0] in args.categories)
        actual = {p.relative_to(args.data_root).as_posix() for c in args.categories
                  for p in (args.data_root/c).rglob("*") if p.is_file()}
        if actual != set(names): raise ValueError("Data file inventory differs from Part 2")
    for name in names:
        p = safe_file(args.data_root,name,normal_only)
        r = expected[name]
        if p.stat().st_size != r["bytes"] or digest(p) != r["sha256"]:
            raise ValueError("Data content mismatch: "+name)
    return contract, runs

def code_hashes():
    paths = ["part3/multilayer.py","part3/multilayer_protocol.py","part3/multilayer_runtime.py",
             "part3/validate_multilayer.py","part3/evaluate_multilayer.py",
             "part3/evaluate_multiscale.py","part3/validate_multiscale.py","part3/multiscale.py",
             "part1/experiment.py","part2/protocol.py","tools/gpu_part2_metrics.py"]
    paths += [f"external/AnomalyDINO-main/src/{n}.py" for n in ("backbones","utils","post_eval")]
    return {n:digest(ROOT/n) for n in paths}

