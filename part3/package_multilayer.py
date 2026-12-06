"""Create an offline portable archive; never loads a model or evaluates images."""
import argparse
import json
import tarfile
from pathlib import Path
from multilayer_protocol import ROOT, CATEGORIES, SMALL_FILES, digest, read_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"dist/part3_multilayer_code.tar.gz")
    p.add_argument("--source",type=Path,default=ROOT/"results/part2_gpu_eval")
    p.add_argument("--include-model",action="store_true")
    p.add_argument("--include-data",action="store_true")
    p.add_argument("--data-root",type=Path,default=ROOT/"data/VisA_pytorch/1cls")
    p.add_argument("--hub-source",type=Path,default=Path.home()/".cache/torch/hub/facebookresearch_dinov2_main")
    p.add_argument("--checkpoint",type=Path,default=Path.home()/".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
    args=p.parse_args()
    if args.output.exists(): p.error("Output already exists; select a new filename")
    entries={}
    def add(src,dst):
        src=Path(src)
        if not src.is_file(): raise FileNotFoundError(src)
        if dst in entries and entries[dst]!=src: raise ValueError("Duplicate archive path")
        entries[dst]=src
    core=["part3/multilayer.py","part3/multilayer_protocol.py","part3/multilayer_runtime.py",
          "part3/validate_multilayer.py","part3/evaluate_multilayer.py","part3/test_multilayer.py",
          "part3/package_multilayer.py","part3/README_MULTILAYER_REMOTE.md","part3/requirements-multilayer.txt",
          "part3/MULTILAYER_STUDY_PLAN.md","part3/multiscale.py","part3/validate_multiscale.py",
          "part3/evaluate_multiscale.py","part1/experiment.py","part2/protocol.py","tools/gpu_part2_metrics.py"]
    for name in core: add(ROOT/name,name)
    for f in (ROOT/"external/AnomalyDINO-main/src").rglob("*.py"): add(f,f.relative_to(ROOT).as_posix())
    for name in ("LICENSE", "LICENSE.md", "README.md"):
        f=ROOT/"external/AnomalyDINO-main"/name
        if f.is_file(): add(f,f.relative_to(ROOT).as_posix())
    add(args.source/"experiment.json","results/part2_gpu_eval/experiment.json")
    for c in CATEGORIES:
        for k in (1,2,4,8):
            for s in (0,1,2):
                rel=f"{c}/{k}shot_seed{s}"
                for n in SMALL_FILES+("complete.json",):
                    add(args.source/rel/n,f"results/part2_gpu_eval/{rel}/{n}")
    if args.include_model:
        mp=read_json(args.source/"experiment.json")["configuration"]["model_provenance"]
        if digest(args.checkpoint)!=mp["checkpoint_sha256"]: raise ValueError("Wrong checkpoint")
        for name,sha in mp["source_sha256"].items():
            if digest(args.hub_source/name)!=sha: raise ValueError("Wrong hub source: "+name)
        for f in args.hub_source.rglob("*"):
            if f.is_file() and not any(n in (".git","__pycache__") for n in f.relative_to(args.hub_source).parts):
                add(f,"assets/dinov2/"+f.relative_to(args.hub_source).as_posix())
        add(args.checkpoint,"assets/dinov2_vits14_pretrain.pth")
    if args.include_data:
        for c in CATEGORIES:
            for f in (args.data_root/c).rglob("*"):
                if f.is_file(): add(f,"data/VisA_pytorch/1cls/"+f.relative_to(args.data_root).as_posix())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix(args.output.suffix+".tmp")
    with tarfile.open(temp,"w:gz") as archive:
        for name,src in sorted(entries.items()):
            archive.add(src,arcname="cv-part3-multilayer/"+name,recursive=False)
    temp.replace(args.output)
    print(json.dumps(dict(archive=str(args.output.resolve()),files=len(entries),bytes=args.output.stat().st_size,
                          sha256=digest(args.output),includes_model=args.include_model,includes_data=args.include_data),indent=2))

if __name__=="__main__": main()

