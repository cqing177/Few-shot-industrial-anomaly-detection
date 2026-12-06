"""Portable 448-only multi-layer study: 72 b12 + 72 ml6912 + 36 ablations."""
from pathlib import Path
import os
# Bound BLAS workers before NumPy imports, including on many-core servers.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
import time
import numpy as np
import torch
from multilayer_protocol import *
from multilayer_runtime import *

def infer(extractor,folder,spec,variant,contract,masking,rotation):
    m=spec["manifest"];c,k,s=spec["category"],spec["shots"],spec["seed"]
    folder.mkdir(parents=True,exist_ok=True);(folder/"maps").mkdir(exist_ok=True)
    atomic_json(folder/"manifest.json",m)
    np.random.seed(s);torch.manual_seed(s)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    index,size,setup_seconds=build_bank(extractor,m,variant,rotation)
    construction_peak=torch.cuda.max_memory_allocated()/1024**2
    test_rng=np.random.get_state()
    cal,threshold=calibrate(extractor,index,m,variant,masking)
    cal_error=baseline_error(cal,spec["source_folder"]) if variant=="b12" else None
    shared.write_csv(folder/"calibration.csv",cal)
    atomic_json(folder/"config.json",dict(contract_id=contract["id"],variant=variant,
        layers_1based={"b12":[12],"ml6912":[6,9,12],"l6":[6],"l9":[9]}[variant],
        resolution=448,threshold=threshold,feature_cache=False))
    np.random.set_state(test_rng)
    warm=shared.image(m["references"][0])
    for _ in range(5): extractor.extract(warm,variant)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    old=read_csv(spec["source_folder"]/"predictions.csv")
    wanted={r["file"]:r for r in old}
    rows=[];max_error=0.
    for group in ("bad","good"):
        names=shared.list_images(shared.DATA/c/"test"/group)
        for i,filename in enumerate(names,1):
            name=f"{c}/test/{group}/{filename}"
            row,patch,keep=shared.predict(extractor,index,name,variant,masking)
            if name not in wanted: raise ValueError("Unexpected test file")
            if variant=="b12":
                max_error=max(max_error,abs(row["score"]-float(wanted[name]["score"])))
                if max_error>TOL: raise ValueError(f"Baseline test score mismatch {name}: {max_error}; inspect remote environment")
            mapname=f"maps/{group}_{Path(filename).stem}.npz"
            np.savez_compressed(folder/mapname,patch_distances=patch,keep=keep.reshape(patch.shape))
            row.update(label=int(group=="bad"),map=mapname,
                mask=f"{c}/ground_truth/bad/{Path(filename).stem}.png" if group=="bad" else "",
                threshold=threshold,decision="NG" if row["score"]>threshold else "OK")
            rows.append(row)
            if i%25==0 or i==len(names):
                print(f"  {variant} {c} {k}shot seed{s} {group}: {i}/{len(names)}",flush=True)
    by_file={r["file"]:r for r in rows}
    if set(by_file)!=set(wanted): raise ValueError("Test inventory mismatch")
    rows=[by_file[r["file"]] for r in old]
    if [r["label"] for r in rows]!=[int(r["label"]) for r in old]: raise ValueError("Test labels mismatch")
    shared.write_csv(folder/"predictions.csv",rows)
    stats=dict(category=c,shots=k,seed=s,variant=variant,test_images=len(rows),threshold=threshold,
        memory_bank_mib=size/1024**2,memory_bank_patches=index.ntotal,memory_bank_setup_seconds=setup_seconds,
        mean_inference_ms=float(np.mean([r["seconds"] for r in rows])*1000),
        peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,
        construction_peak_gpu_memory_mb=construction_peak,baseline_calibration_error=cal_error,
        baseline_test_score_error=max_error if variant=="b12" else None)
    atomic_json(folder/"inference_metrics.json",stats)
    files=[p for p in folder.rglob("*") if p.is_file() and
           (p.suffix==".npz" or p.name in ("manifest.json","config.json","calibration.csv","predictions.csv","inference_metrics.json"))]
    atomic_json(folder/"inference_complete.json",dict(contract_id=contract["id"],
        artifacts={p.relative_to(folder).as_posix():digest(p) for p in files}))

def paired_masks(output,folder,c,k,s,v,contract_id):
    if v=="b12": return "baseline"
    peer=output/"b12"/c/f"{k}shot_seed{s}"
    if not shared.verify_inference(peer,contract_id): raise ValueError("Same-device baseline missing")
    if read_json(peer/"manifest.json")!=read_json(folder/"manifest.json"):
        raise ValueError("Paired reference lists differ")
    for name in ("calibration.csv","predictions.csv"):
        check_masks(read_csv(folder/name),read_csv(peer/name))
    return "PASS"

def main():
    p=arguments(__doc__)
    p.add_argument("--shots",type=int,nargs="+",choices=[1,2,4,8],default=[1,2,4,8])
    p.add_argument("--seeds",type=int,nargs="+",choices=[0,1,2],default=[0,1,2])
    p.add_argument("--stage",choices=["all","main","ablation"],default="all")
    p.add_argument("--validation",type=Path,default=ROOT/"results/part3_layer_validation_v1")
    p.add_argument("--output",type=Path,default=ROOT/"results/part3_multilayer_v1")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args();check_args(args)
    output=args.output.resolve();validation=args.validation.resolve()
    if output==args.source or output.is_relative_to(args.source) or output==validation or output.is_relative_to(validation):
        p.error("Output must be separate from sources and validation")
    print("Checking source protocol, relocated weights and dataset fingerprints...",flush=True)
    source,runs=verify_sources(args,normal_only=False)
    masking,rotation=setup(args)
    vp=read_json(validation/"protocol.json");vr=read_json(validation/"validation.json")
    if not verified_complete(validation,vp["id"]): raise ValueError("Validation is not sealed")
    if vr["status"]!="PASS" or vr["protocol_id"]!=vp["id"]: raise ValueError("Validation incomplete")
    if not set(args.categories)<=set(vr["categories"]): raise ValueError("Validate requested categories first")
    if vp["code_sha256"]!=code_hashes() or vp["environment"]!=environment() or vp["source_contract"]!=source["id"]:
        raise ValueError("Code/environment/source changed since normal validation; rerun validation in a new directory")
    contract=dict(schema=1,source_contract=source["id"],validation_id=vp["id"],
        validation_sha256=digest(validation/"validation.json"),code_sha256=code_hashes(),
        environment=environment(),scope="72 b12 + 72 ml6912 + 18 l6 + 18 l9",
        settings="Frozen 448; norm-mean-norm layers 6/9/12; PCA raw layer 12; original scorer; no cache",
        tolerance=TOL,timing="Synchronized decode through smoothed native map incl. backbone; excludes saving, bank/calibration/evaluation; warmup 5",
        calibration="Same first 20 normal training images; 95th percentile per run",
        metrics="Original full-resolution pixel evaluator; AUPRO cap .30; macro six classes then population std over three selections")
    contract["id"]=identity(contract)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"experiment.json").exists():
        if read_json(output/"experiment.json")!=contract: raise ValueError("Output contract changed; use a new directory")
        if not args.resume: p.error("Existing output requires --resume")
    else:
        if any(output.iterdir()): p.error("Output contains unknown files")
        atomic_json(output/"experiment.json",contract)
    specs={(r["category"],r["shots"],r["seed"]):r for r in runs}
    extractor=None
    jobs=list(schedule(args.categories,args.shots,args.seeds,args.stage))
    print(f"Requested {len(jobs)} jobs (includes paired same-device b12; completed jobs are verified and skipped).",flush=True)
    for c,k,s,v in jobs:
        folder=output/v/c/f"{k}shot_seed{s}"
        if verified_complete(folder,contract["id"]):
            paired_masks(output,folder,c,k,s,v,contract["id"])
            print(f"SKIP verified {v} {c} {k}shot seed{s}",flush=True);continue
        if not shared.verify_inference(folder,contract["id"]):
            if extractor is None: extractor=LayerExtractor(args.hub_source,args.checkpoint)
            infer(extractor,folder,specs[c,k,s],v,contract,masking[c],rotation[c])
        mask_check=paired_masks(output,folder,c,k,s,v,contract["id"])
        rows=read_csv(folder/"predictions.csv")
        for r in rows:
            for key in ("label","original_height","original_width"): r[key]=int(r[key])
        print(f"Evaluating {v} {c} {k}shot seed{s}",flush=True)
        torch.cuda.reset_peak_memory_stats()
        result=read_json(folder/"inference_metrics.json")
        result.update(shared.evaluate_saved(args.data_root,folder,rows,c,s))
        result["peak_gpu_memory_including_evaluation_mb"]=torch.cuda.max_memory_allocated()/1024**2
        decisions,areas=shared.decision_metrics(rows);result.update(decisions)
        result["paired_mask_check"]=mask_check
        atomic_json(folder/"metrics.json",result);shared.write_csv(folder/"area_groups.csv",areas)
        seal_run(folder,contract["id"]);summarize(output,contract["id"])
        print(f"COMPLETE {v} {c} {k}shot seed{s}: image AUROC={result['image_auroc']:.5f}, FPR={result['fpr_calibrated']:.3f}, tiny recall={result['tiny_recall']}",flush=True)
    summarize(output,contract["id"])
    completed=sum((output/v/c/f"{k}shot_seed{s}"/"complete.json").exists() for c,k,s,v in schedule())
    print(f"REQUESTED RUNS COMPLETE; full-study progress {completed}/180: {output/'per_run.csv'}",flush=True)

if __name__=="__main__": main()

