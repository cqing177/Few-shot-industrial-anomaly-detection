"""Normal-only 448 multi-layer validation. Never opens test images or GT."""
from pathlib import Path
import os
# Bound BLAS workers before NumPy imports, including on many-core servers.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
import numpy as np
import torch
from multilayer_protocol import *
from multilayer_runtime import *

def validate(args):
    check_args(args)
    output=args.output.resolve()
    if output==args.source or output.is_relative_to(args.source):
        raise ValueError("Do not write inside source results")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preserve prior validation; choose a new empty --output")
    source,runs=verify_sources(args,normal_only=True)
    masking,rotation=setup(args)
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(schema=1,source_contract=source["id"],categories=args.categories,
                  code_sha256=code_hashes(),environment=environment(),
                  tolerance=TOL,scope="train/good only, 1-shot seed 0, four variants",
                  settings="448, layers [5,8,11], L2 mean L2; PCA raw block 11; no cache",
                  sources={r["category"]:r["manifest"] for r in runs})
    protocol["id"]=identity(protocol)
    atomic_json(output/"protocol.json",protocol)
    extractor=LayerExtractor(args.hub_source,args.checkpoint)
    results=[]
    for spec in runs:
        c=spec["category"];manifest=spec["manifest"]
        ref=shared.image(str(Path(manifest["references"][0]).as_posix()))
        # Independent official last-block path vs explicit multi-output extraction.
        tensor,grid=extractor.view.prepare_image(ref)
        official=extractor.view.extract_features(tensor)
        _,raw,new_grid,_=extractor.extract(ref,"ml6912")
        if grid!=new_grid or not np.allclose(official,raw,rtol=0,atol=1e-6):
            raise ValueError("Multi-output extraction changed raw last-block features")
        peers={};bank_sizes={}
        for v in VARIANTS:
            np.random.seed(0);torch.manual_seed(0)
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            for _ in range(5): extractor.extract(ref,v)
            index,size,setup_seconds=build_bank(extractor,manifest,v,rotation[c])
            rows,threshold=calibrate(extractor,index,manifest,v,masking[c],normal_only=True)
            error=baseline_error(rows,spec["source_folder"]) if v=="b12" else None
            if v!="b12": check_masks(rows,peers["b12"])
            peers[v]=rows;bank_sizes[v]=size
            if size!=bank_sizes["b12"]: raise ValueError("Memory bank size changed")
            folder=output/c/v;folder.mkdir(parents=True)
            shared.write_csv(folder/"calibration.csv",rows)
            result=dict(category=c,variant=v,status="PASS",calibration_images=len(rows),
                        threshold=threshold,baseline_calibration_error=error,
                        mean_normal_inference_ms=float(np.mean([r["seconds"] for r in rows])*1000),
                        memory_bank_mib=size/1024**2,memory_bank_patches=index.ntotal,
                        bank_setup_seconds=setup_seconds,
                        peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                        mask_check="baseline" if v=="b12" else "PASS")
            atomic_json(folder/"result.json",result);results.append(result)
            print(f"PASS {c:12} {v:8} | {result['mean_normal_inference_ms']:.1f} ms | bank {result['memory_bank_mib']:.2f} MiB",flush=True)
            del index
    shared.write_csv(output/"summary.csv",results)
    report=dict(status="PASS",completed_runs=len(results),categories=args.categories,test_images_read=0,
                protocol_id=protocol["id"],limitations="Normal-only technical validation; not AUROC/FPR/tiny recall evaluation.")
    atomic_json(output/"validation.json",report)
    seal_run(output,protocol["id"])
    print("VALIDATION COMPLETE: "+str(output/"validation.json"),flush=True)

def main():
    p=arguments(__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/part3_layer_validation_v1")
    validate(p.parse_args())

if __name__=="__main__": main()

