"""M448-only efficiency replay; no training or accuracy-metric evaluation.

Reuse the frozen original inference function, including calibration, five
extraction warmups, synchronized per-image timing and inference-only GPU peaks.
Original A6000 outputs are read-only. A failed comparison stops the replay.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"

from pathlib import Path
import json
import numpy as np
from multilayer_protocol import (ROOT, CATEGORIES, TOL, arguments, check_args,
    verify_sources, read_json, read_csv, digest, identity, code_hashes)
from multilayer_runtime import (setup, environment, LayerExtractor, shared,
    atomic_json, seal_run, verified_complete)
from evaluate_multilayer import infer

VARIANT = "ml6912"


def compare_rows(local, remote):
    a = {r["file"]: r for r in local}
    b = {r["file"]: r for r in remote}
    if len(a) != len(local) or len(b) != len(remote) or set(a) != set(b):
        raise ValueError("Duplicate or different prediction inventories")
    errors = [abs(float(a[n]["score"]) - float(b[n]["score"])) for n in a]
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite score comparison")
    result = dict(images=len(a), max_abs_score_error=max(errors),
                  mean_abs_score_error=float(np.mean(errors)),
                  mask_mismatches=sum(a[n]["mask_sha256"] != b[n]["mask_sha256"] for n in a))
    if "decision" in local[0]:
        if any(a[n]["label"] != b[n]["label"] for n in a):
            raise ValueError("Test labels differ")
        result["decision_mismatches"] = sum(a[n]["decision"] != b[n]["decision"] for n in a)
    return result


def compare_run(folder, remote):
    test = compare_rows(read_csv(folder/"predictions.csv"), read_csv(remote/"predictions.csv"))
    cal = compare_rows(read_csv(folder/"calibration.csv"), read_csv(remote/"calibration.csv"))
    threshold_error = abs(float(read_json(folder/"config.json")["threshold"]) -
                          float(read_json(remote/"config.json")["threshold"]))
    passed = (test["max_abs_score_error"] <= TOL and cal["max_abs_score_error"] <= TOL
              and threshold_error <= TOL and test["decision_mismatches"] == 0
              and test["mask_mismatches"] == 0 and cal["mask_mismatches"] == 0)
    return dict(status="PASS" if passed else "REVIEW_REQUIRED", tolerance=TOL,
                test=test, calibration=cal, threshold_abs_error=threshold_error,
                scope="Scores, thresholds, decisions and PCA masks; no pixel-map or AUROC recomputation")


def verify_remote(root, source, specs):
    contract = read_json(root/"experiment.json")
    if identity({k:v for k,v in contract.items() if k != "id"}) != contract["id"]:
        raise ValueError("A6000 contract checksum mismatch")
    if contract["source_contract"] != source["id"]:
        raise ValueError("A6000 and local Part 2 source contracts differ")
    current = code_hashes()
    for name, sha in contract["code_sha256"].items():
        if name in current and current[name] != sha:
            raise ValueError("Original inference code changed: " + name)
    fingerprints = {}
    for spec in specs:
        folder = root/VARIANT/spec["category"]/f'{spec["shots"]}shot_seed{spec["seed"]}'
        stamp = read_json(folder/"inference_complete.json")
        if stamp["contract_id"] != contract["id"]:
            raise ValueError("Remote run contract mismatch")
        for name in ("manifest.json", "config.json", "calibration.csv", "predictions.csv", "inference_metrics.json"):
            sha = digest(folder/name)
            if sha != stamp["artifacts"][name]:
                raise ValueError("Remote artifact changed: " + str(folder/name))
            fingerprints[(folder/name).relative_to(root).as_posix()] = sha
        if read_json(folder/"manifest.json") != spec["manifest"]:
            raise ValueError("Remote reference/calibration manifest differs")
    return contract, fingerprints


def summarize(output, contract):
    rows = []
    for c in CATEGORIES:
        for k in (1, 2, 4, 8):
            for s in (0, 1, 2):
                folder = output/VARIANT/c/f"{k}shot_seed{s}"
                if verified_complete(folder, contract["id"]):
                    rows.append(read_json(folder/"efficiency_metrics.json"))
    if rows:
        shared.write_csv(output/"per_run.csv", rows)
        summary = []
        for c in (*CATEGORIES, "six_category_macro"):
            for k in (1, 2, 4, 8):
                selected = [r for r in rows if r["shots"] == k and
                            (c == "six_category_macro" or r["category"] == c)]
                seed_values = []
                for s in (0, 1, 2):
                    group = [r for r in selected if r["seed"] == s]
                    if len(group) == (6 if c == "six_category_macro" else 1):
                        seed_values.append([np.mean([r[m] for r in group]) for m in
                                            ("mean_inference_ms", "peak_gpu_memory_mb")])
                item = dict(variant=VARIANT, category=c, shots=k,
                            seeds_completed=len(seed_values),
                            status="complete" if len(seed_values) == 3 else "incomplete")
                for i, m in enumerate(("mean_inference_ms", "peak_gpu_memory_mb")):
                    item[m+"_mean"] = float(np.mean(np.array(seed_values)[:, i])) if len(seed_values) == 3 else ""
                    item[m+"_std_population"] = float(np.std(np.array(seed_values)[:, i])) if len(seed_values) == 3 else ""
                item["max_run_peak_gpu_memory_mib"] = max((r["peak_gpu_memory_mb"] for r in selected), default="")
                summary.append(item)
        shared.write_csv(output/"summary.csv", summary)
    atomic_json(output/"progress.json", dict(completed=len(rows), expected=72,
        status="COMPLETE" if len(rows) == 72 else "PARTIAL", all_completed_comparisons="PASS"))
    return len(rows)


def main():
    p = arguments(__doc__)
    p.add_argument("--shots", nargs="+", type=int, choices=[1,2,4,8], default=[1,2,4,8])
    p.add_argument("--seeds", nargs="+", type=int, choices=[0,1,2], default=[0,1,2])
    p.add_argument("--remote", type=Path, default=ROOT/"server_backup_multilayer/results/part3_multilayer_v1")
    p.add_argument("--output", type=Path, default=ROOT/"results/part3_m448_local_efficiency_v1")
    p.add_argument("--preflight", action="store_true", help="Verify sources and environment without model execution")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    check_args(args)
    output, remote = args.output.resolve(), args.remote.resolve()
    for protected in (args.source, remote, args.data_root, args.hub_source):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Output must be separate from source/data/model directories")
    masking, rotation = setup(args)
    env = environment()
    if "4060" not in env["gpu"]:
        raise ValueError("Expected local RTX 4060; detected " + env["gpu"])
    print("Verifying Part 2 data, model and reference fingerprints (read-only)...", flush=True)
    source, specs = verify_sources(args, normal_only=False)
    # Contract covers all 72 runs even when the CLI schedules a pilot subset.
    all_specs = []
    for c in CATEGORIES:
        for k in (1,2,4,8):
            for s in (0,1,2):
                folder = args.source/c/f"{k}shot_seed{s}"
                all_specs.append(dict(category=c, shots=k, seed=s,
                    manifest=read_json(folder/"manifest.json"), source_folder=folder))
    old, remote_hashes = verify_remote(remote, source, all_specs)
    contract = dict(schema=1, source_contract=source["id"], remote_contract=old["id"],
        remote_artifacts=remote_hashes, code_sha256=code_hashes(),
        runner_sha256=digest(Path(__file__)), environment=env,
        paths=dict(data=str(args.data_root), source=str(args.source), remote=str(remote),
                   checkpoint=str(args.checkpoint), hub_source=str(args.hub_source)),
        scope="M448 only: 6 categories x 4 shots x 3 seeds = 72 inference runs",
        short_edge=448, spatial_preprocess="Aspect-preserving short-edge resize; crop to multiples of 14",
        layers_1based=[6,9,12], feature_extraction_included=True, feature_cache=False,
        batch_size=1, warmup_iterations=5, tolerance=TOL,
        timing="CUDA-synchronized wall time: decode, preprocess, DINOv2, fusion, PCA, CPU FAISS, score, native smoothed map; excludes model load, bank, calibration, warmup, saving, evaluation",
        memory="Peak PyTorch allocated GPU memory during test inference; MiB; model included; CPU FAISS memory excluded",
        evaluation="No accuracy metrics recomputed; original infer() also saves patch maps for traceability")
    contract["id"] = identity(contract)
    if args.preflight:
        print(f"PREFLIGHT PASS: {env['gpu']}; 72 remote M448 runs verified; no inference executed.", flush=True)
        return
    if (output/"experiment.json").exists():
        if read_json(output/"experiment.json") != contract:
            raise ValueError("Environment/code/source changed; use a new output directory")
        if not args.resume:
            p.error("Existing output requires --resume")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output contains unknown files")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output/"experiment.json", contract)
    extractor = None
    jobs = [r for r in specs if r["shots"] in args.shots and r["seed"] in args.seeds]
    print(f"Requested {len(jobs)} M448 runs; full-test inference only.", flush=True)
    for spec in jobs:
        c, k, s = spec["category"], spec["shots"], spec["seed"]
        folder = output/VARIANT/c/f"{k}shot_seed{s}"
        if verified_complete(folder, contract["id"]):
            print(f"SKIP verified {c} {k}shot seed{s}", flush=True)
            continue
        if not shared.verify_inference(folder, contract["id"]):
            if extractor is None:
                extractor = LayerExtractor(args.hub_source, args.checkpoint)
            infer(extractor, folder, spec, VARIANT, contract, masking[c], rotation[c])
        comparison = compare_run(folder, remote/VARIANT/c/f"{k}shot_seed{s}")
        atomic_json(folder/"comparison.json", comparison)
        if comparison["status"] != "PASS":
            raise RuntimeError(f"REVIEW_REQUIRED: {folder/'comparison.json'}; saved inference retained; tolerance unchanged")
        stats = read_json(folder/"inference_metrics.json")
        rows = read_csv(folder/"predictions.csv")
        recomputed = 1000*float(np.mean([float(r["seconds"]) for r in rows]))
        if abs(recomputed - stats["mean_inference_ms"]) > 1e-8:
            raise ValueError("Saved timing mean does not match per-image seconds")
        stats.update(gpu_name=env["gpu"], short_edge=448, feature_extraction_included=True,
            input_shapes_hw=json.dumps(sorted({(int(r["grid_height"])*14, int(r["grid_width"])*14) for r in rows})),
            batch_size=1, comparison_status="PASS",
            max_abs_score_error_vs_a6000=comparison["test"]["max_abs_score_error"],
            threshold_abs_error_vs_a6000=comparison["threshold_abs_error"],
            decision_mismatches_vs_a6000=comparison["test"]["decision_mismatches"])
        atomic_json(folder/"efficiency_metrics.json", stats)
        seal_run(folder, contract["id"])
        count = summarize(output, contract)
        print(f"COMPLETE {count}/72: {c} {k}shot seed{s}; {stats['mean_inference_ms']:.3f} ms/image; {stats['peak_gpu_memory_mb']:.3f} MiB; comparison PASS", flush=True)
    count = summarize(output, contract)
    print(f"REQUESTED RUNS COMPLETE; full-study progress {count}/72: {output/'per_run.csv'}", flush=True)


if __name__ == "__main__":
    main()
