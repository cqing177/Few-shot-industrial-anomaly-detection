"""Fixed 144-run joint study. Subset flags schedule work, never alter the study.

Keeps the validated extractor and original metric/scoring modules unchanged.
No feature cache; interrupted metrics reuse sealed inference outputs.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
import copy
import gc
import time
from pathlib import Path

from joint_features import JointExtractor, NEW_VARIANTS, SPECS, VARIANTS as ALL_VARIANTS
from multilayer_protocol import (ROOT, CATEGORIES, TOL, arguments, check_args,
                                 verify_sources, read_json, read_csv, digest, identity)
from multilayer_runtime import (setup, environment, build_bank, check_masks, shared,
                                atomic_json, seal_run, verified_complete)
from validate_joint import code_hashes as validated_hashes, MemorySample, compare_calibration
import numpy as np
import torch

SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)


def jobs(categories=CATEGORIES, shots=SHOTS, seeds=SEEDS):
    for k in shots:
        for c in categories:
            for s in seeds:
                for v in NEW_VARIANTS:
                    yield c, k, s, v


def read_contract(path):
    value = read_json(path)
    if identity({k: v for k, v in value.items() if k != "id"}) != value["id"]:
        raise ValueError("Contract checksum mismatch: " + str(path))
    return value


def verify_artifacts(folder, contract_id, stamp_name, required):
    path = folder/stamp_name
    if not path.exists():
        return False
    stamp = read_json(path)
    if stamp["contract_id"] != contract_id or not set(required) <= set(stamp["artifacts"]):
        raise ValueError("Artifact contract or required file set mismatch: " + str(folder))
    for name, expected in stamp["artifacts"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or not (folder/rel).resolve().is_relative_to(folder.resolve()):
            raise ValueError("Unsafe artifact path")
        if not (folder/name).is_file() or digest(folder/name) != expected:
            raise ValueError("Completed artifact missing/modified: " + str(folder/name))
    return True


INFERENCE_FILES = ("manifest.json", "config.json", "calibration.csv", "predictions.csv",
                   "inference_metrics.json")


def verify_inference(folder, contract_id):
    if not verify_artifacts(folder, contract_id, "inference_complete.json", INFERENCE_FILES):
        return False
    stamp = read_json(folder/"inference_complete.json")
    for row in read_csv(folder/"predictions.csv"):
        if row["map"] not in stamp["artifacts"]:
            raise ValueError("Prediction map missing from inference seal")
    return True


def verify_validation(folder, shots, source_id, env):
    protocol = read_contract(folder/"protocol.json")
    if not verified_complete(folder, protocol["id"]):
        raise ValueError("Normal validation not complete: " + str(folder))
    report = read_json(folder/"validation.json")
    expected_variants = list(ALL_VARIANTS if shots == 1 else NEW_VARIANTS)
    if (report["status"] != "PASS" or report["protocol_id"] != protocol["id"]
            or report["shots"] != shots or protocol["shots"] != shots
            or protocol["seed"] != 0 or protocol["variants"] != expected_variants
            or set(protocol["categories"]) != set(CATEGORIES)
            or set(report["categories"]) != set(CATEGORIES)
            or report["completed_runs"] != 6*len(expected_variants)
            or report["test_images_read"] != 0 or report["mask_and_bank_pair_checks"] != "PASS"
            or protocol["source_contract"] != source_id
            or protocol["code_sha256"] != validated_hashes()
            or protocol["environment"] != env):
        raise ValueError("Validation scope/source/code/environment mismatch: " + str(folder))
    return protocol


def scale_peer(args, spec, scale_id):
    """Read only the old fields used as controls, verifying each saved hash."""
    folder = args.scale_source/"fused448_672"/spec["category"]/f"{spec['shots']}shot_seed{spec['seed']}"
    stamp = read_json(folder/"complete.json")
    if stamp["contract_id"] != scale_id:
        raise ValueError("Existing scale control identity mismatch")
    for name in ("manifest.json", "calibration.csv", "predictions.csv", "inference_metrics.json"):
        if digest(folder/name) != stamp["artifacts"][name]:
            raise ValueError("Existing scale control changed: " + str(folder/name))
    if read_json(folder/"manifest.json") != spec["manifest"]:
        raise ValueError("Existing scale reference/calibration manifest differs")
    return folder


def paired_control(folder, peer):
    if read_json(folder/"manifest.json") != read_json(peer/"manifest.json"):
        raise ValueError("Control manifest mismatch")
    for name in ("calibration.csv", "predictions.csv"):
        check_masks(read_csv(folder/name), read_csv(peer/name))
    current = read_json(folder/"inference_metrics.json")
    old = read_json(peer/"inference_metrics.json")
    for name in ("memory_bank_mib", "memory_bank_patches"):
        if current[name] != old[name]:
            raise ValueError("High-resolution control bank size differs")
    return "PASS"


def compare_normal_stage(args, spec, variant, rows, threshold):
    if spec["seed"] != 0 or spec["shots"] not in (1, 8):
        return None
    validation = args.validation1 if spec["shots"] == 1 else args.validation8
    folder = validation/spec["category"]/variant
    if read_json(folder/"manifest.json") != spec["manifest"]:
        raise ValueError("Normal-stage manifest mismatch")
    return compare_calibration(rows, threshold, read_csv(folder/"calibration.csv"),
                               float(read_json(folder/"result.json")["threshold"]))


def infer(args, extractor, folder, spec, variant, contract, masking, rotation):
    started = time.perf_counter()
    category, shots, seed = spec["category"], spec["shots"], spec["seed"]
    manifest = spec["manifest"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"maps").mkdir(exist_ok=True)
    (folder/"calibration_maps").mkdir(exist_ok=True)
    atomic_json(folder/"manifest.json", manifest)
    np.random.seed(seed)
    torch.manual_seed(seed)
    warm = shared.image(manifest["references"][0])
    for _ in range(5):
        extractor.extract(warm, variant)
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"BUILD {variant} {category} {shots}shot seed{seed}", flush=True)
    with MemorySample() as bank_ram:
        index, size, bank_seconds = build_bank(extractor, manifest, variant, rotation)
    bank_gpu = torch.cuda.max_memory_allocated()/1024**2
    test_rng = np.random.get_state()
    torch.cuda.reset_peak_memory_stats()
    cal_started = time.perf_counter()
    calibration, cal_patches = [], []
    for n, name in enumerate(manifest["calibration"]):
        row, patch, keep = shared.predict(extractor, index, name, variant, masking)
        calibration.append(row)
        cal_patches.append(patch.ravel())
        np.savez_compressed(folder/"calibration_maps"/f"{n:02d}.npz",
                            patch_distances=patch, keep=keep.reshape(patch.shape))
    calibration_seconds = time.perf_counter()-cal_started
    calibration_gpu = torch.cuda.max_memory_allocated()/1024**2
    threshold = float(np.percentile([r["score"] for r in calibration], 95))
    display = float(np.percentile(np.concatenate(cal_patches), 99))
    del cal_patches
    if not np.isfinite(threshold) or not np.isfinite(display):
        raise ValueError("Nonfinite calibration result")
    regression = compare_normal_stage(args, spec, variant, calibration, threshold)
    shared.write_csv(folder/"calibration.csv", calibration)
    atomic_json(folder/"config.json", dict(contract_id=contract["id"], variant=variant,
        layers_1based=[6, 9, 12], scales=list(SPECS[variant][0]), layer_weights=[1/3]*3,
        scale_weights=[1/len(SPECS[variant][0])]*len(SPECS[variant][0]),
        threshold=threshold, pixel_display_threshold=display,
        calibration_map_order=manifest["calibration"], feature_cache=False,
        display_rule="99th percentile calibration distances; not a probability",
        normal_stage_regression=regression))
    np.random.set_state(test_rng)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    expected = read_csv(spec["source_folder"]/"predictions.csv")
    wanted = {r["file"]: r for r in expected}
    rows = []
    with MemorySample() as query_ram:
        for group in ("bad", "good"):
            filenames = shared.list_images(args.data_root/category/"test"/group)
            for number, filename in enumerate(filenames, 1):
                name = f"{category}/test/{group}/{filename}"
                row, patch, keep = shared.predict(extractor, index, name, variant, masking)
                if name not in wanted or not np.isfinite(row["score"]) or not np.isfinite(patch).all():
                    raise ValueError("Unexpected test file or nonfinite output: " + name)
                mapname = f"maps/{group}_{Path(filename).stem}.npz"
                np.savez_compressed(folder/mapname, patch_distances=patch, keep=keep.reshape(patch.shape))
                row.update(label=int(group == "bad"), map=mapname,
                    mask=f"{category}/ground_truth/bad/{Path(filename).stem}.png" if group == "bad" else "",
                    threshold=threshold, decision="NG" if row["score"] > threshold else "OK")
                rows.append(row)
                if number % 25 == 0 or number == len(filenames):
                    print(f"  {variant} {category} {shots}shot seed{seed} {group}: {number}/{len(filenames)}", flush=True)
    by_file = {r["file"]: r for r in rows}
    if len(rows) != len(by_file) or set(by_file) != set(wanted):
        raise ValueError("Test inventory differs from Part 2")
    rows = [by_file[r["file"]] for r in expected]
    if [r["label"] for r in rows] != [int(r["label"]) for r in expected]:
        raise ValueError("Test labels differ from Part 2")
    shared.write_csv(folder/"predictions.csv", rows)
    stats = dict(category=category, shots=shots, seed=seed, variant=variant,
        test_images=len(rows), threshold=threshold, memory_bank_mib=size/1024**2,
        memory_bank_patches=int(index.ntotal), memory_bank_setup_seconds=bank_seconds,
        calibration_seconds_including_saving=calibration_seconds,
        mean_inference_ms=float(np.mean([r["seconds"] for r in rows])*1000),
        median_inference_ms=float(np.median([r["seconds"] for r in rows])*1000),
        peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,
        construction_peak_gpu_memory_mb=bank_gpu, calibration_peak_gpu_memory_mb=calibration_gpu,
        bank_sampled_peak_rss_mib=bank_ram.peak/1024**2,
        test_sampled_peak_rss_mib=query_ram.peak/1024**2,
        inference_stage_wall_seconds=time.perf_counter()-started)
    del index
    atomic_json(folder/"inference_metrics.json", stats)
    files = [folder/n for n in INFERENCE_FILES]
    files += sorted((folder/"maps").glob("*.npz"))
    files += sorted((folder/"calibration_maps").glob("*.npz"))
    atomic_json(folder/"inference_complete.json", dict(contract_id=contract["id"],
        artifacts={p.relative_to(folder).as_posix(): digest(p) for p in files}))


def summarize(output, contract_id):
    shared.VARIANTS = NEW_VARIANTS
    shared.summarize(output, contract_id)
    path = output/"per_run.csv"
    rows = read_csv(path) if path.exists() else []
    expected = set(jobs())
    observed = {(r["category"], int(r["shots"]), int(r["seed"]), r["variant"]) for r in rows}
    if len(rows) != len(observed) or not observed <= expected:
        raise ValueError("Duplicate or unexpected completed run")
    status = dict(status="COMPLETE" if observed == expected else "PARTIAL",
                  completed_runs=len(observed), expected_runs=len(expected), contract_id=contract_id,
                  feature_cache=False)
    atomic_json(output/"progress.json", status)
    return status


def main():
    parser = arguments(__doc__)
    hub = Path(torch.hub.get_dir())
    parser.set_defaults(hub_source=hub/"facebookresearch_dinov2_main",
                        checkpoint=hub/"checkpoints/dinov2_vits14_pretrain.pth")
    parser.add_argument("--shots", nargs="+", type=int, choices=SHOTS, default=list(SHOTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--validation1", type=Path, default=ROOT/"results/part3_joint_validation_1shot_v1")
    parser.add_argument("--validation8", type=Path, default=ROOT/"results/part3_joint_validation_8shot_v1")
    parser.add_argument("--scale-source", type=Path, default=ROOT/"results/part3_multiscale_v1")
    parser.add_argument("--output", type=Path, default=ROOT/"results/part3_joint_v1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    check_args(args)
    for name in ("validation1", "validation8", "scale_source", "output"):
        setattr(args, name, getattr(args, name).resolve())
    output = args.output
    if (output.parent != (ROOT/"results").resolve() or not output.name.startswith("part3_joint_")
            or output in (args.source, args.validation1, args.validation8, args.scale_source)):
        parser.error("Use a separate results/part3_joint_* output")
    print("Verifying source data and both normal validation stages...", flush=True)
    full_args = copy.copy(args)
    full_args.categories = list(CATEGORIES)
    source, runs = verify_sources(full_args, normal_only=False)
    masking, rotation = setup(args)
    shared.DATA, shared.SOURCE, shared.VARIANTS = args.data_root, args.source, NEW_VARIANTS
    env = environment()
    v1 = verify_validation(args.validation1, 1, source["id"], env)
    v8 = verify_validation(args.validation8, 8, source["id"], env)
    if v8["prerequisite_id"] != v1["id"]:
        raise ValueError("1-shot/8-shot validation chain differs")
    scale = read_contract(args.scale_source/"experiment.json")
    if scale["source_contract"] != source["id"]:
        raise ValueError("Existing scale study uses a different source protocol")
    for name, sha in scale["code_sha256"].items():
        if digest(ROOT/name) != sha:
            raise ValueError("Existing scale study code changed: " + name)
    code = validated_hashes()
    code["part3/evaluate_joint.py"] = digest(Path(__file__))
    contract = dict(schema=1, source_contract=source["id"], validation1_id=v1["id"],
        validation8_id=v8["id"], scale_control_id=scale["id"], code_sha256=code, environment=env,
        categories=list(CATEGORIES), shots=list(SHOTS), seeds=list(SEEDS), variants=list(NEW_VARIANTS),
        scope="6 categories x 4 shots x 3 seeds x 2 new methods = 144; subset CLI schedules only",
        settings="Frozen float32 ViT-S/14; layers 6/9/12 equal weights; 448/672 equal scale weights; "
                 "original coordinate alignment, high raw last-layer PCA; no reference masking; no cache",
        score="Original CPU FAISS normalized L2/2; full masked grid top-1%; unchanged native smoothing",
        calibration="Original first 20 normal training images; independent 95th percentile per run",
        evaluation="Unchanged Part 2 full-resolution pixel AUROC and AUPRO@.30; includes normal zero GT",
        tiny_max=.001, small_max=.01, std_ddof=0, tolerance=TOL,
        timing="Synchronized decode through smoothed native map; five extraction warmups; "
               "bank/calibration/saving/evaluation excluded; not a matched six-method benchmark",
        rss="Process RSS sampled every 25 ms, observation lower bound; not total RAM or bank payload")
    contract["id"] = identity(contract)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"experiment.json").exists():
        if read_json(output/"experiment.json") != contract:
            raise ValueError("Experiment contract changed; preserve results and use a new output")
        if not args.resume:
            parser.error("Existing experiment requires --resume")
    elif any(output.iterdir()):
        parser.error("Output contains files without a contract")
    else:
        atomic_json(output/"experiment.json", contract)
    specs = {(r["category"], r["shots"], r["seed"]): r for r in runs}
    selected = list(jobs(args.categories, args.shots, args.seeds))
    print(f"Requested {len(selected)} / 144 fixed jobs; no feature cache.", flush=True)
    extractor = None
    for c, k, s, variant in selected:
        spec = specs[c, k, s]
        peer = scale_peer(args, spec, scale["id"])
        folder = output/variant/c/f"{k}shot_seed{s}"
        if verify_artifacts(folder, contract["id"], "complete.json", (*INFERENCE_FILES, "metrics.json", "area_groups.csv")):
            paired_control(folder, peer)
            print(f"SKIP verified {variant} {c} {k}shot seed{s}", flush=True)
            continue
        if not verify_inference(folder, contract["id"]):
            if extractor is None:
                extractor = JointExtractor(args.hub_source, args.checkpoint)
            infer(args, extractor, folder, spec, variant, contract, masking[c], rotation[c])
        mask_check = paired_control(folder, peer)
        rows = read_csv(folder/"predictions.csv")
        for row in rows:
            for key in ("label", "original_height", "original_width"):
                row[key] = int(row[key])
        print(f"Evaluating {variant} {c} {k}shot seed{s}", flush=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = read_json(folder/"inference_metrics.json")
        result.update(shared.evaluate_saved(args.data_root, folder, rows, c, s))
        decisions, areas = shared.decision_metrics(rows)
        result.update(decisions)
        torch.cuda.synchronize()
        result["evaluation_wall_seconds"] = time.perf_counter()-start
        result["evaluation_peak_gpu_allocated_mib"] = torch.cuda.max_memory_allocated()/1024**2
        result["paired_scale_mask_and_bank_check"] = mask_check
        atomic_json(folder/"metrics.json", result)
        shared.write_csv(folder/"area_groups.csv", areas)
        seal_run(folder, contract["id"])
        progress = summarize(output, contract["id"])
        print(f"COMPLETE {variant} {c} {k}shot seed{s}: image AUROC={result['image_auroc']:.5f}, "
              f"pixel AUROC={result['pixel_auroc']:.5f}, FPR={result['fpr_calibrated']:.3f}, "
              f"tiny recall={result['tiny_recall']} | progress {progress['completed_runs']}/144", flush=True)
    progress = summarize(output, contract["id"])
    print(f"REQUESTED RUNS COMPLETE; full-study progress {progress['completed_runs']}/144: {output/'per_run.csv'}", flush=True)


if __name__ == "__main__":
    main()
