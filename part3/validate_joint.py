"""Normal training images only: joint bank/calibration regression and resources.

No training, test-image reads, metrics evaluation, or feature cache.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
import ctypes
import gc
import threading
from pathlib import Path

from joint_features import JointExtractor, VARIANTS, NEW_VARIANTS
from multilayer import LayerExtractor
from multiscale import ScaleExtractor
from multilayer_protocol import (ROOT, TOL, arguments, check_args, verify_sources,
                                 read_json, read_csv, digest, identity, safe_file)
from multilayer_runtime import (setup, environment, build_bank, calibrate, shared,
                                atomic_json, seal_run, verified_complete)
import numpy as np
import torch

OLD_VARIANTS = VARIANTS[:4]


def current_rss():
    """Current process resident bytes, without an additional dependency."""
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "peak_paged",
                "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                               ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        value = Counters()
        value.cb = ctypes.sizeof(value)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                         ctypes.byref(value), value.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return value.ws
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


class MemorySample:
    """Sample process RSS; this is not an exact OS peak or total machine RAM."""
    def __enter__(self):
        self.start = self.peak = current_rss()
        self.error = None
        self.stop = threading.Event()
        def sample():
            try:
                while not self.stop.wait(.025):
                    self.peak = max(self.peak, current_rss())
            except Exception as exc:
                self.error = exc
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, current_rss())
        if self.error is not None:
            raise RuntimeError("RSS sampling failed") from self.error


def check_rows(rows, expected_names):
    if len(rows) != len(expected_names) or [r["file"] for r in rows] != expected_names:
        raise ValueError("Calibration order/count differs from manifest")
    if not all(np.isfinite(float(r["score"])) for r in rows):
        raise ValueError("Nonfinite calibration scores")


def compare_calibration(rows, threshold, old_rows, old_threshold, masks=True):
    names = [r["file"] for r in rows]
    check_rows(rows, names)
    check_rows(old_rows, names)
    if not np.isfinite(threshold) or not np.isfinite(old_threshold):
        raise ValueError("Nonfinite threshold")
    score_error = max(abs(float(a["score"]) - float(b["score"]))
                      for a, b in zip(rows, old_rows))
    threshold_error = abs(threshold - old_threshold)
    if max(score_error, threshold_error) > TOL:
        raise ValueError(f"Regression exceeds {TOL}: score={score_error}, "
                         f"threshold={threshold_error}; do not relax tolerance")
    if masks and any(a["mask_sha256"] != b["mask_sha256"] for a, b in zip(rows, old_rows)):
        raise ValueError("Regression PCA masks differ")
    if any((float(a["score"]) > threshold) != (float(b["score"]) > old_threshold)
           for a, b in zip(rows, old_rows)):
        raise ValueError("Calibration decision mismatch, even within score tolerance")
    return dict(max_score_error=score_error, threshold_error=threshold_error,
                decisions="PASS", masks="PASS" if masks else "not stored in Part 2")


def normal_runs(args):
    # Existing verifier hashes only normal images in this mode, never test/GT.
    source, one_shot = verify_sources(args, normal_only=True)
    if args.shots == 1:
        return source, one_shot
    expected = {r["file"]: r for r in source["data_files"]}
    runs = []
    for one in one_shot:
        category = one["category"]
        folder = args.source / category / "8shot_seed0"
        stamp = read_json(folder / "complete.json")
        if stamp["contract_id"] != source["id"]:
            raise ValueError("8-shot source identity mismatch")
        for name in ("manifest.json", "config.json", "calibration.csv"):
            if digest(folder/name) != stamp["artifacts"][name]:
                raise ValueError("Modified 8-shot source: " + name)
        manifest = read_json(folder / "manifest.json")
        train = sorted(p.name for p in (args.data_root/category/"train/good").iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
        refs = [f"{category}/train/good/{n}" for n in train[20:28]]
        if ((manifest["category"], manifest["shots"], manifest["seed"], manifest["short_edge"])
                != (category, 8, 0, 448) or len(refs) != 8
                or manifest["references"] != refs
                or manifest["calibration"] != one["manifest"]["calibration"]
                or set(refs) & set(manifest["calibration"])):
            raise ValueError("8-shot reference/calibration protocol mismatch")
        for name in manifest["references"] + manifest["calibration"]:
            path = safe_file(args.data_root, name, normal_only=True)
            if path.stat().st_size != expected[name]["bytes"] or digest(path) != expected[name]["sha256"]:
                raise ValueError("Normal data changed: " + name)
        runs.append(dict(category=category, shots=8, seed=0, manifest=manifest, source_folder=folder))
    return source, runs


def code_hashes():
    names = ["part3/validate_joint.py", "part3/joint_features.py", "part3/multilayer.py",
             "part3/multiscale.py", "part3/multilayer_protocol.py", "part3/multilayer_runtime.py",
             "part3/evaluate_multiscale.py", "part3/validate_multiscale.py", "part1/experiment.py",
             "part2/protocol.py", "tools/gpu_part2_metrics.py"]
    names += [f"external/AnomalyDINO-main/src/{n}.py" for n in ("backbones", "utils", "post_eval")]
    return {n: digest(ROOT/n) for n in names}


def run_group(args, extractor, old, spec, variant, output, masking, rotation, contract_id):
    category, manifest = spec["category"], spec["manifest"]
    folder = output/category/variant
    if args.resume and verified_complete(folder, contract_id):
        result = read_json(folder/"result.json")
        rows = read_csv(folder/"calibration.csv")
        check_rows(rows, manifest["calibration"])
        print(f"SKIP verified {category} {variant}", flush=True)
        return result, rows
    folder.mkdir(parents=True, exist_ok=True)
    np.random.seed(0)
    torch.manual_seed(0)
    warm = shared.image(manifest["references"][0])
    for _ in range(5):
        extractor.extract(warm, variant)
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"BUILD {category} {args.shots}shot {variant}", flush=True)
    with MemorySample() as bank_ram:
        index, size, seconds = build_bank(extractor, manifest, variant, rotation)
    bank_gpu = torch.cuda.max_memory_allocated()/1024**2
    bank_reserved = torch.cuda.max_memory_reserved()/1024**2
    patches = index.ntotal
    torch.cuda.reset_peak_memory_stats()
    with MemorySample() as query_ram:
        rows, threshold = calibrate(extractor, index, manifest, variant, masking, normal_only=True)
    query_gpu = torch.cuda.max_memory_allocated()/1024**2
    query_reserved = torch.cuda.max_memory_reserved()/1024**2
    del index
    check_rows(rows, manifest["calibration"])
    result = dict(category=category, variant=variant, shots=args.shots, seed=0, status="PASS",
                  calibration_images=len(rows), threshold=threshold,
                  memory_bank_patches=patches, memory_bank_mib=size/1024**2,
                  bank_setup_seconds=seconds,
                  mean_normal_inference_ms=float(np.mean([r["seconds"] for r in rows])*1000),
                  median_normal_inference_ms=float(np.median([r["seconds"] for r in rows])*1000),
                  bank_gpu_allocated_mib=bank_gpu, calibration_gpu_allocated_mib=query_gpu,
                  bank_gpu_reserved_mib=bank_reserved, calibration_gpu_reserved_mib=query_reserved,
                  bank_rss_start_mib=bank_ram.start/1024**2,
                  bank_sampled_peak_rss_mib=bank_ram.peak/1024**2,
                  calibration_sampled_peak_rss_mib=query_ram.peak/1024**2,
                  old_path_max_score_error=None, old_path_threshold_error=None,
                  part2_max_score_error=None, part2_threshold_error=None)
    if variant in OLD_VARIANTS:
        np.random.seed(0)
        torch.manual_seed(0)
        legacy = old["layer"] if variant == "ml6912" else old["scale"]
        legacy_index, legacy_size, _ = build_bank(legacy, manifest, variant, rotation)
        if legacy_size != size or legacy_index.ntotal != patches:
            raise ValueError("Legacy bank size mismatch")
        legacy_rows, legacy_threshold = calibrate(legacy, legacy_index, manifest, variant,
                                                 masking, normal_only=True)
        del legacy_index
        regression = compare_calibration(rows, threshold, legacy_rows, legacy_threshold)
        result["old_path_max_score_error"] = regression["max_score_error"]
        result["old_path_threshold_error"] = regression["threshold_error"]
        shared.write_csv(folder/"legacy_calibration.csv", legacy_rows)
        atomic_json(folder/"legacy_regression.json", regression)
    if variant == "single448":
        original = compare_calibration(rows, threshold,
                    read_csv(spec["source_folder"]/"calibration.csv"),
                    float(read_json(spec["source_folder"]/"config.json")["threshold"]), masks=False)
        result["part2_max_score_error"] = original["max_score_error"]
        result["part2_threshold_error"] = original["threshold_error"]
        atomic_json(folder/"part2_regression.json", original)
    shared.write_csv(folder/"calibration.csv", rows)
    atomic_json(folder/"manifest.json", manifest)
    atomic_json(folder/"result.json", result)
    seal_run(folder, contract_id)
    print(f"PASS {category} {args.shots}shot {variant} | "
          f"{result['mean_normal_inference_ms']:.1f} ms | bank {size/1024**2:.1f} MiB | "
          f"sampled process RSS {max(bank_ram.peak, query_ram.peak)/1024**2:.1f} MiB", flush=True)
    return result, rows


def compare_peers(results, rows, variants):
    for group in (("single448", "ml6912"),
                  ("single672", "fused448_672", *NEW_VARIANTS)):
        present = [v for v in group if v in variants]
        first = present[0] if present else None
        for variant in present[1:]:
            if any(rows[first][i]["mask_sha256"] != row["mask_sha256"]
                   for i, row in enumerate(rows[variant])):
                raise ValueError("Paired PCA masks differ: " + variant)
            for key in ("memory_bank_patches", "memory_bank_mib"):
                if results[first][key] != results[variant][key]:
                    raise ValueError("Paired bank sizes differ: " + variant)


def main():
    parser = arguments(__doc__)
    hub = Path(torch.hub.get_dir())
    parser.set_defaults(hub_source=hub/"facebookresearch_dinov2_main",
                        checkpoint=hub/"checkpoints/dinov2_vits14_pretrain.pth")
    parser.add_argument("--shots", type=int, choices=(1, 8), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prerequisite", type=Path,
                        default=ROOT/"results/part3_joint_validation_1shot_v1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    # check_args expects a sequence if shots is present.
    requested_shots = args.shots
    args.shots = [requested_shots]
    check_args(args)
    args.shots = requested_shots
    output = args.output.resolve()
    if output.parent != (ROOT/"results").resolve() or not output.name.startswith("part3_joint_validation_"):
        parser.error("Use a dedicated results/part3_joint_validation_* output")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Output not empty: use --resume or a new output directory")
    print("Verifying frozen source, checkpoint, references and normal calibration data...", flush=True)
    source, runs = normal_runs(args)
    masking, rotation = setup(args)
    variants = VARIANTS if args.shots == 1 else NEW_VARIANTS
    contract = dict(schema=1, stage="normal_joint_validation", source_contract=source["id"],
                    categories=args.categories, shots=args.shots, seed=0, variants=list(variants),
                    code_sha256=code_hashes(), environment=environment(), tolerance=TOL,
                    manifests=[r["manifest"] for r in runs], cache=False,
                    rss_measurement="process RSS sampled every 25 ms; lower bound, includes model and allocator retention",
                    timing="normal decode through native smoothed map, five extraction warmups; diagnostic only",
                    output_scope="normal train/good; no test images or GT; no detection metrics")
    if args.shots == 8:
        pre = args.prerequisite.resolve()
        previous = read_json(pre/"protocol.json")
        if identity({k:v for k,v in previous.items() if k != "id"}) != previous["id"]:
            raise ValueError("Prerequisite contract checksum mismatch")
        if not verified_complete(pre, previous["id"]):
            raise ValueError("Complete 1-shot validation first")
        status = read_json(pre/"validation.json")
        if (status["status"] != "PASS" or previous["shots"] != 1
                or not set(args.categories) <= set(previous["categories"])
                or previous["source_contract"] != source["id"]
                or previous["code_sha256"] != contract["code_sha256"]
                or previous["environment"] != contract["environment"]):
            raise ValueError("1-shot prerequisite scope/source/code/environment mismatch")
        contract["prerequisite_id"] = previous["id"]
    contract["id"] = identity(contract)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"protocol.json").exists():
        if read_json(output/"protocol.json") != contract:
            raise ValueError("Resume contract changed; choose a new output")
    elif any(output.iterdir()):
        raise ValueError("Output contains files without a protocol; choose a new output")
    else:
        atomic_json(output/"protocol.json", contract)
    if args.resume and verified_complete(output, contract["id"]):
        print("VALIDATION ALREADY COMPLETE: " + str(output/"validation.json"), flush=True)
        return
    extractor = JointExtractor(args.hub_source, args.checkpoint)
    legacy_scale = ScaleExtractor.__new__(ScaleExtractor)
    legacy_scale.views = extractor.views
    legacy_layer = LayerExtractor.__new__(LayerExtractor)
    legacy_layer.view = extractor.views[448]
    all_results = []
    for spec in runs:
        category = spec["category"]
        results, rows = {}, {}
        for variant in variants:
            results[variant], rows[variant] = run_group(args, extractor,
                dict(scale=legacy_scale, layer=legacy_layer), spec, variant, output,
                masking[category], rotation[category], contract["id"])
            all_results.append(results[variant])
            shared.write_csv(output/"summary.csv", all_results)
        compare_peers(results, rows, variants)
    atomic_json(output/"validation.json", dict(status="PASS", shots=args.shots, seed=0,
        categories=args.categories, completed_runs=len(all_results),
        old_path_regressions=len(runs)*4 if args.shots == 1 else 0,
        mask_and_bank_pair_checks="PASS", test_images_read=0, protocol_id=contract["id"],
        limitations="Normal-only technical validation; no AUROC/FPR/tiny recall or formal benchmark. "
                    "RSS is sampled process resident memory, not exact peak or vector payload."))
    seal_run(output, contract["id"])
    print("VALIDATION COMPLETE: " + str(output/"validation.json"), flush=True)


if __name__ == "__main__":
    main()
