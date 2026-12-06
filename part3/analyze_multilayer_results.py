"""CPU-only audit and descriptive analysis of the completed frozen layer study.

Reads sealed source results; writes only derived analysis files. No tuning/inference.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / "server_backup_multilayer"
RUNS = BACKUP / "results/part3_multilayer_v1"
OUT = ROOT / "results/part3_multilayer_analysis_v1"
CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
METRICS = ["image_auroc", "pixel_auroc", "pixel_aupro_030", "image_ap", "image_f1_max",
           "pixel_f1_max", "fpr_calibrated", "fnr_calibrated", "tiny_recall", "small_recall",
           "larger_recall", "fnr_at_fpr05_test_roc", "mean_inference_ms", "memory_bank_mib",
           "peak_gpu_memory_mb"]
CASES = ["fryum/test/bad/031.JPG", "candle/test/bad/051.JPG", "cashew/test/bad/055.JPG",
         "capsules/test/bad/066.JPG", "candle/test/good/0306.JPG"]

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def identity(obj):
    return hashlib.sha256(json.dumps({k:v for k,v in obj.items() if k != "id"}, sort_keys=True).encode()).hexdigest()

def seal(folder, contract_id):
    stamp = read(folder / "complete.json")
    assert stamp["contract_id"] == contract_id, folder
    for name, expected in stamp["artifacts"].items():
        path = (folder / name).resolve()
        assert path.is_relative_to(folder.resolve()), path
        assert sha(path) == expected, path
    return len(stamp["artifacts"])

def close(a, b, name, tol=1e-11):
    if a is None or pd.isna(a):
        assert b is None or pd.isna(b), name
    elif isinstance(a, (float, int, np.number)):
        assert abs(float(a) - float(b)) <= tol, (name, a, b)
    else:
        assert str(a) == str(b), (name, a, b)

def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contract = read(RUNS / "experiment.json")
    assert identity(contract) == contract["id"]
    source = read(ROOT / "results/part2_gpu_eval/experiment.json")
    assert identity(source) == source["id"] == contract["source_contract"]
    for name, expected in contract["code_sha256"].items():
        path = BACKUP / name if name.startswith("part3/") else ROOT / name
        assert sha(path) == expected, path
    val = BACKUP / "results/part3_layer_validation_v1"
    vp = read(val / "protocol.json")
    assert identity(vp) == vp["id"] == contract["validation_id"]
    assert sha(val / "validation.json") == contract["validation_sha256"]
    assert read(val / "validation.json")["status"] == "PASS"
    artifacts = seal(val, vp["id"])
    expected_data = {r["file"]:r for r in source["data_files"]}
    # GT-derived size bins are checked independently, with each GT read once.
    gt_areas = {}
    for name, record in expected_data.items():
        if name.split("/")[0] in CATS and "/ground_truth/bad/" in name:
            path = ROOT / "data/VisA_pytorch/1cls" / name
            assert sha(path) == record["sha256"], path
            with Image.open(path) as im: gt_areas[name] = float((np.asarray(im) > 0).mean())
    expected = {(v,c,k,s) for c in CATS for k in (1,2,4,8) for s in range(3)
                for v in (("b12","ml6912","l6","l9") if k == 1 else ("b12","ml6912"))}
    folders = {tuple([p.parts[-4],p.parts[-3],int(p.parts[-2].split("shot")[0]),
                       int(p.parts[-2].split("seed")[1])]):p.parent
               for p in RUNS.glob("*/*/*/metrics.json")}
    assert set(folders) == expected and len(folders) == 180
    records, case_rows, predictions = [], [], {}
    old_diffs = []
    for i, key in enumerate(sorted(expected), 1):
        v,c,k,s = key
        folder = folders[key]
        artifacts += seal(folder, contract["id"])
        m = read(folder / "metrics.json")
        assert (m["variant"],m["category"],m["shots"],m["seed"]) == key
        old = ROOT / "results/part2_gpu_eval" / c / f"{k}shot_seed{s}"
        assert read(folder / "manifest.json") == read(old / "manifest.json")
        pred = pd.read_csv(folder / "predictions.csv").set_index("file")
        old_pred = pd.read_csv(old / "predictions.csv").set_index("file")
        assert list(pred.index) == list(old_pred.index)
        assert (pred.label == old_pred.label).all()
        config = read(folder / "config.json")
        cal = pd.read_csv(folder / "calibration.csv").set_index("file")
        close(float(np.percentile(cal.score,95)), config["threshold"], "threshold")
        close(config["threshold"], m["threshold"], "metric threshold")
        assert (pred.threshold == config["threshold"]).all() or np.allclose(pred.threshold,config["threshold"],rtol=0,atol=1e-14)
        ng = pred.score > config["threshold"]
        assert (pred.decision == np.where(ng,"NG","OK")).all()
        close(float(ng[pred.label == 0].mean()), m["fpr_calibrated"], "FPR")
        close(float((~ng[pred.label == 1]).mean()), m["fnr_calibrated"], "FNR")
        close(roc_auc_score(pred.label,pred.score), m["image_auroc"], "Image AUROC")
        areas = pd.read_csv(folder / "area_groups.csv").set_index("file")
        for name, row in areas.iterrows():
            ratio = gt_areas[pred.loc[name,"mask"]]
            close(ratio,row.area_ratio,"area")
            assert row.area_group == ("tiny" if ratio <= .001 else "small" if ratio <= .01 else "larger")
            assert row.decision == pred.loc[name,"decision"]
        for group in ("tiny","small","larger"):
            subset = areas[areas.area_group == group]
            assert len(subset) == m[group + "_n"]
            close(float((subset.decision == "NG").mean()) if len(subset) else None,
                  m[group + "_recall"], group)
        if v != "b12":
            base = RUNS / "b12" / c / f"{k}shot_seed{s}"
            for filename in ("calibration.csv","predictions.csv"):
                a = pd.read_csv(folder / filename).set_index("file").mask_sha256.to_dict()
                b = pd.read_csv(base / filename).set_index("file").mask_sha256.to_dict()
                assert a == b, (key,filename)
        else:
            om = read(old / "metrics.json")
            old_diffs.append({"category":c,"shots":k,"seed":s,
                "max_score_error":float((pred.score-old_pred.score).abs().max()),
                **{n:abs(m[n]-om[n]) for n in ("image_auroc","pixel_auroc","pixel_aupro_030")}})
            assert (pred.decision == old_pred.decision).all()
        records.append(m)
        predictions[key] = pred
        if k == 1 and v in ("b12","ml6912"):
            for name in CASES:
                if name in pred.index:
                    row = pred.loc[name]
                    case_rows.append(dict(file=name,variant=v,seed=s,score=row.score,
                        threshold=row.threshold,decision=row.decision,label=int(row.label)))
        if i % 30 == 0: print(f"AUDIT {i}/180",flush=True)
    d = pd.DataFrame(records)
    saved = pd.read_csv(RUNS / "per_run.csv").set_index(["variant","category","shots","seed"])
    assert len(saved) == 180 and saved.index.is_unique
    for r in records:
        q = saved.loc[(r["variant"],r["category"],r["shots"],r["seed"])]
        for metric in METRICS: close(r[metric], q[metric],metric)
    # Equal category weighting inside each selection; mean/population std over 3 selections.
    seed_macro = d.groupby(["variant","shots","seed"])[METRICS].mean()
    assert d.groupby(["variant","shots","seed"]).size().eq(6).all()
    macros = []
    for (v,k), g in seed_macro.groupby(level=[0,1]):
        r = dict(variant=v,shots=int(k))
        for metric in METRICS:
            r[metric+"_mean"] = float(g[metric].mean())
            r[metric+"_std_population"] = float(g[metric].std(ddof=0))
        macros.append(r)
    macro = pd.DataFrame(macros).set_index(["variant","shots"])
    supplied = pd.read_csv(RUNS / "summary.csv")
    assert supplied.status.eq("complete").all() and supplied.seeds_completed.eq(3).all()
    for _, r in supplied.iterrows():
        group = d[(d.variant == r.variant) & (d.shots == r.shots)]
        if r.category != "six_category_macro": group = group[group.category == r.category]
        g = group.groupby("seed")[METRICS].mean()
        for metric in METRICS:
            close(float(g[metric].mean()),r[metric+"_mean"],"summary mean")
            close(float(g[metric].std(ddof=0)),r[metric+"_std_population"],"summary std")
    paired = d[d.variant == "ml6912"].set_index(["category","shots","seed"])[METRICS] - d[d.variant == "b12"].set_index(["category","shots","seed"])[METRICS]
    accuracy = ["image_auroc","pixel_auroc","pixel_aupro_030","tiny_recall","fpr_calibrated","fnr_calibrated"]
    paired_pp = paired[accuracy] * 100
    category_delta = paired_pp.groupby("category").mean().reindex(CATS)
    scales = pd.read_csv(ROOT / "results/part3_multiscale_v1/per_run.csv")
    assert len(scales) == 216 and not scales.duplicated(["variant","category","shots","seed"]).any()
    sb = scales[scales.variant == "single448"].set_index(["category","shots","seed"])
    b = d[d.variant == "b12"].set_index(["category","shots","seed"])
    baseline_scale_errors = {m:float((b[m]-sb[m]).abs().max()) for m in accuracy}
    assert baseline_scale_errors["image_auroc"] < 1e-10
    for n in ("tiny_recall","fpr_calibrated","fnr_calibrated"): assert baseline_scale_errors[n] < 1e-10
    comparison = pd.concat([d,scales]).groupby(["variant","shots","seed"])[accuracy].mean().groupby(["variant","shots"]).mean()
    seed_macro.to_csv(OUT / "macro_by_seed.csv")
    macro.to_csv(OUT / "macro_mean_std.csv")
    paired_pp.to_csv(OUT / "paired_changes_pp.csv")
    category_delta.to_csv(OUT / "category_changes_pp.csv")
    comparison.to_csv(OUT / "layer_vs_scale_accuracy.csv")
    pd.DataFrame(case_rows).to_csv(OUT / "fixed_cases_all_seeds.csv",index=False)
    pd.DataFrame(old_diffs).to_csv(OUT / "baseline_reproduction.csv",index=False)
    tiny_counts = d[(d.variant == "b12") & (d.shots == 1) & (d.seed == 0)].set_index("category").tiny_n.to_dict()
    audit = dict(status="PASS",runs=180,hashed_artifacts=artifacts,gt_masks_checked=len(gt_areas),
        source_contract=source["id"],experiment_contract=contract["id"],
        variants=d.groupby("variant").size().to_dict(),tiny_images_by_category=tiny_counts,
        max_baseline_reproduction_errors=pd.DataFrame(old_diffs).drop(columns=["category","shots","seed"]).max().to_dict(),
        baseline_scale_metric_errors=baseline_scale_errors,
        checks=["all run and validation artifact SHA256 seals", "source/code/validation contract identity",
                "180 unique scheduled runs", "original reference/calibration manifests", "paired mask hashes",
                "independent image AUROC and calibrated FPR/FNR", "GT areas and size-bin recalls",
                "all per-run and class/macro summary mean/std values", "baseline original test decisions"],
        limitations=["Pixel AUROC/AUPRO accepted from sealed outputs of unchanged evaluator; not rerun",
                     "No independent object/background annotation; normal FPR is not background FPR",
                     "3 reference selections share test images; descriptive, no significance claim",
                     "Cross-scale performance comparison is descriptive across devices; timing is not compared"])
    (OUT / "audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")
    report = ["# Part 3：多层特征实验结果分析", "",
      "结论：固定 448 输入、融合第 6/9/12 层的等权平均方案，没有稳定优于第 12 层基线，未达到“提高微小缺陷召回且不增加正常图误报”的整体目标。局部类别有收益，不能推广成所有多层方法无效。", "",
      "## 数据完整性与统计口径", "",
      f"180/180 组完整：B12 72、ML6912 72、L6 18、L9 18。已核验 {artifacts:,} 个封存文件的 SHA256、模型/代码协议、参考图清单、校准和测试掩膜、逐图判断及全部汇总表。独立重算 Image AUROC、FPR/FNR 和按原始 GT 面积分组的召回。Pixel AUROC/AUPRO 使用未改动评估器的封存结果，没有重新运行 GPU 像素评估。", "",
      "每个 shot：先在各 seed 内对六类等权平均，再对三个参考图选择求均值与总体标准差（ddof=0）。下文百分比变化的单位是百分点，未做显著性检验。三个 seed 复用了相同测试图，不能视作三个独立测试集。", "",
      "tiny：缺陷 GT 总面积/原图面积 ≤ 0.1%；是微小缺陷图像的检测召回，不是缺陷区域定位召回，也不等于只包含划痕。每类 tiny 数量：" + "、".join(f"{c} {tiny_counts[c]}" for c in CATS) + f"，合计 {sum(tiny_counts.values())} 张不同图像。", "",
      "所有方法分别用相同 20 张正常校准图的分数第 95 百分位设阈值；未用测试标签选择层数或融合权重。正常图 FPR 不等于严格的背景误报率。", "",
      "## 主实验：六类宏平均（%）", ""]
    headers = ["shot","方法","Image AUROC","Pixel AUROC","AUPRO@0.30","tiny 召回","正常 FPR","异常 FNR"]
    rows=[]
    for k in (1,2,4,8):
        for v in ("b12","ml6912"):
            r=macro.loc[(v,k)]
            rows.append([k,v]+[f"{100*r[n+'_mean']:.3f}" for n in accuracy[:3]+["tiny_recall","fpr_calibrated","fnr_calibrated"]])
    report += [table(headers,rows),"", "Image AUROC 的差值依次为 −0.428、−0.146、−0.050、−0.007 个百分点；高 shot 近似持平，不能把极小差异描述为显著变差。Pixel AUROC 四个 shot 均下降；AUPRO 在 4/8-shot 的变化约 +0.002/+0.045 个百分点，幅度很小。", "",
      "4-shot：tiny 召回增加约 1.43 个百分点，但正常 FPR 增加约 0.70 个百分点。8-shot：正常 FPR 降低约 2.70 个百分点，同时 tiny 召回降低约 2.51 个百分点、整体 FNR 增加约 2.06 个百分点。这些是检出与误报之间的取舍。", "",
      "三个参考图选择的波动见 macro_mean_std.csv / macro_by_seed.csv；例如 8-shot 的 tiny 召回差值分别约 +5.63、−4.00、−9.15 个百分点，平均变化并不代表每次选择都同方向。", "",
      "## 单层消融：1-shot", ""]
    report += [table(["方案","Image AUROC（%）","tiny 召回（%）","FPR（%）","FNR（%）"],
        [[v]+[f"{100*macro.loc[(v,1),n+'_mean']:.2f}" for n in ("image_auroc","tiny_recall","fpr_calibrated","fnr_calibrated")] for v in ("l6","l9","b12","ml6912")]),"",
        "第 12 层的总体图像区分能力最好；第 6 层的 tiny 召回略高，但伴随更高误报和更低 AUROC，不能据此认为浅层更有效。融合优于 L6/L9 的 AUROC，却没有超过 B12。只在 1-shot 做了单层消融，不能推断其在 2/4/8-shot 的结果。", "",
        "## 类别差异：探索性汇总", "",
        "以下将四种 shot 和三个 seed 等权平均，仅用于解释异质性；不替代按 shot 的主结果。变化 = ML6912 − B12（百分点）。", "",
        table(["类别"]+accuracy,[[c]+[f"{category_delta.loc[c,n]:+.3f}" for n in accuracy] for c in CATS]),"",
        "pipe_fryum 的 Image AUROC 和 tiny 召回平均都有提升；capsules 的退化较明显。收益依赖类别，不能只选择成功类别报告。", "",
        "## 与已完成的 image scales 实验比较", "",
        "原 single448 与本次 B12 的 Image AUROC、正常 FPR、FNR、tiny 召回在浮点误差范围内一致，原始逐图基线判断也一致。以下比较准确率；image scales 在 RTX 4060 Laptop、layers 在 RTX A6000 上运行，不直接比较绝对耗时。", ""]
    rows=[]
    for k in (1,2,4,8):
        for v in ("b12","ml6912","single672","fused448_672"):
            r=comparison.loc[(v,k)]
            rows.append([k,v]+[f"{100*r[n]:.2f}" for n in ("image_auroc","tiny_recall","fpr_calibrated")])
    report += [table(["shot","方法","Image AUROC（%）","tiny 召回（%）","FPR（%）"],rows),"",
        "本项目已测的方案中：双输入尺度融合的总体 Image AUROC 更好，但 tiny 召回仍未稳定优于 448 基线；672 单尺度的 tiny 召回四个 shot 均提高，同时正常 FPR 也均提高。多层融合未进一步解决该取舍。不能据此推广“所有 image scales 方法都优于所有 layers 方法”。", "",
        "## 同一 A6000 上的成本", ""]
    rows=[]
    for k in (1,2,4,8):
        b=macro.loc[("b12",k)];f=macro.loc[("ml6912",k)]
        rows.append([k,f"{b.mean_inference_ms_mean:.1f}",f"{f.mean_inference_ms_mean:.1f}",
            f"{100*(f.mean_inference_ms_mean/b.mean_inference_ms_mean-1):+.1f}%",f"{b.memory_bank_mib_mean:.2f}"])
    report += [table(["shot","B12 ms/张","ML6912 ms/张","观测变化","两者 bank MiB"],rows),"",
        "特征均为 384 维，patch 网格与 bank 大小一致；bank MiB 是 CPU 向量载荷，不是进程总 RAM。计时包含读取、预处理、backbone、PCA、CPU FAISS、原图平滑，排除建库、校准、文件保存和指标计算。未启用特征缓存。计时未做随机顺序的重复专门基准，1/2-shot 的轻微下降不能解释为融合加速；8-shot 观测增加约 8.8%。", "",
        "## 预先规定的五个案例", "",
        "固定 1-shot、seed 0；NG 表示判为异常，OK 表示判为正常。前四张真实异常、最后一张真实正常。", ""]
    case_df=pd.DataFrame(case_rows)
    report += [table(["图像","方案","score","threshold","判断"],
        [[r.file,r.variant,f"{r.score:.4f}",f"{r.threshold:.4f}",r.decision]
         for name in CASES for r in case_df[(case_df.file==name)&(case_df.seed==0)].itertuples()]),"",
        "五个预选案例的错误均没有在该固定选择下被纠正。特别是 fryum/031：融合分数约 0.1411，仍低于阈值约 0.1640，仍然漏检。不同表征的距离尺度不同，不能单凭跨方法的原始分数高低判断好坏；应看各自阈值、排序指标与异常图。", "",
        "## 可用于报告的结论与边界", "",
        "在冻结 DINOv2、固定 448 输入和正常图校准协议下，第 6/9/12 层的归一化等权平均未带来稳定总体提升。中间层可能提供互补局部信息，但也可能削弱最终层的异常区分能力；该解释与单层消融一致，仍属于机制假设。多层特征保持相同 patch 网格，因此不会恢复更高输入分辨率的信息。", "",
        "主结论应为受控负结果及类别/误报-漏检取舍，而不是声称融合必然有效。后续若结合 layers 和 image scales，应预先定义新协议，不能把本次测试集当验证集继续选择层或权重。", "",
        "当前完成的是数值核验和描述性分析。正常图误报所在的背景/产品/边界位置，仍需独立的视觉审查或标注；现有数据不支持“背景误报已下降”的结论。固定案例的热图及错误位置解释也需补充。", ""]
    (OUT / "MULTILAYER_RESULTS_ANALYSIS.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
    print("REPORT:",OUT / "MULTILAYER_RESULTS_ANALYSIS.md")

if __name__ == "__main__": main()
