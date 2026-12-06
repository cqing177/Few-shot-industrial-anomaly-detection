"""Verify paired completed runs and summarize ECC deltas without changing either run."""
import csv
import json
from pathlib import Path
from experiment import verified_complete,summary_rows,atomic_json
from baseline import CATEGORIES,write_csv


def main():
    baseline=Path('results/part1_gpu'); aligned=Path('results/part1_ecc')
    output=Path('results/part1_ecc_comparison'); output.mkdir(exist_ok=True)
    contracts=[json.loads((r/'experiment.json').read_text(encoding='utf-8')) for r in [baseline,aligned]]
    if contracts[0]['data_files'] != contracts[1]['data_files']:
        raise ValueError('Different data fingerprints')
    for key,value in contracts[0]['configuration'].items():
        if key not in ['schema','code_sha256'] and contracts[1]['configuration'].get(key)!=value:
            raise ValueError(f'Different common configuration: {key}')
    original=[]; new=[]; pair_rows=[]
    keys=['image_auroc','image_ap','pixel_auroc','pixel_ap','pixel_aupro_030']
    for category in CATEGORIES:
        for shot in [1,2,4,8]:
            for seed in [0,1,2]:
                folders=[r/category/f'{shot}shot_seed{seed}' for r in [baseline,aligned]]
                for folder,contract in zip(folders,contracts):
                    if not verified_complete(folder,contract['id']):
                        raise ValueError(f'Incomplete run: {folder}')
                manifests=[json.loads((f/'manifest.json').read_text(encoding='utf-8')) for f in folders]
                assert manifests[0]==manifests[1], 'Different reference/calibration selection'
                predictions=[list(csv.DictReader((f/'predictions.csv').open(encoding='utf-8-sig'))) for f in folders]
                assert [(r['file'],r['label']) for r in predictions[0]]==[(r['file'],r['label']) for r in predictions[1]]
                a,b=[json.loads((f/'metrics.json').read_text(encoding='utf-8')) for f in folders]
                original.append(a); new.append(b)
                row={'category':category,'shots':shot,'seed':seed}
                for key in keys:
                    row[key+'_baseline']=a[key]; row[key+'_ecc']=b[key]; row[key+'_delta_pp']=(b[key]-a[key])*100
                row.update(baseline_ms=a['mean_inference_ms'],ecc_ms=b['mean_inference_ms'],
                           runtime_ratio=b['mean_inference_ms']/a['mean_inference_ms'],
                           aligned_pairs=b['aligned_template_pairs'],fallback_pairs=b['fallback_template_pairs'])
                pair_rows.append(row)
        print('Verified paired results:',category,flush=True)
    summaries=[summary_rows(rows,CATEGORIES) for rows in [original,new]]
    comparisons=[]
    for a,b in zip(*summaries):
        row={'category':a['category'],'shots':a['shots']}
        for key in keys:
            for suffix in ['mean','std_population']:
                row[key+'_baseline_'+suffix]=a[key+'_'+suffix]
                row[key+'_ecc_'+suffix]=b[key+'_'+suffix]
            row[key+'_delta_pp']=(b[key+'_mean']-a[key+'_mean'])*100
        row['baseline_ms']=a['mean_inference_ms_mean']; row['ecc_ms']=b['mean_inference_ms_mean']
        comparisons.append(row)
    write_csv(output/'paired_runs.csv',pair_rows)
    write_csv(output/'summary_comparison.csv',comparisons)
    report={'status':'PASS','paired_runs':len(pair_rows),'identical_data':True,'identical_manifests':True,
            'identical_test_lists':True,'hash_verification':'all sealed artifacts in both experiments',
            'aligned_pairs':sum(r['aligned_pairs'] for r in pair_rows),
            'fallback_pairs':sum(r['fallback_pairs'] for r in pair_rows)}
    atomic_json(output/'validation.json',report)
    for row in comparisons:
        if row['category']=='six_category_macro': print(json.dumps(row),flush=True)


if __name__=='__main__': main()
