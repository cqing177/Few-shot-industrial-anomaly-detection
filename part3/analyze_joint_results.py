"""CPU-only audit, six-method comparisons and fixed-case visualization.

Reads completed results, never loads a backbone or fits a threshold.
"""
import argparse
import html
import json
from pathlib import Path
import visualize_multilayer_results as vis
import analyze_multilayer_results as audit
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
from matplotlib.backends.backend_pdf import PdfPages

ROOT = vis.ROOT
CATS, CASES = vis.CATS, vis.CASES
SCALE = ROOT/'results/part3_multiscale_v1'
LAYER = ROOT/'server_backup_multilayer/results/part3_multilayer_v1'
JOINT = ROOT/'results/part3_joint_v1'
METHODS = {
    'B448': (SCALE, 'single448'), 'M448': (LAYER, 'ml6912'),
    'B672': (SCALE, 'single672'), 'S': (SCALE, 'fused448_672'),
    'M672': (JOINT, 'ml6912_672'), 'J': (JOINT, 'ml6912_448_672')}
METRICS = ['image_auroc','pixel_auroc','pixel_aupro_030','tiny_recall','fpr_calibrated','fnr_calibrated']
PAIRS = [('J','S'),('J','M672'),('M672','B672'),('J','B448'),('M448','B448')]


def geometry(shape, grid):
    # Short side is exactly 448 or 672 before bottom/right patch cropping.
    edge = min(grid)*14
    if edge not in (448, 672):
        raise ValueError('Unexpected grid: '+str(grid))
    h,w = shape[:2]
    rh,rw = (edge,int(edge*w/h)) if h <= w else (int(edge*h/w),edge)
    if (rh//14,rw//14) != tuple(grid):
        raise ValueError('Grid/preprocessing mismatch')
    return rh,rw


# Reuse existing diagnostic math with the scale-aware coordinate mapping.
# This changes only this process; no old files or saved results are modified.
vis.geometry = geometry


class Study(vis.Study):
    def __init__(self):
        source = audit.read(ROOT/'results/part2_gpu_eval/experiment.json')
        if audit.identity(source) != source['id']:
            raise ValueError('Source contract checksum mismatch')
        self.source = source['id']
        self.datahash = {r['file']:r['sha256'] for r in source['data_files']}
        self.pred, self.stamps, self.checked = {}, {}, set()
        self.contracts = {}
        self.areas = {}
        for root in (SCALE,LAYER,JOINT):
            contract = audit.read(root/'experiment.json')
            if audit.identity(contract) != contract['id'] or contract['source_contract'] != self.source:
                raise ValueError('Incompatible study contract: '+str(root))
            self.contracts[root] = contract['id']

    def run(self,v,c,k,s):
        root,variant = METHODS[v]
        folder = root/variant/c/f'{k}shot_seed{s}'
        key = (v,c,k,s)
        if key not in self.pred:
            audit.seal(folder,self.contracts[root])
            stamp = audit.read(folder/'complete.json')['artifacts']
            for name in ('metrics.json','config.json','manifest.json','calibration.csv','predictions.csv','area_groups.csv'):
                if name not in stamp: raise ValueError('Missing sealed artifact: '+name)
            df = pd.read_csv(folder/'predictions.csv').set_index('file')
            if not df.index.is_unique or not np.isfinite(df.score).all():
                raise ValueError('Invalid predictions')
            self.pred[key] = df
            self.stamps[key] = stamp
        return folder,self.pred[key]

    def get(self,v,c,s):
        folder,df = self.run(v,c,1,s)
        self.stamps[(v,c,s)] = self.stamps[(v,c,1,s)]
        return folder,df

    def area(self,name):
        if name not in self.areas:
            self.verify(vis.DATA/name,self.datahash[name])
            with Image.open(vis.DATA/name) as im:
                self.areas[name] = float((np.asarray(im.convert('L'))>0).mean())
        return self.areas[name]


def audit_results(st,out):
    records = []
    for k in (1,2,4,8):
        for c in CATS:
            for s in range(3):
                reference = None
                high_masks = None
                low_masks = None
                for v in METHODS:
                    folder,pred = st.run(v,c,k,s)
                    m = audit.read(folder/'metrics.json')
                    if (m['variant'],m['category'],m['shots'],m['seed']) != (METHODS[v][1],c,k,s):
                        raise ValueError('Wrong run identity')
                    manifest = audit.read(folder/'manifest.json')
                    if reference is None: reference = manifest
                    if manifest != reference: raise ValueError('Reference/calibration mismatch')
                    cal = pd.read_csv(folder/'calibration.csv').set_index('file')
                    if list(cal.index) != manifest['calibration']: raise ValueError('Calibration inventory mismatch')
                    threshold = audit.read(folder/'config.json')['threshold']
                    audit.close(float(np.percentile(cal.score,95)),threshold,'threshold')
                    audit.close(threshold,m['threshold'],'metric threshold')
                    if not np.allclose(pred.threshold,threshold,rtol=0,atol=1e-12):
                        raise ValueError('Prediction threshold mismatch')
                    decision = pred.score > threshold
                    if not np.array_equal(pred.decision,np.where(decision,'NG','OK')):
                        raise ValueError('Decision mismatch')
                    audit.close(roc_auc_score(pred.label,pred.score),m['image_auroc'],'AUROC')
                    audit.close(float(decision[pred.label==0].mean()),m['fpr_calibrated'],'FPR')
                    audit.close(float((~decision[pred.label==1]).mean()),m['fnr_calibrated'],'FNR')
                    areas = pd.read_csv(folder/'area_groups.csv').set_index('file')
                    if set(areas.index) != set(pred.index[pred.label==1]) or not areas.index.is_unique:
                        raise ValueError('Area group inventory mismatch')
                    for name,row in areas.iterrows():
                        ratio = st.area(pred.loc[name,'mask'])
                        audit.close(ratio,row.area_ratio,'GT area')
                        group = 'tiny' if ratio<=.001 else 'small' if ratio<=.01 else 'larger'
                        if row.area_group != group or row.decision != pred.loc[name,'decision']:
                            raise ValueError('Size bin or decision mismatch')
                    for group in ('tiny','small','larger'):
                        selected = areas[areas.area_group==group]
                        if len(selected) != m[group+'_n']: raise ValueError('Size-bin count mismatch')
                        audit.close(float(selected.decision.eq('NG').mean()) if len(selected) else None,
                                    m[group+'_recall'],'size-bin recall')
                    masks = (cal.mask_sha256.to_dict(),pred.mask_sha256.to_dict())
                    if v=='B448': low_masks=masks
                    elif v=='M448' and masks!=low_masks: raise ValueError('448 masks differ')
                    elif v=='B672': high_masks=masks
                    elif v in ('S','M672','J') and masks!=high_masks: raise ValueError('672 masks differ')
                    records.append(dict(method=v,category=c,shots=k,seed=s,
                                        **{n:m[n] for n in METRICS}))
        print(f'AUDIT {len(records)}/432',flush=True)
    df = pd.DataFrame(records)
    df.to_csv(out/'six_methods_per_run.csv',index=False)
    seed = df.groupby(['method','shots','seed'])[METRICS].mean()
    seed.to_csv(out/'macro_by_seed.csv')
    macro = []
    for (v,k),g in seed.groupby(level=['method','shots']):
        row = dict(method=v,shots=k)
        for m in METRICS:
            row[m+'_mean'] = g[m].mean()
            row[m+'_std_population'] = g[m].std(ddof=0)
        macro.append(row)
    macro = pd.DataFrame(macro).set_index(['method','shots'])
    macro.to_csv(out/'macro_mean_std.csv')
    deltas = []
    indexed = df.set_index(['method','category','shots','seed'])
    for a,b in PAIRS:
        delta = (indexed.loc[a,METRICS]-indexed.loc[b,METRICS])*100
        delta['comparison'] = a+' minus '+b
        deltas.append(delta.reset_index())
    paired = pd.concat(deltas,ignore_index=True)
    paired.to_csv(out/'paired_changes_pp.csv',index=False)
    paired.groupby(['comparison','category','shots'])[METRICS].mean().to_csv(out/'category_changes_pp.csv')
    paired.groupby(['comparison','shots','seed'])[METRICS].mean().to_csv(out/'paired_macro_by_seed_pp.csv')
    interaction = ((indexed.loc['J',METRICS]-indexed.loc['S',METRICS])-
                   (indexed.loc['M672',METRICS]-indexed.loc['B672',METRICS]))*100
    interaction.to_csv(out/'descriptive_interaction_pp.csv')
    return macro,paired


def fixed_cases(st,out):
    rows=[]
    shown=['B448','S','M672','J']
    (out/'fixed_cases').mkdir()
    with PdfPages(out/'fixed_cases.pdf') as pdf:
        for name in CASES:
            im=st.image(name);gt=st.gt(name,im.shape)
            for s in range(3):
                pairs={v:st.load(v,name,s) for v in METHODS}
                for v,(r,a,keep,top) in pairs.items():
                    rows.append(dict(file=name,method=v,seed=s,shots=1,score=float(r.score),
                        threshold=float(r.threshold),margin=float(r.score-r.threshold),decision=r.decision,
                        **vis.gt_stats(gt,a,keep,top,im.shape)))
                if s: continue
                fig,axs=vis.plt.subplots(3,4,figsize=(16,11),layout='constrained')
                fig.suptitle(name+' | 1-shot seed 0',fontsize=14)
                box=vis.roi_box(gt,im,[pairs['B448']]);x0,y0,x1,y1=box
                axs[0,0].imshow(im);axs[0,0].set_title('Original / fixed ROI')
                axs[0,0].add_patch(vis.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec='cyan'))
                axs[0,1].imshow(gt,cmap='gray',vmin=0,vmax=1);axs[0,1].set_title('Defect GT')
                axs[0,2].imshow(pairs['B448'][2],cmap='gray',vmin=0,vmax=1);axs[0,2].set_title('448 PCA keep mask')
                axs[0,3].imshow(pairs['J'][2],cmap='gray',vmin=0,vmax=1);axs[0,3].set_title('672 PCA keep mask')
                for col,v in enumerate(shown):
                    r,a,keep,top=pairs[v]
                    axs[1,col].imshow(vis.overlay(im,a))
                    axs[1,col].set_title(f'{v}: {r.decision}\nscore {r.score:.4f} / threshold {r.threshold:.4f}')
                    native=vis.dense(a,im.shape)
                    plot=axs[2,col].imshow(native[y0:y1,x0:x1],cmap=vis.CMAP,vmin=0,vmax=vis.VMAX)
                    if gt[y0:y1,x0:x1].any():
                        axs[2,col].contour(gt[y0:y1,x0:x1],levels=[.5],colors=['lime'],linewidths=.7)
                    axs[2,col].set_title(f'{v}: same ROI / top k={len(top)}')
                for ax in axs.ravel(): ax.set_axis_off()
                fig.colorbar(plot,ax=axs[2,:],shrink=.6,label='Smoothed distance; fixed 0-0.5')
                fig.supxlabel('Colors are not probabilities. Compare decisions using each method\'s own threshold.\nGT patch overlap does not establish pixel localization accuracy.',fontsize=9)
                stem=name.replace('/','_').replace('.JPG','')
                fig.savefig(out/'fixed_cases'/f'{stem}.png',dpi=135)
                pdf.savefig(fig);vis.plt.close(fig)
            print('FIXED '+name,flush=True)
    pd.DataFrame(rows).to_csv(out/'fixed_case_diagnostics.csv',index=False)


def normal_card(st,name,seed,path):
    im=st.image(name)
    canvas=Image.new('RGB',(1440,950),'white');draw=ImageDraw.Draw(canvas)
    draw.text((12,8),f'{name} | seed {seed} | NORMAL',fill='black',font=vis.font(20))
    panels=[('Original',im)]
    for v in ('S','M672','J'):
        r,a,keep,top=st.load(v,name,seed)
        panels.append((f'{v}: {r.decision} | score {r.score:.4f} / threshold {r.threshold:.4f}',vis.overlay(im,a)))
    for i,(title,arr) in enumerate(panels):
        x=(i%2)*720;y=(i//2)*440+45
        draw.text((x+12,y),title,fill='black',font=vis.font(18))
        pic=Image.fromarray(arr);pic.thumbnail((700,390))
        canvas.paste(pic,(x+(720-pic.width)//2,y+32+(390-pic.height)//2))
    draw.text((12,925),'Fixed 0-0.5 distance range. Region attribution requires visual review.',fill='black',font=vis.font(17))
    canvas.save(path,quality=88)


def transitions(st,out,gallery):
    tallies=[];union=[];cards={}
    for c in CATS:
        for s in range(3):
            for other in ('S','M672'):
                _,a=st.get(other,c,s);_,b=st.get('J',c,s)
                if list(a.index)!=list(b.index): raise ValueError('Paired image inventory mismatch')
                names=a.index[a.label==0]
                aa=a.loc[names,'decision'].eq('NG');bb=b.loc[names,'decision'].eq('NG')
                tallies.append(dict(comparison='J minus '+other,category=c,shots=1,seed=s,normal_n=len(names),
                    reference_fp=int(aa.sum()),joint_fp=int(bb.sum()),corrected=int((aa&~bb).sum()),
                    introduced=int((~aa&bb).sum()),both_fp=int((aa&bb).sum()),both_ok=int((~aa&~bb).sum())))
                for name in names[aa|bb]:
                    transition='both_fp' if aa[name] and bb[name] else 'corrected' if aa[name] else 'introduced'
                    filename=f'{c}_{Path(name).stem}_seed{s}.jpg'
                    union.append(dict(comparison='J minus '+other,file=name,category=c,seed=s,
                        transition=transition,reference_score=a.loc[name,'score'],reference_threshold=a.loc[name,'threshold'],
                        joint_score=b.loc[name,'score'],joint_threshold=b.loc[name,'threshold'],
                        visual_region='unannotated',figure='normal_union/'+filename if gallery else ''))
                    cards[(name,s)]=filename
        print('TRANSITIONS '+c,flush=True)
    pd.DataFrame(tallies).to_csv(out/'normal_transitions.csv',index=False)
    pd.DataFrame(union).to_csv(out/'normal_union.csv',index=False)
    if gallery:
        (out/'normal_union').mkdir()
        articles=[]
        for i,((name,s),filename) in enumerate(cards.items(),1):
            normal_card(st,name,s,out/'normal_union'/filename)
            articles.append(f'<article><h3>{html.escape(name)} | seed {s}</h3><img loading="lazy" src="normal_union/{filename}"></article>')
            if i%25==0: print(f'GALLERY {i}/{len(cards)}',flush=True)
        doc='<html><meta charset="utf-8"><title>Joint normal-error review</title><style>body{font:16px system-ui;max-width:1440px;margin:auto}img{width:100%}article{margin:32px 0}</style><h1>All 1-shot normal false-positive union records</h1><p>All six categories and three seeds; repeated seeds share images. S, M672, J. No background region annotations; colors are not probabilities.</p>'+''.join(articles)+'</html>'
        (out/'normal_gallery.html').write_text(doc,encoding='utf-8')
    return len(union),len(cards)


def report(macro,paired,out):
    lines=['# 联合特征实验分析','',
        '统计：每个 shot 内先六类等权，再对三个 seed 取均值和总体标准差（ddof=0）。三个 seed 共用测试图，不是三个独立测试集。',
        '','B448/B672：末层单尺度；M448/M672：6/9/12 层单尺度；S：末层双尺度；J：多层双尺度。','',
        '## 六配置结果（%）','']
    values=[]
    for k in (1,2,4,8):
        for v in METHODS:
            r=macro.loc[(v,k)]
            values.append([k,v]+[f"{100*r[m+'_mean']:.3f} ± {100*r[m+'_std_population']:.3f}" for m in METRICS])
    lines += [audit.table(['shot','方法']+METRICS,values),'','## 配对比较（百分点）','']
    for name,g in paired.groupby('comparison',sort=False):
        avg=g.groupby('shots')[METRICS].mean()
        lines += ['### '+name,'',audit.table(['shot']+METRICS,[[k]+[f'{r[m]:+.3f}' for m in METRICS] for k,r in avg.iterrows()]),'']
    lines += ['## 当前解释与边界','',
        'J 相比 S 的四个 shot 平均 tiny 召回提高，但 Image AUROC 均下降；1/2/4-shot 平均正常 FPR 增加，8-shot 基本持平。逐 seed 结果须与平均一起报告。',
        'J 相比 M672 的四个 shot 平均 tiny 召回均更低，额外 448 分支没有表现出 tiny 召回收益。不能据此推广为所有层/尺度融合均无效。',
        '分析为已看过测试结果后的描述性解释，不用于选择新的权重、层或阈值；不作显著性或普遍协同声明。交互文件只是描述性的差中之差。',
        'category_changes_pp.csv 保留每个 shot 的类别差值，不用跨 shot 平均掩盖变化。',
        'fixed_case_diagnostics.csv 包含固定五例、六方法、三个 seed 的决策、score−threshold、GT 保留比例、最佳 GT patch 排名及 top-k 相交数；这些不是因果机制证明。',
        'normal_union.csv 覆盖 J 对 S/M672 的完整 1-shot 正常误报并集。区域标签尚未人工审查，不能把正常 FPR 称为背景 FPR，也不能把 GT 补集或 PCA mask 当物体背景真值。',
        'Pixel AUROC/AUPRO 从经过哈希核验的指标读取，未重新计算像素指标。Image AUROC、FPR/FNR、GT 面积分组和召回在 CPU 重算核验。',
        '本分析不比较跨设备的历史耗时；同设备六方法效率补测仍待单独完成。','',
        '下一步：结合固定案例与完整误报图册人工判读，并整理课程报告；不追加参数搜索。']
    (out/'REPORT_CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axs=vis.plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,m in zip(axs.ravel(),('image_auroc','pixel_auroc','tiny_recall','fpr_calibrated')):
        for v in METHODS:
            g=macro.loc[v].sort_index()
            ax.plot(g.index,100*g[m+'_mean'],marker='o',label=v)
        ax.set_xticks([1,2,4,8]);ax.set_xlabel('Reference shots');ax.set_ylabel(m+' (%)');ax.grid(alpha=.2)
    axs[0,0].legend(ncol=3)
    fig.suptitle('Six-category macro means over three reference selections')
    fig.savefig(out/'six_method_overview.png',dpi=160);vis.plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/part3_joint_analysis_v1')
    p.add_argument('--normal-gallery',action='store_true',help='Render every normal FP union record; CPU only')
    args=p.parse_args();out=args.output.resolve()
    if out.parent!=(ROOT/'results').resolve() or not out.name.startswith('part3_joint_analysis_'):
        p.error('Use a separate results/part3_joint_analysis_* directory')
    if out.exists() and any(out.iterdir()): p.error('Preserve earlier output; use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    st=Study();macro,paired=audit_results(st,out)
    fixed_cases(st,out)
    unions,cards=transitions(st,out,args.normal_gallery)
    report(macro,paired,out)
    result=dict(status='PASS',runs=432,new_joint_runs=144,fixed_case_rows=90,
        normal_union_comparison_rows=unions,normal_union_image_seed_records=cards,
        gallery_rendered=args.normal_gallery,no_model_execution=True,
        contracts={str(k.relative_to(ROOT)):v for k,v in st.contracts.items()},
        source_contract=st.source,gt_masks_checked=len(st.areas),
        code_sha256={p.name:audit.sha(p) for p in [Path(__file__),Path(vis.__file__),Path(audit.__file__)]},
        limitations=['Pixel metrics verified by saved hashes, not recomputed',
                    'Normal gallery region labels unannotated','No matched six-method efficiency benchmark'])
    (out/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    print('ANALYSIS COMPLETE: '+str(out/'REPORT_CN.md'),flush=True)


if __name__=='__main__': main()
