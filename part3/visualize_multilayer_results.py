"""CPU-only visualization of sealed maps; no model execution or threshold fitting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import csv, hashlib, html, json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/VisA_pytorch/1cls'
RUNS=ROOT/'server_backup_multilayer/results/part3_multilayer_v1'
OUT=ROOT/'results/part3_multilayer_visual_v1'
CATS=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
CASES=['fryum/test/bad/031.JPG','candle/test/bad/051.JPG','cashew/test/bad/055.JPG',
       'capsules/test/bad/066.JPG','candle/test/good/0306.JPG']
VARIANTS=['b12','ml6912']
VMAX=.5  # fixed diagnostic display range, not selected per image/method
CMAP=plt.get_cmap('magma')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def csvwrite(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Study:
    def __init__(self):
        source=read(ROOT/'results/part2_gpu_eval/experiment.json')
        self.datahash={r['file']:r['sha256'] for r in source['data_files']}
        self.pred={};self.stamps={};self.checked=set()
        self.contract=read(RUNS/'experiment.json')['id']
    def verify(self,path,expected):
        if path not in self.checked:
            assert sha(path)==expected,str(path)
            self.checked.add(path)
    def get(self,v,c,s):
        key=(v,c,s);p=RUNS/v/c/f'1shot_seed{s}'
        if key not in self.pred:
            stamp=read(p/'complete.json');assert stamp['contract_id']==self.contract
            self.stamps[key]=stamp['artifacts']
            for n in ['predictions.csv','config.json']:
                self.verify(p/n,stamp['artifacts'][n])
            self.pred[key]=pd.read_csv(p/'predictions.csv').set_index('file')
        return p,self.pred[key]
    def load(self,v,name,s):
        c=name.split('/')[0];p,df=self.get(v,c,s);r=df.loc[name]
        self.verify(p/r['map'],self.stamps[(v,c,s)][r['map']])
        with np.load(p/r['map']) as z:
            a=z['patch_distances'].copy();keep=z['keep'].copy()
        assert a.shape==keep.shape==(r.grid_height,r.grid_width)
        assert np.isfinite(a).all() and (a[~keep]==0).all()
        assert hashlib.sha256(keep.astype(np.uint8).tobytes()).hexdigest()==r.mask_sha256
        k=max(1,int(a.size*.01));top=np.argsort(-a.ravel(),kind='stable')[:k]
        assert abs(float(a.ravel()[top].mean())-r.score)<1e-10
        assert (r.score>r.threshold)==(r.decision=='NG')
        return r,a,keep,top
    def image(self,name):
        self.verify(DATA/name,self.datahash[name])
        with Image.open(DATA/name) as im: return np.array(im.convert('RGB'))
    def gt(self,name,shape):
        if '/good/' in name:return np.zeros(shape[:2],bool)
        n=name.split('/')[0]+'/ground_truth/bad/'+Path(name).stem+'.png'
        self.verify(DATA/n,self.datahash[n])
        with Image.open(DATA/n) as im: return np.array(im.convert('L'))>0

def geometry(shape,grid):
    h,w=shape[:2];rh=448 if h<=w else int(448*h/w);rw=448 if w<=h else int(448*w/h)
    assert (rh//14,rw//14)==grid
    return rh,rw

def gt_stats(gt,a,keep,top,shape):
    y,x=np.where(gt);h,w=shape[:2];rh,rw=geometry(shape,a.shape)
    py=np.floor((y+.5)*rh/h/14).astype(int);px=np.floor((x+.5)*rw/w/14).astype(int)
    valid=(py<a.shape[0])&(px<a.shape[1]);hit=np.zeros(a.shape,bool)
    hit[py[valid],px[valid]]=True
    return dict(gt_area_fraction=float(gt.mean()),gt_pixels=int(gt.sum()),
      gt_in_crop_fraction=float(valid.mean()) if len(y) else None,
      gt_pixel_keep_fraction=float(keep[py[valid],px[valid]].sum()/len(y)) if len(y) else None,
      gt_overlap_patches=int(hit.sum()),gt_kept_patches=int((hit&keep).sum()),
      gt_max_patch_score=float(a[hit].max()) if hit.any() else None,
      gt_best_patch_rank=int((a>a[hit].max()).sum()+1) if hit.any() else None,
      gt_topk_patches=int(hit.ravel()[top].sum()),top_k=len(top),
      patch_max=float(a.max()),display_saturated_patch_fraction=float((a>VMAX).mean()))

def dense(a,shape):
    # Same resize + sigma=4 smoothing as src.utils.dists2map. Display only.
    return gaussian_filter(cv2.resize(a,(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR),sigma=4)

def overlay(im,a):
    heat=CMAP(np.clip(dense(a,im.shape)/VMAX,0,1))[:,:,:3]
    return np.uint8(np.clip(.55*im+.45*heat*255,0,255))

def roi_box(gt,im,pairs):
    h,w=im.shape[:2]
    if gt.any():
        y,x=np.where(gt);cx=(x.min()+x.max())/2;cy=(y.min()+y.max())/2
        side=max(160,int(max(x.max()-x.min(),y.max()-y.min())*2.5))
    else:
        a=pairs[0][1];iy,ix=np.unravel_index(a.argmax(),a.shape)
        rh,rw=geometry(im.shape,a.shape);cx=(ix+.5)*14*w/rw;cy=(iy+.5)*14*h/rh;side=300
    side=min(side,h,w);x0=int(np.clip(cx-side/2,0,w-side));y0=int(np.clip(cy-side/2,0,h-side))
    return x0,y0,x0+side,y0+side

def fixed_figure(name,im,gt,pairs,stats):
    fig,axs=plt.subplots(3,3,figsize=(13,12),layout='constrained')
    box=roi_box(gt,im,pairs);x0,y0,x1,y1=box
    fig.suptitle(name+' | 1-shot, seed 0 | frozen DINOv2, input 448',fontsize=15)
    axs[0,0].imshow(im);axs[0,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec='#00ffff',lw=1.7))
    if gt.any():axs[0,0].contour(gt,levels=[.5],colors=['#00ff88'],linewidths=.7)
    axs[0,0].set_title('Original | cyan: zoom region; green: defect GT')
    axs[0,1].imshow(gt,cmap='gray',vmin=0,vmax=1);axs[0,1].set_title(f'Defect GT | area {gt.mean()*100:.4f}%')
    axs[0,2].imshow(pairs[0][2],cmap='gray',vmin=0,vmax=1);axs[0,2].set_title('Shared PCA keep mask | white: retained')
    text=['Image decision: score > own calibrated threshold','Actual: '+('ANOMALOUS' if gt.any() else 'NORMAL'),'']
    for v,(r,a,keep,top),st in zip(VARIANTS,pairs,stats):
        text += [f'{v}: {r.decision}  |  score {r.score:.4f}',f'threshold {r.threshold:.4f}  |  top k = {len(top)}']
        if gt.any():text += [f"GT retained: {100*st['gt_pixel_keep_fraction']:.2f}%",f"GT / top-k overlap: {st['gt_topk_patches']} patches",f"Best GT patch rank: {st['gt_best_patch_rank']}"]
        text += ['']
    axs[1,0].text(0,.98,'\n'.join(text),va='top',fontsize=10,transform=axs[1,0].transAxes)
    axs[2,0].imshow(im[y0:y1,x0:x1]);axs[2,0].set_title('Original ROI | same crop in all three panels')
    if gt[y0:y1,x0:x1].any():axs[2,0].contour(gt[y0:y1,x0:x1],levels=[.5],colors=['#00ff88'],linewidths=1)
    for j,(v,(r,a,keep,top)) in enumerate(zip(VARIANTS,pairs),1):
        ov=overlay(im,a);axs[1,j].imshow(ov);axs[1,j].set_title(f'{v} | full anomaly overlay')
        hm=dense(a,im.shape);plot=axs[2,j].imshow(hm[y0:y1,x0:x1],cmap=CMAP,vmin=0,vmax=VMAX)
        if gt[y0:y1,x0:x1].any():axs[2,j].contour(gt[y0:y1,x0:x1],levels=[.5],colors=['#00ff88'],linewidths=1)
        axs[2,j].set_title(v+' | ROI anomaly map + GT')
    fig.colorbar(plot,ax=axs[2,1:],shrink=.7,label='Smoothed distance')
    for ax in axs.ravel():ax.set_axis_off()
    fig.supxlabel('Fixed color range 0–0.5 for every image and method; no per-image min–max. Colors are not anomaly probabilities.\nGT-overlap counts use patch footprints, not pixel-level localization correctness.',fontsize=9)
    return fig

def font(n):
    try:return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',n)
    except OSError:return ImageFont.load_default()

def normal_card(name,s,im,pairs,dest):
    width=460;height=330
    canvas=Image.new('RGB',(width*3, height+140),'white');dr=ImageDraw.Draw(canvas)
    dr.text((12,8),f'{name} | 1-shot seed {s} | NORMAL',fill='black',font=font(20))
    panels=[im,overlay(im,pairs[0][1]),overlay(im,pairs[1][1])]
    for j,arr in enumerate(panels):
        pic=Image.fromarray(arr);pic.thumbnail((width-12,height-10));left=j*width+(width-pic.width)//2;top=90+(height-pic.height)//2
        canvas.paste(pic,(left,top))
        title='Original | top-k centers: cyan B12, lime ML'
        if j:
            r=pairs[j-1][0];title=f'{VARIANTS[j-1]} {r.decision} | {r.score:.4f} > {r.threshold:.4f}' if r.decision=='NG' else f'{VARIANTS[j-1]} OK | {r.score:.4f} <= {r.threshold:.4f}'
        dr.text((j*width+10,48),title,fill='black',font=font(16))
        if j==0:
            for col,(_,a,keep,inds) in zip(['cyan','lime'],pairs):
                rh,rw=geometry(im.shape,a.shape)
                for idx in inds:
                    yy,xx=np.unravel_index(idx,a.shape)
                    x=left+(xx+.5)*14/rw*pic.width;y=top+(yy+.5)*14/rh*pic.height
                    dr.ellipse((x-3,y-3,x+3,y+3),outline=col,width=1)
    gradient=np.uint8(CMAP(np.linspace(0,1,240))[None,:,:3]*255)
    canvas.paste(Image.fromarray(gradient).resize((240,12)),(800,height+116))
    dr.text((12,height+110),'Fixed distance range 0-0.5; identical overlay opacity; colors are not probabilities.',fill='black',font=font(15))
    dr.text((782,height+110),'0',fill='black',font=font(14));dr.text((1048,height+110),'0.5',fill='black',font=font(14))
    canvas.save(dest,quality=88)

def main():
    for d in ['', 'fixed_cases','normal_union']: (OUT/d).mkdir(parents=True,exist_ok=True)
    st=Study();metrics=[]
    with PdfPages(OUT/'fixed_cases.pdf') as pdf:
        for name in CASES:
            im=st.image(name);gt=st.gt(name,im.shape)
            for seed in range(3):
                pairs=[st.load(v,name,seed) for v in VARIANTS]
                assert np.array_equal(pairs[0][2],pairs[1][2])
                stats=[]
                for v,(r,a,keep,top) in zip(VARIANTS,pairs):
                    m=dict(file=name,seed=seed,variant=v,score=r.score,threshold=r.threshold,decision=r.decision,
                           **gt_stats(gt,a,keep,top,im.shape))
                    metrics.append(m);stats.append(m)
                if seed==0:
                    fig=fixed_figure(name,im,gt,pairs,stats)
                    stem=name.replace('/','_').replace('.JPG','')
                    fig.savefig(OUT/'fixed_cases'/f'{stem}.png',dpi=145);pdf.savefig(fig);plt.close(fig)
            print('FIXED',name,flush=True)
    csvwrite(OUT/'fixed_case_diagnostics.csv',metrics)
    union=[];tally=[];cards=[]
    for c in CATS:
        for seed in range(3):
            dfs=[st.get(v,c,seed)[1] for v in VARIANTS]
            assert list(dfs[0].index)==list(dfs[1].index)
            normal=dfs[0].index[dfs[0].label==0]
            a=dfs[0].loc[normal,'decision'].eq('NG');b=dfs[1].loc[normal,'decision'].eq('NG')
            tally.append(dict(category=c,seed=seed,normal_n=len(normal),b12_fp=int(a.sum()),ml6912_fp=int(b.sum()),
                    both_fp=int((a&b).sum()),corrected_by_ml=int((a&~b).sum()),introduced_by_ml=int((~a&b).sum()),both_ok=int((~a&~b).sum())))
            for name in normal[a|b]:
                pairs=[st.load(v,name,seed) for v in VARIANTS];im=st.image(name)
                assert np.array_equal(pairs[0][2],pairs[1][2])
                row=dict(file=name,category=c,seed=seed)
                for v,(r,patch,keep,top) in zip(VARIANTS,pairs):
                    row.update({v+'_score':r.score,v+'_threshold':r.threshold,v+'_decision':r.decision})
                row['transition']='both_fp' if a[name] and b[name] else 'corrected' if a[name] else 'introduced'
                row['visual_region']='unannotated'
                fname=f'{c}_{Path(name).stem}_seed{seed}.jpg';row['figure']='normal_union/'+fname
                normal_card(name,seed,im,pairs,OUT/row['figure']);union.append(row)
                cards.append(f'<article data-category="{c}" data-transition="{row["transition"]}"><h3>{html.escape(name)} · seed {seed} · {row["transition"]}</h3><a href="{row["figure"]}"><img loading="lazy" src="{row["figure"]}" alt="{html.escape(name)} comparison"></a></article>')
        print('NORMAL',c,flush=True)
    csvwrite(OUT/'normal_union.csv',union);csvwrite(OUT/'normal_transitions.csv',tally)
    t=pd.DataFrame(tally);t.groupby('category').sum(numeric_only=True).drop(columns='seed').to_csv(OUT/'normal_transitions_by_category.csv')
    doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Multilayer visual audit</title>
<style>body{font:16px system-ui;max-width:1450px;margin:30px auto;padding:0 20px;color:#17212c;background:#f5f7fa}article{background:white;padding:12px;margin:20px 0;border-radius:10px}img{width:100%}nav{position:sticky;top:0;background:#e7edf5;padding:12px}select{padding:8px}p{line-height:1.7}</style>
<h1>多层融合：完整正常图误报并集</h1><p>1-shot，三个 seed，203 个图像—seed 记录，123 张不同正常图。包含任一方法误报的所有记录。corrected：融合纠正基线误报；introduced：融合新增误报；both_fp：两者都误报。重复 seed 不是独立图像。</p>
<p>固定色标 0–0.5，magma 从暗到亮表示距离增大；所有图片使用同一色标和混合比例。青色点为 B12 的 top-1% patch 中心，绿色点为 ML6912 的 top-1% patch 中心。颜色不代表异常概率，图像判断使用各自正常校准阈值。未把 PCA 或缺陷标注当成物体背景真值，图册未提供完整人工背景标注。</p>
<nav>类别 <select id="cat"><option value="">全部</option>'''+''.join(f'<option>{c}</option>' for c in CATS)+'''</select> 变化 <select id="trans"><option value="">全部</option><option>corrected</option><option>introduced</option><option>both_fp</option></select></nav>'''+''.join(cards)+'''
<script>const cat=document.getElementById('cat'),trans=document.getElementById('trans');for(const select of [cat,trans])select.onchange=()=>{for(const a of document.querySelectorAll('article'))a.hidden=(cat.value&&a.dataset.category!==cat.value)||(trans.value&&a.dataset.transition!==trans.value);};</script></html>'''
    (OUT/'normal_gallery.html').write_text(doc,encoding='utf-8')
    prov=dict(status='PASS',contract=st.contract,hashed_inputs=len(st.checked),fixed_cases=len(CASES),fixed_case_seed_variant_rows=len(metrics),
       normal_union_rows=len(union),normal_union_unique_images=len({r['file'] for r in union}),
       normal_total_image_seed_records=int(t.normal_n.sum()),counts={k:int(t[k].sum()) for k in ['b12_fp','ml6912_fp','both_fp','corrected_by_ml','introduced_by_ml','both_ok']},
       display_range=[0,VMAX],display_smoothing_sigma=4,no_model_execution=True,
       notes=['GT patch overlap is not pixel localization accuracy.','No independent foreground annotation.','Normal gallery covers every union record; region labels are deliberately unannotated.'])
    (OUT/'provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf-8')
    print(json.dumps(prov,indent=2),flush=True)

if __name__=='__main__':main()
