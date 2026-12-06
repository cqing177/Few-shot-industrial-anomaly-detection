"""Local live image demo. Does not modify experiment artifacts."""
import sys,io,base64,json,time,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'part1'));sys.path.insert(0,str(ROOT/'external/AnomalyDINO-main'))
import numpy as np
import cv2,torch,faiss
from PIL import Image
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps
from flask import Flask,request,jsonify,render_template
from baseline import GPUDetector,load_image
from src.utils import augment_image,dists2map,limit_cpu_threads
from src.post_eval import mean_top1p

CATEGORIES=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
PRESETS=['candle/test/bad/068.JPG','capsules/test/bad/047.JPG','cashew/test/good/467.JPG','fryum/test/bad/031.JPG','candle/test/good/0363.JPG']
DATA=ROOT/'data/VisA_pytorch/1cls'
app=Flask(__name__);app.config['MAX_CONTENT_LENGTH']=20*1024*1024
lock=threading.Lock();model=None;cache={}

def png(array):
 out=io.BytesIO();Image.fromarray(array).save(out,format='PNG')
 return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()

def initialize(category,method):
 global model
 key=(category,method)
 if key in cache:return cache[key]
 folder=ROOT/'results'/('part1_gpu' if method=='part1' else 'part2_gpu_eval')/category/'1shot_seed0'
 manifest=json.loads((folder/'manifest.json').read_text());config=json.loads((folder/'config.json').read_text())
 if not (folder/'complete.json').exists():raise ValueError('Required reference experiment is incomplete')
 if method=='part1':engine=GPUDetector([load_image(DATA/p) for p in manifest['references']])
 else:
  if model is None:
   from src.backbones import get_model
   model=get_model('dinov2_vits14','cuda:0',smaller_edge_size=448,layers=None)
  features=[]
  with torch.inference_mode():
   for p in manifest['references']:
    image=cv2.cvtColor(cv2.imread(str(DATA/p)),cv2.COLOR_BGR2RGB)
    for augmented in augment_image(image):
     tensor,grid=model.prepare_image(augmented);features.append(model.extract_features(tensor))
  bank=np.concatenate(features).astype('float32');faiss.normalize_L2(bank)
  engine=faiss.IndexFlatL2(bank.shape[1]);engine.add(bank)
 cache[key]=(engine,config,manifest);return cache[key]

def predict(raw,category,method):
 engine,config,manifest=initialize(category,method)
 image=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'));h,w=image.shape[:2]
 torch.cuda.synchronize();start=time.perf_counter()
 with torch.inference_mode():
  if method=='part1':
   processed=load_image(io.BytesIO(raw))
   if tuple(processed.shape)!=tuple(engine.references.shape[1:]):
    raise ValueError('Part 1 requires the same processed image dimensions as its reference. Use a matching product capture aspect ratio, or select Part 2 only.')
   amap,score,_=engine(processed)
   native=F.interpolate(torch.as_tensor(amap,device='cuda:0')[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
  else:
   # Match official OpenCV query decoding. Each independent upload has a fixed PCA seed.
   rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
   tensor,grid=model.prepare_image(rgb);features=model.extract_features(tensor)
   state=np.random.get_state();np.random.seed(0)
   try: mask=model.compute_background_mask(features,grid,threshold=10,masking_type=True)
   finally:np.random.set_state(state)
   query=features[mask].copy();faiss.normalize_L2(query)
   distances,_=engine.search(query,1)
   patches=np.zeros(len(mask),dtype=float);patches[mask]=distances.ravel()/2
   score=float(mean_top1p(patches));native=dists2map(patches.reshape(grid),rgb.shape)
 torch.cuda.synchronize();seconds=time.perf_counter()-start
 scale=config['pixel_display_threshold'];heat=(colormaps['turbo'](np.clip(native/max(scale,1e-12),0,1))[:,:,:3]*255).astype('uint8')
 overlay=(image*.45+heat*.55).astype('uint8')
 return dict(method=method,score=float(score),threshold=config['threshold'],decision='NG' if score>config['threshold'] else 'OK',
             heatmap=png(heat),overlay=png(overlay),seconds=seconds,reference=manifest['references'],display_max=scale)

@app.get('/')
def home():return render_template('index.html',categories=CATEGORIES,presets=PRESETS)

@app.post('/predict')
def api():
 try:
  category=request.form.get('category');method=request.form.get('method','both');preset=request.form.get('preset','')
  if category not in CATEGORIES or method not in ['both','part1','part2']:raise ValueError('Invalid selection')
  if preset:
   if preset not in PRESETS:raise ValueError('Invalid preset')
   if preset.split('/')[0]!=category:raise ValueError('Preset category mismatch')
   raw=(DATA/preset).read_bytes()
  else:
   upload=request.files.get('image')
   if not upload:raise ValueError('Please upload a product image')
   raw=upload.read()
  with Image.open(io.BytesIO(raw)) as im:
   if im.width*im.height>20_000_000:raise ValueError('Image too large (maximum 20 megapixels)')
   input_image=png(np.asarray(im.convert('RGB')))
  with lock:
   results=[predict(raw,category,m) for m in (['part1','part2'] if method=='both' else [method])]
  return jsonify(input=input_image,results=results)
 except Exception as ex:return jsonify(error=str(ex)),400

if __name__=='__main__':
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 limit_cpu_threads(2);torch.manual_seed(0)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.allow_tf32=False
 print('Open http://127.0.0.1:7860 in your browser. First use initializes model/reference bank.',flush=True)
 app.run(host='127.0.0.1',port=7860,debug=False,threaded=False)
