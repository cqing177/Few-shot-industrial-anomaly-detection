"""Conservative global ECC registration; no labels/masks used for fitting."""
import cv2
import numpy as np
import torch
from baseline import GPUDetector

ECC_SETTINGS = dict(method='ECC', motion='euclidean', scale=0.5, iterations=100,
                    epsilon=1e-5, gaussian_filter_size=5, max_rotation_degrees=15,
                    max_translation_fraction=0.15, min_overlap=0.80,
                    border='unaligned reference outside valid warped support',
                    rejection='nonconvergence/nonfinite/bounds/overlap/no RGB MAE improvement',
                    device='CPU OpenCV (GPU difference and metrics)',
                    coordinates='warp reference into unchanged query coordinates')


def align_reference(query, reference):
    if query.shape != reference.shape:
        raise ValueError('ECC query and reference must have equal shape')
    h,w=query.shape[:2]
    original=float(np.abs(query-reference).mean())
    info={'status':'fallback','reason':'','ecc':None,'overlap':1.0,
          'mae_before':original,'mae_after':original,
          'warp_query_to_reference':np.eye(2,3,dtype=np.float32).tolist()}
    if original < 1e-8:
        info.update(status='identity',reason='identical')
        return reference.copy(),info
    q=cv2.resize(cv2.cvtColor(query,cv2.COLOR_RGB2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    r=cv2.resize(cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    warp=np.eye(2,3,dtype=np.float32)
    try:
        cc,warp=cv2.findTransformECC(q,r,warp,cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-5),None,5)
    except cv2.error:
        info['reason']='ecc_nonconvergence'
        return reference.copy(),info
    if not np.isfinite(cc) or not np.isfinite(warp).all():
        info['reason']='nonfinite'; return reference.copy(),info
    warp[:,2]/=.5
    angle=float(np.degrees(np.arctan2(warp[1,0],warp[0,0])))
    info.update(ecc=float(cc),warp_query_to_reference=warp.tolist())
    if abs(angle)>15 or abs(warp[0,2])>.15*w or abs(warp[1,2])>.15*h:
        info['reason']='motion_bounds'; return reference.copy(),info
    support=cv2.warpAffine(np.ones((h,w),np.float32),warp,(w,h),
                          flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT)
    valid=support>0.999
    info['overlap']=float(valid.mean())
    if valid.mean()<.80:
        info['reason']='overlap'; return reference.copy(),info
    aligned=cv2.warpAffine(reference,warp,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT)
    # Do not crop test images or zero scores at borders: retain original template
    # there, so every original test pixel remains part of evaluation.
    aligned[~valid]=reference[~valid]
    after=float(np.abs(query-aligned).mean())
    if after>=original:
        info['reason']='no_mae_improvement'; return reference.copy(),info
    info.update(status='aligned',reason='',mae_after=after)
    return aligned,info


class ECCGPUDetector(GPUDetector):
    def __init__(self,references,device='cuda:0'):
        super().__init__(references,device)
        self.original_references=references
        self.last_alignment=[]
        self.last_reference=None

    @torch.inference_mode()
    def __call__(self,image):
        aligned=[]; diagnostics=[]
        for reference in self.original_references:
            result,info=align_reference(image,reference)
            aligned.append(result); diagnostics.append(info)
        self.references=torch.as_tensor(np.stack(aligned),device=self.device)
        amap,score,nearest=super().__call__(image)
        self.last_alignment=diagnostics
        self.last_reference=aligned[nearest]
        return amap,score,nearest
