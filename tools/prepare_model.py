"""Install the recorded DINOv2 source snapshot and verified official weights.

No inference is performed. Existing mismatched source/weights are never replaced.
"""
import argparse,hashlib,json,shutil,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-only',action='store_true',help='Prepare cached Python source without downloading weights.')
    p.add_argument('--check-only',action='store_true',help='Verify vendored Python source and print provenance; write nothing.')
    args=p.parse_args()
    record=json.loads((ROOT/'docs/model_provenance.json').read_text())
    source=ROOT/'external/dinov2'
    for name,wanted in record['source_sha256'].items():
        if digest(source/name)!=wanted:raise ValueError('Vendored DINOv2 source mismatch: '+name)
    if args.check_only:
        print('PASS: recorded DINOv2 Python source snapshot; checkpoint SHA256:',record['checkpoint_sha256'])
        return
    import torch
    hub=Path(torch.hub.get_dir());target=hub/'facebookresearch_dinov2_main'
    files=[f for f in source.rglob('*') if f.is_file() and '__pycache__' not in f.parts]
    if target.exists():
        expected=set(record['source_sha256'])
        extras={f.relative_to(target).as_posix() for f in target.rglob('*.py')}-expected
        if extras:raise ValueError('Different cached DINOv2 tree; use a fresh TORCH_HOME. Extra Python files: '+str(sorted(extras)))
    for f in files:
        dest=target/f.relative_to(source)
        if dest.exists() and digest(dest)!=digest(f):
            raise ValueError('Existing cache differs; use a fresh TORCH_HOME: '+str(dest))
    for f in files:
        dest=target/f.relative_to(source)
        if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
    print('Source ready:',target)
    if args.source_only:return
    checkpoint=hub/'checkpoints'/record['checkpoint']
    if checkpoint.exists():
        if digest(checkpoint)!=record['checkpoint_sha256']:raise ValueError('Existing checkpoint hash mismatch: '+str(checkpoint))
        print('Verified cached checkpoint:',checkpoint);return
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    partial=checkpoint.with_suffix('.download')
    if partial.exists():raise FileExistsError('Previous partial download exists; inspect it before retrying: '+str(partial))
    print('Downloading official DINOv2 ViT-S/14 weights...',flush=True)
    urllib.request.urlretrieve(record['checkpoint_url'],partial)
    if digest(partial)!=record['checkpoint_sha256']:raise ValueError('Downloaded checkpoint hash mismatch; partial retained for inspection.')
    partial.replace(checkpoint)
    print('Verified checkpoint:',checkpoint)

if __name__=='__main__':main()
