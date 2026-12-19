import argparse, csv, json, shutil
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def decompose(bgr, size):
    h,w=bgr.shape[:2]; scale=size/max(h,w)
    rgb=cv2.resize(bgr,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)[:,:,::-1].astype(np.float32)/255
    lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    y=lin@np.array([.2126,.7152,.0722],np.float32)
    log=np.log(np.maximum(y,1e-4))
    s=np.exp(.6*cv2.bilateralFilter(log,9,.35,4)+.4*cv2.bilateralFilter(log,21,.55,10))
    r=lin/np.maximum(s[:,:,None],1e-4)
    return s,r


def features(s):
    l=np.log(np.maximum(s,1e-4)); l=cv2.GaussianBlur(l,(3,3),.6)
    gx=cv2.Sobel(l,cv2.CV_32F,1,0,ksize=3,scale=1/8); gy=cv2.Sobel(l,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    g=np.hypot(gx,gy); yy,xx=np.indices(s.shape,dtype=np.float32)
    nx=gx/np.maximum(g,1e-6); ny=gy/np.maximum(g,1e-6)
    def sample(d): return cv2.remap(l,xx+d*nx,yy+d*ny,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    contrast=np.abs(sample(6)-sample(-6)); near=np.abs(sample(1)-sample(-1))
    mask=(g>.015)&(contrast>.12); mask[:7]=False; mask[-7:]=False; mask[:,:7]=False; mask[:,-7:]=False
    count=int(mask.sum()); evidence=count/g.size
    if not count: return 0.,0.,0.,evidence
    # Near/far contrast ratio is a proxy for inverse transition width, not a measured penumbra width.
    ratio=np.clip(near[mask]/np.maximum(contrast[mask],1e-6),0,1)
    return float(np.percentile(g[mask],75)),float(np.median(ratio)),float(np.mean(ratio>.6)),evidence


def write_image(path, arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),arr): raise IOError(str(path))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True,type=Path); p.add_argument('--out',required=True,type=Path); p.add_argument('--target',type=int,default=5000); p.add_argument('--size',type=int,default=480); p.add_argument('--min-evidence',type=float,default=.001); p.add_argument('--expected',type=int,default=10335); p.add_argument('--rank-all',action='store_true',help='Include low-evidence images in relative ranking'); a=p.parse_args()
    root=a.root.resolve(); out=a.out.resolve()
    if not root.is_dir() or out==root or root in out.parents: p.error('Root must exist; output must be outside root')
    if out.exists() and any(out.iterdir()): p.error('Use a new or empty output directory')
    if a.target<1 or a.size<32 or not 0<=a.min_evidence<=1: p.error('Invalid parameters')
    paths=sorted(x for x in root.rglob('*') if x.is_file() and x.parent.name.lower()=='image' and x.suffix.lower() in {'.jpg','.jpeg','.png'})
    if len(paths)!=a.expected: p.error(f'Found {len(paths)} RGB files, expected {a.expected}; verify root and dataset layout')
    out.mkdir(parents=True,exist_ok=True); rows=[]; errors=[]
    for i,path in enumerate(paths,1):
        uid=f'{i:05d}'; bgr=cv2.imread(str(path))
        if bgr is None: errors.append(str(path)); continue
        s,r=decompose(bgr,a.size); fg,fw,fe,ev=features(s)
        write_image(out/'maps'/'shading'/f'{uid}.png',np.round(np.clip(s,0,1)*65535).astype(np.uint16))
        # Float reflectance preserves values above 1; PNG is display-only.
        rp=out/'maps'/'reflectance_float'/f'{uid}.npy'; rp.parent.mkdir(parents=True,exist_ok=True); np.save(rp,r.astype(np.float32))
        vis=np.clip(r,0,1); vis=np.where(vis<=.0031308,12.92*vis,1.055*vis**(1/2.4)-.055)
        write_image(out/'maps'/'reflectance'/f'{uid}.png',np.round(vis[:,:,::-1]*255).astype(np.uint8))
        rows.append(dict(id=uid,source=str(path.relative_to(root)),gradient=fg,inverse_width_proxy=fw,sharp_ratio=fe,evidence=ev,low_evidence=ev<a.min_evidence))
        if i%100==0: print(f'{i}/{len(paths)}',flush=True)
    if not rows: raise RuntimeError('No readable images')
    eligible=[r for r in rows if a.rank_all or not r['low_evidence']]
    keys=['gradient','inverse_width_proxy','sharp_ratio']; weights=[.4,.4,.2]
    ref=eligible or rows; vals=np.array([[r[k] for k in keys] for r in ref]); lo,hi=np.percentile(vals,[5,95],axis=0)
    for r in rows:
        v=np.array([r[k] for k in keys]); z=np.divide(v-lo,hi-lo,out=np.zeros(3),where=hi-lo>1e-9); r['score']=float(np.clip(z,0,1)@weights); r['class']='reserved'; r['rank']=0
    eligible.sort(key=lambda r:(r['score'],r['id'])); n=min(a.target,len(eligible)//2)
    for j,r in enumerate(eligible,1):
        r['rank']=j
        if j<=n:r['class']='soft_shading'
        elif j>len(eligible)-n:r['class']='hard_shading'
    for r in rows:
        src=root/r['source']; dst=out/r['class']/'images'/(r['id']+src.suffix.lower()); dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst); r['output_image']=str(dst.relative_to(out))
        r['shading_map']=f"maps/shading/{r['id']}.png"; r['reflectance_map']=f"maps/reflectance/{r['id']}.png"
    res=out/'results'; res.mkdir();
    with (res/'classification.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    counts={k:sum(r['class']==k for r in rows) for k in ['soft_shading','hard_shading','reserved']}
    summary=dict(counts=counts,scanned=len(paths),unreadable=errors,low_evidence=sum(r['low_evidence'] for r in rows),rank_all=a.rank_all,normalization_p5=lo.tolist(),normalization_p95=hi.tolist(),size=a.size,min_evidence=a.min_evidence)
    (res/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for k in counts:
        plt.hist([r['score'] for r in rows if r['class']==k],bins=np.linspace(0,1,41),alpha=.6,label=k)
    plt.xlabel('Relative hardness score'); plt.ylabel('Images'); plt.legend(); plt.tight_layout(); plt.savefig(res/'score_distribution.png',dpi=160); plt.close()
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
