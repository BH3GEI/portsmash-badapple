# decode.py — reconstruct frames from channel output via SMT-sibling-gated majority vote.
import numpy as np, sys, json, os
pre=sys.argv[1]; meta=json.load(open(sys.argv[2]))  # pre=run prefix (.rx/.sap/.rap), meta from encode
W,H,R,P,nf,nb=meta['W'],meta['H'],meta['R'],meta['P'],meta['nframes'],meta['nbits']
sys.path.insert(0,os.path.dirname(__file__)); import chan
mean,probe,ref,sib=chan.load(pre,nb)
# per-slot bit decision needs a global threshold learned from sibling slots.
# Use a self-calibrating threshold: median of sibling-slot means split by high/low cluster.
m=mean[sib]
thr=np.nanmedian(m)  # robust split; refined below with Otsu-like
# Otsu on sibling means
vals=m[np.isfinite(m)]; lo,hi=np.percentile(vals,[1,99]); vals=vals[(vals>=lo)&(vals<=hi)]
hist,edges=np.histogram(vals,256); cx=(edges[:-1]+edges[1:])/2; w=hist/hist.sum()
cw=np.cumsum(w); cm=np.cumsum(w*cx); mt=cm[-1]
sigb=(mt*cw-cm)**2/np.maximum(cw*(1-cw),1e-12); thr=cx[np.argmax(sigb)]
print('sibling slots',int(sib.sum()),'of',nb,f'({sib.mean()*100:.1f}%) thr={thr:.1f}')
# contention(high delay)=bit1(white silhouette). per-pixel majority over sibling slots.
idx=np.where(sib)[0]; cell=(idx//(P*R))*P+(idx%(P*R))%P
bitval=(mean[idx]>thr).astype(np.float64)
ones=np.bincount(cell,weights=bitval,minlength=nf*P).reshape(nf,P)
cov=np.bincount(cell,minlength=nf*P).reshape(nf,P).astype(np.float64)
rec=ones
out=np.where(cov>0, (rec/np.maximum(cov,1))>=0.5, np.nan)
rec3=out.reshape(nf,H,W); cov3=cov.reshape(nf,H,W)
np.save(pre+'.rec.npy',rec3); np.save(pre+'.cov.npy',cov3)
# spatial error concealment (display only): fill uncovered pixels by iterated 3x3 neighbour majority.
fill=rec3.copy()
for _ in range(8):
    nan=np.isnan(fill)
    if not nan.any(): break
    v=np.nan_to_num(fill); m=(~nan).astype(np.float64)
    sv=np.zeros_like(v); sm=np.zeros_like(v)
    for dy in(-1,0,1):
        for dx in(-1,0,1):
            if dx==0 and dy==0: continue
            sv+=np.roll(np.roll(v,dy,1),dx,2); sm+=np.roll(np.roll(m,dy,1),dx,2)
    cand=np.where(sm>0,(sv/np.maximum(sm,1))>=0.5,np.nan)
    fill=np.where(nan & (sm>0), cand, fill)
np.save(pre+'.fill.npy',np.nan_to_num(fill).astype(np.uint8))
truth=np.load(sys.argv[3]).reshape(nf,P) if len(sys.argv)>3 else None
nocov=np.isnan(out).mean()
print(f'pixel coverage: {100*(1-nocov):.1f}%  mean sibling-slots/pixel={cov.mean():.1f}')
if truth is not None:
    valid=cov>0; acc=((out[valid]>=0.5)==(truth[valid]==1)).mean()
    print(f'pixel accuracy (covered): {acc*100:.2f}%')
