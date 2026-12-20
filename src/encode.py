# encode.py — Bad Apple silhouette frames -> 1-bit downsampled -> replicated slot bitstream.
# Slot k deterministically carries bit k (sender consumes one bit per slot incl. skipped).
# Layout per frame: P pixels (row-major), each replicated R consecutive slots.
import numpy as np, sys, json, os
from PIL import Image
sil_dir=sys.argv[1]; f0=int(sys.argv[2]); f1=int(sys.argv[3])  # inclusive frame range
W=int(sys.argv[4]); H=int(sys.argv[5]); R=int(sys.argv[6]); out=sys.argv[7]
frames=list(range(f0,f1+1)); P=W*H; nbits=len(frames)*P*R
bits=np.zeros(nbits,np.uint8); small=np.zeros((len(frames),H,W),np.uint8)
for i,fr in enumerate(frames):
    im=Image.open(f"{sil_dir}/s_{fr:04d}.png").convert('L').resize((W,H),Image.BILINEAR)
    b=(np.asarray(im)>=128).astype(np.uint8)  # silhouette: white=1
    small[i]=b
    flat=b.reshape(-1)
    base=i*P*R
    bits[base:base+P*R]=np.tile(flat,R)   # replica-major interleave: slot r*P+p carries pixel p
np.save(out+'.small.npy',small)
pad=(-nbits)%64; bb=np.concatenate([bits,np.zeros(pad,np.uint8)])
np.packbits(bb,bitorder='little').tofile(out+'.bin')
meta=dict(f0=f0,f1=f1,W=W,H=H,R=R,P=P,nframes=len(frames),nbits=int(nbits),layout='interleave')
json.dump(meta,open(out+'.json','w'))
print('encoded',meta)
