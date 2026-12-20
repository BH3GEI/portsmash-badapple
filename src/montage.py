import numpy as np,sys; from PIL import Image
rec=np.load(sys.argv[1]); nf=rec.shape[0]; idx=np.linspace(0,nf-1,9).astype(int)
H,W=rec.shape[1:]; sc=max(1,260//W); tiles=[]
for i in idx:
    a=np.nan_to_num(rec[i]).astype(np.uint8)*255
    tiles.append(np.asarray(Image.fromarray(a).resize((W*sc,H*sc),Image.NEAREST)))
rows=[np.concatenate(tiles[r*3:r*3+3],1) for r in range(3)]
g=np.concatenate([np.concatenate([t]*1,1) if False else r for r in rows],0)
Image.fromarray(g).save(sys.argv[2]); print("montage",sys.argv[2],g.shape)
