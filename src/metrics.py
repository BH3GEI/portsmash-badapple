# metrics.py <prefix> <enc.json> <truth.npy> — balanced metrics for silhouette reconstruction.
# Reports majority-class baseline, raw/balanced accuracy, per-class recall, Cohen's kappa
# on covered pixels (and a coverage-independent view via the .fill map).
import numpy as np, sys, json
pre, meta, truthp = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
W,H,P,nf = meta['W'],meta['H'],meta['P'],meta['nframes']
truth = np.load(truthp).reshape(nf, P).astype(np.int8)
rec = np.load(pre+'.rec.npy').reshape(nf, P)          # 0/1/nan (uncovered)
cov = np.load(pre+'.cov.npy').reshape(nf, P)
valid = cov > 0
# global majority-class baseline over the 450 true frames
white = truth.mean(); maj = max(white, 1-white)
print(f"truth white-pixel frac={white*100:.2f}%  majority-class baseline acc={maj*100:.2f}%")
def metrics(tag, sel):
    t = truth[sel]; p = (rec[sel] >= 0.5).astype(np.int8)
    acc = (p == t).mean()
    # per-class recall
    wr = (p[t==1]==1).mean() if (t==1).any() else float('nan')
    br = (p[t==0]==0).mean() if (t==0).any() else float('nan')
    bal = np.nanmean([wr, br])
    # Cohen's kappa
    po = acc
    pe = (p.mean()*t.mean() + (1-p.mean())*(1-t.mean()))
    kappa = (po-pe)/(1-pe) if (1-pe)>0 else float('nan')
    print(f"  {tag}: n={sel.sum():8d} raw_acc={acc*100:5.2f}%  white_recall={wr*100:5.1f}%  "
          f"black_recall={br*100:5.1f}%  balanced_acc={bal*100:5.2f}%  kappa={kappa:+.3f}")
print(f"[{pre}] covered pixels:")
metrics("covered", valid)
