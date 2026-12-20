# qc.py <prefix> <enc.json> <truth.npy>  — per-segment quality gate for full-film acquisition.
# Prints bit1/bit0 median gap (sibling slots) and pixel balanced accuracy (covered), then a
# VERDICT line. PASS requires gap >= GAP_MIN cyc AND balanced accuracy >= BAL_MIN.
import numpy as np, sys, json, os
GAP_MIN = float(os.environ.get('QC_GAP_MIN', '20'))  # guard: stop if gap < 20 cyc
BAL_MIN = float(os.environ.get('QC_BAL_MIN', '0.80'))
pre, metap, truthp = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.load(open(metap)); nb, nf, P = meta['nbits'], meta['nframes'], meta['P']
sys.path.insert(0, os.path.dirname(__file__)); import chan
sig, probe, ref, sib = chan.load(pre, nb)
bb = np.unpackbits(np.fromfile(metap.replace('.json', '.bin'), np.uint8), bitorder='little')[:nb]
m = sib & np.isfinite(probe)
a = probe[m & (bb == 1)]; b = probe[m & (bb == 0)]
bit1 = float(np.median(a)) if len(a) else float('nan')
bit0 = float(np.median(b)) if len(b) else float('nan')
gap = bit1 - bit0
# pixel balanced accuracy on covered pixels
truth = np.load(truthp).reshape(nf, P).astype(np.int8)
rec = np.load(pre + '.rec.npy').reshape(nf, P); cov = np.load(pre + '.cov.npy').reshape(nf, P)
v = cov > 0; t = truth[v]; p = (rec[v] >= 0.5).astype(np.int8)
wr = (p[t == 1] == 1).mean() if (t == 1).any() else float('nan')
br = (p[t == 0] == 0).mean() if (t == 0).any() else float('nan')
bal = float(np.nanmean([wr, br]))
cover = float(v.mean())
ok = (gap >= GAP_MIN) and (bal >= BAL_MIN) and np.isfinite(gap)
print(f"QC {pre}: sib={sib.mean()*100:.1f}% gap={gap:.1f}cyc (bit1={bit1:.1f}/bit0={bit0:.1f}) "
      f"cover={cover*100:.1f}% balanced_acc={bal*100:.1f}% VERDICT={'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 7)
