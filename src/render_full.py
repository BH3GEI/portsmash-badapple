# render_full.py — stitch all segments and render the full-film 4K HUD frames.
# Usage: render_full.py <seg_dir=out/full> <data_dir=data/full> <hist_stats.json> <outdir> [--no-truth]
# Main content = spatial-error-concealed (.fill), clearly labelled; a small inset shows the raw
# unfilled reconstruction (.rec) for honesty. Stats panel uses the locked wording:
# majority-class baseline, overall balanced accuracy / kappa, port-5 vs idle medians, per-frame coverage.
import numpy as np, sys, json, os, glob
from PIL import Image, ImageDraw, ImageFont
seg_dir, data_dir, statsp, outdir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
use_truth = '--no-truth' not in sys.argv
stats = json.load(open(statsp))
os.makedirs(outdir, exist_ok=True)
tags = sorted(t[:-8] for t in map(os.path.basename, glob.glob(f"{seg_dir}/seg*.rec.npy")))
meta0 = json.load(open(f"{data_dir}/{tags[0]}.json")); W, H, R = meta0['W'], meta0['H'], meta0['R']

# ---- pass 1: global metrics (covered pixels, all frames) ----
tp = fp = tn = fn = cov_sum = cov_cnt = 0
seg_frame0 = {}; gi = 0
for tag in tags:
    rec = np.load(f"{seg_dir}/{tag}.rec.npy").reshape(-1, H * W)
    cov = np.load(f"{seg_dir}/{tag}.cov.npy").reshape(-1, H * W)
    seg_frame0[tag] = gi; gi += rec.shape[0]
    cov_sum += (cov > 0).sum(); cov_cnt += cov.size
    if use_truth and os.path.exists(f"{data_dir}/{tag}.truth.npy"):
        tr = np.load(f"{data_dir}/{tag}.truth.npy").reshape(-1, H * W)
        v = cov > 0; p = (rec >= 0.5); t = (tr == 1)
        tp += (p & t & v).sum(); tn += ((~p) & (~t) & v).sum()
        fp += (p & (~t) & v).sum(); fn += ((~p) & t & v).sum()
nf_total = gi
white = (tp + fn) / max(tp + fn + tn + fp, 1)
wr = tp / max(tp + fn, 1); br = tn / max(tn + fp, 1); bal = (wr + br) / 2
n = tp + tn + fp + fn; po = (tp + tn) / max(n, 1)
pe = (((tp+fp)*(tp+fn) + (fn+tn)*(fp+tn)) / max(n*n, 1))
kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else float('nan')
coverage = cov_sum / max(cov_cnt, 1)
baseline = max(white, 1 - white)
glob_stats = dict(nf=nf_total, baseline=baseline, balanced=bal, kappa=kappa,
                  white_recall=wr, black_recall=br, coverage=coverage,
                  sig_med=stats['sig_med'], idle_med=stats['idle_med'], slot_acc=stats.get('slot_acc'))
json.dump(glob_stats, open(f"{outdir}/global_stats.json", 'w'), ensure_ascii=False, indent=1)
print("global:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in glob_stats.items()})

# ---- pass 2: render HUD ----
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
def Fnt(s): return ImageFont.truetype(FONT, s)
f_t, f_h, f_b, f_s = Fnt(46), Fnt(34), Fnt(28), Fnt(26)
CW, CH = 3840, 2160; cont_w = 1500; cont_h = int(cont_w * H / W); cx = (CW - cont_w)//2; cy = (CH - cont_h)//2 + 40
histp = os.path.join(os.path.dirname(statsp), 'hist_sample.png')
hist = Image.open(histp).convert('RGB') if os.path.exists(histp) else None
def panel(dr):
    dr.text((60,70),"SMT 执行端口争用时序侧信道",font=f_t,fill=(235,235,235))
    L=["发送与接收为同一物理核的两个逻辑线程（SMT）","二者为独立进程，无共享可写内存，仅共享时间基准",
       "发送端占用 Port 5（VPERMD）时，像素显示为白","发送端占用 Port 1（IMUL）时，像素显示为黑",
       "接收端测量自身 Port 5 探针序列时延（RDTSC）","时延升高＝端口被争用＝判定为前景",
       f"下采样 {W}×{H}，每像素重复 {R} 个时隙，时隙 ≈1.04 微秒","仅解码经 CPUID 确认同核的时隙，多数表决重建"]
    y=150
    for i,s in enumerate(L): dr.text((60,y),("· " if i else "")+s,font=f_b,fill=(205,205,205)); y+=52
    rx=CW-660
    dr.text((rx,70),"图例与统计",font=f_h,fill=(235,235,235))
    dr.rectangle([rx,135,rx+40,175],fill=(255,255,255)); dr.text((rx+54,138),"白：Port 5 被占用（时延高）",font=f_s,fill=(205,205,205))
    dr.rectangle([rx,185,rx+40,225],fill=(20,20,20),outline=(120,120,120)); dr.text((rx+54,188),"黑：Port 1 被占用（时延低）",font=f_s,fill=(205,205,205))

for tag in tags:
    rec = np.load(f"{seg_dir}/{tag}.rec.npy"); fill = np.load(f"{seg_dir}/{tag}.fill.npy")
    tr = np.load(f"{data_dir}/{tag}.truth.npy").reshape(-1,H,W) if (use_truth and os.path.exists(f"{data_dir}/{tag}.truth.npy")) else None
    g0 = seg_frame0[tag]
    for i in range(rec.shape[0]):
        gi = g0 + i
        im = Image.new("RGB",(CW,CH),(8,8,8)); dr = ImageDraw.Draw(im)
        # main = fill (concealed)
        main = (np.nan_to_num(fill[i]).astype(np.uint8)*255)
        g = Image.fromarray(main).resize((cont_w,cont_h),Image.NEAREST); im.paste(g,(cx,cy))
        dr.rectangle([cx-3,cy-3,cx+cont_w+2,cy+cont_h+2],outline=(70,70,70),width=3)
        dr.text((cx,cy-44),"主画面：空间误差隐藏（显示用）",font=f_s,fill=(170,170,170))
        # inset = raw rec (honesty)
        iw=360; ih=int(iw*H/W); ix=cx+cont_w-iw-10; iy=cy+cont_h+16
        raw=(np.nan_to_num(rec[i]).astype(np.uint8)*255)
        gi_img=Image.fromarray(raw).resize((iw,ih),Image.NEAREST); im.paste(gi_img,(ix,iy))
        dr.rectangle([ix-2,iy-2,ix+iw+1,iy+ih+1],outline=(90,90,90),width=2)
        dr.text((ix,iy+ih+4),"未填充原始重建（对照）",font=Fnt(22),fill=(150,150,150))
        panel(dr)
        rx=CW-660; y=250
        cov=1-np.isnan(rec[i]).mean()
        lines=[f"多数类基线（猜多数色）：{baseline*100:.1f}%",
               f"全片平衡准确率：{bal*100:.1f}%  （kappa {kappa:+.2f}）",
               f"Port 5 争用中位：{stats['sig_med']:.0f} 周期",
               f"无争用中位：{stats['idle_med']:.0f} 周期",
               f"本帧像素覆盖：{cov*100:.1f}%",
               f"帧 {gi} / {nf_total}"]
        if tr is not None:
            v=~np.isnan(rec[i])
            if v.any():
                acc=((rec[i][v]>=.5)==(tr[i][v]==1)).mean(); lines.insert(5,f"本帧像素准确率：{acc*100:.1f}%")
        for s in lines: dr.text((rx,y),s,font=f_s,fill=(200,200,200)); y+=42
        if hist is not None:
            hh=hist.resize((600,343)); im.paste(hh,(rx,y+12))
        im.save(f"{outdir}/f_{gi:05d}.png")
print("rendered", nf_total, "frames ->", outdir)
