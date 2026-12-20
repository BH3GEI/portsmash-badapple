# render.py — reconstructed frames -> 4K video frames with Chinese explanatory HUD.
# Content (silhouette) centered 4:3; left panel = method, right panel = legend + live stats.
# All wording: neutral engineering terms only.
import numpy as np, sys, json, os
from PIL import Image, ImageDraw, ImageFont
rec=np.load(sys.argv[1]); meta=json.load(open(sys.argv[2])); stats=json.load(open(sys.argv[3])); outdir=sys.argv[4]
truth=np.load(sys.argv[5]) if len(sys.argv)>5 else None
os.makedirs(outdir,exist_ok=True)
W,H,R=meta['W'],meta['H'],meta['R']; nf=rec.shape[0]
FONT="/System/Library/Fonts/Hiragino Sans GB.ttc"
def F(s): return ImageFont.truetype(FONT,s)
CW,CH=3840,2160; cont_w=1600; cont_h=int(cont_w*H/W); cx=(CW-cont_w)//2; cy=(CH-cont_h)//2
f_t=F(46); f_h=F(34); f_b=F(28); f_s=F(26)
hist=Image.open(os.path.join(os.path.dirname(sys.argv[3]),'hist_cal.png')).convert('RGB') if os.path.exists(os.path.join(os.path.dirname(sys.argv[3]),'hist_cal.png')) else None
def panel(dr):
    dr.text((60,70),"SMT 执行端口争用时序侧信道",font=f_t,fill=(235,235,235))
    L=["发送与接收为同一物理核的两个逻辑线程（SMT）","二者为独立进程，无共享可写内存，仅共享时间基准",
       "发送端占用 Port 5（VPERMD）时，像素显示为白","发送端占用 Port 1（IMUL）时，像素显示为黑",
       "接收端测量自身 VPERMD 序列时延（RDTSC）","时延升高＝端口被争用＝判定为前景",
       f"下采样 {W}×{H}，每像素重复 {R} 个时隙，时隙 ≈1.04 微秒","仅解码经 CPUID 确认同核的时隙，多数表决重建"]
    y=150
    for i,s in enumerate(L): dr.text((60,y),("· " if i else "")+s,font=f_b,fill=(205,205,205)); y+=52
    # right panel
    rx=CW-620
    dr.text((rx,70),"图例与实时统计",font=f_h,fill=(235,235,235))
    dr.rectangle([rx,135,rx+40,175],fill=(255,255,255)); dr.text((rx+54,138),"白：Port 5 被占用（时延高）",font=f_s,fill=(205,205,205))
    dr.rectangle([rx,185,rx+40,225],fill=(20,20,20),outline=(120,120,120)); dr.text((rx+54,188),"黑：Port 1 被占用（时延低）",font=f_s,fill=(205,205,205))
for i in range(nf):
    im=Image.new("RGB",(CW,CH),(8,8,8)); dr=ImageDraw.Draw(im)
    fr=np.nan_to_num(rec[i]).astype(np.uint8)*255
    g=Image.fromarray(fr).resize((cont_w,cont_h),Image.NEAREST)
    im.paste(g,(cx,cy))
    dr.rectangle([cx-3,cy-3,cx+cont_w+2,cy+cont_h+2],outline=(70,70,70),width=3)
    panel(dr)
    rx=CW-620; y=250
    cov=1-np.isnan(rec[i]).mean()
    lines=[f"同核时隙占比：{stats['sib_frac']*100:.1f}%",f"端口5争用中位时延：{stats['sig_med']:.0f} 周期",
           f"无争用中位时延：{stats['idle_med']:.0f} 周期",f"效应量 Cohen d：{stats['d']:.2f}",f"本帧像素覆盖：{cov*100:.1f}%",f"帧 {meta['f0']+i}"]
    if truth is not None:
        v=~np.isnan(rec[i]); acc=((rec[i][v]>=.5)==(truth[i][v]==1)).mean(); lines.insert(4,f"本帧像素准确率：{acc*100:.1f}%")
    for s in lines: dr.text((rx,y),s,font=f_s,fill=(200,200,200)); y+=44
    if hist is not None:
        hh=hist.resize((560,320)); im.paste(hh,(rx,y+10))
    im.save(f"{outdir}/f_{i:05d}.png")
print("rendered",nf,"frames ->",outdir)
