# hist.py — delay histograms: signal (port-5 contention) vs idle, on real sibling-slot cal data.
import numpy as np, sys, json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['PingFang SC','Arial Unicode MS','Heiti SC']; plt.rcParams['axes.unicode_minus']=False
cal=sys.argv[1]; truthp=sys.argv[2]; out=sys.argv[3]
sys.path.insert(0,os.path.dirname(__file__)); import chan
mean,probe,ref,sib=chan.load(cal); N=len(mean)
t=(np.unpackbits(np.fromfile(truthp,np.uint8),bitorder='little')[:N] if truthp.endswith('.bin') else np.load(truthp).reshape(-1)[:N]); sib=sib&np.isfinite(mean)
a=mean[sib&(t==1)]; b=mean[sib&(t==0)]
d=(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)   # 未截尾全量值，含长尾离群点，故偏小
ma,mb=float(np.median(a)),float(np.median(b))
thr=(ma+mb)/2; hi_is_sig=ma>mb
pred=(mean[sib]>thr) if hi_is_sig else (mean[sib]<thr)
slot_acc=float((pred==(t[sib]==1)).mean())
lo,hi=np.percentile(np.concatenate([a,b]),[0.5,99.5]); bins=np.linspace(lo,hi,80)
fig,ax=plt.subplots(figsize=(7,4),dpi=140)
ax.hist(b,bins,alpha=.6,label=f'无争用（发送端占用 Port 1）n={len(b)}',color='#4C78A8')
ax.hist(a,bins,alpha=.6,label=f'端口5 争用（发送端占用 Port 5）n={len(a)}',color='#E45756')
ax.axvline(mb,color='#4C78A8',ls='--',lw=1); ax.axvline(ma,color='#E45756',ls='--',lw=1)
ax.set_xlabel('端口 5 探针时延（TSC 周期）'); ax.set_ylabel('同核兄弟线程槽计数')
ax.set_title(f'执行端口争用时序分布（真实采集，仅同核槽）\n'
             f'中位数 {mb:.1f} vs {ma:.1f} cyc，逐槽准确率 {slot_acc*100:.1f}%'
             f'（Cohen d={d:.2f}，未截尾含长尾离群）')
ax.legend(fontsize=8,loc='upper right')
plt.tight_layout(); plt.savefig(out)
json.dump(dict(d=float(d),sig_med=ma,idle_med=mb,slot_acc=slot_acc,
    n_sig=int(len(a)),n_idle=int(len(b)),sib_frac=float(sib.mean())),open(out+'.json','w'))
print('sig_med=%.1f idle_med=%.1f slot_acc=%.3f d=%.2f(untrunc) sib=%.3f'%(ma,mb,slot_acc,d,sib.mean()))
