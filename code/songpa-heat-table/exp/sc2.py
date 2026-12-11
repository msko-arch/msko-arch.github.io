import numpy as np,json
from scipy.optimize import minimize
from shapely.geometry import Polygon
from shapely import contains_xy
D=np.load('ts_blocks.npz'); Ya,Yn,Y,x,y=D['Ya'],D['Yn'],D['Y'],D['x'],D['y']
Z={k:Polygon(c) for k,c in json.load(open('../sat/zones_tm.json')).items()}
T,h,w=Ya.shape; Ya2=Ya.reshape(T,-1); Yn2=Yn.reshape(T,-1); X=x.ravel(); YY=y.ravel()
ok=np.isfinite(Ya2).sum(0)>=T-2
# construction signature from NDVI: drop > 0.12 below unit's own median for >=2 consecutive years
med=np.nanmedian(Yn2,0); drop=(Yn2<med-0.12)
run2=(drop[1:]&drop[:-1]).any(0)
near=np.zeros(X.size,bool)
for P in Z.values(): near|=contains_xy(P.buffer(600),X,YY)
donor=ok&~run2&~near
print('donors',donor.sum(),'of',ok.sum())
def fill(v):
    v=v.copy(); idx=np.arange(len(v)); m=np.isfinite(v); v[~m]=np.interp(idx[~m],idx[m],v[m]); return v
D2=np.array([fill(Ya2[:,j]) for j in np.where(donor)[0]]).T
from scipy.optimize import nnls
def sc_w(A,b,K=60):
    d=np.sqrt(((A-b[:,None])**2).mean(0)); sel=np.argsort(d)[:K]
    M=np.vstack([A[:,sel],100*np.ones((1,len(sel)))]); v=np.r_[b,100]
    wsel,_=nnls(M,v); wv=np.zeros(A.shape[1]); wv[sel]=wsel; return wv
def sc(target,pre): return sc_w(D2[pre],target[pre])
out={}
setup={'helio':dict(pre=(1999,2014),post=(2019,2025),build=(2015,2018)),'parkrio':dict(pre=(1999,2003),post=(2009,2025),build=(2004,2008))}
for k,s in setup.items():
    m=contains_xy(Z[k].buffer(-60),X,YY)&ok
    tgt=fill(np.nanmean(Ya2[:,m],1))
    pre=(Y>=s['pre'][0])&(Y<=s['pre'][1]); post=(Y>=s['post'][0])&(Y<=s['post'][1])
    wv=sc(tgt,pre); synth=D2@wv
    gap=tgt-synth
    att=gap[post].mean(); rm_pre=np.sqrt(np.mean(gap[pre]**2)); rm_post=np.sqrt(np.mean(gap[post]**2))
    # simple DiD vs donor mean
    dm=D2.mean(1); did=(tgt[post].mean()-tgt[pre].mean())-(dm[post].mean()-dm[pre].mean())
    # placebo: each donor as treated using remaining donors (subsample 150 for speed)
    rng=np.random.default_rng(0); idx=rng.choice(D2.shape[1],min(600,D2.shape[1]),replace=False)
    ratios=[];atts=[]
    for j in idx:
        keep=np.ones(D2.shape[1],bool); keep[j]=False
        A=D2[:,keep]; b=D2[:,j]
        wq=sc_w(A[pre],b[pre]); g=b-A@wq; rp=np.sqrt(np.mean(g[pre]**2)); rq=np.sqrt(np.mean(g[post]**2))
        ratios.append(rq/max(rp,1e-6)); atts.append(g[post].mean())
    ratio=rm_post/rm_pre
    p=(1+np.sum(np.array(ratios)>=ratio))/(1+len(ratios))
    p_att=(1+np.sum(np.abs(atts)>=abs(att)))/(1+len(atts))
    top=np.argsort(wv)[::-1][:5]
    out[k]=dict(units=int(m.sum()),att=float(att),did_vs_donor_mean=float(did),pre_rmspe=float(rm_pre),post_rmspe=float(rm_post),ratio=float(ratio),p_ratio=float(p),p_att=float(p_att),
        pre_mean=float(tgt[pre].mean()),post_mean=float(tgt[post].mean()),ndvi_pre=float(np.nanmean(np.nanmean(Yn2[:,m],1)[pre])),ndvi_post=float(np.nanmean(np.nanmean(Yn2[:,m],1)[post])),
        series=dict(years=Y.tolist(),treated=tgt.tolist(),synthetic=synth.tolist()),n_donors=int(D2.shape[1]),top_weights=[float(wv[t]) for t in top],
        placebo_att_sd=float(np.std(atts)))
    print(k,{a:(round(v,3) if isinstance(v,float) else v) for a,v in out[k].items() if a not in('series',)})
json.dump(out,open('sc_results.json','w'),indent=1)
