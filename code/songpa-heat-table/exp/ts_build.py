import numpy as np,glob,os,json,re
D='INPUT/Downloads/songpa_landsat_npy/ts/'
S=json.load(open('INPUT/Downloads/songpa_landsat_npy/stac_summer_1999_2025.json'))
H,W=300,400
Z=np.load('INPUT/Downloads/songpa_landsat_npy/ts_all.npz')
def load(k): return Z[k]
rows=[]; AN=[]; ND=[]
for sid,dt,cc,plat,assets in S:
    if sid+'_stqa' not in Z.files: continue
    a=load(sid+'_stqa'); r=load(sid+'_rednir').astype(float)
    st,qa,m=a[0].astype(float),a[1],a[2]
    bad=((qa&30)>0)|(st==0)|(m==0)|((qa&1)>0); wat=((qa&128)>0)
    if plat in ('landsat-7',): pass
    T=np.where(bad|wat,np.nan,st*0.00341802+149-273.15)
    valid=np.isfinite(T).mean()
    if valid<0.5: continue
    sc=2.75e-5; off=-0.2
    red=r[0]*sc+off; nir=r[1]*sc+off; nd=np.where(bad|wat,np.nan,(nir-red)/(nir+red+1e-9))
    med=np.nanmedian(T)
    AN.append((T-med).astype(np.float32)); ND.append(nd.astype(np.float32)); rows.append(dict(id=sid,date=dt[:10],plat=plat,valid=float(valid),median=float(med)))
np.save('ts_anom.npy',np.array(AN)); np.save('ts_ndvi.npy',np.array(ND)); json.dump(rows,open('ts_scenes.json','w'),indent=0)
import collections; print(len(rows), collections.Counter(r['date'][:4] for r in rows))
