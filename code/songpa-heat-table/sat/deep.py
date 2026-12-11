import numpy as np,json,glob,os
from shapely import contains_xy
from shapely.geometry import Polygon
from scipy import ndimage as nd
D='INPUT/Downloads/songpa_landsat_npy/'
ids=sorted(set(os.path.basename(f).replace('_stqa.npy','') for f in glob.glob(D+'*_stqa.npy')))
x=np.load('px_x.npy'); y=np.load('px_y.npy')
Z={k:Polygon(c) for k,c in json.load(open('zones_tm.json')).items()}
Zi={k:P.buffer(-30) for k,P in Z.items()}
M={k:contains_xy(P,x,y) for k,P in Z.items()}; Mi={k:contains_xy(P,x,y) for k,P in Zi.items()}
LST=[];NDVI=[];VAL=[];WAT=[]
for i in ids:
    a=np.load(D+i+'_stqa.npy'); r=np.load(D+i+'_rednir.npy').astype(float)
    st,qa=a[0].astype(float),a[1]; mask=a[2]
    bad=((qa&30)>0)|(st==0)|(mask==0)
    wat=(qa&128)>0
    T=st*0.00341802+149-273.15
    red=r[0]*0.0000275-0.2; nir=r[1]*0.0000275-0.2
    nd_=(nir-red)/(nir+red+1e-9)
    LST.append(np.where(bad|wat,np.nan,T)); NDVI.append(np.where(bad,np.nan,nd_)); WAT.append(wat&~bad)
LST=np.array(LST); NDVI=np.array(NDVI)
anom=LST-np.nanmedian(LST,axis=(1,2))[:,None,None]
water=(np.array(WAT).sum(0)>=3)
res={'scenes':ids}
# A per-scene
ps={}
for k in Z:
    ps[k]=[float(np.nanmean(anom[s][M[k]])) for s in range(len(ids))]
res['per_scene_anomaly']=ps
order=[sorted(Z,key=lambda k:-ps[k][s]) for s in range(len(ids))]
res['bangi_hottest_in']=sum(o[0]=='bangi' for o in order)
res['spread_bangi_minus_parkrio']=[ps['bangi'][s]-ps['parkrio'][s] for s in range(len(ids))]
# composites
A=np.nanmean(anom,0); V=np.nanmean(NDVI,0); n=np.sum(~np.isnan(anom),0)
ok=(n>=3)&~water
dist=nd.distance_transform_edt(~water)*np.array([0.07/300*111000,0.12/400*111000*np.cos(np.radians(37.5))]).mean()
res['site']={}
for k in Z:
    m=M[k]&ok; mi=Mi[k]&ok
    res['site'][k]=dict(anom=float(A[m].mean()),anom_interior=float(A[mi].mean()),ndvi=float(V[m].mean()),
        dist_water_m=float(np.median(dist[m])),n=int(m.sum()),n_interior=int(mi.sum()),
        anom_sd_across_scenes=float(np.std([ps[k][s] for s in range(len(ids))])))
# B regression LST anomaly ~ NDVI + log distance to water over all land pixels
X=np.c_[np.ones(ok.sum()),V[ok],np.log1p(dist[ok])]; yv=A[ok]
beta,*_=np.linalg.lstsq(X,yv,rcond=None); pred=X@beta; r2=1-((yv-pred)**2).sum()/((yv-yv.mean())**2).sum()
res['regression']=dict(beta=list(map(float,beta)),r2=float(r2),n=int(ok.sum()),terms=['const','NDVI','log1p(dist_water_m)'])
Rfull=np.full(A.shape,np.nan); Rfull[ok]=yv-pred
for k in Z: res['site'][k]['residual']=float(np.nanmean(Rfull[M[k]&ok]))
# C: rank of bangi among all land pixels of similar NDVI
for k in Z:
    v0=res['site'][k]['ndvi']; band=ok&(np.abs(V-v0)<0.03)
    res['site'][k]['pct_rank_among_same_ndvi']=float((A[band]<res['site'][k]['anom']).mean())
np.save('A6.npy',A); np.save('V6.npy',V); np.save('water6.npy',water); np.save('resid.npy',Rfull)
json.dump(res,open('deep.json','w'),indent=1)
print(json.dumps(res,indent=1))
