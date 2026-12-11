import pandas as pd,numpy as np,json
from sklearn.linear_model import RidgeCV
from pyproj import Transformer
g=pd.read_csv('sensors_cv.csv')
F=['lst_1','lst_3','lst_11','lst_33','ndvi_1','ndvi_3','ndvi_11','ndvi_33','dwater','lst_sd11']
m=RidgeCV(alphas=np.logspace(-3,3,20)).fit(g[F].values,g.anom.values)
Z=np.load('seoul_feats.npz'); H,W=Z['lst_1'].shape
Xall=np.stack([Z[f].ravel() for f in F],1); Ta=m.predict(Xall).reshape(H,W)
LST=np.load('seoul_lstanom.npy'); Ta[np.isnan(LST)&np.load('seoul_water.npy')]=np.nan
np.save('air_anom_pred.npy',Ta.astype(np.float32))
json.dump(dict(coef=dict(zip(F,map(float,m.coef_))),intercept=float(m.intercept_),alpha=float(m.alpha_)),open('air_model_final.json','w'),indent=1)
# living pop
P=pd.read_csv('INPUT/Downloads/living_pop/livingpop_Aug2026_13-16h_03h.csv.gz')
P.columns=['d','h','dong','grid','tot','m65','m70','f65','f70','m0','f0']
P['a65']=P[['m65','m70','f65','f70']].sum(1,min_count=1)
P['night']=P.h==3
G=P.groupby(['grid','night']).agg(tot=('tot','mean'),a65=('a65','mean'),dong=('dong','first')).reset_index()
G=G.pivot(index='grid',columns='night',values=['tot','a65']); G.columns=['tot_day','tot_night','a65_day','a65_night']; G=G.reset_index()
L1='가나다라마바사아'
def xy(code):
    e=L1.index(code[0]); n=L1.index(code[1]); return 700000+e*100000+int(code[2:6])*10+125, 1300000+n*100000+int(code[6:10])*10+125
xyv=np.array([xy(c) for c in G.grid]); G['X']=xyv[:,0]; G['Y']=xyv[:,1]
lon,lat=Transformer.from_crs(5179,4326,always_xy=True).transform(G.X.values,G.Y.values); G['lon']=lon; G['lat']=lat
# mean air anomaly per 250m cell: sample 9 points in cell
tr=Transformer.from_crs(5179,4326,always_xy=True)
offs=[-83,0,83]; vals=[]
for dx in offs:
    for dy in offs:
        lo,la=tr.transform(G.X.values+dx,G.Y.values+dy)
        r=((37.72-la)/0.31*H).astype(int); c=((lo-126.76)/0.43*W).astype(int)
        ok=(r>=0)&(r<H)&(c>=0)&(c<W); v=np.full(len(G),np.nan); v[ok]=Ta[r[ok],c[ok]]; vals.append(v)
G['Ta']=np.nanmean(np.array(vals),0)
G.to_csv('grid_exposure.csv',index=False)
G=G.dropna(subset=['Ta','tot_day'])
print(len(G), G[['tot_day','a65_day','Ta']].describe().T[['mean','50%','max']])
