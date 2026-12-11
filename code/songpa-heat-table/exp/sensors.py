import pandas as pd,numpy as np
from scipy import ndimage as nd
A=pd.read_csv('INPUT/Downloads/sdot/sdot_afternoon_JulAug2026.csv.gz')
A=A[(A['T']>15)&(A['T']<48)]
A['anom']=A['T']-A.groupby(['d','h'])['T'].transform('median')
A['tg_anom']=A['Tg']-A.groupby(['d','h'])['Tg'].transform('median')
g=A.groupby('serial').agg(anom=('anom','mean'),sd=('anom','std'),n=('anom','size'),tg=('tg_anom','mean'),landuse=('landuse','first'),Tmean=('T','mean')).reset_index()
L=pd.read_excel('INPUT/Downloads/sdot/sdot_locations.xlsx'); L=L.rename(columns={'모델 시리얼(*)':'serial','위도':'lat','경도':'lon','주소':'addr'})
g=g.merge(L[['serial','lat','lon','addr']],on='serial')
# QC: enough obs, robust outlier removal
g=g[g.n>=150]
med=g.anom.median(); mad=(g.anom-med).abs().median()
g['outlier']=(g.anom-med).abs()>5*1.4826*mad
print(len(g), g.outlier.sum(), g.anom.describe())
# raster features
LST=np.load('seoul_lstanom.npy'); NDV=np.load('seoul_ndvi.npy'); WAT=np.load('seoul_water.npy')
H,W=LST.shape; lon0,lon1,lat0,lat1=126.76,127.19,37.41,37.72
def fill(a): 
    m=np.isnan(a); idx=nd.distance_transform_edt(m,return_distances=False,return_indices=True); return a[tuple(idx)]
LSTf=fill(LST); NDVf=fill(NDV)
px=0.43/W*88200; py=0.31/H*111000
feats={}
for k,(arr) in {'lst':LSTf,'ndvi':NDVf}.items():
    for s in [1,3,11,33]:
        feats['%s_%d'%(k,s)]=nd.uniform_filter(arr,s) if s>1 else arr
feats['dwater']=nd.distance_transform_edt(~WAT)*(px+py)/2
feats['lst_sd11']=np.sqrt(np.maximum(nd.uniform_filter(LSTf**2,11)-nd.uniform_filter(LSTf,11)**2,0))
np.savez_compressed('seoul_feats.npz',**{k:v.astype(np.float32) for k,v in feats.items()})
r=((lat1-g.lat)/(lat1-lat0)*H).astype(int).clip(0,H-1); c=((g.lon-lon0)/(lon1-lon0)*W).astype(int).clip(0,W-1)
g=g[(g.lat>lat0)&(g.lat<lat1)&(g.lon>lon0)&(g.lon<lon1)].copy()
r=((lat1-g.lat)/(lat1-lat0)*H).astype(int); c=((g.lon-lon0)/(lon1-lon0)*W).astype(int)
for k,v in feats.items(): g[k]=v[r,c]
g['row']=r; g['col']=c
g.to_csv('sensors_feat.csv',index=False); print(g[['anom','lst_1','lst_11','ndvi_11','dwater']].corr()['anom'])
