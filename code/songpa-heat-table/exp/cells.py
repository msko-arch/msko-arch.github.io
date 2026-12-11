import numpy as np,pandas as pd,glob,os
from pyproj import Transformer
from scipy import ndimage as nd
H,W=1147,1264
D='INPUT/Downloads/seoul_landsat/'
def load(p,k=3):
    b=open(p,'rb').read(); hl=int.from_bytes(b[8:10],'little'); return np.frombuffer(b[10+hl:],dtype='<u2').reshape(k,H,W)
ids=[os.path.basename(f).replace('_bgs.npy','') for f in glob.glob(D+'*_bgs.npy')]
ALB=[];NDB=[]
for i in ids:
    a=load(D+i+'_stqa.npy'); r=load(D+i+'_rednir.npy').astype(float); g=load(D+i+'_bgs.npy',4).astype(float)
    qa=a[1]; bad=((qa&30)>0)|(a[0]==0)|(a[2]==0)
    sc=lambda v: v*2.75e-5-0.2
    blue,green,swir=sc(g[0]),sc(g[1]),sc(g[2]); red,nir=sc(r[0]),sc(r[1])
    alb=0.356*blue+0.130*red+0.373*nir+0.085*swir+0.072*swir-0.0018
    ndbi=(swir-nir)/(swir+nir+1e-9)
    ALB.append(np.where(bad,np.nan,alb)); NDB.append(np.where(bad,np.nan,ndbi))
ALB=np.nanmean(ALB,0); NDB=np.nanmean(NDB,0)
LST=np.load('seoul_lstanom.npy'); NDV=np.load('seoul_ndvi.npy'); Fz=np.load('seoul_feats.npz'); WAT=np.load('seoul_water.npy')
lon=126.76+(np.arange(W)+.5)*0.43/W; lat=37.72-(np.arange(H)+.5)*0.31/H
LO,LA=np.meshgrid(lon,lat); X,Y=Transformer.from_crs(4326,5179,always_xy=True).transform(LO,LA)
cx=((X-700000)//250).astype(int); cy=((Y-1300000)//250).astype(int)
df=pd.DataFrame({'cx':cx.ravel(),'cy':cy.ravel(),'lst':LST.ravel(),'ndvi':NDV.ravel(),'alb':ALB.ravel(),'ndbi':NDB.ravel(),'dwater':Fz['dwater'].ravel(),'water':WAT.ravel().astype(float)})
C=df.groupby(['cx','cy']).agg(lst=('lst','mean'),ndvi=('ndvi','mean'),ndvi_sd=('ndvi','std'),alb=('alb','mean'),ndbi=('ndbi','mean'),dwater=('dwater','mean'),water=('water','mean'),npx=('lst','size')).reset_index()
G=pd.read_csv('grid_exposure.csv')
G['cx']=((G.X-700000)//250).astype(int); G['cy']=((G.Y-1300000)//250).astype(int)
M=G.merge(C,on=['cx','cy'])
M['dens_night']=np.log1p(M.tot_night/0.0625); M['daynight']=M.tot_day/M.tot_night; M['share65']=M.a65_night/M.tot_night
M=M[(M.npx>=40)&(M.water<0.3)&M.lst.notna()&(M.tot_night>20)]
M.to_csv('cells_seoul.csv',index=False); print(len(M)); print(M[['lst','ndvi','alb','ndbi','dens_night','daynight','share65']].describe().T[['mean','std']])
