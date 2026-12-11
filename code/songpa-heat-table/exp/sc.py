import numpy as np,json
from scipy.optimize import nnls
from shapely.geometry import Polygon
from shapely import contains_xy
AN=np.load('ts_anom.npy'); ND=np.load('ts_ndvi.npy'); R=json.load(open('ts_scenes.json'))
yrs=np.array([int(r['date'][:4]) for r in R]); Y=np.arange(yrs.min(),yrs.max()+1)
B=8; h,w=300//B,400//B
def blocks(a): return np.nanmean(a[:,:h*B,:w*B].reshape(-1,h,B,w,B),axis=(2,4)) if a.ndim==3 else None
import warnings; warnings.filterwarnings('ignore')
cnt=np.isfinite(AN)[:, :h*B,:w*B].reshape(-1,h,B,w,B).mean(axis=(2,4))
Ab=np.where(cnt>=0.5,blocks(AN),np.nan); Nb=np.where(cnt>=0.5,blocks(ND),np.nan)
# annual
Ya=np.full((len(Y),h,w),np.nan); Yn=np.full((len(Y),h,w),np.nan)
for i,y in enumerate(Y):
    s=yrs==y
    if s.sum(): Ya[i]=np.nanmean(Ab[s],0); Yn[i]=np.nanmean(Nb[s],0)
# geometry of blocks
x=np.load('../sat/px_x.npy')[:h*B,:w*B].reshape(h,B,w,B).mean(axis=(1,3)); yy=np.load('../sat/px_y.npy')[:h*B,:w*B].reshape(h,B,w,B).mean(axis=(1,3))
Z=json.load(open('../sat/zones_tm.json'))
np.savez('ts_blocks.npz',Ya=Ya,Yn=Yn,Y=Y,x=x,y=yy)
print('years',Y[0],Y[-1],'scenes/yr',[int((yrs==y).sum()) for y in Y])
