import json,numpy as np,sys
from pyproj import Transformer
from skimage.draw import polygon as dpoly
from numpy.fft import fft2,ifft2
tr=Transformer.from_crs(4326,5186,always_xy=True)
O=json.load(open('INPUT/Downloads/songpa_osm_buildings.json'))['b']
osm=[]
for b in O:
    g=np.array(b['g']); x,y=tr.transform(g[:,1],g[:,0]); osm.append(np.c_[x,y])
allp=np.vstack(osm); X0,Y0=allp.min(0); X1,Y1=allp.max(0)
R=4.0
W=int((X1-X0)/R)+1; H=int((Y1-Y0)/R)+1
def rast(polys,ox,oy,w,h):
    A=np.zeros((h,w),np.float32)
    for p in polys:
        if len(p)<3: continue
        c=(p[:,0]-ox)/R; r=(p[:,1]-oy)/R
        rr,cc=dpoly(r,c,(h,w)); A[rr,cc]=1
    return A
B=rast(osm,X0,Y0,W,H); np.save('osm_r.npy',B)
S=json.load(open('INPUT/site_hulls.json'))
res={}
for k,L in S.items():
    polys=[np.array(h) for h,z,t in L if len(h)>=3]
    # keep only building-ish (area < 40000 m2)
    def area(p): x,y=p[:,0],p[:,1]; return 0.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
    polys=[p for p in polys if 20<area(p)<30000 and np.abs(p).max()<1500]
    best=None
    for ang in np.arange(-6,6.01,0.5):
        t=np.radians(ang); Rm=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        P=[p@Rm.T for p in polys]
        a=np.vstack(P); mx,my=a.min(0); w=int((a.max(0)[0]-mx)/R)+1; h=int((a.max(0)[1]-my)/R)+1
        M=rast(P,mx,my,w,h)
        Mp=np.zeros_like(B); Mp[:h,:w]=M-M.mean()
        C=np.real(ifft2(fft2(B-B.mean())*np.conj(fft2(Mp))))
        i=np.unravel_index(C.argmax(),C.shape); sc=C[i]/ (np.sqrt((M**2).sum()))
        if best is None or sc>best[0]: best=(sc,ang,i,mx,my,C.max(),np.sort(C.ravel())[-50])
    sc,ang,(r,c),mx,my,cmax,c50=best
    # model point (0,0) after rotation -> TM
    ox=X0+c*R-mx; oy=Y0+r*R-my
    lon,lat=Transformer.from_crs(5186,4326,always_xy=True).transform(ox,oy)
    res[k]=dict(angle=float(ang),tm_origin=[ox,oy],lonlat_origin=[lon,lat],score=float(sc),n=len(polys))
    print(k,res[k])
json.dump(res,open('reg.json','w'),indent=1)
