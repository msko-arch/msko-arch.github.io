import json,numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon,MultiPolygon,Point
from shapely.ops import unary_union
from shapely import vectorized
S=json.load(open('INPUT/site_hulls.json')); G=json.load(open('reg.json'))
def place(k,p):
    ox,oy=G[k]['tm_origin']; t=np.radians(G[k]['angle']); Rm=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return np.array(p)@Rm.T+[ox,oy]
Z={}
for k in ['parkrio','helio']:
    best=None
    for h,z,t in S[k]:
        if len(h)<3: continue
        P=Polygon(place(k,h))
        if 1.5e5<P.area<8e5 and P.distance(Point(*G[k]['tm_origin']))<400:
            if best is None or P.area>best.area: best=P
    Z[k]=best; print(k,best.area if best else None)
blds=[Polygon(place('bangi',h)) for h,z,t in S['bangi'] if len(h)>=3 and z<30]
U=unary_union([b.buffer(12) for b in blds])
big=max(U.geoms,key=lambda g:g.area) if isinstance(U,MultiPolygon) else U
bb=big.buffer(-12); Z['bangi']=max(bb.geoms,key=lambda g:g.area) if bb.geom_type=='MultiPolygon' else bb; print('bangi',Z['bangi'].area, len(blds))
json.dump({k:list(map(list,v.exterior.coords)) if v.geom_type=='Polygon' else None for k,v in Z.items()},open('zones_tm.json','w'))
# LST pixels
A=np.load('A.npy'); T=np.load('T.npy')
lon=127.05+(np.arange(400)+.5)*0.12/400; lat=37.54-(np.arange(300)+.5)*0.07/300
LO,LA=np.meshgrid(lon,lat); x,y=Transformer.from_crs(4326,5186,always_xy=True).transform(LO,LA)
np.save('px_x.npy',x);np.save('px_y.npy',y)
v=(A>0)&(A<251); a=(A.astype(float)-1)/8-15; tt=(T.astype(float)-1)/4+10
for k,P in Z.items():
    m=vectorized.contains(P,x,y)&v
    print(k,'px',m.sum(),'anom mean %.2f median %.2f p90 %.2f'%(a[m].mean(),np.median(a[m]),np.percentile(a[m],90)),'T mean %.2f'%tt[m].mean())
print('whole',np.mean(a[v]))
