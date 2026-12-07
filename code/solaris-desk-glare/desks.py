import numpy as np, json
R=np.load('rects_px.npy').astype(float); D=np.load('dots_px.npy')
def X(px): return -8.6+(px-14)/(758-14)*(42.6+8.6)
def Y(py): return 50.9-(py-9)/(752-9)*50.9
desks=[]
for x0,y0,x1,y1 in R:
    cx,cy=(x0+x1)/2,(y0+y1)/2
    d=np.hypot(D[:,1]-cx,D[:,0]-cy); k=d.argmin()
    desks.append(dict(rect=[X(x0),Y(y1),X(x1),Y(y0)],eye=[X(D[k,1]),Y(D[k,0])],dpx=float(d[k])))
print(len(desks), max(d['dpx'] for d in desks))
G=np.load('glass_sec.npy')[:,:,:2]
c=G.mean(1); G=G[~((c[:,0]>16.5)&(c[:,0]<26)&(c[:,1]>4.6)&(c[:,1]<46))]
def nearest(p):
    a=G[:,0];b=G[:,1];ab=b-a;t=np.clip(((p-a)*ab).sum(1)/((ab*ab).sum(1)+1e-12),0,1);q=a+ab*t[:,None];dd=np.linalg.norm(q-p,axis=1);i=dd.argmin();return q[i],dd[i]
for d in desks:
    p=np.array(d['eye']);q,dist=nearest(p);v=(q-p)/max(dist,1e-6)
    d['dist']=float(dist);d['dir']=v.tolist()
    ang=np.degrees(np.arctan2(v[0],v[1]))%360
    d['fac']='NESW'[int(((ang+45)%360)//90)]
from collections import Counter
print(Counter(d['fac'] for d in desks), Counter(d['fac'] for d in desks if d['dist']<=6))
print(np.percentile([d['dist'] for d in desks],[0,25,50,75,100]).round(2))
json.dump(desks,open('desks.json','w'))
