import numpy as np, json
V=np.load('variants.npz')
def sec(P,z):
    d=P[:,:,2]-z; m=(d.max(1)>0)&(d.min(1)<0); out=[]
    for tri,dd in zip(P[m],d[m]):
        pts=[tri[i]+dd[i]/(dd[i]-dd[j])*(tri[j]-tri[i]) for i,j in ((0,1),(1,2),(2,0)) if dd[i]*dd[j]<0]
        if len(pts)==2: out.append([round(float(pts[0][0]),2),round(float(pts[0][1]),2),round(float(pts[1][0]),2),round(float(pts[1][1]),2)])
    return out
def dedup(S):
    s=set(); o=[]
    for a in S:
        k=tuple(round(x,1) for x in a)
        if k in s or (abs(a[0]-a[2])<0.03 and abs(a[1]-a[3])<0.03): continue
        s.add(k); o.append(a)
    return o
z=40.2
plan={'wall':dedup(sec(V['cw_opaque'],z)),'glass':dedup(sec(V['cw_glass'],z))}
dev=[]
for n in ['metal','wood']:
    A=V['sol_'+n]; B=V['cw_'+n]
    S=set(map(tuple,np.round(sec(B,z),1)))
    dev+= [s for s in sec(A,z) if tuple(np.round(s,1)) not in S]
plan['fins']=dedup(dev)
print({k:len(v) for k,v in plan.items()})
json.dump(plan,open('plan.json','w'),separators=(',',':'))
