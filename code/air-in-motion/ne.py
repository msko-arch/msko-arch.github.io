import numpy as np, json
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
D='DATA/'
O=np.array([-7.0,30.5]); ang=np.arctan2(99,70); es=np.array([np.cos(ang),np.sin(ang)]); en=np.array([-np.sin(ang),np.cos(ang)])
def loc(xy): q=xy-O; return np.c_[q@es,q@en]
def slice_walls(wp,wc,sel,plane):
    # plane: function returning signed distance for points; returns 2D segments in local coords
    st=np.concatenate([[0],np.cumsum(wc)[:-1]]); segs=[]
    for k in sel:
        P=wp[st[k]:st[k]+wc[k]].astype(float); dd=plane(P)
        if dd.min()>0 or dd.max()<0: continue
        pts=[]
        for i in range(len(P)):
            j=(i+1)%len(P)
            if dd[i]*dd[j]<0: pts.append(P[i]+dd[i]/(dd[i]-dd[j])*(P[j]-P[i]))
        if len(pts)>=2: segs.append(pts[:2])
    return np.array(segs)
out={}
import sys
for c in sys.argv[1:]:
    d=np.load(D+c+'.npz'); cc=d['cc'].astype(float); u=d['u'].astype(float); wp=d['wp']; wc=d['wc']; wn=d['wn']
    L=loc(cc[:,:2]); us=u[:,:2]@es; un=u[:,:2]@en
    # plan at 1.1 m
    m=(np.abs(cc[:,2]-1.1)<0.4)&(np.abs(L[:,0])<85)&(np.abs(L[:,1])<55)
    gs=np.arange(-80,80.01,0.5); gn=np.arange(-50,50.01,0.5); S,N=np.meshgrid(gs,gn)
    pts=np.c_[S.ravel(),N.ravel()]
    tri=LinearNDInterpolator(L[m],np.c_[us[m],un[m]])
    V=tri(pts); dist,_=cKDTree(L[m]).query(pts); inb=(np.abs(pts[:,0])<61)&(np.abs(pts[:,1])<30.5); solid=np.where(inb,dist>0.9,dist>3.5)|np.isnan(V[:,0])
    V[solid]=0
    sel=np.where(np.isin(wn,['factory','neighbors','context']))[0]
    segP=slice_walls(wp,wc,sel,lambda P:P[:,2]-1.1)
    segP=np.c_[loc(segP[:,0,:2]),loc(segP[:,1,:2])] if len(segP) else np.zeros((0,4))
    # long section n=0
    m2=(np.abs(L[:,1])<0.6)&(np.abs(L[:,0])<85)&(cc[:,2]<26)
    zs=np.arange(0,26.01,0.25); ss=np.arange(-80,80.01,0.25); S2,Z2=np.meshgrid(ss,zs); p2=np.c_[S2.ravel(),Z2.ravel()]
    q=np.c_[L[m2,0],cc[m2,2]]; tri2=LinearNDInterpolator(q,np.c_[us[m2],u[m2,2]]); V2=tri2(p2); d2,_=cKDTree(q).query(p2); inb2=(np.abs(p2[:,0])<61)&(p2[:,1]<12.5); sol2=np.where(inb2,d2>0.6,d2>3.0)|np.isnan(V2[:,0]); V2[sol2]=0
    def nplane(P): return (P[:,:2]-O)@en
    sel2=np.where(np.isin(wn,['factory','ground']))[0] if 'ground' in wn else np.where(wn=='factory')[0]
    segS=slice_walls(wp,wc,np.where(wn=='factory')[0],nplane)
    segS=np.c_[(segS[:,0,:2]-O)@es,segS[:,0,2],(segS[:,1,:2]-O)@es,segS[:,1,2]] if len(segS) else np.zeros((0,4))
    # cross section s=0
    m3=(np.abs(L[:,0])<0.6)&(np.abs(L[:,1])<48)&(cc[:,2]<26)
    xn=np.arange(-45,45.01,0.25); X3,Z3=np.meshgrid(xn,zs); p3=np.c_[X3.ravel(),Z3.ravel()]
    q3=np.c_[L[m3,1],cc[m3,2]]; V3=LinearNDInterpolator(q3,np.c_[un[m3],u[m3,2]])(p3); d3,_=cKDTree(q3).query(p3)
    inb3=(np.abs(p3[:,0])<30.5)&(p3[:,1]<12.5); sol3=np.where(inb3,d3>0.6,d3>3.0)|np.isnan(V3[:,0]); V3[sol3]=0
    segX=slice_walls(wp,wc,np.where(np.isin(wn,['factory','neighbors']))[0],lambda P:(P[:,:2]-O)@es)
    segX=np.c_[(segX[:,0,:2]-O)@en,segX[:,0,2],(segX[:,1,:2]-O)@en,segX[:,1,2]] if len(segX) else np.zeros((0,4))
    # inside stats at 1.1 m
    inside=(np.abs(pts[:,0])<60)&(np.abs(pts[:,1])<29)&~solid
    sp=np.hypot(V[:,0],V[:,1])
    out[c]=dict(plan=V.reshape(len(gn),len(gs),2),pmask=solid.reshape(len(gn),len(gs)),sec=V2.reshape(len(zs),len(ss),2),smask=sol2.reshape(len(zs),len(ss)),segP=segP,segS=segS,xs=V3.reshape(len(zs),len(xn),2),xmask=sol3.reshape(len(zs),len(xn)),segX=segX,
                mean=float(sp[inside].mean()),stag=float((sp[inside]<0.2).mean()*100))
    print(c,'mean',round(out[c]['mean'],3),'stag%',round(out[c]['stag'],1),'segs',len(segP),len(segS))
for c in out: np.save(f'ne_{c}.npy',out[c],allow_pickle=True)
