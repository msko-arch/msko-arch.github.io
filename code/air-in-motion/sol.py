import numpy as np
D='DATA/'
h=0.4; gx=np.arange(0,42.6+1e-6,h); gz=np.arange(10.2,114.2+1e-6,h); nx,nz=len(gx)-1,len(gz)-1
res={}
import sys
for c in sys.argv[1:]:
    d=np.load(D+'sol_'+c+'.npz'); U=d['U'].astype(np.float32); T=d['T'].astype(np.float32); t=d['t']
    g=np.load(D+('sol_A_cc.npz' if c=='A_current' else 'sol_B_proposed.npz' if c=='B_proposed' else f'sol_{c}_cc.npz')); X,Z=g['X'],g['Z']
    assert len(X)==U.shape[1],(c,len(X),U.shape)
    from scipy.spatial import cKDTree
    xc=(gx[:-1]+gx[1:])/2; zc=(gz[:-1]+gz[1:])/2; XX,ZZ=np.meshgrid(xc,zc); P=np.c_[XX.ravel(),ZZ.ravel()]
    dist,nn=cKDTree(np.c_[X,Z]).query(P,k=4); thr=np.where(P[:,1]>82,1.5,0.17)
    xf=np.arange(gx[0]+0.1,gx[-1],0.2); zf=np.arange(gz[0]+0.1,gz[-1],0.2); XF,ZF=np.meshgrid(xf,zf); PF=np.c_[XF.ravel(),ZF.ravel()]
    df,_=cKDTree(np.c_[X,Z]).query(PF); sf=(df>np.where(PF[:,1]>82,1.5,0.2)).reshape(len(zf),len(xf))
    sf=sf[:2*nz,:2*nx].reshape(nz,2,nx,2).any(axis=(1,3))
    mask=sf.ravel()|(dist[:,0]>thr); wgt=1/np.maximum(dist,1e-3); wgt/=wgt.sum(1,keepdims=True)
    step=120 if t[-1]<=2500 else 240
    fr=[k for k in range(len(t)) if t[k]>0 and abs(t[k]/step-round(t[k]/step))<1e-6]
    UU=[];WW=[];TT=[]
    for k in fr:
        f=lambda v:(v[nn]*wgt).sum(1).reshape(nz,nx)
        UU.append(f(U[k][:,0])); WW.append(f(U[k][:,1])); TT.append(f(T[k]))
    res[c]=dict(u=np.array(UU),w=np.array(WW),T=np.array(TT),mask=mask.reshape(nz,nx),t=t[fr])
    print(c,len(fr),'speed p99',np.percentile(np.hypot(res[c]['u'][-1],res[c]['w'][-1]),99).round(2),'T',res[c]['T'][-1][~res[c]['mask']].min().round(1),res[c]['T'][-1][~res[c]['mask']].max().round(1))
for c in res: np.save(f'sol_{c}.npy',dict(r=res[c],gx=gx,gz=gz,h=h),allow_pickle=True)
