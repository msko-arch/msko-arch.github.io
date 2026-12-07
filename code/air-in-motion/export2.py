import numpy as np, json, os
from scipy import ndimage as nd
from scipy.spatial import cKDTree
OUT='SITE/air-in-motion/'; os.makedirs(OUT+'d',exist_ok=True)
D='DATA/'
def runs(mask,x0,z0,h):
    R=[]
    for j in range(mask.shape[0]):
        row=mask[j]; i=0
        while i<len(row):
            if row[i]:
                k=i
                while k+1<len(row) and row[k+1]: k+=1
                R.append([round(x0+i*h,2),round(z0+j*h,2),round((k-i+1)*h,2)]); i=k+1
            else: i+=1
    return R
meta={'sol':{},'ne':{}}
for c in ['A_current','B_proposed','S1_closed','S2_connected','S3_top_open','S4_connected_top_open']:
    o=np.load(f'sol_{c}.npy',allow_pickle=True).item(); r=o['r']; gx,gz,h=o['gx'],o['gz'],o['h']; nx,nz=len(gx)-1,len(gz)-1
    g=np.load(D+('sol_A_cc.npz' if c=='A_current' else 'sol_B_proposed.npz' if c=='B_proposed' else f'sol_{c}_cc.npz')); X,Z=g['X'],g['Z']
    xf=np.arange(0.05,42.6,0.1); zf=np.arange(10.25,114.1,0.1); XF,ZF=np.meshgrid(xf,zf)
    tr=cKDTree(np.c_[X,Z]); sp=tr.query(np.c_[X,Z],k=5)[0][:,4]; d,ii=tr.query(np.c_[XF.ravel(),ZF.ravel()]); sf=(d>np.where(ZF.ravel()>82,1.5,np.maximum(0.62*sp[ii],0.11))).reshape(ZF.shape)
    fine=nd.binary_opening(sf,structure=np.ones((1,9)))|nd.binary_opening(sf,structure=np.ones((9,1)))
    m4=r['mask'].copy(); fz,fx=fine.shape
    zi=((np.arange(fz)*0.1+10.25-gz[0])/h).astype(int); xi=np.clip(((np.arange(fx)*0.1+0.05-gx[0])/h).astype(int),0,nx-1)
    for j in range(fz):
        if zi[j]<nz: np.logical_or.at(m4[zi[j]],xi,fine[j])
    su=float(max(np.abs(r['u']).max(),np.abs(r['w']).max())/127)
    U=np.clip(np.round(r['u']/su),-127,127).astype(np.int8); W=np.clip(np.round(r['w']/su),-127,127).astype(np.int8)
    Tq=np.clip(np.round((r['T']-19)/26*255),0,255).astype(np.uint8); U[:,m4]=0; W[:,m4]=0
    lab,n=nd.label(fine[:,20]); zsl=sorted([np.where(lab==i)[0].mean()*0.1+10.25 for i in range(1,n+1)]); zsl=[10.2]+[z for z in zsl if z<83]
    floors=[]
    for a_,b_ in zip(zsl[:-1],zsl[1:]):
        jj=(gz[:-1]+h/2>a_)&(gz[:-1]+h/2<b_)
        floors.append([round(a_,2),round(b_,2),round(float(r['u'][-1][jj,1].sum()*h-r['u'][-1][jj,-2].sum()*h),3)])
    k=c.split('_')[0]
    with open(OUT+f'd/sol_{k}.bin','wb') as f:
        f.write(np.packbits(m4.ravel()).tobytes()); f.write(U.tobytes()); f.write(W.tobytes()); f.write(Tq.tobytes())
    Tin=r['T'][-1][~m4]
    meta['sol'][k]=dict(nf=len(r['t']),t=r['t'].tolist(),su=su,slabs=runs(fine,0.0,10.2,0.1),floors=floors,Tmax=round(float(np.percentile(Tin,99)),1))
    print(k,len(r['t']),'floors',len(floors),'out',sum(f[2]<0 for f in floors),'Tmax',meta['sol'][k]['Tmax'])
meta['solgrid']=dict(nx=nx,nz=nz,h=h,x0=float(gx[0]),z0=float(gz[0]))
def segs(a,box):
    a=np.round(a,1); m=(np.minimum(a[:,0],a[:,2])>box[0])&(np.maximum(a[:,0],a[:,2])<box[1])&(np.minimum(a[:,1],a[:,3])>box[2])&(np.maximum(a[:,1],a[:,3])<box[3])
    a=a[m]; a=np.unique(a,axis=0); a=a[np.hypot(a[:,2]-a[:,0],a[:,3]-a[:,1])>0.05]; return a.ravel().tolist()
import glob
for fn in sorted(glob.glob('ne_*_*.npy')):
        key=fn[3:-4]
        if key[:2] in ('MF','MH','MG'): continue
        r=np.load(fn,allow_pickle=True).item()
        P=np.clip(np.round(r['plan']*1000),-32767,32767).astype(np.int16); S=np.clip(np.round(r['sec']*1000),-32767,32767).astype(np.int16); X=np.clip(np.round(r['xs']*1000),-32767,32767).astype(np.int16)
        with open(OUT+f'd/ne_{key}.bin','wb') as f:
            for m in (r['pmask'],r['smask'],r['xmask']): f.write(np.packbits(m.ravel()).tobytes())
            f.write(P.tobytes()); f.write(S.tobytes()); f.write(X.tobytes())
        json.dump(dict(segP=segs(r['segP'],(-80,80,-50,50)),segS=segs(r['segS'],(-80,80,-0.5,26.5)),segX=segs(r['segX'],(-45,45,-0.5,26.5))),open(OUT+f'd/ne_{key}.json','w'),separators=(',',':'))
        meta['ne'][key]=dict(mean=round(r['mean'],3),stag=round(r['stag'],1))
meta['negrid']=dict(plan=dict(nx=321,ny=201,h=0.5,x0=-80,y0=-50),sec=dict(nx=641,nz=105,h=0.25,x0=-80,z0=0),xs=dict(nx=361,nz=105,h=0.25,x0=-45,z0=0))
json.dump(meta,open(OUT+'data.json','w'),separators=(',',':'))
os.system(f'du -sh {OUT}d {OUT}data.json; ls -la {OUT}d | head -30')
