import numpy as np,glob,os
D='INPUT/Downloads/seoul_landsat/'
ids=sorted(set(os.path.basename(f).replace('_stqa.npy','') for f in glob.glob(D+'*_stqa.npy') if '115034' not in f))
H,W=1147,1264
def load(p):
    b=open(p,'rb').read(); hl=int.from_bytes(b[8:10],'little'); return np.frombuffer(b[10+hl:],dtype='<u2').reshape(3,H,W)
AN=[];ND=[];WA=[]
for i in ids:
    a=load(D+i+'_stqa.npy'); r=load(D+i+'_rednir.npy').astype(float)
    st,qa,m=a[0].astype(float),a[1],a[2]
    bad=((qa&30)>0)|(st==0)|(m==0); wat=((qa&128)>0)&~bad
    T=np.where(bad|wat,np.nan,st*0.00341802+149-273.15)
    red=r[0]*2.75e-5-0.2; nir=r[1]*2.75e-5-0.2; nd=np.where(bad,np.nan,(nir-red)/(nir+red+1e-9))
    med=np.nanmedian(T); AN.append(T-med); ND.append(nd); WA.append(wat)
    print(i, 'valid %.2f'%np.isfinite(T).mean(), 'median %.1f'%med)
AN=np.array(AN); n=np.sum(np.isfinite(AN),0)
A=np.where(n>=3,np.nanmean(AN,0),np.nan); V=np.nanmean(np.array(ND),0); water=np.array(WA).sum(0)>=3
np.save('seoul_lstanom.npy',A.astype(np.float32)); np.save('seoul_ndvi.npy',V.astype(np.float32)); np.save('seoul_water.npy',water)
print('coverage',np.isfinite(A).mean(),'water',water.mean())
