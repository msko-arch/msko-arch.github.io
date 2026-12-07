import numpy as np, json
def rd(fn):
    b=open(fn,'rb').read(); i=b.index(b'\n\n')+2; return np.frombuffer(b[i:],np.float32)
S=rd('sky.smx').reshape(2306,3650,3); Sg=0.265*S[...,0]+0.670*S[...,1]+0.065*S[...,2]
def ev(fn):
    D=rd(fn).reshape(-1,2306,3); return 179*(0.265*D[...,0]+0.670*D[...,1]+0.065*D[...,2])@Sg
D=json.load(open('desks.json')); n=len(D); SUN=np.load('sun.npz'); VIS=np.load('vis.npz')
fac=np.array([d['fac'] for d in D]); dist=np.array([d['dist'] for d in D])
dni=SUN['dni']
R={}
for v in ['cw','sol']:
    Ev=ev(f'dc_{v}_eye.mtx'); Eh=ev(f'dc_{v}_desk.mtx')
    dgp=np.clip(6.22e-5*Ev+0.184,0,1)
    sun=(VIS[v]>0.05)&(dni[None,:]>120)
    dgp=np.where(sun,np.maximum(dgp,0.45),dgp)
    R[v]=dict(Ev=Ev,Eh=Eh,dgp=dgp,sun=sun)
    np.save(f'dgp_{v}.npy',dgp)
summ={}
for v in R:
    g=(R[v]['dgp']>=0.40).mean(1)*100; da=(R[v]['Eh']>=300).mean(1)*100
    R[v]['g']=g; R[v]['da']=da
    for f in 'SENW':
        for lab,m in [('all',fac==f),('6m',(fac==f)&(dist<=6))]:
            summ[f'{v}_{f}_{lab}']=dict(n=int(m.sum()),glare=round(float(g[m].mean()),1),sun=round(float(R[v]['sun'][m].mean()*100),1),sDA=round(float((da[m]>=50).mean()*100),0),Eh=round(float(np.median(R[v]['Eh'][m])),0))
for f in 'SENW':
    a=summ[f'cw_{f}_6m']; b=summ[f'sol_{f}_6m']
    print(f, f"n={a['n']:3d} glare {a['glare']:5.1f} -> {b['glare']:5.1f} | sun-in-view {a['sun']:4.1f} -> {b['sun']:4.1f} | sDA {a['sDA']:.0f} -> {b['sDA']:.0f} | all-desk glare {summ[f'cw_{f}_all']['glare']} -> {summ[f'sol_{f}_all']['glare']}")
tot={v:round(float(R[v]['g'].mean()),1) for v in R}; print('floor',tot)
json.dump(summ,open('summary.json','w'),indent=1)
np.savez('final.npz',g_cw=R['cw']['g'],g_sol=R['sol']['g'],da_cw=R['cw']['da'],da_sol=R['sol']['da'])
