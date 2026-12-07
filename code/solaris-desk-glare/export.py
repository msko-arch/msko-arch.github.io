import numpy as np, json
D=json.load(open('desks.json')); plan=json.load(open('plan.json')); S=np.load('sun.npz'); summ=json.load(open('summary.json')); F=np.load('final.npz')
dg={v:np.load(f'dgp_{v}.npy') for v in ['cw','sol']}
q=np.stack([np.clip(np.floor(dg[v]*200+1e-6),0,255).astype(np.uint8) for v in ['cw','sol']])
q.tofile('SITE/solaris-desk-glare/dgp.bin')
desks=[dict(r=[round(x,2) for x in d['rect']],e=[round(x,2) for x in d['eye']],v=[round(x,2) for x in d['dir']],f=d['fac'],d=round(d['dist'],1),
            da=[round(float(F['da_cw'][i]),1),round(float(F['da_sol'][i]),1)]) for i,d in enumerate(D)]
hrs=dict(mo=S['mo'].tolist(),dy=S['dy'].tolist(),alt=np.round(S['alt'],1).tolist(),az=np.round(S['az'],0).astype(int).tolist(),dni=np.round(S['dni']).astype(int).tolist())
json.dump(dict(desks=desks,plan=plan,hours=hrs,summary=summ,n=len(D),H=3650),open('SITE/solaris-desk-glare/data.json','w'),separators=(',',':'))
