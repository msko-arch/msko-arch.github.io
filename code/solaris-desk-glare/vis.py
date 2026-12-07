import numpy as np, json, subprocess
D=json.load(open('desks.json')); S=np.load('sun.npz'); n=len(D)
E=np.array([[d['eye'][0],d['eye'][1],40.2] for d in D]); V=np.array([[d['dir'][0],d['dir'][1],0] for d in D])
s=S['s']; up=(S['alt']>0)
cand=(V@s.T>=np.cos(np.radians(30)))&up[None,:]
I,T=np.nonzero(cand)
rays=''.join('%.3f %.3f %.3f %.5f %.5f %.5f\n'%(*E[i],*s[t]) for i,t in zip(I,T))
out={}
for v in ['sol','cw']:
    r=subprocess.run(['rtrace','-h','-ab','0','-av','0','0','0','-dr','0','-lr','6','-ld-','-faf','-ov',f'{v}v.oct'],input=rays.encode(),capture_output=True)
    a=np.frombuffer(r.stdout,np.float32).reshape(-1,3)[:,1]
    M=np.zeros((n,len(up)),np.float32); M[I,T]=a; out[v]=M
    print(v,len(a),np.histogram(a,[0,.01,.2,.4,.7,1.01])[0])
np.savez('vis.npz',**out)
