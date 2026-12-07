import numpy as np
def load(p):
    V=[];F=[]
    for l in open(p):
        if l.startswith('v '): V.append(l.split()[1:4])
        elif l.startswith('f '): F.append([int(t.split('/')[0]) for t in l.split()[1:]])
    V=np.array(V,float); 
    T=[]
    for f in F:
        for k in range(1,len(f)-1): T.append([f[0]-1,f[k]-1,f[k+1]-1])
    return V,np.array(T)
