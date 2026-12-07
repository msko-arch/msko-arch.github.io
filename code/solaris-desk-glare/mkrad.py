import numpy as np, sys
V=np.load('variants.npz')
mat="""void plastic floor 0 0 5 0.2 0.2 0.2 0 0
void plastic ceiling 0 0 5 0.8 0.8 0.8 0 0
void plastic wall 0 0 5 0.5 0.5 0.5 0 0
void plastic metal 0 0 5 0.35 0.35 0.35 0 0
void plastic wood 0 0 5 0.3 0.3 0.3 0 0
void plastic ctx 0 0 5 0.25 0.25 0.25 0 0
void plastic ground 0 0 5 0.15 0.15 0.15 0 0
void glass glaz 0 0 3 0.958 0.958 0.958
"""
open('mat.rad','w').write(mat)
for v in ['sol','cw']:
    out=open(f'{v}.obj','w'); vi=1
    def emit(T,m):
        global vi
        if not len(T): return
        out.write(f'usemtl {m}\n')
        out.write(''.join('v %.3f %.3f %.3f\n'%tuple(p) for p in T.reshape(-1,3)))
        n=len(T); idx=np.arange(n)*3+vi
        out.write(''.join(f'f {a} {a+1} {a+2}\n' for a in idx)); vi+=3*n
    P=V[v+'_opaque']; nr=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); nz=nr[:,2]/(np.linalg.norm(nr,axis=1)+1e-12)
    hz=np.abs(nz)>0.7; rel=(P.mean(1)[:,2]-38.8)%4.15
    emit(P[hz&(rel<1.5)],'floor'); emit(P[hz&(rel>=1.5)],'ceiling'); emit(P[np.abs(nz)<=0.7],'wall')
    emit(V[v+'_metal'],'metal'); emit(V[v+'_wood'],'wood'); emit(V[v+'_glass'],'glaz')
    emit(V['sol_context'],'ctx'); emit(V['sol_terrain'],'ground')
    out.close()
