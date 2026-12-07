import numpy as np
from scipy import ndimage as nd
FH=4.15
L={n:np.load(n+'_P.npy') for n in ['opaque','glass','metal','wood','context','terrain']}
# east-plane gap fill from coverage map
res=np.load('cover.npy',allow_pickle=True).item()
u,v,g,any_=res['E']; r=0.25; tris=[]
gap=~any_
for j,z in enumerate(v):
    if z<13.5 or z>84.3: continue
    row=gap[j]; i=0
    while i<len(u):
        if row[i]:
            k=i
            while k+1<len(u) and row[k+1]: k+=1
            y0,y1=u[i]-r/2,u[k]+r/2; z0,z1=z-r/2,z+r/2
            tris+= [[[42.6,y0,z0],[42.6,y1,z0],[42.6,y1,z1]],[[42.6,y0,z0],[42.6,y1,z1],[42.6,y0,z1]]]
            i=k+1
        else: i+=1
efill=np.array(tris); efill=np.concatenate([efill+np.array([dx,0,0]) for dx in (0,0.006,0.018,0.024)]); print('east fill tris',len(efill), 'area',(gap[(v>13.5)&(v<84.3)].sum()*r*r))
F=np.load('footprint.npz'); M,xs,ys=F['M'],F['xs'],F['ys']
def inside(xy,dil):
    Md=nd.binary_dilation(M,iterations=int(round(dil/0.1))) if dil>0 else M
    i=np.clip(((xy[:,1]-ys[0])/0.1).astype(int),0,len(ys)-1); j=np.clip(((xy[:,0]-xs[0])/0.1).astype(int),0,len(xs)-1); return Md[i,j]
SOL={k:L[k] for k in ['opaque','glass','metal','wood']}
SOL['glass']=np.concatenate([SOL['glass'],efill])
# curtain-wall reference: ninth-floor band repeated, nothing outside the plate
g2=np.array([[[42.6,15.5,34.8],[42.6,29.6,34.8],[42.6,29.6,42.8]],[[42.6,15.5,34.8],[42.6,29.6,42.8],[42.6,15.5,42.8]]])
g2=np.concatenate([g2+np.array([dx,0,0]) for dx in (0,0.006,0.018,0.024)])
roof=np.array([[[-9,-0.5,84.7],[43.2,-0.5,84.7],[43.2,51.4,84.7]],[[-9,-0.5,84.7],[43.2,51.4,84.7],[-9,51.4,84.7]]])
Z9a,Z9b=38.6,42.75; CW={}
for n in ['opaque','glass','metal','wood']:
    P=L[n]; c=P.mean(1)
    B=P[(c[:,2]>Z9a)&(c[:,2]<=Z9b)]; B=B[inside(B.mean(1)[:,:2],0.3 if n in('metal','wood') else 0.6)]
    bc=B.mean(1); B=B[(bc[:,1]>3.75)&(bc[:,1]<47.25)]  # no terraces or projections: plain line at y=4 / y=47
    low=P[(c[:,2]<=13.6)]; low=low[inside(low.mean(1)[:,:2],0.3 if n in('metal','wood') else 0.6)]
    reps=[B+np.array([0,0,k*FH]) for k in range(-6,11)]
    if n=='glass': reps.append(g2)
    if n=='opaque': reps.append(roof)
    CW[n]=np.concatenate([low]+reps)
np.savez_compressed('variants.npz',**{'sol_'+k:SOL[k] for k in SOL},**{'cw_'+k:CW[k] for k in CW},sol_context=L['context'],sol_terrain=L['terrain'])
print({k:len(SOL[k]) for k in SOL},{k:len(CW[k]) for k in CW})
