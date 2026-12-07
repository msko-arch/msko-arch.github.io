import numpy as np, re, sys, time
C=sys.argv[1]; T=sys.argv[2]
B=f'{C}/constant/polyMesh/'
def body(fn):
    s=open(fn).read(); i=s.index('FoamFile'); i=s.index('}',i); s=s[i+1:]
    m=re.search(r'\n\s*(\d+)\s*\n\s*\(',s); n=int(m.group(1)); return n,s[m.end():]
n,s=body(B+'points'); P=np.array(s[:s.rindex(')')].replace('(',' ').replace(')',' ').split(),float)[:3*n].reshape(n,3)
n,s=body(B+'faces'); a=np.array(s[:s.rindex(')')].replace('(',' ').replace(')',' ').split(),np.int64); del s
off=np.empty(n,np.int64); pos=0
for k in range(n): off[k]=pos; pos+=a[pos]+1
cnt=a[off]; mask=np.ones(len(a),bool); mask[off]=False; idx=a[mask]; del a
fid=np.repeat(np.arange(n),cnt); FC=np.zeros((n,3)); np.add.at(FC,fid,P[idx]); FC/=cnt[:,None]
def lab(fn):
    n,s=body(fn); return np.array(s[:s.rindex(')')].split(),np.int64)[:n]
own=lab(B+'owner'); nei=lab(B+'neighbour'); nc=max(own.max(),nei.max())+1
CC=np.zeros((nc,3)); NN=np.zeros(nc); np.add.at(CC,own,FC[:len(own)]); np.add.at(NN,own,1); np.add.at(CC,nei,FC[:len(nei)]); np.add.at(NN,nei,1); CC/=NN[:,None]
s=open(f'{C}/{T}/U').read(); m=re.search(r'internalField\s+nonuniform\s+List<vector>\s*\n?\s*(\d+)\s*\n?\s*\(',s)
s2=s[m.end():]; U=np.array(s2[:s2.index('\n)')].replace('(',' ').replace(')',' ').split(),float).reshape(-1,3)
bs=open(B+'boundary').read(); pat=re.findall(r'(\w+)\s*\{\s*type\s+(\w+);[^}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);',bs)
R=130; keep=(np.abs(CC[:,0])<R)&(np.abs(CC[:,1])<R)&(CC[:,2]<30)
fst=np.concatenate([[0],np.cumsum(cnt)[:-1]]); WC=[];WP=[];WN=[]
for name,typ,nf,sf in pat:
    nf,sf=int(nf),int(sf)
    if typ!='wall': continue
    f=np.arange(sf,sf+nf); fc=FC[f]; mm=(np.abs(fc[:,0])<R)&(np.abs(fc[:,1])<R)&(fc[:,2]<40); f=f[mm]
    if not len(f): continue
    ii=np.concatenate([idx[fst[k]:fst[k]+cnt[k]] for k in f]); WC.append(cnt[f]); WP.append(P[ii]); WN+=[name]*len(f)
np.savez_compressed(sys.argv[3],cc=CC[keep].astype(np.float32),u=U[keep].astype(np.float32),wc=np.concatenate(WC),wp=np.concatenate(WP).astype(np.float32),wn=np.array(WN))
print('ok',keep.sum())
