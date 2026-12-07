# Cell centres of a 2D OpenFOAM case (x, z), saved as <case>_cc.npz in the output folder.
# usage: python openfoam_cellcentres_2d.py CASE_DIR OUT_DIR
import numpy as np, re, sys, os
C=sys.argv[1]; OUT=sys.argv[2]; B=C+'/constant/polyMesh/'
def body(fn):
    s=open(fn).read(); i=s.index('FoamFile'); i=s.index('}',i); s=s[i+1:]
    m=re.search(r'\n\s*(\d+)\s*\n\s*\(',s); return int(m.group(1)),s[m.end():]
n,s=body(B+'points'); P=np.array(s[:s.rindex(')')].replace('(',' ').replace(')',' ').split(),float)[:3*n].reshape(n,3)
n,s=body(B+'faces'); a=np.array(s[:s.rindex(')')].replace('(',' ').replace(')',' ').split(),np.int64)
off=np.empty(n,np.int64); pos=0
for k in range(n): off[k]=pos; pos+=a[pos]+1
cnt=a[off]; mask=np.ones(len(a),bool); mask[off]=False; idx=a[mask]; fid=np.repeat(np.arange(n),cnt)
FC=np.zeros((n,3)); np.add.at(FC,fid,P[idx]); FC/=cnt[:,None]
def lab(fn):
    n,s=body(fn); return np.array(s[:s.rindex(')')].split(),np.int64)[:n]
own=lab(B+'owner'); nei=lab(B+'neighbour'); nc=max(own.max(),nei.max())+1
CC=np.zeros((nc,3)); NN=np.zeros(nc); np.add.at(CC,own,FC[:len(own)]); np.add.at(NN,own,1); np.add.at(CC,nei,FC[:len(nei)]); np.add.at(NN,nei,1); CC/=NN[:,None]
np.savez(os.path.join(OUT,os.path.basename(C.rstrip('/'))+'_cc.npz'),X=CC[:,0],Z=CC[:,2])
