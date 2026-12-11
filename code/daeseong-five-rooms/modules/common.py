
import json, pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
b=gpd.read_file('mokpo/jukgyo_buildings.gpkg'); G=pickle.load(open('mokpo/walk_graph.pkl','rb'))
cx,cy=b.geometry.centroid.x.values,b.geometry.centroid.y.values
V_FLAT=0.9
TOB0=6*np.exp(-3.5*0.05)/3.6
def speed(i,steps):
    v=6*np.exp(-3.5*abs(i+0.05))/3.6*(V_FLAT/TOB0)
    return v*0.5 if steps else v
def minetti(i):
    i=np.clip(i,-0.45,0.45); return 280.5*i**5-58.7*i**4-76.8*i**3+51.9*i**2+19.6*i+2.5
DG=nx.DiGraph()
for u,v,d in G.edges(data=True):
    for a,c,za,zc in [(u,v,d['zu'],d['zv']),(v,u,d['zv'],d['zu'])]:
        i=(zc-za)/d['len']
        DG.add_edge(a,c,len=d['len'],t=d['len']/speed(i,d['steps']),tf=d['len']/V_FLAT,e=float(minetti(i))*d['len'])
RG=DG.reverse(copy=True)
nodes=np.array(list(DG.nodes())); kd=cKDTree(nodes)
b['node']=[tuple(nodes[j]) for j in kd.query(np.c_[cx,cy])[1]]
def bnode(name):
    s=b[b.BLD_NM.fillna('').str.contains(name)]; c=s.geometry.union_all().centroid; return tuple(nodes[kd.query([c.x,c.y])[1]])
def to_nearest(srcs,w): return nx.multi_source_dijkstra_path_length(RG,srcs,weight=w)
