import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
WD = 'mokpo/daeseong/'
site = gpd.read_file(WD + 'site.gpkg').to_crs(5186).geometry.iloc[0]
G = pickle.load(open(WD + 'walk_graph3.pkl', 'rb')); nodes = list(G.nodes()); kd = cKDTree(np.array(nodes))
C = gpd.read_file(WD + 'cands.gpkg'); H = gpd.read_file(WD + 'homes_site.gpkg'); SC = pd.read_pickle(WD + 'prox_scen.pkl')
F2 = pickle.load(open(WD + 'flows_v2.pkl', 'rb'))
Es = gpd.read_file(WD + 'streets_v4.gpkg')
INC = pickle.load(open(WD + 'incidence.pkl', 'rb')); Ainc, Tall, hn_, demv, ins = INC['Ainc'], INC['Tall'], INC['hn'], INC['dem'], INC['ins']
Mo = np.load(WD + 'Mo_tobler.npy'); Mt = np.load(WD + 'prox_Mt.npy'); Macc = np.load(WD + 'Mo_access.npy')
Pp = pd.read_csv(WD + 'synthetic_persons.csv')
schools = [(s, 0.30) for s in F2['ELEM']] + [(s, 0.60) for s in F2['SEC']]
A = np.array([s['size'] for s, _ in schools]); sh = np.array([x for _, x in schools])
snode = [nodes[kd.query(s['xy'])[1]] for s, _ in schools]
hnode = [nodes[j] for j in kd.query(np.c_[H.geometry.centroid.x, H.geometry.centroid.y])[1]]
cnode = [nodes[j] for j in kd.query(np.c_[C.geometry.centroid.x, C.geometry.centroid.y])[1]]
L = Es.len.values; sh0 = Es.shared.values.astype(bool); team_e = Es.team.values & ins
mid = np.c_[Es.geometry.centroid.x, Es.geometry.centroid.y]
pos = {n: i for i, n in enumerate(hn_)}
def flows(beta=2.0, se=0.30, ss=0.60, scale=1.0, mask=None):
    f = np.zeros(len(Es)); d = demv * scale * (1 if mask is None else mask)
    for grp, shv in ((range(0, 4), se), (range(4, 9), ss)):
        gg = list(grp); Tg = np.maximum(Tall[:, gg], 60); U = A[gg] / Tg ** beta; P = U / U.sum(1, keepdims=True)
        for kk, k in enumerate(gg): f += Ainc[k] @ (d * shv * P[:, kk])
    return f
def vac_edges(excl):
    cc = C.drop(C.index[list(excl)]) if len(excl) else C
    kdv = cKDTree(np.c_[cc.geometry.centroid.x, cc.geometry.centroid.y]); return np.array([len(x) > 0 for x in kdv.query_ball_point(mid, 15)])
stud = Pp[(Pp.age >= 10) & (Pp.age < 20)].copy(); stud['j'] = [pos[hnode[h]] for h in stud.home]
Tg_ = np.maximum(Tall, 60); Pr = np.zeros_like(Tg_)
for grp, shv in ((range(0, 4), 0.30), (range(4, 9), 0.60)):
    gg = list(grp); U_ = A[gg] / Tg_[:, gg] ** 2; Pr[:, gg] = shv * U_ / U_.sum(1, keepdims=True)
Pr /= 0.9
def exposure_students(shared, vac):
    w = (L / 1.0) * (shared | vac) * ins / 60
    Ex = np.array([Ainc[k].T @ w for k in range(9)]).T
    return (Pr[stud.j.values] * Ex[stud.j.values]).sum(1)
near = None
def flow_score(f):
    global near
    if near is None:
        idx = Es.sindex; near = []
        for g in C.geometry:
            near.append([j for j in idx.query(g.buffer(20)) if ins[j] and Es.geometry.iloc[j].distance(g) <= 20])
    return np.array([f[j].max() if j else 0 for j in near])
