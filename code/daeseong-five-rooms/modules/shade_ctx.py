# context for the summer shade test: network, older residents, students, CFD wind, sun/shade and UTCI
import numpy as np, pandas as pd, geopandas as gpd, pickle, json, networkx as nx
WD = 'mokpo/daeseong/'
exec(open(WD + 'ctx.py').read())
Z = pickle.load(open(WD + 'eyes_sensors.pkl', 'rb')); pts, eid, segL = Z['pts'], Z['eid'], Z['segL']
key = lambda a, b: (tuple(np.round(a, 1)), tuple(np.round(b, 1)))
emap = {}
for j, g in enumerate(Es.geometry):
    c = list(g.coords); emap[key(c[0], c[-1])] = j; emap[key(c[-1], c[0])] = j
GE = [(a, b, d) for a, b, d in G.edges(data=True)]
gedge = np.array([emap.get(key(a, b), -1) for a, b, d in GE])
main_nodes = set()
for a, b, d in GE:
    if d.get('w', 0) >= 12: main_nodes.update([a, b])
WR = pickle.load(open(WD + 'winter_rest.pkl', 'rb')); olds = WR['olds']; hn_olds = [hnode[i] for i in range(len(H))]
OP = pickle.load(open(WD + 'opt_results.pkl', 'rb')); r5 = OP['r5']; plans = OP['plans']
exec(open(WD + 'summer_utci.py').read())
HOT = pd.read_pickle(WD + 'summer_hot_hours.pkl').reset_index(drop=True)
G_ = np.load(WD + 'summer_geom.npz'); SVF = G_['SVF']; LIT = G_['LIT']; ALT = G_['ALT']
SEC = np.array([135, 180, 225, 270]); KC = np.load(WD + 'cfd_ped_ratio.npz'); K = {s: KC[str(s)] for s in SEC}; Kfb = np.mean([K[s] for s in SEC], 0)
def sector_of(wd):
    d = np.abs(((wd[:, None] - SEC[None, :]) + 180) % 360 - 180); return np.where(d.min(1) <= 45, SEC[d.argmin(1)], -1)
sec = sector_of(HOT.WD.values.astype(float))
def utci_pts(idx, lit, svf):
    """UTCI for all hot hours at points idx, with given lit [hours x len(idx)] and svf [len(idx)]"""
    out = np.zeros((len(HOT), len(idx)))
    for i, r in HOT.iterrows():
        Tr = tmrt(r.Tdb, r.GHI, r.DNI, r.DHI, r.IR, ALT[i], lit[i], svf)
        k = (K[sec[i]] if sec[i] > 0 else Kfb)[idx]
        out[i] = utci(r.Tdb, Tr, r.WS * k, r.RH)
    return out
def reach_rooms(Gx, rooms, lim=200.0):
    dm = nx.multi_source_dijkstra_path_length(Gx, [n for n in main_nodes if n in Gx], cutoff=lim, weight='c')
    ok_h = np.array([dm.get(n, np.inf) <= lim for n in hn_olds])
    rooms = list(rooms); dr = {c: nx.single_source_dijkstra_path_length(Gx, cnode[c], cutoff=lim, weight='c') for c in rooms}
    okc = {c: dm.get(cnode[c], np.inf) <= lim for c in rooms}
    for _ in range(len(rooms)):
        ch = False
        for c in rooms:
            if not okc[c] and any(okc[o] and dr[c].get(cnode[o], np.inf) <= lim for o in rooms if o != c): okc[c] = True; ch = True
        if not ch: break
    good = [c for c in rooms if okc[c]]
    r = ok_h.copy()
    for c in good:
        r |= np.array([dr[c].get(n, np.inf) <= lim for n in hn_olds])
    return float((r * olds).sum() / olds.sum())
def make_graph(mult):
    Gx = nx.Graph()
    for (a, b, d), j in zip(GE, gedge):
        m = 1.0 if j < 0 else mult[j]
        Gx.add_edge(a, b, c=d['len'] * m)
    return Gx
