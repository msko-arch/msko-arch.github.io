# rebuilds the sight / evening / sensor context (needs ctx.py first)
import networkx as nx
Z = pickle.load(open(WD + 'eyes_sensors.pkl', 'rb')); VP = pd.read_pickle(WD + 'vis_pairs.pkl')
B = gpd.read_file(WD + 'site_buildings.gpkg'); uf = B.UFID.values
isH = np.isin(uf, H.UFID.values); idxH = np.where(isH)[0]; hh = H.set_index('UFID').loc[uf[idxH]]
shop = np.isin(B.use2.values, ['03', '04']) & ~isH & ~np.isin(uf, C.UFID.values)
bidx_of_c = np.array([np.where(uf == u)[0][0] for u in C.UFID.values])
adults = (hh.syn_pop - hh.syn_old - hh.syn_teen).clip(lower=0)
def presence(old_w, ad_w, shop_w):
    w = np.zeros(len(B)); w[idxH] = np.minimum(old_w * hh.syn_old + ad_w * adults, 3) * (1 - hh.pv2035.values); w[shop] = shop_w; return w
pres_day = presence(0.8, 0.3, 0.8); pres_eve = presence(0.9, 0.8, 0.3)
pts, eid, segL = Z['pts'], Z['eid'], Z['segL']
dec = np.clip((15 - VP.d.values) / 10, 0, 1); VPd = VP.d.values
def surv(w, rooms=(), room_w=3.0):
    w = w.copy()
    for c in rooms: w[bidx_of_c[c]] = room_w
    s = np.bincount(VP.i.values, weights=w[VP.b.values] * dec, minlength=len(pts)); return 1 - np.exp(-s)
def lit(w, rooms=()):
    w = w.copy()
    for c in rooms: w[bidx_of_c[c]] = 3
    lw = np.where(w > 0.2, 1.0, 0.0)
    for c in rooms: lw[bidx_of_c[c]] = 2.0
    reach = np.where(lw[VP.b.values] >= 2, 15, 8); ok = (VPd <= reach) & (lw[VP.b.values] > 0)
    return np.bincount(VP.i.values[ok], minlength=len(pts)) > 0
def eve_bad(rooms): return ~((surv(pres_eve, rooms) >= 0.5) & lit(pres_eve, rooms))
def edge_len(mask):
    u = np.zeros(len(Es)); np.add.at(u, eid, segL * mask); return u
def stud_unw(S):
    u = edge_len(S < 0.5); Ex = np.array([Ainc[k].T @ u for k in range(9)]).T
    return (Pr[stud.j.values] * Ex[stud.j.values]).sum(1)
key = lambda a, b: (tuple(np.round(a, 1)), tuple(np.round(b, 1)))
emap = {}
for j, g in enumerate(Es.geometry):
    c = list(g.coords); emap[key(c[0], c[-1])] = j; emap[key(c[-1], c[0])] = j
stud_home = [hnode[h] for h in stud.home]
uniq_h = sorted(set(stud_home)); hpos = {h: i for i, h in enumerate(uniq_h)}; sidx = np.array([hpos[h] for h in stud_home])
NC = len(C); Dm = np.full((NC, len(uniq_h)), np.inf); Pe = {}
for c in range(NC):
    D, P = nx.single_source_dijkstra(G, cnode[c], weight='len', cutoff=1500)
    for h, i in hpos.items():
        if h in D:
            Dm[c, i] = D[h]; p = P[h]; Pe[(c, i)] = np.array([emap[key(a, b)] for a, b in zip(p[:-1], p[1:])], int)
def walk_home(rooms, lit_rooms=True):
    rooms = list(rooms); bad = edge_len(eve_bad(rooms if lit_rooms else []))
    k = Dm[rooms][:, sidx].argmin(0); Le = Es.len.values; B_, D_, R_ = [], [], []
    for kk, i in zip(k, sidx):
        e_ = Pe.get((rooms[kk], i))
        if e_ is None: B_.append(np.nan); D_.append(np.nan); R_.append(np.nan); continue
        bl = bad[e_]; ll = Le[e_]; run = mx = 0
        for b_, l_ in zip(bl, ll):
            run = run + l_ if b_ > 0.5 * l_ else 0; mx = max(mx, run)
        B_.append(bl.sum()); D_.append(ll.sum()); R_.append(mx)
    return np.array(B_), np.array(D_), np.array(R_)
kdP = cKDTree(pts); Wt = Z['Wt']
cb = []
for c in range(NC):
    g = C.geometry.iloc[c]; cb.append(np.array(kdP.query_ball_point([g.centroid.x, g.centroid.y], Z['RS'] + np.sqrt(g.area / np.pi)), int))
def sense(rooms):
    m = np.zeros(len(pts), bool)
    for c in rooms: m[cb[c]] = True
    return Wt[m].sum()
