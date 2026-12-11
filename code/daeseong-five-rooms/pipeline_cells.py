
# ============================================================================
# notebook cell 65: Redo steps 1–3 for legal-dong Daeseong-dong: buildings, residents, slope network, unavoidable grade
# ============================================================================
import json, pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx, tifffile
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
from shapely.geometry import Point
U='INPUT/Downloads/'
bld=gpd.read_file(U+'F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949'); bld['ld']=bld.PNU.astype(str).str[:10]
b=bld[bld.ld=='4611010400'].copy()
b['use2']=b.USABILITY.astype(str).str[:2]
b['yr']=pd.to_numeric(b.USEAPR_DAY.astype(str).str[:4],errors='coerce'); b.loc[(b.yr<1900)|(b.yr>2026),'yr']=np.nan; b['age']=2026-b.yr
res=b.use2.isin(['01','02'])
POP,P65,P14=3571,0.243,0.121   # legal-dong Daeseong-dong, resident registration June 2026 (k-calc.com summary of MOIS)
b['res_area']=np.where(res,b.TOTALAREA,0.0); b['residents']=b.res_area/b.res_area.sum()*POP
b['elderly']=b.residents*P65; b['children']=b.residents*P14
b['cand']=(b.use2=='01')&(b.age>=40)&(b.TOTALAREA<100)
area=b.geometry.buffer(25).union_all().buffer(-20)
print('buildings',len(b),'residential',int(res.sum()),'res m2',round(b.res_area.sum()),'m2/resident',round(b.res_area.sum()/POP,1),'area km2',round(area.area/1e6,3))
print('age classes',pd.cut(b.age,[0,20,30,40,50,200],right=False).value_counts().sort_index().to_dict(),'no date',int(b.age.isna().sum()))
print('vacant-house candidates',int(b.cand.sum()))
near=bld[bld.geometry.centroid.distance(area)<500]
nm=near.BLD_NM.dropna(); print(sorted(set(nm[nm.str.contains('학교|도서관|경로|복지|센터|시장|어린이|요양|노인|주민',na=False)])))
# DEM + network
raw=tifffile.imread(U+'mokpo_dem_crop.tif').astype(float); dem=gaussian_filter(raw[...,0],2.0); H_,W_=dem.shape
x0,y0,x1,y1=126.350,34.770,126.400,34.815
t45=Transformer.from_crs(5186,4326,always_xy=True); t54=Transformer.from_crs(4326,5186,always_xy=True)
def z_at(lon,lat):
    lon=np.asarray(lon); lat=np.asarray(lat); c=(lon-x0)/(x1-x0)*W_-0.5; r=(y1-lat)/(y1-y0)*H_-0.5
    c=np.clip(c,0,W_-1.001); r=np.clip(r,0,H_-1.001); c0=np.floor(c).astype(int); r0=np.floor(r).astype(int); fc=c-c0; fr=r-r0
    return dem[r0,c0]*(1-fc)*(1-fr)+dem[r0,c0+1]*fc*(1-fr)+dem[r0+1,c0]*(1-fc)*fr+dem[r0+1,c0+1]*fc*fr
print('site bbox (wgs84)',gpd.GeoSeries([area],crs=5186).to_crs(4326).total_bounds.round(4))
O=json.load(open(U+'mokpo_osm_ways.json',encoding='utf-8-sig'))
ok={'footway','path','steps','pedestrian','living_street','residential','service','unclassified','tertiary','secondary','primary','tertiary_link','secondary_link','primary_link','track','corridor','trunk'}
G=nx.Graph()
for e in O['elements']:
    if e['type']!='way' or e.get('tags',{}).get('highway') not in ok or e['tags'].get('foot')=='no': continue
    lon=np.array([p['lon'] for p in e['geometry']]); lat=np.array([p['lat'] for p in e['geometry']]); X,Y=t54.transform(lon,lat); Z=z_at(lon,lat)
    for i in range(len(X)-1):
        a=(round(X[i],1),round(Y[i],1)); c=(round(X[i+1],1),round(Y[i+1],1)); L_=float(np.hypot(X[i+1]-X[i],Y[i+1]-Y[i]))
        if L_>=0.1: G.add_edge(a,c,len=L_,zu=float(Z[i]),zv=float(Z[i+1]),g=abs(float(Z[i+1]-Z[i]))/L_,steps=e['tags']['highway']=='steps')
G=G.subgraph(max(nx.connected_components(G),key=len)).copy()
E_=[d for u,v,d in G.edges(data=True) if area.buffer(150).contains(Point(u))]
gr=np.array([d['g'] for d in E_]); Lg=np.array([d['len'] for d in E_])
print('site network km %.1f; mean grade %.3f, >8%% %.2f, >15%% %.2f'%(Lg.sum()/1000,(gr*Lg).sum()/Lg.sum(),(Lg*(gr>0.08)).sum()/Lg.sum(),(Lg*(gr>0.15)).sum()/Lg.sum()))
cx,cy=b.geometry.centroid.x.values,b.geometry.centroid.y.values; b['z']=z_at(*t45.transform(cx,cy))
print('house elevation: median %.0f m, p90 %.0f, max %.0f'%(np.median(b.z[res]),np.percentile(b.z[res],90),b.z[res].max()))
import os; os.makedirs('mokpo/daeseong',exist_ok=True)
b.drop(columns=['ld']).to_file('mokpo/daeseong/buildings.gpkg',driver='GPKG'); gpd.GeoDataFrame({'n':['대성동']},geometry=[area],crs=5186).to_file('mokpo/daeseong/area.gpkg',driver='GPKG')
pickle.dump(G,open('mokpo/daeseong/walk_graph.pkl','wb'))
near[near.BLD_NM.notna()][['BLD_NM','USABILITY','geometry']].to_file('mokpo/daeseong/named_near.gpkg',driver='GPKG')
# ============================================================================
# notebook cell 67: Extract the red dashed site boundary and school/shrine areas from the final presentation's master plan page
# ============================================================================
import numpy as np, pymupdf as fz
from PIL import Image
from scipy import ndimage as ndi
d=fz.open('INPUT/site_plan_source.pdf'); pg=d[14]
pix=pg.get_pixmap(dpi=200,clip=fz.Rect(300,0,960,540)); im=np.array(Image.frombytes('RGB',(pix.width,pix.height),pix.samples)).astype(int)
Image.fromarray(im.astype(np.uint8)).save('mokpo/daeseong/plan_p15.png')
r,g,b_=im[...,0],im[...,1],im[...,2]
red=(r>110)&(r<200)&(g<70)&(b_<70)
lav=(abs(r-232)<14)&(abs(g-232)<14)&(b_>243)&(b_-r>8)
beige=(r>245)&(g>235)&(b_<235)&(b_>200)
print(im.shape, red.sum(), lav.sum(), beige.sum())
for nm,m in [('lav',lav),('beige',beige)]:
    lab,n=ndi.label(ndi.binary_opening(m,iterations=2)); sz=ndi.sum(m,lab,range(1,n+1)); idx=np.argsort(sz)[::-1][:5]
    for i in idx: ys,xs=np.where(lab==i+1); print(nm,int(sz[i]),'centre px',round(xs.mean()),round(ys.mean()),'bbox',xs.min(),ys.min(),xs.max(),ys.max())
np.save('/tmp/red.npy',red)
# ============================================================================
# notebook cell 85: Step 1 on the final-presentation site: buildings, ages, vacant-house candidates, schools inside
# ============================================================================
bld['ld']=bld.PNU.astype(str).str[:10]
b=bld[bld.geometry.centroid.within(site)].copy()
b['use2']=b.USABILITY.astype(str).str[:2]
b['yr']=pd.to_numeric(b.USEAPR_DAY.astype(str).str[:4],errors='coerce'); b.loc[(b.yr<1900)|(b.yr>2026),'yr']=np.nan; b['age']=2026-b.yr
res=b.use2.isin(['01','02'])
b['cand']=(b.use2=='01')&(b.age>=40)&(b.TOTALAREA<100)
print('buildings',len(b),'residential',int(res.sum()),'res floor m2',round(b.loc[res,'TOTALAREA'].sum()))
print('legal dongs inside',b.ld.value_counts().to_dict())
print('age classes',pd.cut(b.age,[0,20,30,40,50,200],right=False).value_counts().sort_index().to_dict(),'no date',int(b.age.isna().sum()))
print('detached houses',int((b.use2=='01').sum()),'vacant-house candidates',int(b.cand.sum()))
nm=b.BLD_NM.dropna(); print(sorted(set(nm[nm.str.contains('학교|성지|경로|복지|센터|어린이|아파트',na=False)])))
b.drop(columns=['ld']).to_file('mokpo/daeseong/site_buildings.gpkg',driver='GPKG')
# ============================================================================
# notebook cell 87: Assign home-to-school walking flows (Huff model) on the network; vacancy exposure and shared-lane share per street
# ============================================================================
import pickle, networkx as nx, json
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
G=pickle.load(open('mokpo/daeseong/walk_graph.pkl','rb'))
# highway class per edge is not stored: rebuild a lookup from OSM
O=json.load(open('INPUT/Downloads/mokpo_osm_ways.json',encoding='utf-8-sig'))
from pyproj import Transformer; t54=Transformer.from_crs(4326,5186,always_xy=True)
hwmap={}
for e in O['elements']:
    if e['type']!='way' or 'highway' not in e.get('tags',{}): continue
    X,Y=t54.transform([p['lon'] for p in e['geometry']],[p['lat'] for p in e['geometry']])
    for i in range(len(X)-1): hwmap[frozenset([(round(X[i],1),round(Y[i],1)),(round(X[i+1],1),round(Y[i+1],1))])]=(e['tags']['highway'],e['tags'].get('sidewalk',''))
shared_cls={'residential','service','living_street','unclassified','track'}
for u,v,d in G.edges(data=True):
    h,sw=hwmap.get(frozenset([u,v]),('?',''))
    d['hw']=h; d['shared']=(h in shared_cls) and sw not in ('both','left','right','separate')
    d['t']=d['len']/1.1*(1.5 if d['steps'] else 1.0)*(1+2*max(d['g']-0.05,0))   # children ~1.1 m/s, mild slope penalty
nodes=np.array(list(G.nodes())); kd=cKDTree(nodes)
def nn(x,y): return tuple(nodes[kd.query([x,y])[1]])
catch=site.buffer(1000)
H=bld[bld.geometry.centroid.within(catch)].copy(); H['use2']=H.USABILITY.astype(str).str[:2]; H=H[H.use2.isin(['01','02'])&(H.TOTALAREA>0)]
TEEN=678/4428   # share of 10–19 year-olds in the Daeseong-dong age pyramid (final presentation p.5)
H['residents']=H.TOTALAREA/23.0; H['teens']=H.residents*TEEN
H['elem']=H.teens*0.3; H['sec']=H.teens*0.6
print('homes in 1 km catchment',len(H),'teens %.0f'%H.teens.sum())
def school(nm,exact=False):
    s=bld[(bld.BLD_NM.fillna('')==nm) if exact else bld.BLD_NM.fillna('').str.contains(nm)]; c=s.geometry.union_all().convex_hull.centroid; return dict(name=nm,node=nn(c.x,c.y),size=float(s.TOTALAREA.sum()),xy=(c.x,c.y))
ELEM=[school('목포중앙초'),school('대성초'),school('북교초'),school('산정초')]
SEC=[school('목포여자고'),school('정명여중'),school('홍일'),school('혜인'),school('덕인')]
for s in ELEM+SEC: print(s['name'],round(s['size']),[round(t) for t in s['xy']])
H['node']=[nn(x,y) for x,y in zip(H.geometry.centroid.x,H.geometry.centroid.y)]
flow={}
def assign(schools,col,beta=2.0):
    D={s['name']:nx.single_source_dijkstra(G,s['node'],weight='t') for s in schools}
    for _,r in H.iterrows():
        w=np.array([s['size']*(max(D[s['name']][0].get(r.node,np.inf),60.0))**-beta for s in schools]); 
        if w.sum()==0: continue
        w=w/w.sum()*r[col]
        for s,f in zip(schools,w):
            if f<1e-4: continue
            path=D[s['name']][1].get(r.node)
            if path is None: continue
            for a,c in zip(path[:-1],path[1:]): k=frozenset([a,c]); flow[k]=flow.get(k,0)+f
assign(ELEM,'elem'); assign(SEC,'sec')
print('edges carrying flow',len(flow),'max per edge %.0f'%max(flow.values()))
pickle.dump(dict(flow=flow,ELEM=ELEM,SEC=SEC),open('mokpo/daeseong/flows.pkl','wb'))
pickle.dump(G,open('mokpo/daeseong/walk_graph2.pkl','wb'))
# ============================================================================
# notebook cell 91: Rerun corridor comparison with fresh colour channels
# ============================================================================
R_,G_,B_=im[...,0],im[...,1],im[...,2]
pink=(R_>200)&(G_>140)&(G_<200)&(B_>160)&(B_<215)&(R_-G_>40)
ys,xs=np.where(pink); print('pink px',len(xs))
P=np.array([tr(x,y) for x,y in zip(xs[::5],ys[::5])]); pkd=cKDTree(P)
E['near_team']=[pkd.query(((l.coords[0][0]+l.coords[1][0])/2,(l.coords[0][1]+l.coords[1][1])/2))[0]<25 for l in E.geometry]
top=E.sort_values('flow',ascending=False)
topq=top[top.flow>=top.flow.quantile(0.9)]
print('team corridor length in network %.0f m'%E[E.near_team].len.sum())
print('top-10%% flow streets: %.0f m, of which on team corridor %.0f%%'%(topq.len.sum(),100*topq[topq.near_team].len.sum()/topq.len.sum()))
print('length-weighted mean flow: team corridor %.0f vs other site streets %.0f'%(np.average(E[E.near_team].flow,weights=E[E.near_team].len),np.average(E[~E.near_team].flow,weights=E[~E.near_team].len)))
print('team corridor: shared-lane share %.0f%%, vacant candidates per 100 m %.1f (site mean %.1f)'%(100*E[E.near_team&E.shared].len.sum()/E[E.near_team].len.sum(),np.average(E[E.near_team].vac_per100,weights=E[E.near_team].len),np.average(E.vac_per100,weights=E.len)))
rk=E.sort_values('risk',ascending=False); print('top-20 risk streets on team corridor:',int(rk.head(20).near_team.sum()))
st=nn(143861,244092); shn=school('목포 산정동 가톨릭 성지',exact=True)['node']
pp=nx.shortest_path(G,st,shn,weight='t'); pl=sum(G[a][c]['len'] for a,c in zip(pp[:-1],pp[1:]))
pset=set(frozenset([a,c]) for a,c in zip(pp[:-1],pp[1:]))
E['pilgrim']=[frozenset([u,v]) in pset for u,v in zip(E.u,E.v)]
print('station→shrine walk %.0f m; inside site %.0f m; on team corridor %.0f m; on top-10%% student streets %.0f m'%(pl,E[E.pilgrim].len.sum(),E[E.pilgrim&E.near_team].len.sum(),E[E.pilgrim&E.index.isin(topq.index)].len.sum()))
E.drop(columns=['u','v']).to_file('mokpo/daeseong/streets.gpkg',driver='GPKG')
gpd.GeoDataFrame(geometry=[LineString(pp)],crs=5186).to_file('mokpo/daeseong/pilgrim.gpkg',driver='GPKG')
gpd.GeoDataFrame(geometry=gpd.points_from_xy(P[:,0],P[:,1]),crs=5186).to_file('mokpo/daeseong/team_corridor_pts.gpkg',driver='GPKG')
# ============================================================================
# notebook cell 98: Derive alleys from gaps between building footprints: rasterise, skeletonise, keep narrow connected passages
# ============================================================================
import numpy as np, geopandas as gpd, pandas as pd, pickle, networkx as nx
from skimage.draw import polygon as skpoly
from skimage.morphology import skeletonize
from scipy import ndimage as ndi
site=gpd.read_file('mokpo/daeseong/site.gpkg').geometry.iloc[0]
bld=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949')
reg=site.buffer(1200); x0,y0,x1,y1=reg.bounds; RES=1.0
W_=int((x1-x0)/RES)+1; H_=int((y1-y0)/RES)+1; print('raster',W_,H_)
B=bld[bld.geometry.intersects(reg)]
built=np.zeros((H_,W_),bool)
for geom in B.geometry.buffer(0.6):
    for poly in (geom.geoms if geom.geom_type=='MultiPolygon' else [geom]):
        xs,ys=np.array(poly.exterior.coords).T
        rr,cc=skpoly((y1-ys)/RES,(xs-x0)/RES,built.shape); built[rr,cc]=True
openm=~built
dist=ndi.distance_transform_edt(openm)*RES
sk=skeletonize(openm)
narrow=sk&(dist<=4.0)&(dist>=0.6)     # passages up to ~8 m wide, at least ~1.2 m
print('skeleton px',int(sk.sum()),'narrow px',int(narrow.sum()))
np.save('mokpo/daeseong/narrow.npy',narrow); np.save('mokpo/daeseong/built.npy',built)
pickle.dump(dict(x0=x0,y1=y1,RES=RES,shape=built.shape),open('mokpo/daeseong/raster_meta.pkl','wb'))
# ============================================================================
# notebook cell 100: Turn the alley skeleton into a graph, prune spurs, join it to the OSM streets, and draw a check map
# ============================================================================
from scipy.spatial import cKDTree
G0=pickle.load(open('mokpo/daeseong/walk_graph2.pkl','rb'))
# prune short spurs iteratively (dead ends shorter than 5 px)
nb=np.ones((3,3)); nb[1,1]=0
m=narrow.copy()
for _ in range(5):
    deg=ndi.convolve(m.astype(int),nb.astype(int),mode='constant')*m
    m[(deg<=1)&m]=False
ys,xs=np.where(m); idx=-np.ones(m.shape,int); idx[ys,xs]=np.arange(len(xs))
X=x0+(xs+0.5)*RES; Y=y1-(ys+0.5)*RES
A=nx.Graph()
for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
    yy=ys+dy; xx=xs+dx; ok=(yy<m.shape[0])&(xx>=0)&(xx<m.shape[1])
    j=np.full(len(xs),-1); j[ok]=idx[yy[ok],xx[ok]]; s=j>=0
    L=np.hypot(dx,dy)*RES
    A.add_edges_from([(int(a),int(b_),{'len':L}) for a,b_ in zip(np.arange(len(xs))[s],j[s])])
# keep components that touch OSM network within 6 m
on=np.array(list(G0.nodes())); okd=cKDTree(on)
d_,nn_=okd.query(np.c_[X,Y])
keep=set()
for comp in nx.connected_components(A):
    c=np.fromiter(comp,int)
    if (d_[c]<6).any() and len(c)>=15: keep|=set(c.tolist())
A=A.subgraph(keep).copy()
print('alley pixels kept',A.number_of_nodes(),'≈ km',round(sum(d['len'] for *_,d in A.edges(data=True))/1000,1))
# merge: relabel alley nodes to coordinates, connect to nearest OSM node where within 6 m
GA=nx.Graph()
for a,c,d in A.edges(data=True): GA.add_edge((X[a],Y[a]),(X[c],Y[c]),len=d['len'],steps=False,g=0.0,hw='alley',shared=True)
for n in A.nodes():
    if d_[n]<6: GA.add_edge((X[n],Y[n]),tuple(on[nn_[n]]),len=float(max(d_[n],0.5)),steps=False,g=0.0,hw='link',shared=True)
GM=nx.compose(G0,GA)
for u,v,d in GM.edges(data=True):
    if 't' not in d: d['t']=d['len']/1.1
    d.setdefault('shared',True)
GM=GM.subgraph(max(nx.connected_components(GM),key=len)).copy()
print('merged nodes',GM.number_of_nodes())
pickle.dump(GM,open('mokpo/daeseong/walk_graph_alleys.pkl','wb'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
fig,ax=plt.subplots(figsize=(7,7))
bb=bld[bld.geometry.centroid.distance(site)<250]; bb.plot(ax=ax,color='#dddddd',lw=0)
ax.add_collection(LineCollection([[u,v] for u,v,d in GA.edges(data=True)],colors='#c4553b',linewidths=0.6))
ax.add_collection(LineCollection([[u,v] for u,v in G0.edges()],colors='#2E5F7F',linewidths=0.8))
gpd.GeoSeries([site]).boundary.plot(ax=ax,color='k',lw=0.6,ls='-.')
xa,ya,xb,yb=site.buffer(100).bounds; ax.set_xlim(xa,xb); ax.set_ylim(ya,yb); ax.set_aspect('equal'); ax.set_axis_off()
ax.set_title('blue: OpenStreetMap streets   red: alleys derived from gaps between buildings',fontsize=7,loc='left')
fig.savefig('mokpo/daeseong/alley_check.png',dpi=220); plt.close(fig)
# ============================================================================
# notebook cell 102: Rerun school flows, exposure and corridor comparison on the OSM + derived-alley network
# ============================================================================
import json, pymupdf as fz
from PIL import Image
from shapely.geometry import LineString, Point, Polygon
GM=pickle.load(open('mokpo/daeseong/walk_graph_alleys.pkl','rb'))
for u,v,d in GM.edges(data=True): d['t']=d['len']/1.1*(1.5 if d.get('steps') else 1.0)
nodes=np.array(list(GM.nodes())); kd=cKDTree(nodes)
def nn(x,y): return tuple(nodes[kd.query([x,y])[1]])
catch=site.buffer(1000)
H=bld[bld.geometry.centroid.within(catch)].copy(); H['use2']=H.USABILITY.astype(str).str[:2]; H=H[H.use2.isin(['01','02'])&(H.TOTALAREA>0)]
TEEN=678/4428
H['teens']=H.TOTALAREA/23.0*TEEN; H['elem']=H.teens*0.3; H['sec']=H.teens*0.6
H['node']=[nn(x,y) for x,y in zip(H.geometry.centroid.x,H.geometry.centroid.y)]
def school(nm,exact=False):
    s=bld[(bld.BLD_NM.fillna('')==nm) if exact else bld.BLD_NM.fillna('').str.contains(nm)]; c=s.geometry.union_all().convex_hull.centroid
    return dict(name=nm,node=nn(c.x,c.y),size=float(s.TOTALAREA.sum()),xy=(c.x,c.y))
ELEM=[school('목포중앙초'),school('대성초'),school('북교초'),school('산정초')]
SEC=[school('목포여자고'),school('정명여중'),school('홍일'),school('혜인'),school('덕인')]
flow={}
def assign(schools,col,beta=2.0):
    D={s['name']:nx.single_source_dijkstra(GM,s['node'],weight='t') for s in schools}
    for nd,val in H.groupby('node')[col].sum().items():
        w=np.array([s['size']*(max(D[s['name']][0].get(nd,np.inf),60.0))**-beta for s in schools])
        if w.sum()==0: continue
        w=w/w.sum()*val
        for s,f in zip(schools,w):
            path=D[s['name']][1].get(nd)
            if path is None or f<1e-4: continue
            for a,c in zip(path[:-1],path[1:]): k=frozenset([a,c]); flow[k]=flow.get(k,0)+f
assign(ELEM,'elem'); assign(SEC,'sec')
b=gpd.read_file('mokpo/daeseong/site_buildings.gpkg'); cp=b[b.cand].geometry.centroid; ckd=cKDTree(np.c_[cp.x,cp.y])
rows=[]
for u,v,d in GM.edges(data=True):
    mid=((u[0]+v[0])/2,(u[1]+v[1])/2)
    if not site.buffer(30).contains(Point(mid)): continue
    rows.append(dict(u=u,v=v,len=d['len'],flow=flow.get(frozenset([u,v]),0.0),vac=len(ckd.query_ball_point(mid,15+d['len']/2)),shared=d.get('shared',True),hw=d.get('hw','?'),geometry=LineString([u,v])))
E=gpd.GeoDataFrame(rows,crs=5186); E['vac_per100']=E.vac/np.maximum(E.len,20)*100
sm=(E.flow*E.len).sum()
print('site network km %.1f (alleys %.1f); student-km/day one way %.0f'%(E.len.sum()/1000,E[E.hw.isin(['alley','link'])].len.sum()/1000,sm/1000))
print('student-km on shared lanes %.0f%%; passing vacant candidates within 15 m %.0f%%; on derived alleys %.0f%%'%(100*(E.flow*E.len)[E.shared].sum()/sm,100*(E.flow*E.len)[E.vac>0].sum()/sm,100*(E.flow*E.len)[E.hw.isin(['alley','link'])].sum()/sm))
# team corridor: pink line only (exclude tag boxes by keeping thin, elongated components)
d=fz.open('INPUT/site_plan_source.pdf'); pix=d[14].get_pixmap(dpi=200,clip=fz.Rect(300,0,960,540)); im=np.array(Image.frombytes('RGB',(pix.width,pix.height),pix.samples)).astype(int)
R_,G_,B_=im[...,0],im[...,1],im[...,2]
pink=(R_>200)&(G_>140)&(G_<200)&(B_>160)&(B_<215)&(R_-G_>40)
lab,n=ndi.label(pink); keep=np.zeros_like(pink)
for i in range(1,n+1):
    yy,xx=np.where(lab==i)
    if len(yy)<300: continue
    h=yy.max()-yy.min()+1; w=xx.max()-xx.min()+1
    if max(h,w)/max(1,min(h,w))>3 or len(yy)>4000: keep|=lab==i
ys,xs=np.where(keep); print('corridor px',len(xs))
# georef (same landmarks as site boundary)
real={}
for k,nm in {'girls':'목포여자고','jm':'정명여중','jungang':'중앙초'}.items():
    s=bld[bld.BLD_NM.fillna('').str.contains(nm)]; c=s.geometry.union_all().convex_hull.centroid; real[k]=(c.x,c.y)
s=bld[bld.BLD_NM.fillna('')=='목포 산정동 가톨릭 성지']; c=s.geometry.union_all().convex_hull.centroid; real['shrine']=(c.x,c.y)
px={'girls':(1016,823),'jm':(690,1195),'jungang':(1211,1240),'shrine':(1053,238)}
Am=[];Bm=[]
for k in px:
    x,y=px[k]; y=-y; Am+=[[x,-y,1,0],[y,x,0,1]]; Bm+=list(real[k])
a,bb,tx,ty=np.linalg.lstsq(np.array(Am,float),np.array(Bm,float),rcond=None)[0]
def tr(x,y): y=-y; return a*x-bb*y+tx, bb*x+a*y+ty
P=np.array([tr(x,y) for x,y in zip(xs[::4],ys[::4])]); pkd=cKDTree(P)
E['near_team']=[pkd.query(((l.coords[0][0]+l.coords[1][0])/2,(l.coords[0][1]+l.coords[1][1])/2))[0]<20 for l in E.geometry]
print('team corridor length in network %.0f m'%E[E.near_team].len.sum())
topq=E[E.flow>=E.flow.quantile(0.9)]
print('top-10%% flow: %.0f m, on team corridor %.0f%%'%(topq.len.sum(),100*topq[topq.near_team].len.sum()/topq.len.sum()))
print('mean flow team corridor %.0f vs rest %.0f'%(np.average(E[E.near_team].flow,weights=E[E.near_team].len),np.average(E[~E.near_team].flow,weights=E[~E.near_team].len)))
E['risk']=E.flow*E.vac_per100*np.where(E.shared,1.5,1.0)
print('top-20 risk segments on team corridor',int(E.sort_values('risk',ascending=False).head(20).near_team.sum()))
st=nn(143861,244092); shn=school('목포 산정동 가톨릭 성지',exact=True)['node']
pp=nx.shortest_path(GM,st,shn,weight='t'); pset=set(frozenset([u,v]) for u,v in zip(pp[:-1],pp[1:]))
E['pilgrim']=[frozenset([u,v]) in pset for u,v in zip(E.u,E.v)]
print('station→shrine %.0f m; in site %.0f m; on team corridor %.0f m; on top-10%% student streets %.0f m'%(sum(GM[u][v]['len'] for u,v in zip(pp[:-1],pp[1:])),E[E.pilgrim].len.sum(),E[E.pilgrim&E.near_team].len.sum(),E[E.pilgrim&E.index.isin(topq.index)].len.sum()))
E.drop(columns=['u','v']).to_file('mokpo/daeseong/streets_v2.gpkg',driver='GPKG')
gpd.GeoDataFrame(geometry=[LineString(pp)],crs=5186).to_file('mokpo/daeseong/pilgrim_v2.gpkg',driver='GPKG')
gpd.GeoDataFrame(geometry=gpd.points_from_xy(P[:,0],P[:,1]),crs=5186).to_file('mokpo/daeseong/team_corridor_v2.gpkg',driver='GPKG')
pickle.dump(dict(flow=flow,ELEM=ELEM,SEC=SEC),open('mokpo/daeseong/flows_v2.pkl','wb'))
# ============================================================================
# notebook cell 105: vworld 도로중심선 목포 부분 불러와 대상지와 겹쳐 보기
# ============================================================================
import geopandas as gpd, pandas as pd, os
W='mokpo/daeseong/'
rd=gpd.read_file('INPUT/mokpo_rdcl.shp',encoding='cp949').to_crs(5186)
site=gpd.read_file(W+'site.gpkg').to_crs(5186)
print(len(rd), rd.columns.tolist())
sb=site.geometry.iloc[0]
ins=rd[rd.intersects(sb.buffer(300))]
print('near site',len(ins))
print(ins['RDDV'].value_counts())
print(ins['RVWD'].describe())
print((ins.clip(sb).length.groupby(ins['RDDV']).sum()/1000).round(2))
rd.to_file(W+'vworld_rdcl.gpkg')
# ============================================================================
# notebook cell 107: 대상지 안 OSM과 브이월드 도로망 길이·폭 비교, 확인 그림
# ============================================================================
import geopandas as gpd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W='mokpo/daeseong/'
rd=gpd.read_file(W+'vworld_rdcl.gpkg'); site=gpd.read_file(W+'site.gpkg').to_crs(5186); sb=site.geometry.iloc[0]
st=gpd.read_file(W+'streets_v2.gpkg').to_crs(5186); bl=gpd.read_file(W+'site_buildings.gpkg').to_crs(5186)
rin=rd.clip(sb); oin=st.clip(sb)
print('vworld km',round(rin.length.sum()/1000,2),'OSM km',round(oin.length.sum()/1000,2))
print('width bins km', (rin.length.groupby(pd.cut(rin.RVWD,[0,2,3,4,6,8,50])).sum()/1000).round(2).to_dict() if 'pd' in dir() else '')
import pandas as pd
print((rin.length.groupby(pd.cut(rin.RVWD,[0,2,3,4,6,8,50])).sum()/1000).round(2))
fig,ax=plt.subplots(1,2,figsize=(12,6))
for a,g,t in [(ax[0],oin,'OSM'),(ax[1],rin,'vworld 도로중심선')]:
    bl.plot(ax=a,color='#ddd'); gpd.GeoSeries([sb.boundary]).plot(ax=a,color='r',lw=.8)
    g.plot(ax=a,color='#2E5F7F',lw=.8); a.set_axis_off(); a.set_title(t)
fig.savefig(W+'vworld_vs_osm.png',dpi=150,bbox_inches='tight'); plt.close(fig)
# ============================================================================
# notebook cell 119: 대상지 안 브이월드 + 바깥 OSM으로 보행망 다시 만들기
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from shapely.geometry import LineString, Point
from scipy.spatial import cKDTree
W='mokpo/daeseong/'
site=gpd.read_file(W+'site.gpkg').to_crs(5186).geometry.iloc[0]
G0=pickle.load(open(W+'walk_graph2.pkl','rb'))
rd=gpd.read_file(W+'vworld_rdcl.gpkg').to_crs(5186)
inner=site.buffer(15)
osm=[]
for u,v,d in G0.edges(data=True):
    ln=LineString([u,v])
    if not inner.contains(ln.interpolate(0.5,normalized=True)):
        osm.append(dict(geometry=ln,src='osm',hw=d['hw'],steps=d['steps'],shared=d['shared'],w=np.nan))
osm=gpd.GeoDataFrame(osm,crs=5186)
v=rd[rd.intersects(inner)].copy(); v['geometry']=v.geometry.intersection(inner)
v=v.explode(index_parts=False); v=v[v.geom_type=='LineString']
w=v.RVWD.fillna(4).values
v=gpd.GeoDataFrame(dict(geometry=v.geometry.values,src='vworld',hw=v.RDDV.values,steps=False,shared=(w>=2.5)&(w<8),w=w),crs=5186)
L=pd.concat([osm,v],ignore_index=True)
q=lambda p:(round(p[0],1),round(p[1],1))
G=nx.Graph()
for r in L.itertuples():
    c=[q(p) for p in r.geometry.coords]
    for a,b in zip(c[:-1],c[1:]):
        if a!=b: G.add_edge(a,b,len=float(np.hypot(a[0]-b[0],a[1]-b[1])),steps=bool(r.steps),shared=bool(r.shared),src=r.src,hw=r.hw,w=float(r.w) if r.w==r.w else np.nan)
# merge nodes within 1 m (union-find)
N=list(G.nodes()); kd=cKDTree(np.array(N)); par=list(range(len(N)))
def f(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for i,j in kd.query_pairs(1.0): par[f(i)]=f(j)
m={N[i]:N[f(i)] for i in range(len(N))}
H=nx.Graph()
for a,b,d in G.edges(data=True):
    A,B=m[a],m[b]
    if A!=B and not H.has_edge(A,B): H.add_edge(A,B,**d)
G=H
osmn=np.array([n for n in G.nodes() if any(G[n][k]['src']=='osm' for k in G[n])]); ko=cKDTree(osmn); add=0
for n in list(G.nodes()):
    if G.degree(n)==1 and all(G[n][k]['src']=='vworld' for k in G[n]) and site.boundary.distance(Point(n))<40:
        dd,j=ko.query(n)
        if dd<=30: G.add_edge(n,tuple(osmn[j]),len=float(max(dd,0.5)),steps=False,shared=False,src='link',hw='link',w=np.nan); add+=1
G=G.subgraph(max(nx.connected_components(G),key=len)).copy()
# elevation: nearest OSM-graph node elevation (DEM-smoothed earlier)
zn={};[zn.__setitem__(u,d['zu']) or zn.__setitem__(v_,d['zv']) for u,v_,d in G0.edges(data=True)]
P=np.array(list(zn.keys())); Z=np.array(list(zn.values())); kz=cKDTree(P)
nodes=list(G.nodes()); dd,ii=kz.query(np.array(nodes),k=4); wt=1/np.maximum(dd,1); zz=(Z[ii]*wt).sum(1)/wt.sum(1)
z=dict(zip(nodes,zz))
for a,b,d in G.edges(data=True): d['zu']=z[a]; d['zv']=z[b]
pickle.dump(G,open(W+'walk_graph3.pkl','wb'))
E=pd.DataFrame([(d['src'],d['len'],d['shared']) for *_,d in G.edges(data=True)],columns=['src','len','shared'])
print('nodes',G.number_of_nodes(),'edges',G.number_of_edges(),'links',add); print(E.groupby('src').len.sum().div(1000).round(2))
# ============================================================================
# notebook cell 121: 새 보행망으로 통학 흐름·노출 다시 계산
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from shapely.geometry import LineString, Point
from scipy.spatial import cKDTree
W='mokpo/daeseong/'
site=gpd.read_file(W+'site.gpkg').to_crs(5186).geometry.iloc[0]
G=pickle.load(open(W+'walk_graph3.pkl','rb')); F2=pickle.load(open(W+'flows_v2.pkl','rb'))
V_FLAT=0.9; TOB0=6*np.exp(-3.5*0.05)/3.6
def speed(i,st): v=6*np.exp(-3.5*abs(i+0.05))/3.6*(V_FLAT/TOB0); return v*0.5 if st else v
DG=nx.DiGraph()
for u,v,d in G.edges(data=True):
    for a,c,za,zc in [(u,v,d['zu'],d['zv']),(v,u,d['zv'],d['zu'])]:
        DG.add_edge(a,c,t=d['len']/speed((zc-za)/max(d['len'],1),d['steps']))
RG=DG.reverse(copy=True)
nodes=list(G.nodes()); NA=np.array(nodes); kd=cKDTree(NA)
# vworld dangle check inside site
dang=sum(1 for n in nodes if G.degree(n)==1 and site.contains(Point(n)))
# homes
B=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
B=B[B.geometry.centroid.distance(site)<=1000]
us=B.USABILITY.astype(str)
H=B[us.str.startswith('01')|us.str.startswith('02')].copy()
H['teens']=H.TOTALAREA.fillna(0)/23*678/4428
c=H.geometry.centroid; H['node']=[nodes[j] for j in kd.query(np.c_[c.x,c.y])[1]]
dem=H.groupby('node').teens.sum()
print('homes',len(H),'teens',round(H.teens.sum()))
flow={}
def add(a,b,x):
    k=frozenset((a,b)); flow[k]=flow.get(k,0)+x
for group,share in [(F2['ELEM'],0.30),(F2['SEC'],0.60)]:
    sn=[nodes[kd.query(s['xy'])[1]] for s in group]
    trees=[nx.dijkstra_predecessor_and_distance(RG,s,weight='t') for s in sn]
    T=np.array([[max(tr[1].get(n,np.inf),60) for tr in trees] for n in dem.index])
    A=np.array([s['size'] for s in group]); U=A/T**2; P=U/U.sum(1,keepdims=True)
    for k,(pred,dist) in enumerate(trees):
        load=pd.Series(dem.values*share*P[:,k],index=dem.index)
        acc={}
        for n,x in load.items(): acc[n]=acc.get(n,0)+x
        # push loads toward the school, farthest first
        order=sorted([n for n in dist],key=lambda n:-dist[n])
        for n in order:
            x=acc.get(n,0)
            if x>0 and pred[n]:
                p=pred[n][0]; add(n,p,x); acc[p]=acc.get(p,0)+x
# edges table
rows=[]
for u,v,d in G.edges(data=True):
    rows.append(dict(geometry=LineString([u,v]),len=d['len'],src=d['src'],shared=d['shared'],w=d['w'],flow=flow.get(frozenset((u,v)),0)))
E=gpd.GeoDataFrame(rows,crs=5186)
E['in_site']=E.geometry.centroid.within(site)
# vacancy candidates
S=gpd.read_file(W+'site_buildings.gpkg').to_crs(5186)
yr=pd.to_numeric(S.USEAPR_DAY.astype(str).str[:4],errors='coerce')
S['cand']=S.USABILITY.astype(str).str.startswith('01')&(2026-yr>=40)&(S.TOTALAREA<100)
C=S[S.cand]; cv=cKDTree(np.c_[C.geometry.centroid.x,C.geometry.centroid.y])
mid=np.c_[E.geometry.centroid.x,E.geometry.centroid.y]
E['vac']=[len(x) for x in cv.query_ball_point(mid,15)]
E['vac_per100']=E.vac/np.maximum(E.len,1)*100
team=gpd.read_file(W+'team_corridor_v2.gpkg').to_crs(5186); tp=team.geometry.union_all()
E['near_team']=E.geometry.distance(tp)<=15
E.to_file(W+'streets_v3.gpkg'); pickle.dump(dict(flow=flow,cand_idx=C.index.tolist()),open(W+'flows_v3.pkl','wb'))
s=E[E.in_site]; sk=(s.flow*s.len)
print('dangles in site',dang,'cands',len(C))
print('site student-km',round(sk.sum()/1000,1),'shared %',round(100*sk[s.shared].sum()/sk.sum(),1),
      'pass vacancy %',round(100*sk[s.vac>0].sum()/sk.sum(),1),'narrow<2.5m %',round(100*sk[(s.src=='vworld')&(s.w<2.5)].sum()/sk.sum(),1))
print('corridor mean flow',round(np.average(s[s.near_team].flow,weights=s[s.near_team].len)),'other',round(np.average(s[~s.near_team].flow,weights=s[~s.near_team].len)))
# ============================================================================
# notebook cell 89: Street-level exposure: student flow, vacant-house frontage, shared lanes; compare top corridor with the team's pink corridor and the station–shrine route
# ============================================================================
cand_pts=b[b.cand].geometry.centroid
ckd=cKDTree(np.c_[cand_pts.x,cand_pts.y])
rows=[]
for u,v,d in G.edges(data=True):
    f=flow.get(frozenset([u,v]),0.0)
    mid=((u[0]+v[0])/2,(u[1]+v[1])/2)
    if not site.buffer(30).contains(Point(mid)): continue
    ln=LineString([u,v]); n_=len(ckd.query_ball_point(mid,max(15,d['len']/2+15)))
    rows.append(dict(u=u,v=v,len=d['len'],flow=f,vac=n_,shared=d['shared'],hw=d['hw'],geometry=ln))
E=gpd.GeoDataFrame(rows,crs=5186)
E['vac_per100']=E.vac/np.maximum(E.len,20)*100
sm=(E.flow*E.len).sum()
print('site streets km %.1f; student-km per day (one way) %.0f'%(E.len.sum()/1000,sm/1000))
print('share of student-km on shared lanes (no sidewalk): %.0f%%'%(100*(E.flow*E.len)[E.shared].sum()/sm))
print('share of student-km passing >=1 vacant-house candidate within 15 m: %.0f%%'%(100*(E.flow*E.len)[E.vac>0].sum()/sm))
E['risk']=E.flow*E.vac_per100*np.where(E.shared,1.5,1.0)
# team corridor (pink) from plan image
pink=(r>200)&(g>140)&(g<200)&(b_>160)&(b_<215)&(r-g>40)
ys,xs=np.where(pink); print('pink px',len(xs))
P=np.array([tr(x,y) for x,y in zip(xs[::5],ys[::5])]); pkd=cKDTree(P)
E['near_team']=[pkd.query(((l.coords[0][0]+l.coords[1][0])/2,(l.coords[0][1]+l.coords[1][1])/2))[0]<25 for l in E.geometry]
top=E.sort_values('flow',ascending=False); cum=(top.flow*top.len).cumsum()/sm
topq=top[top.flow>=top.flow.quantile(0.9)]
print('team corridor length in network %.0f m'%E[E.near_team].len.sum())
print('top-10%% flow streets: %.0f m, of which on team corridor %.0f%%'%(topq.len.sum(),100*topq[topq.near_team].len.sum()/topq.len.sum()))
print('mean flow on team corridor %.0f vs other site streets %.0f'%(np.average(E[E.near_team].flow,weights=E[E.near_team].len),np.average(E[~E.near_team].flow,weights=E[~E.near_team].len)))
rk=E.sort_values('risk',ascending=False); print('top-risk streets on team corridor (top 20 by risk):',int(rk.head(20).near_team.sum()))
# station -> shrine
st=nn(143861,244092); sh=school('목포 산정동 가톨릭 성지',exact=True)['node']
pp=nx.shortest_path(G,st,sh,weight='t'); pl=sum(G[a][c]['len'] for a,c in zip(pp[:-1],pp[1:]))
pset=set(frozenset([a,c]) for a,c in zip(pp[:-1],pp[1:]))
E['pilgrim']=[frozenset([u,v]) in pset for u,v in zip(E.u,E.v)]
print('station→shrine walk %.0f m; length inside site %.0f m; shared with team corridor %.0f m; with top-10%% student streets %.0f m'%(pl,E[E.pilgrim].len.sum(),E[E.pilgrim&E.near_team].len.sum(),E[E.pilgrim&E.index.isin(topq.index)].len.sum()))
E.drop(columns=['u','v']).to_file('mokpo/daeseong/streets.gpkg',driver='GPKG')
gpd.GeoDataFrame(geometry=[LineString(pp)],crs=5186).to_file('mokpo/daeseong/pilgrim.gpkg',driver='GPKG')
gpd.GeoDataFrame(geometry=gpd.points_from_xy(P[:,0],P[:,1]),crs=5186).to_file('mokpo/daeseong/team_corridor_pts.gpkg',driver='GPKG')
# ============================================================================
# notebook cell 125: 마스터플랜의 팀 회랑과 1-1~1-5 위치를 좌표로 옮기기
# ============================================================================
import numpy as np, geopandas as gpd, pandas as pd
from shapely.geometry import LineString, Point
W='mokpo/daeseong/'
B=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
def cen(pat):
    s=B[B.BLD_NM.fillna('').str.contains(pat)]; print(pat,s.BLD_NM.unique()[:5]); c=s.geometry.union_all().convex_hull.centroid; return c.x,c.y
real={'girls':cen('목포여자고'),'jm':cen('정명여'),'jungang':cen('목포중앙초'),'shrine':cen('가톨릭 성지')}
pix={'girls':(1016,823),'jm':(690,1195),'jungang':(1211,1240),'shrine':(1053,238)}
A=[];bv=[]
for k in pix:
    x,y=pix[k]; y=-y; X,Y=real[k]
    A+=[[x,-y,1,0],[y,x,0,1]]; bv+=[X,Y]
a,bb,tx,ty=np.linalg.lstsq(np.array(A,float),np.array(bv),rcond=None)[0]
def tr(x,y): y=-y; return a*x-bb*y+tx, bb*x+a*y+ty
res=[np.hypot(*(np.array(tr(*pix[k]))-real[k])) for k in pix]; print('scale m/px',np.hypot(a,bb),'resid',np.round(res,1))
s=1834/1400
north=[(518,205),(545,225),(540,300),(530,370),(538,450),(548,545)]
south=[(642,728),(668,800),(690,850),(712,890),(735,930),(742,980),(725,1040),(690,1080)]
tags={'1-1':(765,790),'1-2':(675,758),'1-3':(625,812),'1-4':(725,848),'1-5':(625,752)}
cor=[LineString([tr(x*s,y*s) for x,y in p]) for p in (north,south)]
T=gpd.GeoDataFrame(dict(part=['north','south']),geometry=cor,crs=5186); T.to_file(W+'team_corridor_v3.gpkg')
P=gpd.GeoDataFrame(dict(tag=list(tags)),geometry=[Point(tr(x*s,y*s)) for x,y in tags.values()],crs=5186); P.to_file(W+'team_hubs.gpkg')
print('corridor m',T.length.round().tolist())
# ============================================================================
# notebook cell 127: 팀 회랑·순례길 비교, 위험 구간, 교육거점 5곳 선정
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from shapely.geometry import LineString, Point
from scipy.spatial import cKDTree
W='mokpo/daeseong/'
site=gpd.read_file(W+'site.gpkg').to_crs(5186).geometry.iloc[0]
G=pickle.load(open(W+'walk_graph3.pkl','rb')); E=gpd.read_file(W+'streets_v3.gpkg')
nodes=list(G.nodes()); kd=cKDTree(np.array(nodes))
T=gpd.read_file(W+'team_corridor_v3.gpkg'); TH=gpd.read_file(W+'team_hubs.gpkg')
def route(pts):
    ns=[nodes[kd.query(p)[1]] for p in pts]; path=[ns[0]]
    for a,b in zip(ns[:-1],ns[1:]): path+=nx.shortest_path(G,a,b,weight='len')[1:]
    return path
cor_edges=set()
for g in T.geometry:
    pts=[g.interpolate(d) for d in np.linspace(0,g.length,6)]
    p=route([(q.x,q.y) for q in pts]); cor_edges|={frozenset(e) for e in zip(p[:-1],p[1:])}
key=[frozenset((tuple(np.round(c[0],1)),tuple(np.round(c[1],1)))) for c in (list(g.coords) for g in E.geometry)]
E['team']=[k in cor_edges for k in key]
# pilgrim path station->shrine
B=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
def cen(p): c=B[B.BLD_NM.fillna('').str.contains(p)].geometry.union_all().convex_hull.centroid; return (c.x,c.y)
st=cen('목포역'); sh=cen('가톨릭 성지')
pp=route([st,sh]); pe={frozenset(e) for e in zip(pp[:-1],pp[1:])}
E['pilgrim']=[k in pe for k in key]
s=E[E.within(site.buffer(5))|E.geometry.centroid.within(site)].copy()
sk=s.flow*s.len
print('team corridor len m',round(s[s.team].len.sum()),'mean flow on it',round(np.average(s[s.team].flow,weights=s[s.team].len)),
      'site other',round(np.average(s[~s.team].flow,weights=s[~s.team].len)))
print('top-decile flow threshold',round(s.flow.quantile(.9)),'share of corridor length in top decile',round(100*s[s.team&(s.flow>=s.flow.quantile(.9))].len.sum()/s[s.team].len.sum()))
print('pilgrim len m',round(sum(G[a][b]['len'] for a,b in zip(pp[:-1],pp[1:]))),'overlap with team m',round(E[E.pilgrim&E.team].len.sum()))
# risk streets
s['risk']=s.flow*s.shared*(s.vac_per100)
top=s.sort_values('risk',ascending=False).head(20)
print('top20 risk on team corridor',int(top.team.sum()),'on pilgrim',int(top.pilgrim.sum()))
# hubs: candidates
S=gpd.read_file(W+'site_buildings.gpkg').to_crs(5186)
yr=pd.to_numeric(S.USEAPR_DAY.astype(str).str[:4],errors='coerce')
C=S[S.USABILITY.astype(str).str.startswith('01')&(2026-yr>=40)&(S.TOTALAREA<100)].copy()
sidx=s.sindex
def score(geom):
    near=s.iloc[list(sidx.query(geom.buffer(20)))]; near=near[near.distance(geom)<=20]
    return near.flow.max() if len(near) else 0
C['score']=[score(g) for g in C.geometry]
C=C.sort_values('score',ascending=False); pick=[]
for i,r in C.iterrows():
    if all(r.geometry.centroid.distance(C.loc[j].geometry.centroid)>=100 for j in pick): pick.append(i)
    if len(pick)==5: break
H=C.loc[pick]; print('our 5 hubs students/day passing',H.score.round().tolist())
TH['score']=[score(g) for g in TH.geometry]
pct=lambda x:round(100*(C.score<x).mean())
print('team hubs',dict(zip(TH.tag,TH.score.round())),'percentile among candidates',[pct(x) for x in TH.score])
print('candidates median',round(C.score.median()),'max',round(C.score.max()))
E.to_file(W+'streets_v3.gpkg'); H.to_file(W+'hubs_v3.gpkg'); TH.to_file(W+'team_hubs.gpkg')
pickle.dump(dict(pilgrim=pp,station=st,shrine=sh),open(W+'pilgrim_v3.pkl','wb'))
# ============================================================================
# notebook cell 151: 맞춘 회랑으로 비교 수치 다시 내기
# ============================================================================
import pickle, networkx as nx, pandas as pd
from shapely.geometry import LineString
G=pickle.load(open(W+'walk_graph3.pkl','rb')); E=gpd.read_file(W+'streets_v3.gpkg')
nodes=list(G.nodes()); from scipy.spatial import cKDTree; kdn=cKDTree(np.array(nodes))
T=gpd.read_file(W+'team_corridor_v4.gpkg'); TH=gpd.read_file(W+'team_hubs_v4.gpkg')
def route(pts):
    ns=[nodes[kdn.query(p)[1]] for p in pts]; path=[ns[0]]
    for a,b in zip(ns[:-1],ns[1:]): path+=nx.shortest_path(G,a,b,weight='len')[1:]
    return path
ce=set(); plen=[]
for g in T.geometry:
    p=route([g.interpolate(d).coords[0] for d in np.linspace(0,g.length,8)])
    ce|={frozenset(e) for e in zip(p[:-1],p[1:])}; plen.append(sum(G[a][b]['len'] for a,b in zip(p[:-1],p[1:])))
key=[frozenset((tuple(np.round(c[0],1)),tuple(np.round(c[1],1)))) for c in (list(g.coords) for g in E.geometry)]
E['team']=[k in ce for k in key]
s=E[E.geometry.centroid.within(site)].copy()
print('drawn m',T.length.round().tolist(),'routed m',np.round(plen))
print('team corridor mean flow',round(np.average(s[s.team].flow,weights=s[s.team].len)),'site other',round(np.average(s[~s.team].flow,weights=s[~s.team].len)))
q90=s.flow.quantile(.9); print('corridor length in site top-10% flow streets %',round(100*s[s.team&(s.flow>=q90)].len.sum()/s[s.team].len.sum()))
print('corridor shared-lane % of length',round(100*s[s.team&s.shared].len.sum()/s[s.team].len.sum()),'site',round(100*s[s.shared].len.sum()/s.len.sum()))
s['risk']=s.flow*s.shared*s.vac_per100; top=s.sort_values('risk',ascending=False).head(20)
print('top20 risk on corridor',int(top.team.sum()))
Sb=gpd.read_file(W+'site_buildings.gpkg').to_crs(5186); yr=pd.to_numeric(Sb.USEAPR_DAY.astype(str).str[:4],errors='coerce')
C=Sb[Sb.USABILITY.astype(str).str.startswith('01')&(2026-yr>=40)&(Sb.TOTALAREA<100)].copy(); sidx=s.sindex
def score(geom):
    near=s.iloc[list(sidx.query(geom.buffer(20)))]; near=near[near.distance(geom)<=20]; return near.flow.max() if len(near) else 0
C['score']=[score(g) for g in C.geometry]; TH['score']=[score(g) for g in TH.geometry]
pct=lambda x:round(100*(C.score>=x).mean(),1)
print('team hubs',dict(zip(TH.tag,TH.score.round())),'top-% rank',[pct(x) for x in TH.score])
H=gpd.read_file(W+'hubs_v3.gpkg'); print('our hubs',H.score.round().tolist(), 'dist to nearest team hub m',[round(TH.distance(g).min()) for g in H.geometry])
E.to_file(W+'streets_v4.gpkg'); TH.to_file(W+'team_hubs_v4.gpkg')
pp=pickle.load(open(W+'pilgrim_v3.pkl','rb'))['pilgrim']
fig,ax=plt.subplots(figsize=(8,8)); Sb.plot(ax=ax,color='#e3e3e3',lw=0)
from matplotlib.collections import LineCollection
e=E[E.flow>0]; ax.add_collection(LineCollection([list(g.coords) for g in e.geometry],linewidths=0.3+e.flow.values/120,colors='#9fb8c8'))
E[E.team].plot(ax=ax,color='#e07aa8',lw=3,alpha=.85); gpd.GeoSeries([LineString(pp)]).plot(ax=ax,color='#e0892b',lw=1.5)
H.centroid.plot(ax=ax,color='#2E5F7F',markersize=40,marker='s'); TH.plot(ax=ax,color='#5b3f8c',markersize=30)
for r in TH.itertuples(): ax.annotate(r.tag,(r.geometry.x,r.geometry.y),fontsize=7,xytext=(3,3),textcoords='offset points')
gpd.GeoSeries([site.boundary]).plot(ax=ax,color='#8b1e1e',lw=.8,ls='-.')
x0,y0,x1,y1=site.buffer(60).bounds; ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_aspect('equal'); ax.set_axis_off()
fig.savefig(W+'compare_check_v4.png',dpi=150); plt.close(fig)
# ============================================================================
# notebook cell 154: 빈집 후보 436곳에서 각 주택까지 도보 시간 행렬 계산
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
W='mokpo/daeseong/'
site=gpd.read_file(W+'site.gpkg').to_crs(5186).geometry.iloc[0]
G=pickle.load(open(W+'walk_graph3.pkl','rb')); nodes=list(G.nodes()); kd=cKDTree(np.array(nodes))
TOB0=6*np.exp(-3.5*0.05)/3.6
def mk(vflat):
    DG=nx.DiGraph()
    for u,v,d in G.edges(data=True):
        for a,c,za,zc in [(u,v,d['zu'],d['zv']),(v,u,d['zv'],d['zu'])]:
            i=(zc-za)/max(d['len'],1); s=6*np.exp(-3.5*abs(i+0.05))/3.6*(vflat/TOB0)
            DG.add_edge(a,c,t=d['len']/(s*0.5 if d['steps'] else s))
    return DG.reverse(copy=True)
R_teen=mk(1.2); R_old=mk(0.9)   # flat walking speed: teens 1.2 m/s, older adults 0.9 m/s
B=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
us=B.USABILITY.astype(str); H=B[(us.str.startswith('01')|us.str.startswith('02'))&B.geometry.centroid.within(site)].copy()
H['pop']=H.TOTALAREA.fillna(0)/23; H['teen']=H['pop']*678/4428; H['old']=H['pop']*0.243
c=H.geometry.centroid; H['node']=[nodes[j] for j in kd.query(np.c_[c.x,c.y])[1]]
print('site residents est',round(H['pop'].sum()),'teens',round(H.teen.sum()),'65+',round(H.old.sum()))
S=gpd.read_file(W+'site_buildings.gpkg').to_crs(5186); yr=pd.to_numeric(S.USEAPR_DAY.astype(str).str[:4],errors='coerce')
C=S[S.USABILITY.astype(str).str.startswith('01')&(2026-yr>=40)&(S.TOTALAREA<100)].copy()
cc=C.geometry.centroid; C['node']=[nodes[j] for j in kd.query(np.c_[cc.x,cc.y])[1]]
# time from every candidate to every home (teen & old), within 15 min
hn=H.node.values
def tmat(R):
    M=np.full((len(C),len(H)),np.inf)
    for i,n in enumerate(C.node):
        d=nx.single_source_dijkstra_path_length(R.reverse(copy=False),n,cutoff=900,weight='t')  # hub -> homes? use homes->hub: dist on G from home to hub = reverse
        M[i]=[d.get(x,np.inf) for x in hn]
    return M
# homes->hub time = shortest path on forward graph home->hub = on reverse graph hub->home
def tmat2(R):
    M=np.full((len(C),len(H)),np.inf)
    for i,n in enumerate(C.node):
        d=nx.single_source_dijkstra_path_length(R,n,cutoff=900,weight='t'); M[i]=[d.get(x,np.inf) for x in hn]
    return M
Mt=tmat2(R_teen); Mo=tmat2(R_old)
np.save(W+'prox_Mt.npy',Mt); np.save(W+'prox_Mo.npy',Mo); C.to_file(W+'cands.gpkg'); H.to_file(W+'homes_site.gpkg')
print('done',Mt.shape, np.isfinite(Mt).mean().round(3))
# ============================================================================
# notebook cell 156: 거점 배치안 4개의 도보 5·10분 권역 비교
# ============================================================================
import numpy as np, geopandas as gpd, pandas as pd
W='mokpo/daeseong/'
Mt=np.load(W+'prox_Mt.npy'); Mo=np.load(W+'prox_Mo.npy'); C=gpd.read_file(W+'cands.gpkg'); H=gpd.read_file(W+'homes_site.gpkg')
E=gpd.read_file(W+'streets_v4.gpkg'); site=gpd.read_file(W+'site.gpkg').to_crs(5186).geometry.iloc[0]
s=E[E.geometry.centroid.within(site)]; sidx=s.sindex
def score(g):
    near=s.iloc[list(sidx.query(g.buffer(20)))]; near=near[near.distance(g)<=20]; return near.flow.max() if len(near) else 0
C['flow']=[score(g) for g in C.geometry]
te,ol=H.teen.values,H.old.values; Tt,To=te.sum(),ol.sum()
def cov(idx,m=5):
    at=(Mt[idx].min(0)<=m*60); ao=(Mo[idx].min(0)<=m*60)
    return 100*te[at].sum()/Tt, 100*ol[ao].sum()/To
TH=gpd.read_file(W+'team_hubs_v4.gpkg'); cen=C.geometry.centroid
team=[int(cen.distance(p).idxmin()) for p in TH.geometry]; print('team snap m',[round(cen.distance(p).min()) for p in TH.geometry])
HB=gpd.read_file(W+'hubs_v3.gpkg'); flowpick=[int(cen.distance(g.centroid).idxmin()) for g in HB.geometry]
def greedy(start,k,m=5):
    sel=list(start)
    while len(sel)<k:
        best=None
        for i in range(len(C)):
            if i in sel: continue
            at=(Mt[sel+[i]].min(0)<=m*60); ao=(Mo[sel+[i]].min(0)<=m*60)
            v=te[at].sum()/Tt+ol[ao].sum()/To
            if best is None or v>best[0]: best=(v,i)
        sel.append(best[1])
    return sel
cover=greedy([],5); mix=greedy([team[0],team[1],team[4]],5)
rows=[]
for nm,idx in [('팀안 1-1~1-5',team),('통학흐름안',flowpick),('근접성 최적안',cover),('팀 회랑 3곳+근접성 2곳',mix)]:
    t5,o5=cov(idx,5); t10,o10=cov(idx,10)
    rows.append(dict(안=nm,teen5=round(t5),old5=round(o5),teen10=round(t10),old10=round(o10),flow=round(C.flow.iloc[idx].mean()),spread_m=round(np.mean([cen.iloc[i].distance(cen.iloc[j]) for i in idx for j in idx if i<j]))))
R=pd.DataFrame(rows); print(R.to_string())
pd.to_pickle(dict(team=team,flow=flowpick,cover=cover,mix=mix,table=R),W+'prox_scen.pkl')
C.to_file(W+'cands.gpkg')
# ============================================================================
# notebook cell 158: 등교 시각 분포로 회랑의 분 단위 통행량과 서비스수준 계산
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
from scipy.stats import norm
W='mokpo/daeseong/'
site=gpd.read_file(W+'site.gpkg').to_crs(5186).geometry.iloc[0]
G=pickle.load(open(W+'walk_graph3.pkl','rb')); F2=pickle.load(open(W+'flows_v2.pkl','rb'))
nodes=list(G.nodes()); kd=cKDTree(np.array(nodes))
V_FLAT=0.9; TOB0=6*np.exp(-3.5*0.05)/3.6
DG=nx.DiGraph()
for u,v,d in G.edges(data=True):
    for a,c,za,zc in [(u,v,d['zu'],d['zv']),(v,u,d['zv'],d['zu'])]:
        i=(zc-za)/max(d['len'],1); sp=6*np.exp(-3.5*abs(i+0.05))/3.6*(V_FLAT/TOB0)
        DG.add_edge(a,c,t=d['len']/(sp*0.5 if d['steps'] else sp))
RG=DG.reverse(copy=True)
B=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
B=B[B.geometry.centroid.distance(site)<=1000]; us=B.USABILITY.astype(str)
Hh=B[us.str.startswith('01')|us.str.startswith('02')].copy(); Hh['teens']=Hh.TOTALAREA.fillna(0)/23*678/4428
c=Hh.geometry.centroid; Hh['node']=[nodes[j] for j in kd.query(np.c_[c.x,c.y])[1]]; dem=Hh.groupby('node').teens.sum()
E=gpd.read_file(W+'streets_v4.gpkg')
key=[frozenset((tuple(np.round(cc[0],1)),tuple(np.round(cc[1],1)))) for cc in (list(g.coords) for g in E.geometry)]
team_keys={k for k,t in zip(key,E.team) if t}
# arrival assumptions: elementary arrive mean 08:30 sd 8 min; secondary mean 08:10 sd 8 min
t_axis=np.arange(7*60+20,9*60+1)  # minutes
prof={k:np.zeros(len(t_axis)) for k in team_keys}; tot=0
for group,share,mu in [(F2['ELEM'],0.30,8*60+30),(F2['SEC'],0.60,8*60+10)]:
    sn=[nodes[kd.query(s['xy'])[1]] for s in group]
    trees=[nx.dijkstra_predecessor_and_distance(RG,s,weight='t') for s in sn]
    T=np.array([[max(tr[1].get(n,np.inf),60) for tr in trees] for n in dem.index])
    A=np.array([s['size'] for s in group]); U=A/T**2; P=U/U.sum(1,keepdims=True)
    for k,(pred,dist) in enumerate(trees):
        acc=dict(zip(dem.index,dem.values*share*P[:,k]))
        for n in sorted(dist,key=lambda n:-dist[n]):
            x=acc.get(n,0)
            if x>0 and pred[n]:
                p=pred[n][0]; e=frozenset((n,p)); acc[p]=acc.get(p,0)+x
                if e in prof:
                    # passes node n at arrival - dist[n]
                    prof[e]+=x*norm.pdf(t_axis, mu-dist[n]/60, 8)
P=pd.DataFrame(prof,index=t_axis)
Ek=dict(zip(key,range(len(E))))
peak=P.max(); worst=peak.idxmax(); w=E.iloc[Ek[worst]]
daily=P.sum()
print('corridor edges',P.shape[1],'max daily on an edge',round(daily.max()),'peak min flow (students/min)',round(peak.max(),1),'at',f"{int(P[worst].idxmax()//60)}:{int(P[worst].idxmax()%60):02d}")
print('that edge width m',w.w,'shared',w.shared)
# peak 5-min share
tot_daily=daily[worst]; win=P[worst].rolling(5).sum().max(); print('busiest 5-min share %',round(100*win/tot_daily))
# LOS (HCM 2010 walkway, p/min/m): A<=16,B<=23,C<=33,D<=49,E<=75
def los(q):
    for L,th in zip('ABCDE',[16,23,33,49,75]):
        if q<=th: return L
    return 'F'
for nm,width in [('차와 공유: 길가 유효폭 1.0 m',1.0),('차와 공유: 유효폭 1.5 m',1.5),('보행 전용: 전체 폭',w.w if w.w==w.w else 4)]:
    q=peak.max()/width; print(nm,'flow',round(q,1),'p/min/m LOS',los(q))
# along-corridor profile of all edges at peak minute
pickle.dump(dict(P=P,worst=worst),open(W+'peak_profile.pkl','wb'))
print('corridor edges widths', E[E.team].w.describe().round(1).to_dict())
# ============================================================================
# notebook cell 161: 대상지 합성 인구(가구·연령) 생성과 목표 비율 맞추기
# ============================================================================
import numpy as np, pandas as pd, geopandas as gpd
WD='mokpo/daeseong/'
H=gpd.read_file(WD+'homes_site.gpkg')
yr=pd.to_numeric(H.USEAPR_DAY.astype(str).str[:4],errors='coerce').fillna(1985); H['age_b']=2026-yr
H['det']=H.USABILITY.astype(str).str.startswith('01')
rng=np.random.default_rng(7)
# households per building: detached 1 per ~85 m2 (min 1), multi-unit ~60 m2 per unit
H['n_hh']=np.where(H.det,np.maximum(1,np.round(H.TOTALAREA/85)),np.maximum(1,np.round(H.TOTALAREA/60))).astype(int)
# household size: 1+Poisson(0.92) -> mean 1.92 (Daeseong-dong register 2025: 4,518 people, 2,353 households)
# household types: S = older (all members 65+), F = family with child 10-19, A = working-age adults only
# prior odds by building: older, smaller, detached -> more S
def priors(r):
    s=0.25+0.35*(r.age_b>=40)+0.15*(r.det)-0.10*(r.TOTALAREA>150)
    f=0.20+0.10*(not r.det)-0.05*(r.age_b>=40)
    return np.clip([s,f,1-s-f],0.05,1)
P0=np.array([priors(r) for r in H.itertuples()]); P0/=P0.sum(1,keepdims=True)
age_bins=['10s','20s','30s','40s','50s','60s','70s','80s','90s']; pyr=np.load('INPUT/age_pyramid.npy')  # [REDACTED in this copy] 9 age-band counts from the studio team's material; not published
target_old=0.243; target_teen=pyr[0]
def synth(w):
    P=P0*w; P/=P.sum(1,keepdims=True); persons=[]
    for i,r in enumerate(H.itertuples()):
        for h in range(r.n_hh):
            t=rng.choice(3,p=P[i]); n=1+rng.poisson(0.92)
            if t==0: ages=rng.choice([65,72,82,92],size=min(n,2),p=[.25,.45,.25,.05])
            elif t==1:
                n=max(n,2); ages=[rng.choice([38,45,52])]+[15]*rng.integers(1,min(n,3)) + [rng.choice([38,45,52])]*(n-1-0>1)
                ages=list(ages)[:max(n,2)]
            else: ages=rng.choice([25,35,45,55,62],size=n,p=[.17,.18,.25,.25,.15])
            for a in ages: persons.append((i,h,t,a))
    return pd.DataFrame(persons,columns=['home','hh','type','age'])
w=np.ones(3)
for it in range(8):
    Pp=synth(w); o=(Pp.age>=65).mean(); te=((Pp.age>=10)&(Pp.age<20)).mean()
    w[0]*=target_old/o; w[1]*=target_teen/te; w/=w.sum()
Pp=synth(w); hh=Pp.groupby(['home','hh']).size()
print('persons',len(Pp),'households',len(hh),'mean size',round(hh.mean(),2),'65+ %',round(100*(Pp.age>=65).mean(),1),'10-19 %',round(100*((Pp.age>=10)&(Pp.age<20)).mean(),1))
one=hh[hh==1]; old1=Pp.groupby(['home','hh']).age.max()[one.index]
print('1-person share %',round(100*len(one)/len(hh),1),'older living alone',int((old1>=65).sum()))
H['syn_old']=Pp[Pp.age>=65].groupby('home').size().reindex(range(len(H)),fill_value=0).values
H['syn_teen']=Pp[(Pp.age>=10)&(Pp.age<20)].groupby('home').size().reindex(range(len(H)),fill_value=0).values
alone=Pp.groupby(['home','hh']).agg(n=('age','size'),mx=('age','max')).reset_index(); alone=alone[(alone.n==1)&(alone.mx>=65)]
H['syn_alone']=alone.groupby('home').size().reindex(range(len(H)),fill_value=0).values
H['syn_pop']=Pp.groupby('home').size().reindex(range(len(H)),fill_value=0).values
# correlation check vs old uniform-share estimate
print('corr old vs uniform',round(np.corrcoef(H.syn_old,H.old)[0,1],2))
print('share of 65+ in detached 40+ yr homes: synthetic',round(100*H[H.det&(H.age_b>=40)].syn_old.sum()/H.syn_old.sum()),'% uniform',round(100*H[H.det&(H.age_b>=40)].old.sum()/H.old.sum()),'%')
H.to_file(WD+'homes_site.gpkg'); Pp.to_csv(WD+'synthetic_persons.csv',index=False)
# ============================================================================
# notebook cell 163: 경사 3가지 기준 노인 권역과 세대 간 만남 잠재력 계산
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
WD='mokpo/daeseong/'
G=pickle.load(open(WD+'walk_graph3.pkl','rb')); nodes=list(G.nodes())
H=gpd.read_file(WD+'homes_site.gpkg'); C=gpd.read_file(WD+'cands.gpkg'); SC=pd.read_pickle(WD+'prox_scen.pkl')
kd=cKDTree(np.array(nodes)); hn=[tuple(x) for x in np.array(nodes)[kd.query(np.c_[H.geometry.centroid.x,H.geometry.centroid.y])[1]]]
cn=[tuple(x) for x in np.array(nodes)[kd.query(np.c_[C.geometry.centroid.x,C.geometry.centroid.y])[1]]]
gr=[]
for u,v,d in G.edges(data=True): gr.append(abs(d['zv']-d['zu'])/max(d['len'],1))
gr=np.array(gr); print('edges >8%',round(100*(gr>0.08).mean(),1),'steps',sum(d['steps'] for *_,d in G.edges(data=True)))
TOB0=6*np.exp(-3.5*0.05)/3.6
def build(mode):
    DG=nx.DiGraph()
    for u,v,d in G.edges(data=True):
        for a,c,za,zc in [(u,v,d['zu'],d['zv']),(v,u,d['zv'],d['zu'])]:
            i=(zc-za)/max(d['len'],1)
            if mode=='distance': t=d['len']/0.9
            else:
                s=6*np.exp(-3.5*abs(i+0.05))/3.6*(0.9/TOB0); s=s*0.5 if d['steps'] else s; t=d['len']/s
                if mode=='access' and (d['steps'] or abs(i)>0.08): t*=5
            DG.add_edge(a,c,t=t)
    return DG.reverse(copy=True)
M={}
for mode in ['distance','tobler','access']:
    R=build(mode); A=np.full((len(C),len(H)),np.inf)
    for j,n in enumerate(cn):
        d=nx.single_source_dijkstra_path_length(R,n,cutoff=900,weight='t'); A[j]=[d.get(x,np.inf) for x in hn]
    M[mode]=A; np.save(WD+'Mo_%s.npy'%mode,A)
old=H.syn_old.values; alone=H.syn_alone.values; oldu=H.old.values
rows=[]
for nm in ['team','flow','cover','mix']:
    idx=SC[nm]; r={'plan':nm}
    for mode in M:
        cov=M[mode][idx].min(0)<=300
        r[mode]=round(100*old[cov].sum()/old.sum())
    r['uniform_tobler']=round(100*oldu[M['tobler'][idx].min(0)<=300].sum()/oldu.sum())
    r['alone_tobler']=round(100*alone[M['tobler'][idx].min(0)<=300].sum()/alone.sum())
    rows.append(r)
T=pd.DataFrame(rows); print(T.to_string())
# encounter potential per candidate: students passing x older residents within 5 min (tobler, synthetic)
reach=(M['tobler']<=300)
C['old5']=reach@old; C['alone5']=reach@alone
C['enc']=C.flow*C.old5
for nm in ['team','flow','cover','mix']:
    idx=SC[nm]; print(nm,'encounter sum',int(C.enc.iloc[idx].sum()),'per room',C.enc.iloc[idx].round().astype(int).tolist())
print('candidate encounter: median',int(C.enc.median()),'90th',int(C.enc.quantile(.9)),'max',int(C.enc.max()))
# greedy encounter-max with 100 m spacing
cen=C.geometry.centroid; order=C.enc.sort_values(ascending=False).index; pick=[]
for i in order:
    if all(cen[i].distance(cen[j])>=100 for j in pick): pick.append(int(i))
    if len(pick)==5: break
print('encounter-max 5',int(C.enc.iloc[pick].sum()),'old cover',round(100*old[M['tobler'][pick].min(0)<=300].sum()/old.sum()),'flow mean',int(C.flow.iloc[pick].mean()))
SC['enc']=pick; pd.to_pickle(SC,WD+'prox_scen.pkl'); C.to_file(WD+'cands.gpkg'); T.to_pickle(WD+'slope_table.pkl')
# ============================================================================
# notebook cell 169: 격자 맞춘 뒤 여름 지표온도 계산
# ============================================================================
from scipy.ndimage import zoom
H0,W0=83,93
lst2=[]
for t in lst:
    if t.shape!=(H0,W0):
        nanm=np.isnan(t); tt=np.where(nanm,0,t)
        z=zoom(tt,(H0/t.shape[0],W0/t.shape[1]),order=0); zm=zoom(nanm.astype(float),(H0/t.shape[0],W0/t.shape[1]),order=0)>0.5
        z[zm]=np.nan; t=z
    lst2.append(t)
L=np.array(lst2); H_,W_=L.shape[1:]
xs=np.linspace(126.370,126.398,W_+1); ys=np.linspace(34.805,34.780,H_+1)
xc=(xs[:-1]+xs[1:])/2; yc=(ys[:-1]+ys[1:])/2
from shapely import contains_xy
XX,YY=np.meshgrid(xc,yc); ins=contains_xy(site,XX,YY)
frac=[np.isfinite(t[ins]).mean() for t in L]
print(pd.DataFrame({'date':dates,'clear_in_site':np.round(frac,2),'mean':[np.nanmean(t[ins]) if f>0 else np.nan for t,f in zip(L,frac)]}).round(1).to_string())
good=[i for i,f in enumerate(frac) if f>0.95]
A=np.array([L[i]-np.nanmedian(L[i]) for i in good]); Amean=np.nanmean(A,0); Abs=np.nanmean(L[good],0)
np.savez(WD+'lst_site.npz',anom=Amean,abs=Abs,xs=xs,ys=ys,dates=np.array(dates)[good])
print('scenes used',len(good),'site mean anomaly',round(np.nanmean(Amean[ins]),2),'site mean LST',round(np.nanmean(Abs[ins]),1), 'n px in site',ins.sum())
# ============================================================================
# notebook cell 171: 회랑·거점별 여름 지표온도 비교
# ============================================================================
good=[i for i,f in enumerate(frac) if f>0.95 and np.nanmean(L[i][ins])>10]
A=np.array([L[i]-np.nanmedian(L[i]) for i in good]); Amean=np.nanmean(A,0); Abs=np.nanmean(L[good],0)
np.savez(WD+'lst_site.npz',anom=Amean,abs=Abs,xs=xs,ys=ys,dates=np.array(dates)[good])
print('scenes',len(good),[dates[i] for i in good])
print('site mean LST',round(np.nanmean(Abs[ins]),1),'crop median',round(np.nanmedian(Abs),1),'site anomaly',round(np.nanmean(Amean[ins]),2))
# sample along corridor / streets / rooms
E=gpd.read_file(WD+'streets_v4.gpkg').to_crs(4326); C=gpd.read_file(WD+'cands.gpkg').to_crs(4326); SC=pd.read_pickle(WD+'prox_scen.pkl')
def samp(geom):
    p=geom.centroid; j=int((p.x-126.370)/(0.028/W_)); i=int((34.805-p.y)/(0.025/H_)); return Abs[min(max(i,0),H_-1),min(max(j,0),W_-1)]
E['lst']=[samp(g) for g in E.geometry]; C['lst']=[samp(g) for g in C.geometry]
s=E[E.geometry.centroid.within(site)]
print('LST corridor',round(np.average(s[s.team].lst,weights=s[s.team].len),1),'other site streets',round(np.average(s[~s.team].lst,weights=s[~s.team].len),1))
for nm in ['team','flow','cover','mix','enc']: print(nm,'rooms LST',np.round(C.lst.iloc[SC[nm]].values,1))
print('candidates LST range',round(C.lst.min(),1),round(C.lst.max(),1))
E.to_crs(5186).to_file(WD+'streets_v4.gpkg'); C.to_crs(5186).to_file(WD+'cands.gpkg')
# ============================================================================
# notebook cell 173: 웰빙 지표 일부(안전·연결·보행경사·다양성) 현재와 계획안 비교
# ============================================================================
from scipy.spatial import cKDTree
E=gpd.read_file(WD+'streets_v4.gpkg'); C=gpd.read_file(WD+'cands.gpkg'); S=gpd.read_file(WD+'site_buildings.gpkg').to_crs(5186)
H=gpd.read_file(WD+'homes_site.gpkg'); sitep=gpd.read_file(WD+'site.gpkg').to_crs(5186).geometry.iloc[0]
Mo=np.load(WD+'Mo_tobler.npy')
s=E[E.geometry.centroid.within(sitep)].copy(); s['grade']=0.0
import pickle; G=pickle.load(open(WD+'walk_graph3.pkl','rb'))
gk={frozenset((tuple(np.round(u,1)),tuple(np.round(v,1)))):abs(d['zv']-d['zu'])/max(d['len'],1) for u,v,d in G.edges(data=True)}
s['grade']=[gk.get(frozenset((tuple(np.round(c[0],1)),tuple(np.round(c[-1],1)))),0) for c in (list(g.coords) for g in s.geometry)]
use=S.USABILITY.astype(str).str[:2]
def entropy(codes):
    p=codes.value_counts(normalize=True); return float(-(p*np.log(p)).sum()/np.log(max(len(p),2)))
def indicators(plan):
    rooms=SC[plan] if plan else []
    rc=C.iloc[rooms]
    # safety: street length passing vacancy candidates (minus converted ones) ; shared length minus corridor if pedestrianised
    cand=C.drop(C.index[rooms]) if plan else C
    kd=cKDTree(np.c_[cand.geometry.centroid.x,cand.geometry.centroid.y]); mid=np.c_[s.geometry.centroid.x,s.geometry.centroid.y]
    vac=np.array([len(x)>0 for x in kd.query_ball_point(mid,15)])
    shared=s.shared.values.copy()
    if plan=='team': shared=shared&~s.team.values
    L=s.len.values; F=s.flow.values
    safety=100*(1-((vac|shared)*L*F).sum()/(L*F).sum())        # student-km away from vacancy and cars
    conn=100*H.syn_old[Mo[rooms].min(0)<=300].sum()/H.syn_old.sum() if plan else 0
    phys=100*(L*(s.grade.values<=0.08)).sum()/L.sum()
    codes=use.copy()
    if plan:
        bi=[int(S.geometry.centroid.distance(g.centroid).idxmin()) for g in rc.geometry]; codes.iloc[bi]='ED'
    div=100*entropy(codes)
    return dict(safety=round(safety),connect=round(conn),walkable_grade=round(phys),diversity=round(div))
rows={'now':indicators(None),'team':indicators('team'),'mix':indicators('mix')}
W_=pd.DataFrame(rows).T; print(W_)
W_.to_pickle(WD+'wellbeing.pkl')
# ============================================================================
# notebook cell 175: 두 계획안 모두 회랑 보행 전용으로 두고 웰빙 지표 다시 계산
# ============================================================================
import inspect
src=inspect.getsource(indicators) if False else None
def ind2(plan):
    r=indicators(plan)
    return r
# patch: corridor pedestrianised for both plans
_old=indicators
def indicators(plan):
    rooms=SC[plan] if plan else []
    rc=C.iloc[rooms]; cand=C.drop(C.index[rooms]) if plan else C
    kd=cKDTree(np.c_[cand.geometry.centroid.x,cand.geometry.centroid.y]); mid=np.c_[s.geometry.centroid.x,s.geometry.centroid.y]
    vac=np.array([len(x)>0 for x in kd.query_ball_point(mid,15)])
    shared=s.shared.values.copy()
    if plan: shared=shared&~s.team.values
    L=s.len.values; F=s.flow.values
    safety=100*(1-((vac|shared)*L*F).sum()/(L*F).sum())
    conn=100*H.syn_old[Mo[rooms].min(0)<=300].sum()/H.syn_old.sum() if plan else 0
    phys=100*(L*(s.grade.values<=0.08)).sum()/L.sum()
    codes=use.copy()
    if plan:
        bi=[int(S.geometry.centroid.distance(g.centroid).idxmin()) for g in rc.geometry]; codes.iloc[bi]='ED'
    return dict(safety=round(safety),connect=round(conn),walkable_grade=round(phys),diversity=round(100*entropy(codes)))
W_=pd.DataFrame({'now':indicators(None),'team':indicators('team'),'mix':indicators('mix')}).T; print(W_); W_.to_pickle(WD+'wellbeing.pkl')
# ============================================================================
# notebook cell 177: 인터랙티브 도구용 데이터 묶기
# ============================================================================
import base64, json
from shapely.geometry import mapping
x0,y0,x1,y1=sitep.buffer(40).bounds
def P(x,y): return [round(x-x0,1),round(y1-y,1)]
Bd=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
Bd=Bd[Bd.intersects(sitep.buffer(40).envelope)].copy(); Bd['geometry']=Bd.geometry.simplify(0.8)
blds=[]
for g in Bd.geometry:
    for p in getattr(g,'geoms',[g]):
        blds.append([P(x,y) for x,y in p.exterior.coords])
ee=E[E.intersects(sitep.buffer(40).envelope)&(E.flow>2)]
streets=[{'c':[P(x,y) for x,y in g.coords],'f':round(float(f))} for g,f in zip(ee.geometry,ee.flow)]
cor=[[P(x,y) for x,y in g.coords] for g in E[E.team].geometry]
cands=[{'p':P(g.centroid.x,g.centroid.y),'flow':round(float(f)),'lst':round(float(l),1)} for g,f,l in zip(C.geometry,C.flow,C.lst)]
homes=[{'p':P(g.centroid.x,g.centroid.y),'o':int(o),'t':int(t),'a':int(a)} for g,o,t,a in zip(H.geometry,H.syn_old,H.syn_teen,H.syn_alone)]
def enc(M):
    m=np.clip(np.nan_to_num(M/60,nan=255,posinf=255),0,255).astype(np.uint8); return base64.b64encode(m.tobytes()).decode()
Mt=np.load(WD+'prox_Mt.npy')
data={'w':round(x1-x0),'h':round(y1-y0),'b':blds,'s':streets,'cor':cor,'c':cands,'hm':homes,'site':[P(x,y) for x,y in sitep.exterior.coords],
      'M':{'distance':enc(np.load(WD+'Mo_distance.npy')),'tobler':enc(np.load(WD+'Mo_tobler.npy')),'access':enc(np.load(WD+'Mo_access.npy')),'teen':enc(Mt)},
      'nc':len(C),'nh':len(H),'scen':{k:[int(i) for i in SC[k]] for k in ['team','flow','cover','mix','enc']}}
js=json.dumps(data,separators=(',',':')); open('mokpo/daeseong/tool_data.json','w').write(js) if False else None
open(WD+'tool_data.json','w').write(js); print(len(js)/1e6,'MB',len(blds),len(streets))
# ============================================================================
# notebook cell 180: 두 길 사이를 잇는 빈집(통로 후보) 찾기
# ============================================================================
import pickle, numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
WD='mokpo/daeseong/'
site=gpd.read_file(WD+'site.gpkg').to_crs(5186).geometry.iloc[0]
G=pickle.load(open(WD+'walk_graph3.pkl','rb')); nodes=list(G.nodes()); NA=np.array(nodes); kd=cKDTree(NA)
C=gpd.read_file(WD+'cands.gpkg'); H=gpd.read_file(WD+'homes_site.gpkg'); SC=pd.read_pickle(WD+'prox_scen.pkl'); F2=pickle.load(open(WD+'flows_v2.pkl','rb'))
TOB0=6*np.exp(-3.5*0.05)/3.6
def spd(i,st,v=0.9): s=6*np.exp(-3.5*abs(i+0.05))/3.6*(v/TOB0); return s*0.5 if st else s
def DGbuild(v):
    DG=nx.DiGraph()
    for u,w,d in G.edges(data=True):
        for a,c,za,zc in [(u,w,d['zu'],d['zv']),(w,u,d['zv'],d['zu'])]:
            DG.add_edge(a,c,t=d['len']/spd((zc-za)/max(d['len'],1),d['steps'],v),len=d['len'])
    return DG
DGo=DGbuild(0.9); DGt=DGbuild(1.2)
# edges near each candidate
E=gpd.GeoDataFrame(geometry=[LineString([u,w]) for u,w in G.edges()],crs=5186); EU=list(G.edges()); sidx=E.sindex
gates=[]
for i,r in C.iterrows():
    poly=r.geometry; b=poly.buffer(5)
    hit=[j for j in sidx.query(b) if E.geometry.iloc[j].intersects(b) and site.buffer(10).contains(E.geometry.iloc[j].centroid)]
    if len(hit)<2: continue
    ends=list({n for j in hit for n in EU[j]})
    best=None
    for a_ in range(len(ends)):
        for b_ in range(a_+1,len(ends)):
            pa,pb=ends[a_],ends[b_]; dd=np.hypot(pa[0]-pb[0],pa[1]-pb[1])
            if dd<4 or dd>40: continue
            if not LineString([pa,pb]).intersects(poly): continue
            try: net=nx.shortest_path_length(G,pa,pb,weight='len',)
            except nx.NetworkXNoPath: continue
            if net>max(60,3*dd):
                gain=net-dd
                if best is None or gain>best[0]: best=(gain,pa,pb,dd,net)
    if best: gates.append(dict(cand=i,a=best[1],b=best[2],straight=best[3],net=best[4]))
GT=pd.DataFrame(gates); print('gate candidates',len(GT)); print(GT[['straight','net']].describe().round(0))
pickle.dump(dict(GT=GT),open(WD+'gates.pkl','wb'))
# ============================================================================
# notebook cell 182: 통로 후보 조건 완화해 다시 찾기
# ============================================================================
from shapely.ops import nearest_points
gates=[]
for i,r in C.iterrows():
    poly=r.geometry; b=poly.buffer(8); c0=poly.centroid
    hit=[j for j in sidx.query(b) if E.geometry.iloc[j].distance(poly)<=8 and site.buffer(10).contains(E.geometry.iloc[j].centroid)]
    if len(hit)<2: continue
    best=None
    for x in range(len(hit)):
        for y in range(x+1,len(hit)):
            ea,eb=E.geometry.iloc[hit[x]],E.geometry.iloc[hit[y]]
            pa=nearest_points(ea,c0)[0]; pb=nearest_points(eb,c0)[0]
            dd=pa.distance(pb)
            if dd<6 or dd>45: continue
            ln=LineString([pa,pb])
            if ln.distance(c0)>6 or not ln.intersects(poly): continue
            ua,va=EU[hit[x]]; ub,vb=EU[hit[y]]
            best_net=np.inf
            for na in (ua,va):
                for nb in (ub,vb):
                    try: n=nx.shortest_path_length(G,na,nb,weight='len')
                    except nx.NetworkXNoPath: continue
                    n+=Point(na).distance(pa)+Point(nb).distance(pb); best_net=min(best_net,n)
            if best_net>max(50,2.5*dd):
                if best is None or best_net-dd>best[0]: best=(best_net-dd,(pa.x,pa.y),(pb.x,pb.y),dd,best_net,hit[x],hit[y])
    if best: gates.append(dict(cand=i,a=best[1],b=best[2],straight=best[3],net=best[4],ea=best[5],eb=best[6]))
GT=pd.DataFrame(gates); print('gate candidates',len(GT)); print(GT[['straight','net']].describe().round(0).T)
# ============================================================================
# notebook cell 184: 통로 후보 33곳 각각 열었을 때 통학 시간 절감·노인 접근 증가 계산
# ============================================================================
import time
Bd=gpd.read_file('INPUT/Downloads/F_FAC_BUILDING_전남_목포시/F_FAC_BUILDING_46110_202605.shp',encoding='cp949').to_crs(5186)
Bd=Bd[Bd.geometry.centroid.distance(site)<=1000]; us=Bd.USABILITY.astype(str)
Hh=Bd[us.str.startswith('01')|us.str.startswith('02')].copy(); Hh['teens']=Hh.TOTALAREA.fillna(0)/23*678/4428
c=Hh.geometry.centroid; Hh['node']=[nodes[j] for j in kd.query(np.c_[c.x,c.y])[1]]; dem=Hh.groupby('node').teens.sum()
schools=[(s,0.30) for s in F2['ELEM']]+[(s,0.60) for s in F2['SEC']]
snode=[nodes[kd.query(s['xy'])[1]] for s,_ in schools]
hnode=[nodes[j] for j in kd.query(np.c_[H.geometry.centroid.x,H.geometry.centroid.y])[1]]
cnode=[nodes[j] for j in kd.query(np.c_[C.geometry.centroid.x,C.geometry.centroid.y])[1]]
old=H.syn_old.values
def with_gate(DG,g):
    D2=DG.copy(); pa,pb=tuple(g['a']),tuple(g['b'])
    for p,ei in ((pa,g['ea']),(pb,g['eb'])):
        u,w=EU[ei]
        for n in (u,w):
            L=Point(n).distance(Point(p)); t=L/0.9
            D2.add_edge(p,n,t=t,len=L); D2.add_edge(n,p,t=t,len=L)
    D2.add_edge(pa,pb,t=g['straight']/0.9,len=g['straight']); D2.add_edge(pb,pa,t=g['straight']/0.9,len=g['straight'])
    return D2
def old_reach(DG,rooms):
    d=nx.multi_source_dijkstra_path_length(DG,[cnode[i] for i in rooms],cutoff=300,weight='t')  # rooms->homes symmetric approx
    return old[[n in d for n in hnode]].sum()
def school_times(DG):
    R=DG.reverse(copy=False); out=[]
    for n in snode:
        d=nx.single_source_dijkstra_path_length(R,n,weight='t'); out.append(np.array([d.get(h,np.inf) for h in dem.index]))
    return np.array(out).T
t0=time.time()
base_T=school_times(DGo)  # same speed model used for flows (0.9 base)
A=np.array([s['size'] for s,_ in schools]); sh=np.array([x for _,x in schools])
def demand_time(T):
    tot=0
    for grp in (range(0,4),range(4,9)):
        g=list(grp); Tg=np.maximum(T[:,g],60); U=A[g]/Tg**2; P=U/U.sum(1,keepdims=True)
        tot+=(dem.values[:,None]*sh[g]*P*Tg).sum()
    return tot
base_student=demand_time(base_T)
base_old={k:old_reach(DGo,SC[k]) for k in ['team','mix']}
res=[]
for gi,g in GT.iterrows():
    D2=with_gate(DGo,g)
    T2=school_times(D2)
    res.append(dict(g=gi,cand=g.cand,student_min_saved=(base_student-demand_time(T2))/60,
                    old_team=old_reach(D2,SC['team'])-base_old['team'],old_mix=old_reach(D2,SC['mix'])-base_old['mix'],
                    straight=g.straight,net=g.net))
R=pd.DataFrame(res).sort_values('student_min_saved',ascending=False)
print('base old team',base_old,'elapsed',round(time.time()-t0))
print(R.round(1).head(12).to_string())
pickle.dump(dict(GT=GT,R=R,base_old=base_old,base_student=base_student),open(WD+'gates.pkl','wb'))
# ============================================================================
# notebook cell 186: 겹치지 않는 상위 통로 3곳과 이용 학생 수 계산
# ============================================================================
GT2=GT.copy(); GT2['mx']=[(a[0]+b[0])/2 for a,b in zip(GT.a,GT.b)]; GT2['my']=[(a[1]+b[1])/2 for a,b in zip(GT.a,GT.b)]
R2=R.merge(GT2[['mx','my']],left_on='g',right_index=True)
uniq=[]
for _,r in R2.iterrows():
    if all(np.hypot(r.mx-u.mx,r.my-u.my)>40 for u in uniq): uniq.append(r)
    if len(uniq)==3: break
U=pd.DataFrame(uniq); print(U[['g','cand','student_min_saved','straight','net']].round(1))
def users(D2,g):
    pa,pb=tuple(GT.loc[g,'a']),tuple(GT.loc[g,'b']); R_=D2.reverse(copy=False); tot=0
    T=[];preds=[]
    for n in snode:
        pred,dist=nx.dijkstra_predecessor_and_distance(R_,n,weight='t'); preds.append((pred,dist)); T.append([dist.get(h,np.inf) for h in dem.index])
    T=np.array(T).T; use=np.zeros(len(dem))
    for grp in (range(0,4),range(4,9)):
        gg=list(grp); Tg=np.maximum(T[:,gg],60); Uu=A[gg]/Tg**2; P=Uu/Uu.sum(1,keepdims=True)
        for kk,k in enumerate(gg):
            pred,dist=preds[k]
            # mark nodes whose path to school passes the gate link
            via={}
            for nd in sorted(dist,key=lambda x:dist[x]):
                p=pred[nd][0] if pred[nd] else None
                via[nd]=False if p is None else (via.get(p,False) or {nd,p}=={pa,pb})
            m=np.array([via.get(h,False) for h in dem.index]); use+=m*dem.values*sh[k]*P[:,kk]
    return use.sum()
D3=DGo
for g in U.g: D3=with_gate(D3,GT.loc[g])
allsave=(base_student-demand_time(school_times(D3)))/60
U['students']=[users(with_gate(DGo,GT.loc[g]),g) for g in U.g]
print(U[['g','students','student_min_saved']].round(1)); print('three gates together, student-min/day saved',round(allsave))
pickle.dump(dict(GT=GT,R=R,U=U,base_old=base_old,base_student=base_student,allsave=allsave),open(WD+'gates.pkl','wb'))
# ============================================================================
# notebook cell 190: 통로 효과 재계산(분할 비율 보정)
# ============================================================================
def with_gate(DG,g):
    D2=DG.copy(); pa,pb=tuple(g['a']),tuple(g['b'])
    for p,ei in ((pa,g['ea']),(pb,g['eb'])):
        u,w=EU[ei]; du=Point(u).distance(Point(p)); dw=Point(w).distance(Point(p))
        for x,y,dx in ((u,w,du),(w,u,dw)):
            f=min(max(dx/max(du+dw,0.1),0.0),1.0)
            D2.add_edge(x,p,t=DG[x][y]['t']*f+1e-6,len=dx); D2.add_edge(p,y,t=DG[x][y]['t']*(1-f)+1e-6,len=du+dw-dx)
    D2.add_edge(pa,pb,t=g['straight']/0.9,len=g['straight']); D2.add_edge(pb,pa,t=g['straight']/0.9,len=g['straight'])
    return D2
res=[]
for gi,g in GT.iterrows():
    D2=with_gate(DGo,g)
    res.append(dict(g=gi,cand=g.cand,student_min_saved=(base_student-demand_time(school_times(D2)))/60,
                    old_team=old_reach(D2,SC['team'])-base_old['team'],old_mix=old_reach(D2,SC['mix'])-base_old['mix'],straight=g.straight,net=g.net))
R=pd.DataFrame(res).sort_values('student_min_saved',ascending=False)
R2=R.merge(GT2[['mx','my']],left_on='g',right_index=True); uniq=[]
for _,r in R2.iterrows():
    if all(np.hypot(r.mx-u.mx,r.my-u.my)>40 for u in uniq): uniq.append(r)
    if len(uniq)==3: break
U=pd.DataFrame(uniq)
D3=DGo
for g in U.g: D3=with_gate(D3,GT.loc[g])
allsave=(base_student-demand_time(school_times(D3)))/60
U['students']=[users(with_gate(DGo,GT.loc[g]),g) for g in U.g]
print(R.round(1).head(8).to_string()); print(U[['g','cand','students','student_min_saved','straight','net']].round(1)); print('3 together',round(allsave),'gates with saving >5 min',int((R.student_min_saved>5).sum()))
pickle.dump(dict(GT=GT,R=R,U=U,base_old=base_old,base_student=base_student,allsave=allsave),open(WD+'gates.pkl','wb'))
# ============================================================================
# notebook cell 192: 상위 통로 결과 이상 원인 확인
# ============================================================================
g=GT.loc[8]; D2=with_gate(DGo,g); T2=school_times(D2)
dT=base_T-T2; nz=(np.abs(dT)>1).sum(0); print('homes with changed time per school',nz, 'max saving s',np.round(dT.max(0)))
print('inf before',np.isinf(base_T).sum(0),'inf after',np.isinf(T2).sum(0))
print('gate',g.a,g.b,g.straight,g.ea,g.eb, EU[g.ea],EU[g.eb])
# ============================================================================
# notebook cell 194: 연결 끊긴 구간 제외하고 통로 효과 확정
# ============================================================================
CAP=1800
def demand_time(T):
    T=np.minimum(T,CAP); tot=0
    for grp in (range(0,4),range(4,9)):
        gg=list(grp); Tg=np.maximum(T[:,gg],60); Uu=A[gg]/Tg**2; P=Uu/Uu.sum(1,keepdims=True)
        tot+=(dem.values[:,None]*sh[gg]*P*Tg).sum()
    return tot
bad=(base_T.min(1)>CAP).sum(); print('homes with >30 min to every school (network gap)',bad)
base_student=demand_time(base_T)
res=[]
for gi,g in GT.iterrows():
    D2=with_gate(DGo,g); T2=school_times(D2)
    keep=base_T.min(1)<=CAP
    res.append(dict(g=gi,cand=g.cand,student_min_saved=(demand_time(base_T[keep])-demand_time(T2[keep]))/60 if False else None,straight=g.straight,net=g.net,T2=T2))
# compute savings only over homes with a sane baseline
keep=base_T.min(1)<=CAP
def dtime(T,mask):
    T=np.minimum(T,CAP); tot=0
    for grp in (range(0,4),range(4,9)):
        gg=list(grp); Tg=np.maximum(T[mask][:,gg],60); Uu=A[gg]/Tg**2; P=Uu/Uu.sum(1,keepdims=True)
        tot+=(dem.values[mask][:,None]*sh[gg]*P*Tg).sum()
    return tot
b0=dtime(base_T,keep)
for r in res: r['student_min_saved']=(b0-dtime(r.pop('T2'),keep))/60
R=pd.DataFrame(res).sort_values('student_min_saved',ascending=False)
R2=R.merge(GT2[['mx','my']],left_on='g',right_index=True); uniq=[]
for _,r in R2.iterrows():
    if all(np.hypot(r.mx-u.mx,r.my-u.my)>40 for u in uniq): uniq.append(r)
    if len(uniq)==3: break
U=pd.DataFrame(uniq); D3=DGo
for g in U.g: D3=with_gate(D3,GT.loc[g])
allsave=(b0-dtime(school_times(D3),keep))/60
U['students']=[users(with_gate(DGo,GT.loc[g]),g) for g in U.g]
U['min_per_student']=U.student_min_saved/U.students
print(R.round(1).head(8)[['g','cand','student_min_saved','straight','net']].to_string()); print(U[['g','cand','students','student_min_saved','min_per_student','straight','net']].round(1)); print('3 together',round(allsave),'gates saving >5 min/day',int((R.student_min_saved>5).sum()),'of',len(R))
pickle.dump(dict(GT=GT,R=R,U=U,base_old=base_old,allsave=allsave,gap_homes=int(bad)),open(WD+'gates.pkl','wb'))
# ============================================================================
# notebook cell 165: 대상지 여름 Landsat 장면 검색
# ============================================================================
import json, urllib.request
q={"collections":["landsat-c2-l2"],"bbox":[126.375,34.785,126.392,34.800],"datetime":"2023-06-15/2025-09-15",
   "query":{"eo:cloud_cover":{"lt":15},"platform":{"in":["landsat-8","landsat-9"]}},"limit":50}
r=urllib.request.Request('https://planetarycomputer.microsoft.com/api/stac/v1/search',data=json.dumps(q).encode(),headers={'Content-Type':'application/json'})
js=json.load(urllib.request.urlopen(r,timeout=60))
items=[f for f in js['features'] if f['properties']['datetime'][5:7] in ('06','07','08','09')]
for f in items: print(f['id'],f['properties']['datetime'][:10],f['properties']['eo:cloud_cover'])
json.dump(items,open('mokpo/daeseong/landsat_items.json','w'))
# ============================================================================
# notebook cell 167: Landsat 여름 지표온도 계산(구름 제거, 장면별 편차 평균)
# ============================================================================
import numpy as np, glob, os, geopandas as gpd, pandas as pd
D='INPUT/Downloads/landsat_mokpo/'
WD='mokpo/daeseong/'
site=gpd.read_file(WD+'site.gpkg').to_crs(4326).geometry.iloc[0]
lst=[];dates=[]
for f in sorted(glob.glob(D+'*_lwir11.npy')):
    a=np.load(f); q=np.load(f.replace('lwir11','qa_pixel'))
    if len(lst)==0: print(a.shape,a.dtype,q.shape)
    st=a[0].astype(float); m=a[-1]>0; qa=q[0].astype(np.int64)
    clear=((qa>>6)&1).astype(bool)&~((qa>>3)&1).astype(bool)&~((qa>>4)&1).astype(bool)&~((qa>>1)&1).astype(bool)&m&(st>0)
    t=st*0.00341802+149.0-273.15; t[~clear]=np.nan
    lst.append(t); dates.append(os.path.basename(f)[17:25])
L=np.array(lst); H_,W_=L.shape[1:]
xs=np.linspace(126.370,126.398,W_+1); ys=np.linspace(34.805,34.780,H_+1)
xc=(xs[:-1]+xs[1:])/2; yc=(ys[:-1]+ys[1:])/2
from shapely.geometry import Point
from shapely import contains_xy
XX,YY=np.meshgrid(xc,yc); ins=contains_xy(site,XX,YY)
frac=[np.isfinite(t[ins]).mean() for t in L]
print(pd.DataFrame({'date':dates,'clear_in_site':np.round(frac,2),'mean':[np.nanmean(t[ins]) if f>0 else np.nan for t,f in zip(L,frac)]}).to_string())
good=[i for i,f in enumerate(frac) if f>0.95]
# anomaly: each scene minus its own median over the crop, then mean
A=np.array([L[i]-np.nanmedian(L[i]) for i in good]); Amean=np.nanmean(A,0); Abs=np.nanmean(L[good],0)
np.savez(WD+'lst_site.npz',anom=Amean,abs=Abs,xs=xs,ys=ys,dates=np.array(dates)[good])
print('scenes used',len(good),'site mean anomaly',round(np.nanmean(Amean[ins]),2),'site mean LST',round(np.nanmean(Abs[ins]),1))
# ============================================================================
# notebook cell 200: 사망 확률과 이주율 보정
# ============================================================================
CARE=0.03
def qx(age):
    age=np.asarray(age,float)
    g=1-np.exp(-a/b*(np.exp(b*(age+1-65))-np.exp(b*(age-65))))
    return np.where(age<40,0.001,np.where(age<65,0.001+0.004*(age-40)/25,g))
print('q70 %.3f q80 %.3f q90 %.3f'%(qx(70),qx(80),qx(90)))
Pp=pd.read_csv(WD+'synthetic_persons.csv'); Pp['key']=Pp.home*100+Pp.hh
hhkeys=np.unique(Pp.key.values)
older_keys=set(Pp.groupby('key').age.min().loc[lambda s:s>=65].index)
def run(m,years=10,seed=0):
    r=np.random.default_rng(seed); age=Pp.age.values.astype(float).copy(); key=Pp.key.values; alive=np.ones(len(Pp),bool); vac={}; pop=[alive.sum()]
    young_hh=np.array([k not in older_keys for k in hhkeys])
    for y in range(years):
        die=r.random(len(age))<qx(age); care=(age>=80)&(r.random(len(age))<CARE); alive&=~(die|care)
        leave=hhkeys[young_hh&(r.random(len(hhkeys))<m)]; alive&=~np.isin(key,leave)
        age+=1; livek=set(key[alive])
        for k in hhkeys:
            if k not in livek and k not in vac: vac[k]=y+1
        pop.append(alive.sum())
    return vac,pop
for m in [0.0,0.01,0.02,0.03]:
    _,pop=run(m,5,1); print('m',m,'annual change %.2f%%'%(100*((pop[-1]/pop[0])**(1/5)-1)))
print('observed Daeseong-dong 2020-25: %.2f%%'%(100*((4518/5195)**(1/5)-1)))
# ============================================================================
# notebook cell 202: 2035년까지 300회 모의: 집별 빈집 확률과 거점별 미래 노인 수
# ============================================================================
m=0.028; N=300
home_hh=pd.Series(hhkeys).groupby(hhkeys//100).apply(list)
nH=len(H); V30=np.zeros(nH); V35=np.zeros(nH); old35=np.zeros(nH); pop35=[]
Mo=np.load(WD+'Mo_tobler.npy')
for s_ in range(N):
    r=np.random.default_rng(1000+s_); age=Pp.age.values.astype(float).copy(); key=Pp.key.values; alive=np.ones(len(Pp),bool)
    young_hh=np.array([k not in older_keys for k in hhkeys]); vacy={}
    for y in range(10):
        die=r.random(len(age))<qx(age); care=(age>=80)&(r.random(len(age))<CARE); alive&=~(die|care)
        leave=hhkeys[young_hh&(r.random(len(hhkeys))<m)]; alive&=~np.isin(key,leave); age+=1
        livek=set(key[alive])
        if y==4: v30=set(k for k in hhkeys if k not in livek)
    v35=set(k for k in hhkeys if k not in livek)
    for h,ks in home_hh.items():
        if all(k in v30 for k in ks): V30[h]+=1
        if all(k in v35 for k in ks): V35[h]+=1
    o=pd.Series((age>=65)&alive).groupby(Pp.home.values).sum(); old35[o.index]+=o.values
    pop35.append(alive.sum())
V30/=N; V35/=N; old35/=N
H['pv2030']=V30; H['pv2035']=V35; H['old2035']=old35
print('pop 2025 %d -> 2035 mean %d'%(len(Pp),np.mean(pop35)))
print('expected newly empty homes: 2030 %.0f, 2035 %.0f of %d; homes with P>0.5 by 2035: %d'%(V30.sum(),V35.sum(),nH,(V35>0.5).sum()))
print('older residents 2025 %d -> 2035 %.0f'%(H.syn_old.sum(),old35.sum()))
for k in ['team','flow','cover','mix','enc']:
    rr=Mo[SC[k]].min(0)<=300; print(k,'65+ in reach 2025 %d -> 2035 %.0f; new empty homes in reach by 2035 %.1f'%(H.syn_old[rr].sum(),old35[rr].sum(),V35[rr].sum()))
# where: corridor vs north etc. - share of expected new vacancy in detached 40+
yr=pd.to_numeric(H.USEAPR_DAY.astype(str).str[:4],errors='coerce'); oldhouse=H.det&(2026-yr>=40)
print('share of expected new empties in detached 40+ homes %.0f%%'%(100*V35[oldhouse.values].sum()/V35.sum()))
H.to_file(WD+'homes_site.gpkg')
# ============================================================================
# notebook cell 204: 학교별 경로 행렬 만들어 흐름을 빠르게 재계산할 수 있게 준비
# ============================================================================
import scipy.sparse as sp
Es=gpd.read_file(WD+'streets_v4.gpkg'); ins=Es.geometry.centroid.within(site).values
ekey=[frozenset((tuple(np.round(c[0],1)),tuple(np.round(c[-1],1)))) for c in (list(g.coords) for g in Es.geometry)]
eidx={k:i for i,k in enumerate(ekey) if ins[i]}
RG=DGo.reverse(copy=True)
hn_=list(dem.index); Tall=[]; Ainc=[]
for k,n in enumerate(snode):
    pred,dist=nx.dijkstra_predecessor_and_distance(RG,n,weight='t'); Tall.append([dist.get(h,np.inf) for h in hn_])
    rows=[];cols=[]
    memo={}
    for j,h in enumerate(hn_):
        x=h; path=[]
        while pred.get(x):
            p=pred[x][0]; e=eidx.get(frozenset((x,p)))
            if e is not None: path.append(e)
            x=p
        rows+=path; cols+=[j]*len(path)
    Ainc.append(sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(Es),len(hn_))))
Tall=np.array(Tall).T
print('built',[a.nnz for a in Ainc][:3])
pickle.dump(dict(Ainc=Ainc,Tall=Tall,hn=hn_,dem=dem.values,ins=ins),open(WD+'incidence.pkl','wb'))
# check: reproduce base flows
def flows(beta=2.0,se=0.30,ss=0.60,scale=1.0):
    f=np.zeros(len(Es)); d=dem.values*scale
    for grp,shv in ((range(0,4),se),(range(4,9),ss)):
        gg=list(grp); Tg=np.maximum(Tall[:,gg],60); Uu=A[gg]/Tg**beta; P=Uu/Uu.sum(1,keepdims=True)
        for kk,k in enumerate(gg): f+=Ainc[k]@(d*shv*P[:,kk])
    return f
f0=flows(); print('corr with stored flow',np.corrcoef(f0[ins],Es.flow.values[ins])[0,1].round(3))
# ============================================================================
# notebook cell 206: 가정 1,000가지(라틴 하이퍼큐브)로 결론 유지 확률과 후회 계산
# ============================================================================
from scipy.stats import qmc
Cg=gpd.read_file(WD+'cands.gpkg'); esidx=Es.sindex
near=[]
for g in Cg.geometry:
    js=[j for j in esidx.query(g.buffer(20)) if ins[j] and Es.geometry.iloc[j].distance(g)<=20]; near.append(js)
team_e=(Es.team.values&ins); oth=(~Es.team.values)&ins; L=Es.len.values; wv=Es.w.values; sh0=Es.shared.values.astype(bool); vacp=Es.vac_per100.values
uni=H.old.values/H.old.sum()*H.syn_old.sum(); syn=H.syn_old.values
plans=['team','flow','cover','mix','enc']
rng=qmc.LatinHypercube(d=9,seed=42).random(1000)
lo=np.array([18,1.5,0.2,0.5,5,2.0,6,0.7,0]); hi=np.array([30,2.5,0.4,0.7,12,3.0,10,1.1,1])
X=lo+rng*(hi-lo); out=[]
for x in X:
    m2,beta,se,ss,sd,wlo,whi,v,wsyn=x
    f=flows(beta,se,ss,23/m2)
    shared=np.where(np.isnan(wv),sh0,(wv>=wlo)&(wv<whi))
    cr=np.average(f[team_e],weights=L[team_e])/np.average(f[oth],weights=L[oth])
    q90=np.quantile(f[ins],0.9); topdec=(L*(team_e&(f>=q90))).sum()/L[team_e].sum()
    risk=np.where(ins,f*shared*vacp,-1); top=np.argsort(-risk)[:20]; ontop=team_e[top].sum()
    pk=f[team_e].max()/(sd*np.sqrt(2*np.pi))
    old=wsyn*syn+(1-wsyn)*uni; thr=300*v/0.9
    reach={p:old[(Mo[SC[p]].min(0)<=thr)].sum()/old.sum() for p in plans}
    fs=np.array([f[j].max() if j else 0 for j in near])
    enc={p:sum(fs[i]*old[Mo[i]<=thr].sum() for i in SC[p]) for p in plans}
    out.append(dict(m2=m2,beta=beta,se=se,ss=ss,sd=sd,wlo=wlo,whi=whi,v=v,wsyn=wsyn,cor_ratio=cr,topdec=topdec,risk_on_cor=ontop,
                    los_shared=pk/1.5,los_ped=pk/5.5,**{'reach_'+p:reach[p] for p in plans},**{'enc_'+p:enc[p] for p in plans}))
O=pd.DataFrame(out); O.to_pickle(WD+'futures.pkl')
R_=O[['reach_'+p for p in plans]].values; En=O[['enc_'+p for p in plans]].values
print('P(team worst on reach) %.2f'%(R_.argmin(1)==0).mean(),' P(team worst on meetings) %.2f'%(En.argmin(1)==0).mean())
print('P(corridor ratio>1) %.2f, >1.5 %.2f, median %.2f'%((O.cor_ratio>1).mean(),(O.cor_ratio>1.5).mean(),O.cor_ratio.median()))
print('risk segments on corridor: median %d, 5-95%% %d-%d'%(O.risk_on_cor.median(),O.risk_on_cor.quantile(.05),O.risk_on_cor.quantile(.95)))
def los(q): return np.select([q<=16,q<=23,q<=33,q<=49,q<=75],list('ABCDE'),'F')
print('shared LOS dist',pd.Series(los(O.los_shared)).value_counts(normalize=True).round(2).to_dict(),' ped',pd.Series(los(O.los_ped)).value_counts(normalize=True).round(2).to_dict())
# regret (normalised): reach regret in points, meeting regret relative to best
rr=(R_.max(1,keepdims=True)-R_)*100; er=1-En/En.max(1,keepdims=True)
comb=(rr/rr.max()+er/er.max())/2
for i,p in enumerate(plans): print(p,'max reach regret %.0f pts, max meeting regret %.0f%%, mean combined %.2f, max combined %.2f'%(rr[:,i].max(),100*er[:,i].max(),comb[:,i].mean(),comb[:,i].max()))
# which assumption matters most for corridor ratio (rank correlation)
from scipy.stats import spearmanr
print({c:round(spearmanr(O[c],O.cor_ratio)[0],2) for c in ['m2','beta','se','ss']})
print({c:round(spearmanr(O[c],O.reach_team-O.reach_mix)[0],2) for c in ['v','wsyn']})
# ============================================================================
# notebook cell 208: 합성 학생 한 명씩 차도·빈집 노출 시간과 계획별 혜택 분배
# ============================================================================
mid=np.c_[Es.geometry.centroid.x,Es.geometry.centroid.y]
def vac_edges(excl):
    cc=Cg.drop(Cg.index[excl]) if len(excl) else Cg
    kdv=cKDTree(np.c_[cc.geometry.centroid.x,cc.geometry.centroid.y]); return np.array([len(x)>0 for x in kdv.query_ball_point(mid,15)])
tsec=L/1.0  # ~1 m/s for students, seconds per edge
def exposure(shared,vac):
    w=tsec*(shared|vac)*ins/60   # minutes on in-site street that is shared with cars or passes an empty house
    return np.array([Ainc[k].T@w for k in range(9)]).T   # homes x schools
pos={n:i for i,n in enumerate(hn_)}
stud=Pp[(Pp.age>=10)&(Pp.age<20)].copy(); stud['j']=[pos[hnode[h]] for h in stud.home]
print('students in site',len(stud))
Tg_=np.maximum(Tall,60)
def probs():
    P=np.zeros_like(Tg_)
    for grp,shv in ((range(0,4),0.30),(range(4,9),0.60)):
        gg=list(grp); U_=A[gg]/Tg_[:,gg]**2; P[:,gg]=shv*U_/U_.sum(1,keepdims=True)
    return P/0.9   # condition on studying at one of the nine schools
Pr=probs()
def per_student(Ex):
    return (Pr[stud.j.values]*Ex[stud.j.values]).sum(1)   # expected minutes per student per trip
vac0=vac_edges([])
cases={'now':(sh0,vac0),'team':(sh0&~Es.team.values,vac_edges(SC['team'])),'mix':(sh0&~Es.team.values,vac_edges(SC['mix'])),
       'enc':(sh0&~Es.team.values,vac_edges(SC['enc']))}
def gini(x): x=np.sort(x); n=len(x); return (2*np.arange(1,n+1)-n-1).dot(x)/(n*x.sum())
res={k:per_student(exposure(*v)) for k,v in cases.items()}
now=res['now']; top=now>=np.quantile(now,0.9)
for k,v in res.items():
    print(k,'median %.1f min, top10%% mean %.1f, gini %.2f'%(np.median(v),v[top].mean(),gini(v)))
for k in ['team','mix','enc']:
    gain=now-res[k]; print(k,'students with any gain %.0f%%; share of total gain going to the most-exposed 10%%: %.0f%%; top-10%% students gaining >1 min: %.0f%%'%(100*(gain>0.05).mean(),100*gain[top].sum()/gain.sum(),100*(gain[top]>1).mean()))
pd.to_pickle(dict(res=res,top=top,stud=stud[['home','age']]),WD+'exposure.pkl')
# ============================================================================
# notebook cell 210: 회랑 이용 학생이 대상지 안 주민인지, 노출 상위 학생은 어디 사는지
# ============================================================================
insite_home=np.array([site.contains(Point(n)) for n in hn_])
def flows_mask(mask):
    f=np.zeros(len(Es)); d=dem.values*mask
    for grp,shv in ((range(0,4),0.30),(range(4,9),0.60)):
        gg=list(grp); Tg=np.maximum(Tall[:,gg],60); Uu=A[gg]/Tg**2; P=Uu/Uu.sum(1,keepdims=True)
        for kk,k in enumerate(gg): f+=Ainc[k]@(d*shv*P[:,kk])
    return f
fin=flows_mask(insite_home); fall=flows(); 
print('share of corridor student-km from homes inside the site: %.0f%%'%(100*(fin[team_e]*L[team_e]).sum()/(fall[team_e]*L[team_e]).sum()))
hy=H.geometry.centroid.y.values; cy=site.centroid.y
ty=hy[stud.home.values]
print('most-exposed 10%%: share living in north half %.0f%% (all students %.0f%%)'%(100*(ty[top]>cy).mean(),100*(ty>cy).mean()))
# with best gate set + corridor: does it help top-exposed?
print('dem in-site share of all teen demand %.0f%%'%(100*dem.values[insite_home].sum()/dem.values.sum()))
# ============================================================================
# notebook cell 212: 패널용 결과 파일 정리
# ============================================================================
import json
GTd=pickle.load(open(WD+'gates.pkl','rb'))
gl=[dict(a=list(GT.loc[g,'a']),b=list(GT.loc[g,'b'])) for g in GT.index]
top3=[dict(a=list(GT.loc[int(r.g),'a']),b=list(GT.loc[int(r.g),'b']),students=float(r.students),saved=float(r.student_min_saved),per=float(r.min_per_student)) for _,r in GTd['U'].iterrows()]
json.dump(dict(gates=gl,top3=top3,allsave=float(GTd['allsave']),n=len(GT),gap=int(GTd['gap_homes'])),open(WD+'gates_panel.json','w'))
ex=pd.read_pickle(WD+'exposure.pkl'); json.dump(dict(now=ex['res']['now'].tolist(),team=ex['res']['team'].tolist(),top=ex['top'].tolist(),y=ty.tolist(),cy=float(cy)),open(WD+'exposure_panel.json','w'))
print('ok', GTd['U'][['students','student_min_saved','min_per_student']].round(1).values.tolist())
# ============================================================================
# notebook cell 215: 커널 상태 확인
# ============================================================================
print('A' in globals(), 'Ainc' in globals(), 'DGo' in globals())
# ============================================================================
# notebook cell 217: 북쪽 회랑 대안 경로(동네 아이들이 쓰는 길) 찾기
# ============================================================================
exec(open('mokpo/daeseong/ctx.py').read())
TC=gpd.read_file(WD+'team_corridor_v4.gpkg'); tn,ts=TC.geometry.iloc[0],TC.geometry.iloc[1]
cm=Es.geometry.centroid
south_e=team_e&(cm.distance(ts).values<cm.distance(tn).values); north_e=team_e&~south_e
insite_home=np.array([site.contains(Point(n)) for n in hn_])
fin=flows(mask=insite_home); fall=flows()
ex_now=exposure_students(sh0,vac_edges([])); top=ex_now>=np.quantile(ex_now,0.9)
hy=H.geometry.centroid; th=stud.home.values[top]
tx,ty=hy.x.values[th].mean(),hy.y.values[th].mean()
print('top-exposed centroid',round(tx),round(ty),'north corridor bounds',np.round(tn.bounds))
# local exposure flow per edge: local students on shared/vacancy edges in north
# build weighted graph for path search
ekey={frozenset((tuple(np.round(c[0],1)),tuple(np.round(c[-1],1)))):i for i,c in enumerate(list(g.coords) for g in Es.geometry)}
Gw=nx.Graph()
for u,v,d in G.edges(data=True):
    i=ekey.get(frozenset((u,v)))
    w=d['len']/(1+(fin[i] if i is not None else 0)/5)
    Gw.add_edge(u,v,w=w,i=i)
# start: node at the south end of north corridor (nearest to tn endpoint with lower y)
p0=min(tn.boundary.geoms,key=lambda p:p.y); a=nodes[kd.query((p0.x,p0.y))[1]]; b=nodes[kd.query((tx,ty))[1]]
path=nx.shortest_path(Gw,a,b,weight='w'); new_n=np.zeros(len(Es),bool)
for u,v in zip(path[:-1],path[1:]):
    i=Gw[u][v]['i']
    if i is not None: new_n[i]=True
print('new north path m',round(L[new_n].sum()),'team north m',round(L[north_e].sum()))
print('local students/day: team north %.0f, new north %.0f (length-weighted mean)'%(np.average(fin[north_e],weights=L[north_e]),np.average(fin[new_n],weights=L[new_n])))
rev_cor=south_e|new_n
pickle.dump(dict(south_e=south_e,north_e=north_e,new_n=new_n,rev_cor=rev_cor,fin=fin,fall=fall,top=top,tc=(tx,ty)),open(WD+'revised.pkl','wb'))
# ============================================================================
# notebook cell 219: 팀안과 수정안을 모든 기준으로 한 번에 비교
# ============================================================================
import json
RV=pickle.load(open(WD+'revised.pkl','rb')); rev_cor=RV['rev_cor']; top=RV['top']; fall=RV['fall']
GTd=pickle.load(open(WD+'gates.pkl','rb')); O=pd.read_pickle(WD+'futures.pkl')
old=H.syn_old.values; old35=H.old2035.values; alone=H.syn_alone.values
fs=flow_score(fall)
def plan_eval(rooms,cor):
    r5=Mo[rooms].min(0)<=300; ra=Macc[rooms].min(0)<=300
    meet=sum(fs[i]*old[Mo[i]<=300].sum() for i in rooms)
    shared=sh0&~cor; vac=vac_edges(rooms)
    ex=exposure_students(shared,vac)
    s=ins; risk=((vac|shared)*L*fall)[s].sum()/(L*fall)[s].sum()
    return dict(old_now=old[r5].sum(),old_2035=old35[r5].sum(),old_steep=old[ra].sum(),alone=alone[r5].sum(),meet=meet,
                ex=ex,heat=C.lst.iloc[rooms].mean(),safety=100*(1-risk))
ex0=exposure_students(sh0,vac_edges([]))
T_=plan_eval(SC['team'],team_e); R_=plan_eval(SC['enc'],rev_cor)
def exstats(ex):
    g=ex0-ex; return dict(median=np.median(ex),top=ex[top].mean(),gain_share=100*(g>0.05).mean(),gain_to_top=100*g[top].sum()/max(g.sum(),1e-9),top_gain=g[top].mean())
out={}
for nm,v in [('team',T_),('revised',R_)]:
    d={k:(float(x) if not isinstance(x,np.ndarray) else None) for k,x in v.items() if k!='ex'}; d.update({k:float(x) for k,x in exstats(v['ex']).items()}); out[nm]=d
out['team']['meet_rel']=1.0; out['revised']['meet_rel']=R_['meet']/T_['meet']
out['now']=dict(median=float(np.median(ex0)),top=float(ex0[top].mean()))
out['doors']=dict(students=float(GTd['U'].students.sum()),saved=float(GTd['allsave']))
out['futures']=dict(p_reach=float((O.reach_enc>O.reach_team).mean()),p_meet=float((O.enc_enc>O.enc_team).mean()),reach_team_med=float(O.reach_team.median()),reach_enc_med=float(O.reach_enc.median()))
out['corridor']=dict(team_m=float(L[team_e].sum()),rev_m=float(L[rev_cor].sum()),local_team=float(np.average(RV['fin'][team_e],weights=L[team_e])),local_rev=float(np.average(RV['fin'][rev_cor],weights=L[rev_cor])),all_team=float(np.average(fall[team_e],weights=L[team_e])),all_rev=float(np.average(fall[rev_cor],weights=L[rev_cor])))
json.dump(out,open(WD+'synthesis.json','w'),indent=1)
for k in ['team','revised']: print(k,{a:round(b,2) for a,b in out[k].items()})
print(out['now'],out['doors'],out['futures'],{a:round(b) for a,b in out['corridor'].items()})
# ============================================================================
# notebook cell 196: 생명표 맞춘 사망 확률과 이주율 보정
# ============================================================================
from scipy.optimize import brentq, minimize
# Gompertz hazard mu(x)=a*exp(b*(x-65)); fit to Korea 2024 life table: survival 65->80 ~0.796 (avg of male 72.4 %, female 86.8 %), e65 = 21.7 y
def S(x,a,b): return np.exp(-a/b*(np.exp(b*(x-65))-1))
def e65(a,b): xs=np.arange(65,121,0.1); return np.trapz(S(xs,a,b),xs)
def loss(p): a,b=np.exp(p); return (S(80,a,b)-0.796)**2*100+(e65(a,b)-21.7)**2/10
o=minimize(loss,[np.log(0.01),np.log(0.1)],method='Nelder-Mead'); a,b=np.exp(o.x)
print('a %.4f b %.4f S80 %.3f e65 %.1f'%(a,b,S(80,a,b),e65(a,b)))
def q(x): x=np.asarray(x,float); return 1-S(x+1,a,b)/S(x,a,b) if True else 0
qx=lambda age: np.where(age<40,0.001,np.where(age<65,0.001+0.004*(age-40)/25,1-np.exp(-a/b*(np.exp(b*(age+1-65))-np.exp(b*(age-65))))))
print('q70 %.3f q80 %.3f q90 %.3f'%(qx(70),qx(80),qx(90)))
Pp=pd.read_csv(WD+'synthetic_persons.csv')
hh=Pp.groupby(['home','hh']).agg(n=('age','size'),mn=('age','min')).reset_index()
olderhh=set(map(tuple,hh[hh.mn>=65][['home','hh']].values))
CARE=0.03   # assumption: 3 %/yr of people 80+ move to care
def run(m,years=10,seed=0):
    r=np.random.default_rng(seed); P=Pp.copy(); P['alive']=True; vac_year={}
    pop=[len(P)]
    for y in range(years):
        al=P.alive.values; age=P.age.values
        die=r.random(len(P))<qx(age); care=(age>=80)&(r.random(len(P))<CARE)
        P.loc[al&(die|care),'alive']=False
        # whole younger household moves out at rate m
        g=P[P.alive].groupby(['home','hh'])
        for key,grp in g:
            if key not in olderhh and r.random()<m: P.loc[grp.index,'alive']=False
        P['age']=P.age+1
        live=P[P.alive].groupby(['home','hh']).size()
        for key in hh.set_index(['home','hh']).index:
            if key not in live.index and key not in vac_year: vac_year[key]=y+1
        pop.append(int(P.alive.sum()))
    return vac_year,pop
# calibrate m to Daeseong-dong trend: 5,195 (2020) -> 4,518 (2025): -2.8 %/yr  (no in-movers modelled, so this is net)
target=(4518/5195)**(1/5)-1
for m in [0.0,0.01,0.02,0.03]:
    _,pop=run(m,5,1); print('m',m,'annual change %.2f%%'%(100*((pop[-1]/pop[0])**(1/5)-1)))
# ============================================================================
# notebook cell 198: 사망 확률 맞추기와 실제 인구 추세로 이주율 보정
# ============================================================================
def e65(a,b): xs=np.arange(65,121,0.1); return np.trapezoid(S(xs,a,b),xs)
o=minimize(loss,[np.log(0.01),np.log(0.1)],method='Nelder-Mead'); a,b=np.exp(o.x)
print('a %.4f b %.4f S80 %.3f e65 %.1f'%(a,b,S(80,a,b),e65(a,b)))
print('q70 %.3f q80 %.3f q90 %.3f'%(qx(70),qx(80),qx(90)))
Pp=pd.read_csv(WD+'synthetic_persons.csv'); Pp['key']=Pp.home*100+Pp.hh
hhkeys=np.unique(Pp.key.values)
older_keys=set(Pp.groupby('key').age.min().loc[lambda s:s>=65].index)
def run(m,years=10,seed=0):
    r=np.random.default_rng(seed); age=Pp.age.values.astype(float).copy(); key=Pp.key.values; alive=np.ones(len(Pp),bool); vac={}; pop=[alive.sum()]
    young_hh=np.array([k not in older_keys for k in hhkeys])
    for y in range(years):
        die=r.random(len(age))<qx(age); care=(age>=80)&(r.random(len(age))<CARE); alive&=~(die|care)
        leave=set(hhkeys[young_hh&(r.random(len(hhkeys))<m)]); alive&=~np.isin(key,list(leave))
        age+=1
        livek=set(key[alive])
        for k in hhkeys:
            if k not in livek and k not in vac: vac[k]=y+1
        pop.append(alive.sum())
    return vac,pop
for m in [0.0,0.01,0.02,0.03]:
    _,pop=run(m,5,1); print('m',m,'annual change %.2f%%'%(100*((pop[-1]/pop[0])**(1/5)-1)))
print('observed Daeseong-dong 2020-25: %.2f%%'%(100*((4518/5195)**(1/5)-1)))
# ============================================================================
# notebook cell 225: List Daeseong work files
# ============================================================================
import os, glob
D='mokpo/daeseong/'
print(os.path.exists(D))
for f in sorted(os.listdir(D)): 
    p=D+f; print(f, os.path.getsize(p) if os.path.isfile(p) else 'dir')
print(open(D+'ctx.py').read()[:3000])
# ============================================================================
# notebook cell 227: Inspect buildings and candidates
# ============================================================================
exec(open('mokpo/daeseong/ctx.py').read())
B=gpd.read_file(WD+'site_buildings.gpkg'); print(B.crs, len(B)); print(B.columns.tolist()); print(B.head(3).drop(columns='geometry'))
print(C.columns.tolist(), len(C)); print(H.columns.tolist(), len(H))
print(Es.columns.tolist(), len(Es), ins.sum())
print(SC)
# ============================================================================
# notebook cell 229: Sample alley points, classify buildings
# ============================================================================
from shapely.strtree import STRtree
from shapely.ops import nearest_points
import shapely
print(L[ins].sum(), np.median(L[ins]))
f0=flows(); print(f0[ins].max(), (f0[ins]>0).mean())
# sample points every 5 m along in-site edges
pts=[];eid=[]
for j in np.where(ins)[0]:
    g=Es.geometry.iloc[j]; n=max(1,int(round(g.length/5)))
    for t in (np.arange(n)+0.5)/n:
        p=g.interpolate(t,normalized=True); pts.append((p.x,p.y)); eid.append(j)
pts=np.array(pts); eid=np.array(eid); print(len(pts))
Bg=B.geometry.values; tree=STRtree(Bg)
uf=B.UFID.values
isH=np.isin(uf,H.UFID.values); isC=np.isin(uf,C.UFID.values)
print(isH.sum(), isC.sum(), (~isH&~isC).sum())
print(B[~isH&~isC].use2.value_counts().head(10))
# ============================================================================
# notebook cell 231: Compute sightlines from buildings to alley points
# ============================================================================
R=15.0
P=shapely.points(pts)
cand_pairs=tree.query(shapely.buffer(P,R), predicate='intersects')  # (2, n)
pi,bi=cand_pairs
print(len(pi))
q=[nearest_points(Bg[b], P[i])[0] for i,b in zip(pi,bi)]
segs=shapely.linestrings([[ (a.x,a.y),(pts[i][0],pts[i][1]) ] for a,i in zip(q,pi)])
# shrink segment slightly at building end to avoid touching own building
segs_s=[shapely.line_interpolate_point(s,0.3) for s in segs]
seg2=shapely.linestrings([[(a.x,a.y),(pts[i][0],pts[i][1])] for a,i in zip(segs_s,pi)])
hits=tree.query(seg2, predicate='crosses')
blocked=np.zeros(len(pi),bool)
for k,b in zip(*hits):
    if b!=bi[k]: blocked[k]=True
# also block if segment crosses interior of own building beyond facade (i.e., point is inside? no)
d=shapely.length(segs)
ok=~blocked
print(ok.mean(), np.median(d[ok]))
VP=pd.DataFrame(dict(i=pi[ok],b=bi[ok],d=d[ok]))
VP.to_pickle(WD+'vis_pairs.pkl'); print(len(VP))
# ============================================================================
# notebook cell 233: Daytime presence per home
# ============================================================================
print(H[['syn_pop','syn_old','syn_teen','pv2035','old2035','n_hh']].describe().T)
Hm=H.set_index('UFID')
pres=np.zeros(len(B)); pres35=np.zeros(len(B))
idxH=np.where(isH)[0]
hh=Hm.loc[uf[idxH]]
adults=(hh.syn_pop-hh.syn_old-hh.syn_teen).clip(lower=0)
pres[idxH]=0.8*hh.syn_old+0.3*adults
print(pd.Series(pres[idxH]).describe())
# ============================================================================
# notebook cell 235: Surveillance scenarios now, 2035, with rooms
# ============================================================================
CAP=3.0
pres=np.minimum(pres,CAP)
pres35=pres.copy(); pres35[idxH]=pres[idxH]*(1-hh.pv2035.values)
shop=np.isin(B.use2.values,['03','04'])&~isH&~isC
pres[shop]=1.0; pres35[shop]=0.8
dec=np.clip((R-VP.d.values)/(R-5),0,1)
Cm=list(C.UFID.values); bidx_of_c=np.array([np.where(uf==u)[0][0] for u in Cm])
def surv(w, rooms=(), room_w=3.0):
    w=w.copy()
    for c in rooms: w[bidx_of_c[c]]=room_w
    s=np.bincount(VP.i.values, weights=w[VP.b.values]*dec, minlength=len(pts))
    return 1-np.exp(-s)
fe=f0[eid]  # flow at sample
segL=np.array([L[j]/max(1,int(round(L[j]/5))) for j in eid])
def metrics(S, thr=0.5):
    watched=S>=thr
    return dict(route_watched=(fe*segL*watched).sum()/(fe*segL).sum(), alley_watched=(segL*watched).sum()/segL.sum(),
                unwatched_route_m=(segL*(~watched)*(fe>20)).sum())
S0=surv(pres); S35=surv(pres35)
rows=[('2026 now',metrics(S0)),('2035 no action',metrics(S35))]
for k in ['team','flow','cover','mix','enc']:
    rows.append(('2035 + '+k, metrics(surv(pres35, SC[k]))))
T=pd.DataFrame({a:b for a,b in rows}).T; print(T.round(3))
print(np.percentile(S0,[10,25,50,75]))
# ============================================================================
# notebook cell 237: Debug room visibility
# ============================================================================
for k in ['team','flow']:
    for c in SC[k]:
        b=bidx_of_c[c]; print(k,c,b,(VP.b==b).sum(), round(Es.geometry[ins].distance(Bg[b]).min(),1), C.flow.iloc[c] if 'flow' in C else '')
# where are unwatched high-flow samples
hi=fe>200
print(hi.sum(), (S0[hi]<0.5).mean())
print(Es.src.value_counts())
# ============================================================================
# notebook cell 239: Loss of watched route and greedy watch plan
# ============================================================================
w_s=fe*segL
lost=(S0>=0.5)&(S35<0.5)
print('lost samples',lost.sum(),'lost route-weighted share',w_s[lost].sum()/w_s.sum(), 'lost alley m', segL[lost].sum())
def score(S): return (w_s*np.minimum(S,1)).sum()/w_s.sum()
base=score(S35); print('mean S 2026',score(S0),'2035',base)
for k in ['team','flow','cover','mix','enc']:
    S=surv(pres35,SC[k]); print(k, round(score(S)-base,4), 'lost recovered', (lost&(S>=.5)).sum())
# greedy 'watch' plan
chosen=[]; cur=pres35.copy()
gains=[]
for it in range(5):
    best=None
    for c in range(len(C)):
        if c in chosen: continue
        S=surv(pres35, chosen+[c]); g=score(S)
        if best is None or g>best[1]: best=(c,g)
    chosen.append(best[0]); gains.append(best[1])
print('watch plan',chosen,[round(g-base,4) for g in gains])
Sw=surv(pres35,chosen); print('lost recovered',(lost&(Sw>=.5)).sum(), metrics(Sw))
# ============================================================================
# notebook cell 241: Per-student unwatched route metres
# ============================================================================
def edge_unw(S):
    u=np.zeros(len(Es)); np.add.at(u, eid, segL*(S<0.5)); return u
def stud_unw(S):
    u=edge_unw(S)
    Ex=np.array([Ainc[k].T @ u for k in range(9)]).T
    return (Pr[stud.j.values]*Ex[stud.j.values]).sum(1)
U0=stud_unw(S0); U35=stud_unw(S35)
print(len(U0), 'median unwatched m per student 2026',np.median(U0),'2035',np.median(U35),'mean',U0.mean(),U35.mean())
print('students with >100 m more', ((U35-U0)>100).sum(), 'p90', np.percentile(U35-U0,90))
for k in ['team','flow','cover','mix','enc']:
    print(k, round(stud_unw(surv(pres35,SC[k])).mean(),1))
# greedy on total student unwatched
chosen=[]; 
cand_ok=[c for c in range(len(C)) if (VP.b==bidx_of_c[c]).any()]
print(len(cand_ok))
for it in range(5):
    best=None
    for c in cand_ok:
        if c in chosen: continue
        v=stud_unw(surv(pres35, chosen+[c])).mean()
        if best is None or v<best[1]: best=(c,v)
    chosen.append(best[0]); print(it,best)
watch=chosen
# ============================================================================
# notebook cell 245: Greedy sensor placement on three layers
# ============================================================================
from scipy.spatial import cKDTree as KD
lst_e=Es.lst.values; print(np.nanpercentile(lst_e[ins],[5,50,95]))
# layers on sample points
Hc=np.c_[H.geometry.centroid.x,H.geometry.centroid.y]
kdH=KD(Hc); old=H.syn_old.values.astype(float); old35=H.old2035.values.astype(float)
dd,ii=kdH.query(pts,k=40,distance_upper_bound=120)
wold=np.zeros(len(pts))
for k in range(40):
    m=np.isfinite(dd[:,k]); wold[m]+=old[ii[m,k]]*np.exp(-dd[m,k]/60)
lay_flow=fe*segL; lay_old=wold*segL
ls=lst_e[eid]; ls=np.where(np.isnan(ls),np.nanmedian(ls),ls)
lay_heat=np.clip(ls-np.percentile(ls,50),0,None)*segL
norm=lambda a:a/a.sum()
Wt=(norm(lay_flow)+norm(lay_old)+norm(lay_heat))/3
kdP=KD(pts); RS=25
cover=kdP.query_ball_point(pts,RS)
def cov_of(sel):
    m=np.zeros(len(pts),bool)
    for s in sel: m[cover[s]]=True
    return m
def layers(m): return dict(flow=norm(lay_flow)[m].sum(), old=norm(lay_old)[m].sum(), heat=norm(lay_heat)[m].sum())
# greedy
sel=[];m=np.zeros(len(pts),bool); curve=[]
gain_vec=lambda m: np.array([Wt[c][~m[c]].sum() for c in [np.array(x) for x in cover]])
for it in range(30):
    g=np.array([Wt[np.array(c)][~m[np.array(c)]].sum() for c in cover])
    s=int(g.argmax()); sel.append(s); m[cover[s]]=True; curve.append((it+1, Wt[m].sum(), layers(m)))
for c in curve[:12]+curve[19:20]+curve[29:30]: print(c[0], round(c[1],3), {k:round(v,3) for k,v in c[2].items()})
# ============================================================================
# notebook cell 247: Sensor coverage of room plans
# ============================================================================
cb=[]
for c in range(len(C)):
    g=Bg[bidx_of_c[c]]
    cb.append(np.array(kdP.query_ball_point([g.centroid.x,g.centroid.y], RS+np.sqrt(g.area/np.pi)),int))
def cov_c(sel):
    m=np.zeros(len(pts),bool)
    for c in sel: m[cb[c]]=True
    return m
res={}
for k in ['team','flow','cover','mix','enc']:
    mm=cov_c(SC[k]); res[k]=(round(Wt[mm].sum(),3),{a:round(b,3) for a,b in layers(mm).items()})
res['watch']=(round(Wt[cov_c(watch)].sum(),3),{a:round(b,3) for a,b in layers(cov_c(watch)).items()})
# best 5 candidate rooms as sensor posts
selc=[];m=np.zeros(len(pts),bool)
for it in range(5):
    g=np.array([Wt[c][~m[c]].sum() if len(c) else 0 for c in cb]); s=int(g.argmax()); selc.append(s); m[cb[s]]=True
res['sense_rooms']=(round(Wt[m].sum(),3),{a:round(b,3) for a,b in layers(m).items()}); sense=selc
for k,v in res.items(): print(k,v)
print('sense rooms',sense,'free 5:',sel[:5])
# 10 sensors: 5 on team rooms + 5 free greedy
m=cov_c(SC['team']).copy(); add=[]
for it in range(5):
    g=np.array([Wt[np.array(c)][~m[np.array(c)]].sum() for c in cover]); s=int(g.argmax()); add.append(s); m[cover[s]]=True
print('team5+free5',round(Wt[m].sum(),3),layers(m))
# ============================================================================
# notebook cell 249: Sensitivity of surveillance result
# ============================================================================
import itertools
out=[]
for thr,Rx,cap in itertools.product([0.4,0.5,0.6],[10,15],[2,3,5]):
    decx=np.clip((Rx-VP.d.values)/(Rx-5),0,1)
    def sv(w,rooms=()):
        w=np.minimum(w.copy(),np.where(shop,1,cap)) 
        for c in rooms: w[bidx_of_c[c]]=3
        s=np.bincount(VP.i.values,weights=w[VP.b.values]*decx,minlength=len(pts)); return 1-np.exp(-s)
    def su(S):
        u=np.zeros(len(Es)); np.add.at(u,eid,segL*(S<thr))
        Ex=np.array([Ainc[k].T@u for k in range(9)]).T; return (Pr[stud.j.values]*Ex[stud.j.values]).sum(1).mean()
    a=su(sv(pres)); b=su(sv(pres35)); t=su(sv(pres35,SC['team'])); w_=su(sv(pres35,watch))
    out.append((thr,Rx,cap,round(a,1),round(b,1),round(t,1),round(w_,1)))
O=pd.DataFrame(out,columns=['thr','R','cap','2026','2035','team','watch']); O['rise%']=(O['2035']/O['2026']-1)*100; O['watch_recover%']=(O['2035']-O['watch'])/(O['2035']-O['2026'])*100
print(O.round(1).to_string())
# ============================================================================
# notebook cell 251: Save surveillance and sensor results
# ============================================================================
import pickle
pickle.dump(dict(pts=pts,eid=eid,segL=segL,fe=fe,S0=S0,S35=S35,Swatch=surv(pres35,watch),Steam=surv(pres35,SC['team']),
  watch=watch,sense=sense,free5=sel[:5],free30=sel,curve=[(a,b,c) for a,b,c in curve],U0=U0,U35=U35,
  Uteam=stud_unw(surv(pres35,SC['team'])),Uwatch=stud_unw(surv(pres35,watch)),sens_table=O,
  cov=res,Wt=Wt,lay=dict(flow=lay_flow,old=lay_old,heat=lay_heat),RS=RS),open(WD+'eyes_sensors.pkl','wb'))
print('saved')
# ============================================================================
# notebook cell 253: Sight and sensor scores for revision
# ============================================================================
Ue=stud_unw(surv(pres35,SC['enc'])); print(Ue.mean(), stud_unw(surv(pres35,SC['team'])).mean())
print(res['enc'], res['team'])
import json
S7=json.load(open(WD+'synthesis.json')); S7['eyes']=dict(team_unseen=float(stud_unw(surv(pres35,SC['team'])).mean()),rev_unseen=float(Ue.mean()),
  team_sense=float(res['team'][0]),rev_sense=float(res['enc'][0])); json.dump(S7,open(WD+'synthesis.json','w')); print(S7['eyes'])
# ============================================================================
# notebook cell 262: Download leaf-on Sentinel-2 crops 2017–2025
# ============================================================================
import os
SD=WD if 'WD' in dir() else 'mokpo/daeseong/'
WD='mokpo/daeseong/'
os.makedirs(WD+'s2',exist_ok=True)
sel={}
for f_ in F:
    d=f_['properties']['datetime'][:10]
    if d[5:7] not in ('05','06','07','08','09','10'): continue
    if d not in sel or f_['properties']['eo:cloud_cover']<sel[d]['properties']['eo:cloud_cover']: sel[d]=f_
print(len(sel), collections.Counter(d[:4] for d in sel))
stack={}
for d,f_ in sorted(sel.items()):
    u=("https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/%s.npy?collection=sentinel-2-l2a&item=%s&assets=B04&assets=B08&assets=SCL")%(bb,f_['id'])
    try:
        a=np.load(io.BytesIO(urllib.request.urlopen(u,timeout=180).read())); stack[d]=a
    except Exception as e: print(d,'ERR',e)
print(len(stack), {d:a.shape for d,a in list(stack.items())[:3]})
np.savez_compressed(WD+'s2/s2_leafon.npz', **{d:a for d,a in stack.items()})
# ============================================================================
# notebook cell 265: Download annual land cover 2017–2023
# ============================================================================
import json, urllib.request, numpy as np, io
WD='mokpo/daeseong/'
bb="126.375,34.785,126.392,34.800"
q={"collections":["io-lulc-annual-v02"],"bbox":[126.375,34.785,126.392,34.800],"limit":50}
r=urllib.request.Request('https://planetarycomputer.microsoft.com/api/stac/v1/search',data=json.dumps(q).encode(),headers={'Content-Type':'application/json'})
js=json.load(urllib.request.urlopen(r,timeout=60))
out={}
for f in js['features']:
    y=f['properties'].get('start_datetime',f['properties'].get('datetime'))[:4]
    u=("https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/%s.npy?collection=io-lulc-annual-v02&item=%s&assets=data")%(bb,f['id'])
    try:
        a=np.load(io.BytesIO(urllib.request.urlopen(u,timeout=120).read())); out[y]=a; print(y,f['id'],a.shape,np.unique(a[0],return_counts=True))
    except Exception as e: print(y,'ERR',e)
np.savez_compressed(WD+'s2/lulc.npz',**out)
# ============================================================================
# notebook cell 268: Test aligned 10 m crop in EPSG:5186
# ============================================================================
import geopandas as gpd
site=gpd.read_file(WD+'site.gpkg').to_crs(5186).geometry.iloc[0]
x0,y0,x1,y1=site.bounds; pad=150
x0-=pad;y0-=pad;x1+=pad;y1+=pad
x0=np.floor(x0/10)*10;y0=np.floor(y0/10)*10;x1=np.ceil(x1/10)*10;y1=np.ceil(y1/10)*10
Wd,Hd=int((x1-x0)/10),int((y1-y0)/10); print(x0,y0,x1,y1,Wd,Hd)
from pyproj import Transformer
tr=Transformer.from_crs(5186,4326,always_xy=True)
lo0,la0=tr.transform(x0,y0); lo1,la1=tr.transform(x1,y1); print(lo0,la0,lo1,la1)
def get(f_):
    u=("https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/%.2f,%.2f,%.2f,%.2f/%dx%d.npy?collection=sentinel-2-l2a&item=%s&assets=B04&assets=B08&assets=SCL&coord_crs=epsg:5186&dst_crs=epsg:5186&resampling=nearest"
       %(x0,y0,x1,y1,Wd,Hd,f_['id']))
    return np.load(io.BytesIO(urllib.request.urlopen(u,timeout=180).read()))
a=get(sel[sorted(sel)[0]]); print(a.shape)
print({k:sel[sorted(sel)[i]]['properties'].get('s2:processing_baseline') for i,k in enumerate(['a','b'])})
print(set(f_['properties'].get('s2:processing_baseline') for f_ in sel.values()))
# ============================================================================
# notebook cell 270: Download aligned Sentinel-2 stack
# ============================================================================
js2=stac({"collections":["sentinel-2-l2a"],"bbox":[lo0,la0,lo1,la1],"datetime":"2017-01-01T00:00:00Z/2025-12-31T00:00:00Z","query":{"eo:cloud_cover":{"lt":40}},"limit":1000})
sel={}
for f_ in js2['features']:
    d=f_['properties']['datetime'][:10]
    if d[5:7] not in ('05','06','07','08','09','10'): continue
    if d not in sel or f_['properties']['eo:cloud_cover']<sel[d]['properties']['eo:cloud_cover']: sel[d]=f_
print(len(js2['features']),len(sel),collections.Counter(d[:4] for d in sel))
from concurrent.futures import ThreadPoolExecutor
def g2(d):
    try: return d,get(sel[d])
    except Exception as e: return d,None
with ThreadPoolExecutor(6) as ex: R=list(ex.map(g2,sorted(sel)))
stk={d:a for d,a in R if a is not None}; print(len(stk))
meta={d:dict(pb=sel[d]['properties'].get('s2:processing_baseline'),cc=sel[d]['properties']['eo:cloud_cover'],id=sel[d]['id']) for d in stk}
np.savez_compressed(WD+'s2/s2_5186.npz',**stk); json.dump(dict(meta=meta,grid=[x0,y0,x1,y1,Wd,Hd]),open(WD+'s2/s2_meta.json','w'))
# ============================================================================
# notebook cell 272: Annual NDVI medians and per-pixel trend
# ============================================================================
Z=np.load(WD+'s2/s2_5186.npz'); M=json.load(open(WD+'s2/s2_meta.json'))['meta']
years=range(2017,2026); ndv={}
nobs={}
for y in years:
    L_=[]
    for d in sorted(Z.files):
        if not d.startswith(str(y)): continue
        a=Z[d].astype(float); pb=float(M[d]['pb'])
        if pb>=4: a[:2]-=1000
        ok=np.isin(Z[d][2],[4,5,7])&(Z[d][3]>0)&(a[0]>0)&(a[1]>0)
        if ok.mean()<0.5: continue
        n=(a[1]-a[0])/(a[1]+a[0]); n[~ok]=np.nan; L_.append(n)
    ndv[y]=np.nanmedian(np.array(L_),0); nobs[y]=len(L_)
print(nobs)
NDV=np.array([ndv[y] for y in years])
print([round(np.nanmean(ndv[y]),3) for y in years])
from scipy.stats import theilslopes
yy=np.array(list(years))
slope=np.full(NDV.shape[1:],np.nan)
for i in range(NDV.shape[1]):
    for j in range(NDV.shape[2]):
        v=NDV[:,i,j]; m=np.isfinite(v)
        if m.sum()>=6: slope[i,j]=theilslopes(v[m],yy[m])[0]
print(np.nanpercentile(slope,[5,25,50,75,95]))
np.savez_compressed(WD+'s2/ndvi_annual.npz',NDV=NDV,slope=slope,years=yy)
# ============================================================================
# notebook cell 274: Compare greening at empty vs lived-in houses
# ============================================================================
from scipy.stats import mannwhitneyu
from scipy.ndimage import uniform_filter
exec(open(WD+'ctx.py').read())
def pix(xy):
    j=((xy[:,0]-x0)//10).astype(int); i=((y1-xy[:,1])//10).astype(int); return i,j
sl3=uniform_filter(np.nan_to_num(slope),3)
n25=np.nanmean(NDV[-3:],0); n17=np.nanmean(NDV[:3],0)
def samp(g):
    xy=np.c_[g.centroid.x,g.centroid.y]; i,j=pix(xy); return slope[i,j], n25[i,j]-n17[i,j], n25[i,j]
Cs=samp(C.geometry); Hs=samp(H.geometry)
for k,nm in enumerate(['slope/yr','change 23-25 vs 17-19','ndvi 23-25']):
    a,b=Cs[k][np.isfinite(Cs[k])],Hs[k][np.isfinite(Hs[k])]
    print(nm,'empty',round(np.median(a),4),'lived-in',round(np.median(b),4), 'p',mannwhitneyu(a,b).pvalue)
# local matched difference
kdHH=cKDTree(np.c_[H.geometry.centroid.x,H.geometry.centroid.y])
dl=[]
for c,(x,y) in enumerate(zip(C.geometry.centroid.x,C.geometry.centroid.y)):
    nb=kdHH.query_ball_point([x,y],60)
    if len(nb)>=3 and np.isfinite(Cs[1][c]): dl.append(Cs[1][c]-np.nanmean(Hs[1][nb]))
dl=np.array(dl); print('local diff empty-minus-neighbours', np.median(dl), np.mean(dl), (dl>0).mean(), len(dl))
from scipy.stats import wilcoxon; print(wilcoxon(dl))
# pv2035 relation for homes
m=np.isfinite(Hs[1]); from scipy.stats import spearmanr; print('homes: change vs pv2035',spearmanr(Hs[1][m],H.pv2035.values[m]))
# ============================================================================
# notebook cell 276: Block-level greening and extreme pixels
# ============================================================================
ch=n25-n17
inside=np.zeros_like(ch,bool)
ii,jj=np.mgrid[0:ch.shape[0],0:ch.shape[1]]
X=x0+(jj+.5)*10; Y=y1-(ii+.5)*10
import shapely
inside=shapely.contains_xy(site,X,Y)
print('site pixels',inside.sum(),'mean change',np.nanmean(ch[inside]), 'site ndvi 17-19',np.nanmean(n17[inside]),'23-25',np.nanmean(n25[inside]))
# 50 m blocks
B5=5
rows=[]
cx_=np.c_[C.geometry.centroid.x,C.geometry.centroid.y]; hx_=np.c_[H.geometry.centroid.x,H.geometry.centroid.y]
for bi in range(0,ch.shape[0]-B5+1,B5):
    for bj in range(0,ch.shape[1]-B5+1,B5):
        sub=inside[bi:bi+B5,bj:bj+B5]
        if sub.mean()<0.8: continue
        xa,xb=x0+bj*10,x0+(bj+B5)*10; ya,yb=y1-(bi+B5)*10,y1-bi*10
        nc=((cx_[:,0]>=xa)&(cx_[:,0]<xb)&(cx_[:,1]>=ya)&(cx_[:,1]<yb)).sum()
        nh=((hx_[:,0]>=xa)&(hx_[:,0]<xb)&(hx_[:,1]>=ya)&(hx_[:,1]<yb)).sum()
        rows.append((nc,nh,np.nanmean(ch[bi:bi+B5,bj:bj+B5]),np.nanmean(n17[bi:bi+B5,bj:bj+B5])))
Rb=pd.DataFrame(rows,columns=['nc','nh','ch','n17']); Rb['share']=Rb.nc/(Rb.nc+Rb.nh).replace(0,np.nan)
print(len(Rb)); print(spearmanr(Rb.share,Rb.ch,nan_policy='omit'), spearmanr(Rb.nc,Rb.ch))
# biggest change pixels inside site
o=np.argsort(np.where(inside,np.nan_to_num(ch,nan=0),0).ravel())
for k in list(o[-5:])+list(o[:5]):
    i,j=np.unravel_index(k,ch.shape); print(round(ch[i,j],3), round(X[i,j]),round(Y[i,j]))
# ============================================================================
# notebook cell 278: Inspect greening hotspots
# ============================================================================
B=gpd.read_file(WD+'site_buildings.gpkg')
from shapely.geometry import Point
for (x,y) in [(143690,245140),(143510,244525)]:
    p=Point(x,y); near=B[B.distance(p)<25]
    print((x,y), len(near), near[['use2','yr','USEAPR_DAY','TOTALAREA']].to_string()[:600])
    print('in site', site.contains(p), 'dist to site edge', site.exterior.distance(p))
# fraction of site with |change|>0.1
print((np.abs(ch[inside])>0.1).mean(), (ch[inside]>0.1).mean(), (ch[inside]<-0.1).mean())
# ============================================================================
# notebook cell 280: Save satellite results
# ============================================================================
pickle.dump(dict(ch=ch,n17=n17,n25=n25,inside=inside,grid=(x0,y0,x1,y1),nobs=nobs,
  site_mean=[float(np.nanmean(ndv[y][inside])) for y in years],
  empty_med=float(np.nanmedian(Cs[1])),lived_med=float(np.nanmedian(Hs[1])),p_mw=float(mannwhitneyu(Cs[1][np.isfinite(Cs[1])],Hs[1][np.isfinite(Hs[1])]).pvalue),
  local_p=float(wilcoxon(dl).pvalue),local_pos=float((dl>0).mean()),n_local=len(dl),
  gain=float((ch[inside]>0.1).mean()),loss=float((ch[inside]<-0.1).mean()),n_scenes=int(sum(nobs.values())),
  rho_pv=float(spearmanr(Hs[1][m],H.pv2035.values[m])[0])),open(WD+'satellite.pkl','wb'))
print([round(v,3) for v in [np.nanmean(ndv[y][inside]) for y in years]])
# ============================================================================
# notebook cell 283: Check streetlight data access and graph edges
# ============================================================================
import urllib.request
for u in ['https://www.data.go.kr/data/15017321/standard.do','https://api.data.go.kr/openapi/tn_pubr_public_scrty_lmp_api']:
    try:
        r=urllib.request.urlopen(u,timeout=30); print(u, r.status, len(r.read()))
    except Exception as e: print(u,'ERR',e)
import pickle,networkx as nx
WD='mokpo/daeseong/'
G=pickle.load(open(WD+'walk_graph3.pkl','rb'))
e=next(iter(G.edges(data=True))); print(type(G), G.number_of_edges(), e)
# ============================================================================
# notebook cell 285: Set up evening sight model and edge mapping
# ============================================================================
exec(open(WD+'ctx.py').read())
Z=pickle.load(open(WD+'eyes_sensors.pkl','rb')); VP=pd.read_pickle(WD+'vis_pairs.pkl')
B=gpd.read_file(WD+'site_buildings.gpkg'); uf=B.UFID.values
isH=np.isin(uf,H.UFID.values); idxH=np.where(isH)[0]; hh=H.set_index('UFID').loc[uf[idxH]]
shop=np.isin(B.use2.values,['03','04'])&~isH&~np.isin(uf,C.UFID.values)
bidx_of_c=np.array([np.where(uf==u)[0][0] for u in C.UFID.values])
adults=(hh.syn_pop-hh.syn_old-hh.syn_teen).clip(lower=0)
def presence(old_w,ad_w,shop_w,y2035=True):
    w=np.zeros(len(B)); w[idxH]=np.minimum(old_w*hh.syn_old+ad_w*adults,3)*((1-hh.pv2035.values) if y2035 else 1); w[shop]=shop_w; return w
pres_day=presence(0.8,0.3,0.8); pres_eve=presence(0.9,0.8,0.3)
pts,eid,segL=Z['pts'],Z['eid'],Z['segL']
dec=np.clip((15-VP.d.values)/10,0,1)
def surv(w,rooms=(),room_w=3.0):
    w=w.copy()
    for c in rooms: w[bidx_of_c[c]]=room_w
    s=np.bincount(VP.i.values,weights=w[VP.b.values]*dec,minlength=len(pts)); return 1-np.exp(-s)
# edge -> Es index
key=lambda a,b: (tuple(np.round(a,1)),tuple(np.round(b,1)))
emap={}
for j,g in enumerate(Es.geometry):
    c=list(g.coords); a,b=c[0],c[-1]; emap[key(a,b)]=j; emap[key(b,a)]=j
miss=0
for u,v in list(G.edges())[:2000]:
    if key(u,v) not in emap: miss+=1
print('unmapped of 2000',miss)
print('day vs eve mean S', surv(pres_day).mean(), surv(pres_eve).mean())
# ============================================================================
# notebook cell 287: Evening walks home from rooms
# ============================================================================
VPd=VP.d.values
def lit(w,rooms=()):
    w=w.copy()
    for c in rooms: w[bidx_of_c[c]]=3
    lw=np.where(w>0.2,1.0,0.0)
    for c in rooms: lw[bidx_of_c[c]]=2.0   # room: shopfront light reaches 15 m
    reach=np.where(lw[VP.b.values]>=2,15,8)
    ok=(VPd<=reach)&(lw[VP.b.values]>0)
    return np.bincount(VP.i.values[ok],minlength=len(pts))>0
def eve_bad(rooms):
    S=surv(pres_eve,rooms); L_=lit(pres_eve,rooms); return ~((S>=0.5)&L_)
def edge_bad_len(bad):
    u=np.zeros(len(Es)); np.add.at(u,eid,segL*bad); return u
stud_home=[hnode[h] for h in stud.home]
old_people=Pp[Pp.age>=65]; old_home=[hnode[h] for h in old_people.home]
import functools
@functools.lru_cache(None)
def sp_from(src):
    return nx.single_source_dijkstra(G,src,weight='len',cutoff=1500)
def trips(rooms, homes):
    rn=[cnode[c] for c in rooms]; res=[]
    dists=[sp_from(r) for r in rn]
    for h in homes:
        best=None
        for k,(D,P) in enumerate(dists):
            if h in D and (best is None or D[h]<best[0]): best=(D[h],k,P[h])
        res.append(best)
    return res
def trip_bad(rooms, homes, maxlen=400):
    bad=edge_bad_len(eve_bad(rooms)); out=[]
    for t in trips(rooms,homes):
        if t is None or t[0]>maxlen: out.append(np.nan); continue
        p=t[2]; out.append(sum(bad[emap[key(a,b)]] for a,b in zip(p[:-1],p[1:])))
    return np.array(out), np.array([np.nan if t is None else t[0] for t in trips(rooms,homes)])
for k in ['team','enc']:
    b,d=trip_bad(SC[k],stud_home); m=np.isfinite(b)
    print(k,'students within 400 m',m.sum(),'median trip',np.nanmedian(d[m]),'mean dark-unseen m',np.nanmean(b), 'share of trip',np.nansum(b)/np.nansum(d[m]))
w=Z['watch']; b,d=trip_bad(w,stud_home); m=np.isfinite(b); print('watch',m.sum(),np.nanmean(b),np.nansum(b)/np.nansum(d[m]))
# ============================================================================
# notebook cell 289: Dark unseen stretches per student
# ============================================================================
def trip_stats(rooms, homes):
    bad=edge_bad_len(eve_bad(rooms)); Le=Es.len.values
    B_,D_,R_=[],[],[]
    for t in trips(rooms,homes):
        if t is None: B_.append(np.nan);D_.append(np.nan);R_.append(np.nan);continue
        p=t[2]; js=[emap[key(a,b)] for a,b in zip(p[:-1],p[1:])]
        bl=np.array([bad[j] for j in js]); ll=np.array([Le[j] for j in js])
        run=0;mx=0
        for b_,l_ in zip(bl,ll):
            if b_>0.5*l_: run+=l_; mx=max(mx,run)
            else: run=0
        B_.append(bl.sum());D_.append(t[0]);R_.append(mx)
    return np.array(B_),np.array(D_),np.array(R_)
res={}
for k,r in [('team',SC['team']),('revision',SC['enc']),('watch',Z['watch'])]:
    b,d,r_=trip_stats(r,stud_home); res[k]=(b,d,r_)
    print(k,'walk',round(np.nanmedian(d)),'dark-unseen mean',round(np.nanmean(b)),'longest run median',round(np.nanmedian(r_)),'p90',round(np.nanpercentile(r_,90)),'students with run>100m',int((r_>100).sum()))
# ============================================================================
# notebook cell 291: Greedy evening room plan
# ============================================================================
import time
t0=time.time()
uniq_h=sorted(set(stud_home)); hpos={h:i for i,h in enumerate(uniq_h)}; sidx=np.array([hpos[h] for h in stud_home])
NC=len(C); Dm=np.full((NC,len(uniq_h)),np.inf); Pe={}
for c in range(NC):
    D,P=sp_from(cnode[c])
    for h,i in hpos.items():
        if h in D:
            Dm[c,i]=D[h]; p=P[h]; Pe[(c,i)]=np.array([emap[key(a,b)] for a,b in zip(p[:-1],p[1:])],int)
print('paths',time.time()-t0)
def obj(rooms):
    bad=edge_bad_len(eve_bad(rooms))
    dd=Dm[rooms][:,sidx]; k=dd.argmin(0)
    tot=0
    for s,(kk,i) in enumerate(zip(k,sidx)):
        e_=Pe.get((rooms[kk],i))
        if e_ is not None: tot+=bad[e_].sum()
    return tot/len(sidx)
print('team',obj(list(SC['team'])),'rev',obj(list(SC['enc'])))
chosen=[]
for it in range(5):
    best=None
    for c in range(NC):
        if c in chosen: continue
        v=obj(chosen+[c])
        if best is None or v<best[1]: best=(c,v)
    chosen.append(best[0]); print(it,best,round(time.time()-t0))
eve_plan=chosen
# ============================================================================
# notebook cell 293: Evening walk stats with and without room light
# ============================================================================
def obj_full(rooms, lit_rooms=True):
    bad=edge_bad_len(eve_bad(rooms if lit_rooms else []))
    dd=Dm[rooms][:,sidx]; k=dd.argmin(0); Le=Es.len.values
    B_,D_,R_=[],[],[]
    for kk,i in zip(k,sidx):
        e_=Pe.get((rooms[kk],i))
        if e_ is None: B_.append(np.nan);D_.append(np.nan);R_.append(np.nan);continue
        bl=bad[e_]; ll=Le[e_]; run=mx=0
        for b_,l_ in zip(bl,ll):
            run = run+l_ if b_>0.5*l_ else 0; mx=max(mx,run)
        B_.append(bl.sum());D_.append(ll.sum());R_.append(mx)
    return np.array(B_),np.array(D_),np.array(R_)
EV={}
for k,r in [('team',list(SC['team'])),('revision',list(SC['enc'])),('evening',eve_plan)]:
    for litf in (True,False):
        b,d,r_=obj_full(r,litf); EV[(k,litf)]=(b,d,r_)
        print(k,'lit' if litf else 'dark', 'walk',round(np.nanmedian(d)),'bad mean',round(np.nanmean(b),1),'share',round(np.nansum(b)/np.nansum(d),3),'run p50/p90',round(np.nanmedian(r_)),round(np.nanpercentile(r_,90)),'>100m',int((r_>100).sum()))
pickle.dump(dict(EV=EV,eve_plan=eve_plan,pts=pts,bad_rev=eve_bad(list(SC['enc'])),bad_rev_dark=eve_bad([]),bad_team=eve_bad(list(SC['team'])),bad_eve=eve_bad(eve_plan)),open(WD+'evening.pkl','wb'))
# ============================================================================
# notebook cell 295: Path usage and what each revision room would measure
# ============================================================================
def usage(rooms):
    dd=Dm[rooms][:,sidx]; k=dd.argmin(0); u=np.zeros(len(Es))
    for kk,i in zip(k,sidx):
        e_=Pe.get((rooms[kk],i))
        if e_ is not None: np.add.at(u,e_,1)
    return u
def edge_badfrac(bad):
    u=np.zeros(len(Es)); l=np.zeros(len(Es)); np.add.at(u,eid,segL*bad); np.add.at(l,eid,segL); return np.where(l>0,u/np.maximum(l,1e-9),np.nan)
EVp=pickle.load(open(WD+'evening.pkl','rb'))
EVp.update(use_rev=usage(list(SC['enc'])),use_eve=usage(eve_plan),use_team=usage(list(SC['team'])),
  bf_rev=edge_badfrac(EVp['bad_rev']),bf_eve=edge_badfrac(EVp['bad_eve']),bf_team=edge_badfrac(EVp['bad_team']),n_stud=len(sidx))
# five revision rooms: what a sensor would see
Wt=Z['Wt']; kdP=cKDTree(pts)
rows=[]
for c in SC['enc']:
    g=C.geometry.iloc[c]; idx=kdP.query_ball_point([g.centroid.x,g.centroid.y],25+np.sqrt(g.area/np.pi))
    rows.append(dict(c=c,flow=float(C.flow.iloc[c]),old5=int(C.old5.iloc[c]),alone5=int(C.alone5.iloc[c]),lst=float(C.lst.iloc[c]),
       unseen35=float((Z['S35'][idx]<0.5).mean()) if idx else np.nan, dark9=float(EVp['bad_rev'][idx].mean()) if idx else np.nan,
       year=float(C.yr.iloc[c]) if 'yr' in C else np.nan, empty50=int(len(cKDTree(np.c_[C.geometry.centroid.x,C.geometry.centroid.y]).query_ball_point([g.centroid.x,g.centroid.y],50))-1)))
R5=pd.DataFrame(rows); print(R5.round(2)); EVp['rooms5']=R5
pickle.dump(EVp,open(WD+'evening.pkl','wb'))
# ============================================================================
# notebook cell 298: Check kernel state
# ============================================================================
try:
    Dm; print('kernel alive')
except NameError: print('LOST')
# ============================================================================
# notebook cell 300: Five plans across sight, walk home and sensing
# ============================================================================
WD='mokpo/daeseong/'
exec(open(WD+'ctx.py').read()); exec(open(WD+'ctx_night.py').read())
EVp=pickle.load(open(WD+'evening.pkl','rb'))
plans=[('team',list(SC['team'])),('revision',list(SC['enc'])),('watch',list(Z['watch'])),('sense',list(Z['sense'])),('evening',list(EVp['eve_plan']))]
rows=[]
for k,r in plans:
    U=stud_unw(surv(pres_day,r)); b,d,rr=walk_home(r)
    rows.append(dict(plan=k,unseen_school=U.mean(),dark_home=np.nanmean(b),walk=np.nanmedian(d),run100=int((rr>100).sum()),sense=sense(r),
        old5=int(H.syn_old.values[(Mo[r].min(0)<=300)].sum()), flow=float(C.flow.iloc[r].sum())))
M=pd.DataFrame(rows).set_index('plan'); print(M.round(3))
M.to_pickle(WD+'night_matrix.pkl')
# ============================================================================
# notebook cell 302: Day table for five placements
# ============================================================================
Md=np.load(WD+'Mo_distance.npy'); Mtob=np.load(WD+'Mo_tobler.npy'); Mac=np.load(WD+'Mo_access.npy'); Mtt=np.load(WD+'prox_Mt.npy')
old=H.syn_old.values.astype(float); teen=H.syn_teen.values.astype(float)
rows=[]
for k in ['team','flow','cover','mix','enc']:
    r=list(SC[k]); f=lambda M,w: 100*w[(M[r].min(0)<=300)].sum()/w.sum()
    rows.append(dict(plan=k,distance=f(Md,old),tobler=f(Mtob,old),access=f(Mac,old),teen5=f(Mtt,teen),flow=float(C.flow.iloc[r].sum()),meet=float(C.enc.iloc[r].sum())))
D=pd.DataFrame(rows).set_index('plan'); D['meet']=D.meet/D.meet['team']; print(D.round(2)); D.to_pickle(WD+'day_matrix.pkl')
# ============================================================================
# notebook cell 378: Winter sun hours on every alley point
# ============================================================================
exec(open('mokpo/daeseong/winter.py').read())
import datetime as dt
print('known heights', np.isfinite(B.h).sum(), len(B), 'terrain range', np.nanmin(Tc), np.nanmax(Tc))
for d in [dt.date(2025,12,21)]:
    for hh in [9,12,15]:
        print(hh, np.round(sunpos(dt.datetime(2025,12,21,hh,0)),1))
H21=sun_hours(dt.date(2025,12,21)); H15=sun_hours(dt.date(2026,1,15))
print(np.percentile(H21,[10,25,50,75,90]), (H21<1).mean(), (H15<1).mean())
np.savez(WD+'winter_sun.npz',H21=H21,H15=H15)
# ============================================================================
# notebook cell 380: Steep, shaded and icy alley segments
# ============================================================================
WD='mokpo/daeseong/'
exec(open(WD+'ctx.py').read())
Wn=np.load(WD+'winter_sun.npz'); H21,H15=Wn['H21'],Wn['H15']
Z=pickle.load(open(WD+'eyes_sensors.pkl','rb')); pts,eid,segL=Z['pts'],Z['eid'],Z['segL']
key=lambda a,b:(tuple(np.round(a,1)),tuple(np.round(b,1)))
emap={}
for j,g in enumerate(Es.geometry):
    c=list(g.coords); emap[key(c[0],c[-1])]=j; emap[key(c[-1],c[0])]=j
slope=np.full(len(Es),np.nan); steps=np.zeros(len(Es),bool)
for u,v,d in G.edges(data=True):
    j=emap.get(key(u,v))
    if j is None: continue
    if np.isfinite(d.get('zu',np.nan)) and np.isfinite(d.get('zv',np.nan)) and d['len']>0: slope[j]=abs(d['zu']-d['zv'])/d['len']
    steps[j]=bool(d.get('steps',False))
# per-edge winter sun: share of the edge's points with < 1 h direct sun on 15 Jan
shade=np.zeros(len(Es)); cnt=np.zeros(len(Es)); np.add.at(shade,eid,segL*(H15<1)); np.add.at(cnt,eid,segL)
shade_frac=np.where(cnt>0,shade/np.maximum(cnt,1e-9),np.nan)
icy=ins&((slope>=0.05)|steps)&(shade_frac>=0.5)
print('in-site alley m',L[ins].sum().round(),'steep m',L[ins&((slope>=0.05)|steps)].sum().round(),'shaded m',L[ins&(shade_frac>=0.5)].sum().round(),'icy m',L[icy].sum().round(), 'n icy',icy.sum())
f=flows(); print('student walking on icy (flow-weighted share of in-site walking)', (f*L*icy).sum()/(f*L*ins).sum())
np.savez(WD+'winter_edges.npz',slope=slope,steps=steps,shade_frac=shade_frac,icy=icy)
# ============================================================================
# notebook cell 382: Rest-limited reach of older residents, summer and winter
# ============================================================================
import networkx as nx
print(Es.columns.tolist()); 
w_=pd.to_numeric(Es.w,errors='coerce'); print(w_.describe())
icy_edges=set()
for u,v in G.edges():
    j=emap.get(key(u,v))
    if j is not None and icy[j]: icy_edges.add((u,v))
Gw=G.copy(); Gw.remove_edges_from(list(icy_edges)); print('removed',len(icy_edges))
# main roads: edges outside site or width >= 12 -> bus/main-road nodes
main_nodes=set()
for u,v,d in G.edges(data=True):
    j=emap.get(key(u,v))
    if j is None: continue
    if (np.isfinite(w_[j]) and w_[j]>=12): main_nodes.update([u,v])
print('main nodes',len(main_nodes))
olds=H.syn_old.values.astype(float); home_nodes=hnode
def reach(Gx, rooms, R=200):
    rnodes=set(cnode[c] for c in rooms)
    cache={}
    def ball(n):
        if n not in cache: cache[n]=nx.single_source_dijkstra_path_length(Gx,n,cutoff=R,weight='len') if n in Gx else {n:0}
        return cache[n]
    out_main=np.zeros(len(H),bool); out_room=np.zeros(len(H),bool); out_len=np.zeros(len(H))
    for i,h in enumerate(home_nodes):
        seen=set(ball(h).keys()); frontier=[n for n in seen if n in rnodes]; done=set()
        while frontier:
            n=frontier.pop(); 
            if n in done: continue
            done.add(n); b=ball(n); new=set(b.keys())-seen; seen|=set(b.keys())
            frontier+= [m for m in b if m in rnodes and m not in done]
        out_main[i]=bool(seen & main_nodes); out_room[i]=bool(seen & rnodes); out_len[i]=len(seen)
    return out_main,out_room,out_len
res={}
for k,r in [('none',[]),('team',list(SC['team'])),('revision',list(SC['enc']))]:
    for season,Gx in [('normal',G),('winter',Gw)]:
        m,rm,ln=reach(Gx,r); res[(k,season)]=(m,rm,ln)
        print(k,season,'65+ reaching a main road',round((olds*m).sum()/olds.sum(),3),'reaching a room',round((olds*rm).sum()/olds.sum(),3),'mean nodes',round(np.average(ln,weights=olds+1e-9)))
# ============================================================================
# notebook cell 384: Detours in winter and a rest-stop placement
# ============================================================================
import time
# detour to the nearest main road, normal vs winter
src='__main__'
def dist_to_main(Gx):
    Gt=Gx.copy(); Gt.add_node(src)
    for n in main_nodes:
        if n in Gt: Gt.add_edge(src,n,len=0)
    D=nx.single_source_dijkstra_path_length(Gt,src,weight='len'); return np.array([D.get(h,np.inf) for h in home_nodes])
d0=dist_to_main(G); d1=dist_to_main(Gw)
m=olds>0
print('65+ homes',m.sum(),'median to main road',np.median(d0[m]),'winter',np.median(d1[np.isfinite(d1)&m]),'cut off in winter',(~np.isfinite(d1[m])).sum(), 'longer by >50 m', ((d1[m]-d0[m])>50).sum())
t0=time.time()
def obj(r):
    mm,rm,ln=reach(Gw,r); return (olds*mm).sum()+(olds*ln).sum()/2000
chosen=[]; 
cand=[c for c in range(len(C))]
for it in range(5):
    best=None
    for c in cand:
        if c in chosen: continue
        v=obj(chosen+[c])
        if best is None or v>best[1]: best=(c,v)
    chosen.append(best[0]); print(it,best,round(time.time()-t0))
rest_plan=chosen
for season,Gx in [('normal',G),('winter',Gw)]:
    mm,rm,ln=reach(Gx,rest_plan); res[('rest',season)]=(mm,rm,ln)
    print('rest',season,round((olds*mm).sum()/olds.sum(),3),round((olds*rm).sum()/olds.sum(),3),round(np.average(ln,weights=olds+1e-9)))
pickle.dump(dict(res=res,rest_plan=rest_plan,d0=d0,d1=d1,icy=icy,H15=H15,H21=H21,olds=olds),open(WD+'winter_rest.pkl','wb'))
# ============================================================================
# notebook cell 400: Inspect DEM and Mokpo summer weather
# ============================================================================
import rasterio, numpy as np, pandas as pd, os, glob, geopandas as gpd
r=rasterio.open('INPUT/Downloads/mokpo_dem_crop.tif'); print(r.crs, r.res, r.shape, r.bounds)
WD='mokpo/daeseong/'
site=gpd.read_file(WD+'site.gpkg').to_crs(5186); print(site.total_bounds)
epw=glob.glob(os.environ['CS_WORKDIR']+'/.cache/mokpo_epw/**/*.epw',recursive=True); print(epw)
cols=['yr','mo','dy','hr','mi','src','Tdb','Tdp','RH','P','ExtH','ExtN','IR','GHI','DNI','DHI','GHIll','DNIll','DHIll','Zl','WD','WS','TSC','OSC','vis','ceil','pw','pwc','pwat','aod','snow','dsls','alb','rain','rainh']
E=pd.read_csv(epw[0],skiprows=8,header=None,names=cols)
J=E[E.mo.isin([7,8])]
d=J[(J.hr>=11)&(J.hr<=17)]
print(d[['Tdb','RH','WS','GHI','DNI']].describe().round(1))
print('dir share (day JA):',(d.WD//45*45%360).value_counts(normalize=True).sort_index().round(2).to_dict())
dmax=J.groupby(['mo','dy']).Tdb.max(); print('days Tmax>=30:',(dmax>=30).sum(),'>=32:',(dmax>=32).sum(), 'p90 Tmax',dmax.quantile(.9))
# ============================================================================
# notebook cell 402: Prepare terrain grid and buildings for CFD
# ============================================================================
import numpy as np, geopandas as gpd, pandas as pd, rasterio, pickle
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
WD='mokpo/daeseong/'
site=gpd.read_file(WD+'site.gpkg').to_crs(5186).geometry.iloc[0]
cx,cy=site.centroid.x,site.centroid.y; print('centre',cx,cy)
B=pd.concat([gpd.read_file(WD+f).to_crs(5186) for f in ('buildings.gpkg','site_buildings.gpkg')],ignore_index=True)
print(len(B), B.total_bounds)
h=pd.to_numeric(B.HEIGHT,errors='coerce'); fl=pd.to_numeric(B.GRND_FLR,errors='coerce')
B['h']=np.where(h>2,h,np.where(fl>0,fl*3.0+1,7.0)); print(B.h.describe().round(1))
# DEM to 5186, 4 m grid over 2000 m square
R=1000; res=4.0; W=int(2*R/res)
tr=from_origin(cx-R,cy+R,res,res); dem=np.full((W,W),np.nan,np.float32)
src=rasterio.open('INPUT/Downloads/mokpo_dem_crop.tif')
reproject(rasterio.band(src,1),dem,dst_transform=tr,dst_crs='EPSG:5186',resampling=Resampling.bilinear,dst_nodata=np.nan)
print('dem nan share',np.isnan(dem).mean(), np.nanmin(dem),np.nanmax(dem))
# compare to graph-node elevations
G=pickle.load(open(WD+'walk_graph3.pkl','rb'))
P=[];Z=[]
for u,v,d in G.edges(data=True):
    for n,k in ((u,'zu'),(v,'zv')):
        if d.get(k) is not None and np.isfinite(d.get(k)): P.append(n);Z.append(d[k])
P=np.array(P);Z=np.array(Z)
ii=((cy+R-P[:,1])/res).astype(int); jj=((P[:,0]-(cx-R))/res).astype(int); ok=(ii>=0)&(ii<W)&(jj>=0)&(jj<W)
dz=dem[ii[ok],jj[ok]]-Z[ok]; print('DEM - node z: mean %.1f sd %.1f n %d'%(np.nanmean(dz),np.nanstd(dz),ok.sum()))
np.savez(WD+'dem4m.npz',dem=dem,x0=cx-R,y1=cy+R,res=res)
# ============================================================================
# notebook cell 426: Compute sky view factor and sun/shade on hot afternoons
# ============================================================================
exec(open('mokpo/daeseong/summer_geom.py').read())
import time, glob, os
t=time.time(); SVF=svf(36); print('svf',time.time()-t, np.percentile(SVF,[5,25,50,75,95]).round(2))
epw=glob.glob(os.environ['CS_WORKDIR']+'/.cache/mokpo_epw/**/*.epw',recursive=True)[0]
cols=['yr','mo','dy','hr','mi','src','Tdb','Tdp','RH','P','ExtH','ExtN','IR','GHI','DNI','DHI','GHIll','DNIll','DHIll','Zl','WD','WS','TSC','OSC','vis','ceil','pw','pwc','pwat','aod','snow','dsls','alb','rain','rainh']
E=pd.read_csv(epw,skiprows=8,header=None,names=cols)
J=E[E.mo.isin([7,8])].copy(); dmax=J.groupby(['mo','dy']).Tdb.transform('max')
HOT=J[(dmax>=30)&(J.hr>=10)&(J.hr<=18)].copy(); print('hot hours',len(HOT), HOT.groupby(['mo','dy']).ngroups,'days')
LIT=np.zeros((len(HOT),len(pts)),bool); ALT=np.zeros(len(HOT)); AZ=np.zeros(len(HOT))
t=time.time()
for i,(mo,dy,hr) in enumerate(zip(HOT.mo,HOT.dy,HOT.hr)):
    w=dt.datetime(2024,mo,dy,0,0)+dt.timedelta(hours=hr-0.5)
    ALT[i],AZ[i]=sunpos(w); LIT[i]=lit_at(ALT[i],AZ[i])
print('lit',time.time()-t, 'mean lit share by hour', pd.Series(LIT.mean(1),index=HOT.hr.values).groupby(level=0).mean().round(2).to_dict())
np.savez(WD+'summer_geom.npz',SVF=SVF,LIT=LIT,ALT=ALT,AZ=AZ,z0=z0,hot_idx=HOT.index.values)
HOT.to_pickle(WD+'summer_hot_hours.pkl')
# ============================================================================
# notebook cell 428: Sanity-check Tmrt and UTCI on a hot afternoon
# ============================================================================
exec(open(WD+'summer_utci.py').read())
G_=np.load(WD+'summer_geom.npz'); SVF=G_['SVF']; LIT=G_['LIT']; ALT=G_['ALT']
r=HOT.reset_index(drop=True)
i=int(np.where((r.mo==8)&(r.hr==14))[0][0]); row=r.iloc[i]; print(row[['mo','dy','hr','Tdb','RH','WS','WD','GHI','DNI','DHI','IR']].to_dict(), 'alt',ALT[i])
T=tmrt(row.Tdb,row.GHI,row.DNI,row.DHI,row.IR,ALT[i],LIT[i],SVF)
print('Tmrt sun',np.percentile(T[LIT[i]],[10,50,90]).round(1),'shade',np.percentile(T[~LIT[i]],[10,50,90]).round(1) if (~LIT[i]).any() else '-')
U=utci(row.Tdb,T,np.full(len(T),1.0),row.RH); print('UTCI v=1',np.percentile(U,[10,50,90]).round(1))
# ============================================================================
# notebook cell 430: Load Daeseong day/night model context
# ============================================================================
import time; t=time.time()
exec(open(WD+'ctx.py').read()); print('ctx',round(time.time()-t))
exec(open(WD+'ctx_night.py').read()); print('night',round(time.time()-t))
WR=pickle.load(open(WD+'winter_rest.pkl','rb')); print(WR['res'].keys() if hasattr(WR['res'],'keys') else WR['res'])
print('rest_plan',WR['rest_plan'], 'olds',WR['olds'][:5], WR['olds'].shape, 'd0',WR['d0'][:5])
print('Mo shape',Mo.shape,Mt.shape,Macc.shape, 'C',len(C),'H',len(H))
print(Es.columns.tolist())
# ============================================================================
# notebook cell 432: Inspect winter rest results and graph attributes
# ============================================================================
for k,v in WR['res'].items(): print(k, v if np.isscalar(v) else (type(v).__name__, getattr(v,'shape',None), v if isinstance(v,(dict,list,tuple)) and len(str(v))<300 else ''))
u,v,dd=next(iter(G.edges(data=True))); print('G edge attrs',dd.keys()); print(G.number_of_nodes(),G.number_of_edges())
print('Es w>=12',(Es.w>=12).sum(), 'olds total',WR['olds'].sum(), 'homes with olds',(WR['olds']>0).sum())
print('d0 stats',np.nanpercentile(WR['d0'],[10,50,90]), np.isinf(WR['d0']).sum())
# ============================================================================
# notebook cell 434: Show winter result tuples
# ============================================================================
for k,v in WR['res'].items(): print(k, [ (type(x).__name__, getattr(x,'shape',x) if not np.isscalar(x) else round(float(x),3)) for x in v])
# ============================================================================
# notebook cell 436: Match arrays to published reach shares
# ============================================================================
w=WR['olds']
for k,v in WR['res'].items():
    print(k,[ (round(float((x.astype(float)*w).sum()/w.sum()),3) if x.dtype==bool else (x.dtype.name, np.round(np.nanpercentile(x[np.isfinite(x)],[10,50,90]),1).tolist(), int(np.isinf(x).sum()))) for x in v])
# ============================================================================
# notebook cell 438: Rebuild rest-limited reach and check against published values
# ============================================================================
import networkx as nx
icy=WR['icy'].astype(bool)
# map graph edges -> Es index
gedge=[]; 
for a,b,d in G.edges(data=True):
    gedge.append(emap.get(key(a,b),-1))
gedge=np.array(gedge); print('unmapped edges',(gedge<0).sum())
main_nodes=set()
for a,b,d in G.edges(data=True):
    if d.get('w',0)>=12: main_nodes.update([a,b])
print('main nodes',len(main_nodes))
olds=WR['olds']; hn_olds=[hnode[i] for i in range(len(H))]
def make_graph(mult):  # mult per Es index multiplier on length
    Gx=nx.Graph()
    for (a,b,d),j in zip(G.edges(data=True),gedge):
        m=1.0 if j<0 else mult[j]
        if np.isfinite(m): Gx.add_edge(a,b,c=d['len']*m)
    return Gx
def precompute(Gx,cut=200):
    dm=nx.multi_source_dijkstra_path_length(Gx,[n for n in main_nodes if n in Gx],cutoff=cut,weight='c')
    d_main_c=np.array([dm.get(n,np.inf) for n in cnode]); d_main_h=np.array([dm.get(n,np.inf) for n in hn_olds])
    nidx={}; 
    for i,n in enumerate(cnode): nidx.setdefault(n,[]).append(i)
    hidx={}
    for i,n in enumerate(hn_olds): hidx.setdefault(n,[]).append(i)
    A_cc=np.zeros((len(cnode),len(cnode)),bool); A_hc=np.zeros((len(hn_olds),len(cnode)),bool)
    for c,n in enumerate(cnode):
        if n not in Gx: continue
        D=nx.single_source_dijkstra_path_length(Gx,n,cutoff=cut,weight='c')
        for m in D:
            for j in nidx.get(m,[]): A_cc[c,j]=True
            for h in hidx.get(m,[]): A_hc[h,c]=True
    return dict(dmc=d_main_c<=cut,dmh=d_main_h<=cut,A_cc=A_cc,A_hc=A_hc)
def reach(P,rooms):
    rooms=np.array(sorted(set(rooms)),int)
    ok=np.zeros(len(cnode),bool)
    if len(rooms):
        ok[rooms]=P['dmc'][rooms]; sub=P['A_cc'][np.ix_(rooms,rooms)]
        for _ in range(len(rooms)):
            new=ok[rooms]|(sub[:, ok[rooms]].any(1)); 
            if (new==ok[rooms]).all(): break
            ok[rooms]=new
    r=P['dmh']|(P['A_hc'][:,ok].any(1) if ok.any() else False)
    return float((r*olds).sum()/olds.sum())
t=time.time()
PN=precompute(make_graph(np.ones(len(Es)))); PW=precompute(make_graph(np.where(icy,np.inf,1.0))); print('pre',round(time.time()-t))
print('none normal',reach(PN,[]),'none winter',reach(PW,[]),'rest winter',reach(PW,WR['rest_plan']),'rest normal',reach(PN,WR['rest_plan']))
# ============================================================================
# notebook cell 446: Inspect day placement inputs and earlier plans
# ============================================================================
print('Mo',np.percentile(Mo,[1,10,50,90]).round(1),'Mt',np.percentile(Mt,[1,10,50,90]).round(1),'Macc',np.percentile(Macc,[1,10,50,90]).round(2))
DM=pd.read_pickle(WD+'day_matrix.pkl'); print(DM)
f0=flows(); fs0=flow_score(f0); print('flow score',np.percentile(fs0,[10,50,90]).round(1))
EYE=Z; print('watch',EYE['watch'],'sense',EYE['sense'],'free5',EYE['free5'])
EV=pickle.load(open(WD+'evening.pkl','rb')); print('eve_plan',EV['eve_plan']); print(EV['rooms5'])
print(json.load(open(WD+'synthesis.json'))['revised'])
# ============================================================================
# notebook cell 448: Verify day metrics reproduce published values
# ============================================================================
r5=[279,315,153,269,215]
ow=olds
def old5(c_list,Mx=Mo,lim=300): return np.array([(ow*(Mx[c]<=lim)).sum() for c in c_list])
print('old5',old5(r5))
print('tobler share',(ow*(np.nanmin(Mo[r5],0)<=300)).sum()/ow.sum())
print('meet', (fs0[r5]*old5(r5)).sum(), EV['rooms5'].flow.values.round(0))
FU=pd.read_pickle(WD+'futures.pkl'); print(FU.describe().T[['min','50%','max']].round(2).head(12))
# ============================================================================
# notebook cell 450: Time the night and sensor evaluators
# ============================================================================
t=time.time(); b,dd,rr=walk_home(r5); print('walk_home',round(time.time()-t,2),'s', np.nanmean(b).round(1), np.nanmean(rr).round(1))
t=time.time(); s=sense(r5); print('sense',round(time.time()-t,3), s, Wt.sum())
t=time.time(); print(reach(PW,r5), round(time.time()-t,4))
NIGHT=pd.read_pickle(WD+'night_matrix.pkl'); print(NIGHT)
# ============================================================================
# notebook cell 452: Precompute rest-leg distances for normal and winter networks
# ============================================================================
def precompute_d(Gx,cut=300):
    dm=nx.multi_source_dijkstra_path_length(Gx,[n for n in main_nodes if n in Gx],cutoff=cut,weight='c')
    dmc=np.array([dm.get(n,np.inf) for n in cnode]); dmh=np.array([dm.get(n,np.inf) for n in hn_olds])
    nidx={}; hidx={}
    for i,n in enumerate(cnode): nidx.setdefault(n,[]).append(i)
    for i,n in enumerate(hn_olds): hidx.setdefault(n,[]).append(i)
    Dcc=np.full((len(cnode),len(cnode)),np.inf,np.float32); Dhc=np.full((len(hn_olds),len(cnode)),np.inf,np.float32)
    for c,n in enumerate(cnode):
        if n not in Gx: continue
        D=nx.single_source_dijkstra_path_length(Gx,n,cutoff=cut,weight='c')
        for m,dv in D.items():
            for j in nidx.get(m,[]): Dcc[c,j]=dv
            for h in hidx.get(m,[]): Dhc[h,c]=dv
    return dict(dmc=dmc,dmh=dmh,Dcc=Dcc,Dhc=Dhc)
def reach_d(P,rooms,lim=200.0):
    rooms=np.array(sorted(set(rooms)),int)
    okc=np.zeros(len(cnode),bool)
    if len(rooms):
        okr=P['dmc'][rooms]<=lim; sub=P['Dcc'][np.ix_(rooms,rooms)]<=lim
        for _ in range(len(rooms)):
            new=okr|(sub[:,okr].any(1))
            if (new==okr).all(): break
            okr=new
        okc[rooms]=okr
    r=(P['dmh']<=lim)|((P['Dhc'][:,okc]<=lim).any(1) if okc.any() else False)
    return float((r*olds).sum()/olds.sum())
t=time.time()
DN=precompute_d(make_graph(np.ones(len(Es)))); DWi=precompute_d(make_graph(np.where(icy,np.inf,1.0)))
print('pre',round(time.time()-t), reach_d(DN,[]),reach_d(DWi,[]),reach_d(DWi,WR['rest_plan']),reach_d(DWi,r5))
pickle.dump(dict(DN=DN,DWi=DWi),open(WD+'opt_reach_pre.pkl','wb'))
# ============================================================================
# notebook cell 454: Sample 40 futures and precompute meeting inputs
# ============================================================================
rng=np.random.default_rng(7)
FS=FU.sample(40,random_state=7).reset_index(drop=True)
# summer heat multiplier k and threshold dUTCI drawn per future (assumptions, documented)
FS['kheat']=rng.uniform(2.0,4.0,len(FS)); FS['uthr']=rng.choice([36.0,38.0,40.0],len(FS))
t=time.time()
FSC=np.array([flow_score(flows(beta=r.beta,se=r.se,ss=r.ss)) for r in FS.itertuples()])
OLD5=np.array([(ow[None,:]*((Mo*(0.9/r.v))<=300)).sum(1) for r in FS.itertuples()])   # futures x candidates
print('fut flows',round(time.time()-t,1), FSC.shape, OLD5.shape)
team_meet=416166.4463847871/2.776146380541192
def meet_f(rooms): return (FSC[:,rooms]*OLD5[:,rooms]).sum(1)/team_meet   # per future, relative to team (base future)
print('revision meet across futures P10/median',np.percentile(meet_f(r5),[10,50]).round(2))
# ============================================================================
# notebook cell 456: Define summer UTCI and edge heat functions
# ============================================================================
HOTr=HOT.reset_index(drop=True)
SEC=np.array([135,180,225,270])
def sector_of(wd):
    d=np.abs(((wd[:,None]-SEC[None,:])+180)%360-180); m=d.min(1); s=SEC[d.argmin(1)]
    return np.where(m<=45, s, -1)   # -1 -> not simulated
def utci_all(KR, Kfallback):
    """KR: dict sector->ped speed ratio per point (U1.5m / U10m ref). returns UTCI [hours x pts]"""
    sec=sector_of(HOTr.WD.values.astype(float)); out=np.zeros((len(HOTr),len(pts)))
    for i,r in HOTr.iterrows():
        Tr=tmrt(r.Tdb,r.GHI,r.DNI,r.DHI,r.IR,ALT[i],LIT[i],SVF)
        k=KR[sec[i]] if sec[i]>0 else Kfallback
        out[i]=utci(r.Tdb,Tr,r.WS*k,r.RH)
    return out
def edge_hot(Uh, thr, hours=(14,15,16)):
    sel=HOTr.hr.isin(hours).values
    med=np.median(Uh[sel],0)                      # median hot afternoon per point
    hotlen=np.zeros(len(Es)); np.add.at(hotlen,eid,segL*(med>=thr)); tot=np.zeros(len(Es)); np.add.at(tot,eid,segL)
    frac=np.where(tot>0,hotlen/np.maximum(tot,1e-9),np.nan)
    return med, frac
print('ready')
# ============================================================================
# notebook cell 458: Define OpenFOAM field reader
# ============================================================================
import re, os
def read_field(path):
    s=open(path).read()
    m=re.search(r'internalField\s+nonuniform\s+List<(\w+)>\s*\n?(\d+)\s*\n?\(',s)
    n=int(m.group(2)); start=m.end()
    end=s.index('\n)\n',start) if '\n)\n' in s[start:] else s.index(')\n;',start)
    body=s[start:end]
    if m.group(1)=='vector':
        a=np.array(body.replace('(',' ').replace(')',' ').split(),float).reshape(-1,3)
    else: a=np.array(body.split(),float)
    assert len(a)==n,(len(a),n); return a
def load_case(d):
    C_,U_=[],[]
    for p in ('processor0','processor1'):
        base=f'{CF}{d}/{p}/'; ts=sorted([x for x in os.listdir(base) if re.fullmatch(r'\d+',x) and x!='0'],key=int)
        t=ts[-1]; C_.append(read_field(base+t+'/C')); U_.append(read_field(base+t+'/U'))
    return np.vstack(C_),np.vstack(U_),t
print('ok')
# ============================================================================
# notebook cell 463: Trial summer reach with placeholder wind
# ============================================================================
t=time.time()
Uh0=utci_all({s:np.full(len(pts),0.35) for s in SEC}, np.full(len(pts),0.35)); print('utci all',round(time.time()-t,1), np.percentile(Uh0,[10,50,90]).round(1))
def summer_pre(Uh,kheat,thr):
    med,frac=edge_hot(Uh,thr)
    f=np.where(np.isnan(frac), np.where(Es.w.values>=12,1.0,np.nanmedian(frac)), frac)
    return precompute_d(make_graph(1+(kheat-1)*f)), med, f
t=time.time(); PS,med0,f0_=summer_pre(Uh0,3.0,38.0); print('summer pre',round(time.time()-t,1),'reach none',reach_d(PS,[]),'rev',reach_d(PS,r5),'rest',reach_d(PS,WR['rest_plan']))
# ============================================================================
# notebook cell 465: Compare summer reach by time window and heat weight
# ============================================================================
def summer_pre(Uh,kheat,thr,hours=(10,11)):
    med,frac=edge_hot(Uh,thr,hours)
    f=np.where(np.isnan(frac), np.where(Es.w.values>=12,1.0,np.nanmedian(frac)), frac)
    return precompute_d(make_graph(1+(kheat-1)*f)), med, f
for hrs in [(10,11),(14,15,16)]:
    for kh in (2.0,3.0):
        PS,med0,f0_=summer_pre(Uh0,kh,38.0,hrs); print(hrs,kh,'hot share',np.nanmean(f0_[ins]).round(2),'reach none',round(reach_d(PS,[]),3),'rev',round(reach_d(PS,r5),3),'rest',round(reach_d(PS,WR['rest_plan']),3))
# ============================================================================
# notebook cell 467: Set up the six-objective room placement problem
# ============================================================================
FS['kheat']=np.random.default_rng(11).uniform(1.5,3.0,len(FS))
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize
NC=len(C); KMAX=8
def build_PSF(Uh):
    return [summer_pre(Uh,r.kheat,r.uthr)[0] for r in FS.itertuples()]
def winter_lims(): return [200.0*r.v/0.9 for r in FS.itertuples()]
WL=winter_lims()
def evaluate(rooms, PSF):
    rooms=list(rooms)
    m=np.percentile(meet_f(rooms),10)
    b,_,_=walk_home(rooms); dark=np.nanmean(b)
    w=np.percentile([reach_d(DWi,rooms,lim) for lim in WL],10)
    s=np.percentile([reach_d(P,rooms,lim) for P,lim in zip(PSF,WL)],10)
    return np.array([-m, dark, -w, -s, -sense(rooms), len(rooms)])
class RoomProblem(ElementwiseProblem):
    def __init__(self,PSF): super().__init__(n_var=KMAX,n_obj=6,xl=0,xu=NC,vtype=int); self.PSF=PSF
    def _evaluate(self,x,out,*a,**k):
        r=sorted(set(int(v) for v in x if v<NC))
        if not r: out['F']=np.array([0,1e3,0,0,0,0]); return
        out['F']=evaluate(r,self.PSF)
PSF0=build_PSF(Uh0)
t=time.time(); print(evaluate(r5,PSF0).round(3), round(time.time()-t,3),'s per eval')
# ============================================================================
# notebook cell 469: Extract pedestrian wind ratio from the 180° run (iteration 100)
# ============================================================================
from scipy.spatial import cKDTree as KD
INFO=json.load(open(CF+'info.json'))
site_c=(site.centroid.x,site.centroid.y)
def to_rot_pts(theta,x,y):
    fdir=np.radians(theta+180); ang=np.arctan2(np.cos(fdir),np.sin(fdir)); c,s=np.cos(-ang),np.sin(-ang)
    dx,dy=x-site_c[0],y-site_c[1]; return c*dx-s*dy, s*dx+c*dy
zt_pts=zt(pts[:,0],pts[:,1])
def ped_ratio(theta, z_above=1.5):
    Cc,Uc,t=load_case(f'd{theta:03d}')
    u,v=to_rot_pts(theta,pts[:,0],pts[:,1]); q=np.c_[u,v,zt_pts+z_above]
    kd=KD(Cc); d,i=kd.query(q,k=4)
    w=1/np.maximum(d,0.3); spd=np.linalg.norm(Uc[i],axis=2); s=(spd*w).sum(1)/w.sum(1)
    # reference: inlet profile at 10 m above zGround = Uref 4.0
    return s/4.0, t, d[:,0]
t0=time.time(); K180,tt,dnear=ped_ratio(180); print('time',tt, round(time.time()-t0,1),'s', 'ratio pct',np.percentile(K180,[5,25,50,75,95]).round(2),'nearest cell dist med',np.median(dnear).round(2))
# ============================================================================
# notebook cell 525: Rebuild CFD reading functions in the new kernel
# ============================================================================
import os, re, json
from scipy.spatial import cKDTree as KD
from scipy.ndimage import map_coordinates
CF=os.environ['CS_WORKDIR']+'/.cache/cfd/'
site=gpd.read_file(WD+'site.gpkg').to_crs(5186).geometry.iloc[0]; site_c=(site.centroid.x,site.centroid.y)
Dz=np.load(WD+'dem4m.npz'); dem=Dz['dem']; X0=float(Dz['x0']); Y1=float(Dz['y1']); RES=float(Dz['res'])
zt_pts=map_coordinates(dem,[(Y1-pts[:,1])/RES,(pts[:,0]-X0)/RES],order=1,mode='nearest')
def to_rot_pts(theta,x,y):
    fdir=np.radians(theta+180); ang=np.arctan2(np.cos(fdir),np.sin(fdir)); c,s=np.cos(-ang),np.sin(-ang)
    dx,dy=x-site_c[0],y-site_c[1]; return c*dx-s*dy, s*dx+c*dy
def read_field(path):
    s=open(path).read(); m=re.search(r'internalField\s+nonuniform\s+List<(\w+)>\s*\n?(\d+)\s*\n?\(',s); n=int(m.group(2)); st=m.end()
    en=s.index('\n)\n',st); body=s[st:en]
    a=np.array(body.replace('(',' ').replace(')',' ').split(),float).reshape(-1,3) if m.group(1)=='vector' else np.array(body.split(),float)
    assert len(a)==n; return a
def _list_body(path):
    s=open(path).read(); m=re.search(r'\n(\d+)\s*\n\(',s); return int(m.group(1)), s[m.end():s.rindex(')')]
def cell_centres(pdir):
    pm=pdir+'/constant/polyMesh/'
    n,b=_list_body(pm+'points'); P=np.array(b.replace('(',' ').replace(')',' ').split(),float).reshape(-1,3)
    n,b=_list_body(pm+'faces'); toks=re.findall(r'(\d+)\(([^)]*)\)',b); cnt=np.array([int(c) for c,_ in toks]); flat=np.array(' '.join(v for _,v in toks).split(),np.int64)
    own=np.array(_list_body(pm+'owner')[1].split(),np.int64); nei=np.array(_list_body(pm+'neighbour')[1].split(),np.int64)
    fid=np.repeat(np.arange(len(cnt)),cnt); fc=np.zeros((len(cnt),3))
    for k in range(3): fc[:,k]=np.bincount(fid,P[flat,k],minlength=len(cnt))/cnt
    nc=own.max()+1; acc=np.zeros((nc,3))
    for k in range(3): acc[:,k]=np.bincount(own,fc[:,k],minlength=nc)+np.bincount(nei,fc[:len(nei),k],minlength=nc)
    return acc/(np.bincount(own,minlength=nc)+np.bincount(nei,minlength=nc))[:,None]
def load_case(d,t=None):
    C_,U_=[],[]
    for p in ('processor0','processor1'):
        base=f'{CF}{d}/{p}/'; tt=t or sorted([x for x in os.listdir(base) if re.fullmatch(r'\d+',x) and x!='0'],key=int)[-1]
        cc=f'{base}cc.npy'
        if not os.path.exists(cc): np.save(cc,cell_centres(base))
        C_.append(np.load(cc)); U_.append(read_field(base+tt+'/U'))
    return np.vstack(C_),np.vstack(U_),tt
def ped_ratio(case,theta,t=None,z_above=1.5):
    Cc,Uc,tt=load_case(case,t); u,v=to_rot_pts(theta,pts[:,0],pts[:,1]); q=np.c_[u,v,zt_pts+z_above]
    d,i=KD(Cc).query(q,k=4); w=1/np.maximum(d,0.3); return (np.linalg.norm(Uc[i],axis=2)*w).sum(1)/w.sum(1)/4.0, tt
Kc,_=ped_ratio('d180',180); KCF=np.load(WD+'cfd_ped_ratio.npz'); print('reload check',np.abs(Kc-KCF['180']).max())
# ============================================================================
# notebook cell 483: Extract pedestrian wind ratios for 180° and 135°
# ============================================================================
K={}
for th in (180,135):
    K[th],tt,_=ped_ratio(th); print(th,tt,np.percentile(K[th],[5,25,50,75,95]).round(2))
np.savez(WD+'cfd_ped_ratio_partial.npz',**{str(k):v for k,v in K.items()})
# ============================================================================
# notebook cell 487: Extract 225° pedestrian wind ratio
# ============================================================================
K[225],tt,_=ped_ratio(225); print(225,tt,np.percentile(K[225],[5,25,50,75,95]).round(2))
print('corr 180-135 %.2f, 180-225 %.2f'%(np.corrcoef(K[180],K[135])[0,1],np.corrcoef(K[180],K[225])[0,1]))
# ============================================================================
# notebook cell 489: Final UTCI with CFD wind for all four directions
# ============================================================================
K[270],tt,_=ped_ratio(270); print(270,tt,np.percentile(K[270],[5,25,50,75,95]).round(2))
np.savez(WD+'cfd_ped_ratio.npz',**{str(k):v for k,v in K.items()})
Kfb=np.mean([K[s] for s in SEC],0)
KR={s:K[s] for s in SEC}
sec=sector_of(HOTr.WD.values.astype(float)); print('share of hot hours not simulated (N/NE/E):',round((sec<0).mean(),2))
Uh=utci_all(KR,Kfb)
Ucalm=utci_all({s:np.full(len(pts),0.5/3.9) for s in SEC},np.full(len(pts),0.5/3.9))  # reference: calm 0.5 m/s everywhere (scaled by WS)
am=HOTr.hr.isin([10,11]).values; pm=HOTr.hr.isin([14,15,16]).values
medAM=np.median(Uh[am],0); medPM=np.median(Uh[pm],0)
L=segL
def share(mask): return float((L*mask).sum()/L.sum())
print('very strong (>=38) share AM %.2f PM %.2f; strong (>=32) PM %.2f'%(share(medAM>=38),share(medPM>=38),share(medPM>=32)))
print('UTCI AM pct',np.percentile(medAM,[5,50,95]).round(1),'PM',np.percentile(medPM,[5,50,95]).round(1))
# shade effect at 15h: points lit vs shaded (median over hot days 15h)
i15=HOTr.hr.values==15
litfrac=LIT[i15].mean(0); u15=np.median(Uh[i15],0)
print('15h UTCI lit-mostly vs shaded-mostly',np.median(u15[litfrac>0.8]).round(1),np.median(u15[litfrac<0.2]).round(1), (litfrac<0.2).mean().round(2))
# wind effect
d_wind=np.median(Uh[pm],0)-np.median(Ucalm[pm],0); print('wind cooling vs 0.5 m/s calm PM: median %.1f, p10 %.1f'%(np.median(d_wind),np.percentile(d_wind,10)))
# ============================================================================
# notebook cell 491: Summer reach by plan, greedy cool rooms, student heat minutes
# ============================================================================
def utci_fixedv(v0, sel):
    out=[]
    for i in np.where(sel)[0]:
        r=HOTr.iloc[i]; Tr=tmrt(r.Tdb,r.GHI,r.DNI,r.DHI,r.IR,ALT[i],LIT[i],SVF); out.append(utci(r.Tdb,Tr,np.full(len(pts),v0),r.RH))
    return np.array(out)
Uc05=utci_fixedv(0.5,pm); dw=np.median(Uh[pm],0)-np.median(Uc05,0)
print('wind vs still air (0.5 m/s) PM: median %.1f, p10 %.1f, p90 %.1f'%(np.median(dw),np.percentile(dw,10),np.percentile(dw,90)))
ped_ms=np.median(np.array([HOTr.WS.values[pm][j]*(KR[sec[pm][j]] if sec[pm][j]>0 else Kfb) for j in range(pm.sum())]),0)
print('PM walking-height wind m/s pct',np.percentile(ped_ms,[10,50,90]).round(2))
PSc,medc,fc=summer_pre(Uh,2.0,38.0)
plans={'none':[],'team':list(SC['team']),'revision':r5,'winter rest':list(WR['rest_plan'])}
for k_,v_ in plans.items(): print(k_, 'summer %.3f winter %.3f normal %.3f'%(reach_d(PSc,v_),reach_d(DWi,v_),reach_d(DN,v_)))
# greedy summer rooms (central future)
sel=[]
for _ in range(5):
    best=max(range(NC),key=lambda c: reach_d(PSc,sel+[c]) if c not in sel else -1); sel.append(best)
print('summer greedy',sel, reach_d(PSc,sel), 'winter',reach_d(DWi,sel))
plans['summer rest']=sel
# students: minutes in very strong heat on afternoon trips (expected route to nine schools)
hotlen=np.zeros(len(Es)); np.add.at(hotlen,eid,segL*(medPM>=38))
w_=hotlen*ins/60/1.2  # minutes at 1.2 m/s
Ex=np.array([Ainc[k].T @ w_ for k in range(9)]).T; stud_min=(Pr[stud.j.values]*Ex[stud.j.values]).sum(1)
tot_=np.array([Ainc[k].T @ (Es.len.values*ins/60/1.2) for k in range(9)]).T; stud_tot=(Pr[stud.j.values]*tot_[stud.j.values]).sum(1)
print('students in-site minutes per trip: total %.1f, very strong heat %.1f'%(stud_tot.mean(),stud_min.mean()))
# ============================================================================
# notebook cell 493: Run final six-objective NSGA-III over 40 futures
# ============================================================================
PSF=build_PSF(Uh)
t=time.time()
from pymoo.termination import get_termination
alg=NSGA3(pop_size=126, ref_dirs=get_reference_directions("das-dennis",6,n_partitions=4), sampling=IntegerRandomSampling(), crossover=SBX(prob=0.9,eta=15,vtype=float,repair=RoundingRepair()), mutation=PM(eta=20,vtype=float,repair=RoundingRepair()), eliminate_duplicates=True)
RES=minimize(RoomProblem(PSF), alg, ('n_gen',300), seed=3, verbose=False, save_history=False)
print('NSGA-III',round(time.time()-t),'s; front',len(RES.F))
Xs=[sorted(set(int(v) for v in x if v<NC)) for x in RES.X]
FR=pd.DataFrame(RES.F,columns=['meet','dark','winter','summer','sense','k']); FR[['meet','winter','summer','sense']]*=-1
for n_,r_ in plans.items(): print(n_, evaluate(r_,PSF).round(3) if r_ else '-')
print(FR.describe().round(3))
pickle.dump(dict(X=Xs,F=FR,plans=plans),open(WD+'opt_front.pkl','wb'))
# ============================================================================
# notebook cell 495: Five-room front with five robust objectives
# ============================================================================
class Room5(ElementwiseProblem):
    def __init__(self,PSF): super().__init__(n_var=5,n_obj=5,xl=0,xu=NC-1,vtype=int); self.PSF=PSF
    def _evaluate(self,x,out,*a,**k):
        r=list(dict.fromkeys(int(v) for v in x))
        pen=5-len(r)
        f=evaluate(r,self.PSF)[:5]
        out['F']=f+np.array([1,50,1,1,1])*pen
t=time.time()
alg5=NSGA3(pop_size=126, ref_dirs=get_reference_directions("das-dennis",5,n_partitions=5), sampling=IntegerRandomSampling(), crossover=SBX(prob=0.9,eta=15,vtype=float,repair=RoundingRepair()), mutation=PM(eta=20,vtype=float,repair=RoundingRepair()), eliminate_duplicates=True)
R5=minimize(Room5(PSF), alg5, ('n_gen',400), seed=5, verbose=False)
X5=[list(dict.fromkeys(int(v) for v in x)) for x in R5.X]; ok=[len(x)==5 for x in X5]
F5=pd.DataFrame(R5.F[ok],columns=['meet','dark','winter','summer','sense']); F5[['meet','winter','summer','sense']]*=-1; X5=[x for x,o in zip(X5,ok) if o]
print('front5',len(F5),round(time.time()-t),'s'); print(F5.describe().round(3))
pickle.dump(dict(X=X5,F=F5),open(WD+'opt_front5.pkl','wb'))
# ============================================================================
# notebook cell 497: Pick a compromise plan and compare with the revision
# ============================================================================
named={k:evaluate(v,PSF)[:5]*np.array([-1,1,-1,-1,-1]) for k,v in plans.items() if v}
NM=pd.DataFrame(named,index=['meet','dark','winter','summer','sense']).T; print(NM.round(3))
rev=NM.loc['revision']
dom=[(F5.iloc[i].meet>=rev.meet)&(F5.iloc[i].dark<=rev.dark)&(F5.iloc[i].winter>=rev.winter)&(F5.iloc[i].summer>=rev.summer)&(F5.iloc[i].sense>=rev.sense) for i in range(len(F5))]
print('front plans dominating the revision:',sum(dom))
ALLF=pd.concat([F5,NM]); lo=ALLF.min(); hi=ALLF.max()
def norm(df):
    n=(df-lo)/(hi-lo); n['dark']=1-n['dark']; return n
N5=norm(F5); mm=N5.min(1); ib=int(mm.idxmax()); comp=X5[ib]
print('compromise',comp, F5.iloc[ib].round(3).to_dict(),'min-norm',round(mm.max(),2),' revision min-norm',round(norm(NM).min(1)['revision'],2))
# dominated-by-compromise check
print('compromise vs revision:', (F5.iloc[ib]-rev).round(3).to_dict())
freq=np.zeros(NC); 
for x in X5: freq[x]+=1
for x in Xs: freq[x]+=1
print('houses in any front plan',(freq>0).sum(),'top',np.argsort(-freq)[:8],np.sort(freq)[::-1][:8])
# ============================================================================
# notebook cell 499: Evaluate revision and compromise across all 1,000 futures
# ============================================================================
rngp=np.random.default_rng(21)
FA=FU.copy().reset_index(drop=True); FA['kheat']=rngp.uniform(1.5,3.0,len(FA)); FA['uthr']=rngp.choice([36.0,38.0,40.0],len(FA))
t=time.time()
cache={}
def PSfor(kh,thr):
    key=(round(kh,2),thr)
    if key not in cache: cache[key]=summer_pre(Uh,kh,thr)[0]
    return cache[key]
FA['kheat']=FA.kheat.round(1)   # 16 levels x 3 thresholds -> 48 precomputes
out=[]
for r in FA.itertuples():
    P=PSfor(r.kheat,r.uthr); lim=200*r.v/0.9
    fs=flow_score(flows(beta=r.beta,se=r.se,ss=r.ss)); o5=lambda rooms: np.array([(ow*((Mo[c]*(0.9/r.v))<=300)).sum() for c in rooms])
    row=dict(i=r.Index)
    for nm,rr in (('none',[]),('revision',r5),('comp',comp)):
        row[nm+'_s']=reach_d(P,rr,lim); row[nm+'_w']=reach_d(DWi,rr,lim)
        if rr: row[nm+'_m']=(fs[rr]*o5(rr)).sum()/team_meet
    out.append(row)
OUTF=pd.DataFrame(out); print('evaluated 1000 futures',round(time.time()-t),'s', len(cache),'summer networks')
for nm in ('revision','comp'):
    OUTF[nm+'_sg']=OUTF[nm+'_s']-OUTF['none_s']; OUTF[nm+'_wg']=OUTF[nm+'_w']-OUTF['none_w']
    print(nm, 'summer gain pct',np.percentile(OUTF[nm+'_sg'],[10,50,90]).round(3),'winter gain',np.percentile(OUTF[nm+'_wg'],[10,50,90]).round(3),'meet',np.percentile(OUTF[nm+'_m'],[10,50,90]).round(2))
# ============================================================================
# notebook cell 501: Find where each plan's winter benefit disappears (PRIM)
# ============================================================================
feats=['v','kheat','uthr','beta','se','ss','m2']
Xf=FA[feats].values.astype(float)
def prim(y, alpha=0.05, min_cov=0.3):
    inb=np.ones(len(y),bool); box={f:[Xf[:,j].min(),Xf[:,j].max()] for j,f in enumerate(feats)}; traj=[]
    while True:
        best=None
        for j,f in enumerate(feats):
            xs=Xf[inb,j]
            for side in ('lo','hi'):
                q=np.quantile(xs,alpha) if side=='lo' else np.quantile(xs,1-alpha)
                keep=inb&((Xf[:,j]>q) if side=='lo' else (Xf[:,j]<q))
                if keep.sum()<20 or keep.sum()==inb.sum(): continue
                d=y[keep].mean()
                if best is None or d>best[0]: best=(d,j,side,q,keep)
        if best is None: break
        d,j,side,q,keep=best; cov=y[keep].sum()/y.sum()
        if cov<min_cov: break
        inb=keep; box[feats[j]][0 if side=='lo' else 1]=q; traj.append((round(d,3),round(cov,3),dict((k,[round(a,2),round(b,2)]) for k,b_ in [(feats[j],None)] for a,b in [box[feats[j]]])))
    return inb, box, traj
for nm in ('revision','comp'):
    y=(OUTF[nm+'_wg']<0.01).values
    inb,box,traj=prim(y)
    print('==',nm,'fail share %.2f'%y.mean(),'box density %.2f coverage %.2f n %d'%(y[inb].mean(), y[inb].sum()/y.sum(), inb.sum()))
    print({k:[round(a,2),round(b,2)] for k,(a,b) in box.items() if (a>Xf[:,feats.index(k)].min()+1e-9) or (b<Xf[:,feats.index(k)].max()-1e-9)})
ys=(OUTF['revision_m']<1.5).values; print('revision meet<1.5 share',ys.mean().round(2))
# ============================================================================
# notebook cell 503: Break down plan benefits by walking speed and heat assumptions
# ============================================================================
FA2=pd.concat([FA[feats],OUTF],axis=1)
FA2['vb']=pd.cut(FA2.v,[0.69,0.8,0.9,1.0,1.11]); FA2['kb']=pd.cut(FA2.kheat,[1.4,2.0,2.5,3.01])
print(FA2.groupby('vb',observed=True)[['none_w','revision_wg','comp_wg','none_s','revision_sg','comp_sg']].mean().round(3))
print(FA2.groupby('kb',observed=True)[['none_s','revision_sg','comp_sg']].mean().round(3))
print(FA2.groupby('uthr')[['none_s','revision_sg','comp_sg']].mean().round(3))
for nm in ('revision','comp'):
    y=(OUTF[nm+'_sg']<0.03).values; inb,box,traj=prim(y,min_cov=0.5)
    print(nm,'summer gain<3pt share %.2f; box dens %.2f cov %.2f'%(y.mean(),y[inb].mean(),y[inb].sum()/y.sum()), {k:[round(a,2),round(b,2)] for k,(a,b) in box.items() if (a>Xf[:,feats.index(k)].min()+1e-9) or (b<Xf[:,feats.index(k)].max()-1e-9)})
# ============================================================================
# notebook cell 505: Save summer and optimization results for the panels
# ============================================================================
dirshare={s:float((sector_of(HOTr.WD.values[pm].astype(float))==s).mean()) for s in SEC}; print(dirshare)
tab={}
for k_,v_ in plans.items():
    s10=np.percentile([reach_d(P,v_,lim) for P,lim in zip(PSF,WL)],10)
    tab[k_]=(reach_d(DN,v_),reach_d(DWi,v_),reach_d(PSc,v_),s10)
for k_,v_ in tab.items(): print(k_,np.round(v_,3))
shade15=float((litfrac<0.2).mean()); dshade=float(np.median(u15[litfrac<0.2])-np.median(u15[litfrac>0.8]))
SRd=dict(medPM=medPM,medAM=medAM,ped_ms=ped_ms,K={s:K[s] for s in SEC},dirshare=dirshare,n_old=int(round(olds.sum())),table=tab,
         share_pm=share(medPM>=38),share_am=share(medAM>=38),shade15=shade15,dshade=dshade,wind_med=float(np.median(ped_ms)),
         wind_cool_med=float(np.median(dw)),wind_cool_p10=float(np.percentile(dw,10)),stud_min=float(stud_min.mean()),stud_tot=float(stud_tot.mean()),
         n_days=int(HOTr.groupby(['mo','dy']).ngroups), greedy_summer=plans['summer rest'])
print({k:(round(v,3) if isinstance(v,float) else '') for k,v in SRd.items() if isinstance(v,float)})
OPT=dict(front6=dict(X=Xs,F=FR),front5=dict(X=X5,F=F5),named=NM,comp=comp,comp_F=F5.iloc[ib].to_dict(),freq=freq,
         futures=FA2,rev_fail=float((OUTF['revision_wg']<0.01).mean()),comp_fail=float((OUTF['comp_wg']<0.01).mean()))
pickle.dump(SRd,open(WD+'summer_results.pkl','wb')); pickle.dump(OPT,open(WD+'opt_results.pkl','wb'))
print('rev winter gain<1pt among v>=1.0:',(OUTF['revision_wg'][FA2.v>=1.0]<0.01).mean().round(2),' among v<0.9:',(OUTF['revision_wg'][FA2.v<0.9]<0.01).mean().round(2))
# ============================================================================
# notebook cell 507: Add hour-by-hour shade and UTCI to summer results
# ============================================================================
hrs=[]
for hr in range(10,19):
    s_=HOTr.hr.values==hr
    hrs.append((hr, float((~LIT[s_]).mean()), float(np.median(np.median(Uh[s_],0)))))
print([(h,round(a,2),round(b,1)) for h,a,b in hrs])
SR2=pickle.load(open(WD+'summer_results.pkl','rb')); SR2['hours']=hrs
SR2['para'][2]='they depend on heat costing older residents about twice the effort of a cool walk. Panels 28–30 look for placements that hold up across these futures.'
pickle.dump(SR2,open(WD+'summer_results.pkl','wb'))
# ============================================================================
# notebook cell 509: Summarise robustness numbers for the page
# ============================================================================
n_plans=len(Xs)+len(X5); top=np.argsort(-freq)[:5]
print('plans',n_plans,'top houses',top,freq[top], 'revision rooms freq',{c:int(freq[c]) for c in r5},'comp rooms freq',{c:int(freq[c]) for c in comp})
ff=FA2
by_v=ff.groupby(pd.cut(ff.v,[0.69,0.8,0.9,1.0,1.11]),observed=True)[['revision_wg','comp_wg']].mean()
by_t=ff.groupby('uthr')[['revision_sg','comp_sg']].mean()
by_k=ff.groupby(pd.cut(ff.kheat,[1.4,2.0,2.5,3.01]),observed=True)[['revision_sg','comp_sg']].mean()
OPT=pickle.load(open(WD+'opt_results.pkl','rb'))
OPT.update(n_plans=n_plans, by_v=by_v.values.tolist(), by_v_lab=['0.7–0.8','0.8–0.9','0.9–1.0','1.0–1.1'], by_t=by_t.values.tolist(), by_t_lab=['36 °C','38 °C','40 °C'], by_k=by_k.values.tolist(), by_k_lab=['1.5–2','2–2.5','2.5–3'],
           rev_fail_fast=float((OUTF['revision_wg'][FA2.v>=1.0]<0.01).mean()), rev_fail_slow=float((OUTF['revision_wg'][FA2.v<0.9]<0.01).mean()), r5=r5, team=list(SC['team']), plans=plans)
pickle.dump(OPT,open(WD+'opt_results.pkl','wb')); print(by_v.round(3)); print(by_t.round(3)); print(by_k.round(3))
# ============================================================================
# notebook cell 514: Inspect Landsat crops and existing site surface temperature
# ============================================================================
import numpy as np, glob, pickle, pandas as pd, geopandas as gpd
WD='mokpo/daeseong/'
fs=sorted(glob.glob('INPUT/Downloads/landsat_mokpo/*lwir11.npy'))
for f in fs[:3]:
    a=np.load(f); print(f.split('/')[-1][:40], a.shape, a.dtype, np.nanpercentile(a.astype(float),[1,50,99]))
L_=np.load(WD+'lst_site.npz',allow_pickle=True); print(L_.files)
for k in L_.files: v=L_[k]; print(k, getattr(v,'shape',None), v if np.size(v)<10 else '')
# ============================================================================
# notebook cell 516: Compare modelled morning heat with Landsat surface temperature
# ============================================================================
from scipy.stats import spearmanr
SR=pickle.load(open(WD+'summer_results.pkl','rb')); Z=pickle.load(open(WD+'eyes_sensors.pkl','rb')); pts=Z['pts']; segL=Z['segL']
G_=np.load(WD+'summer_geom.npz'); SVF=G_['SVF']; LIT=G_['LIT']; HOT=pd.read_pickle(WD+'summer_hot_hours.pkl').reset_index(drop=True)
xs,ys,absT,anom=L_['xs'],L_['ys'],L_['abs'],L_['anom']
print('xs',xs[:3],xs[-1],'ys',ys[:3],ys[-1], 'abs pct',np.nanpercentile(absT,[5,50,95]).round(1))
dx=np.diff(xs).mean(); dy=np.diff(ys).mean(); print('cell',dx,dy)
# cell index of each point (xs/ys are edges if len = n+1)
ci=np.floor((pts[:,0]-xs[0])/dx).astype(int); ri=np.floor((pts[:,1]-ys[0])/dy).astype(int)
ok=(ci>=0)&(ci<absT.shape[1])&(ri>=0)&(ri<absT.shape[0]); print('points in grid',ok.mean())
am=HOT.hr.isin([11]).values
lit11=LIT[am].mean(0)
res=[]
for blk in (1,3):
    key=(ri//blk)*1000+(ci//blk)
    df=pd.DataFrame(dict(k=key[ok],u=SR['medAM'][ok],lit=lit11[ok],svf=SVF[ok],T=absT[ri[ok],ci[ok]],w=segL[ok]))
    g=df.groupby('k').agg(u=('u','mean'),lit=('lit','mean'),svf=('svf','mean'),T=('T','mean'),n=('u','size'))
    g=g[g.n>=4]
    for col in ('u','lit','svf'):
        r,p=spearmanr(g[col],g['T']); res.append((blk*30,col,len(g),round(r,2),round(p,4)))
print(pd.DataFrame(res,columns=['block_m','model','n_blocks','spearman','p']))
# ============================================================================
# notebook cell 520: Check what the satellite surface temperature tracks
# ============================================================================
meta=pickle.load(open(WD+'raster_meta.pkl','rb')); built=np.load(WD+'built.npy')
# built fraction per LST cell within site bbox
x0r,y1r=meta['x0'],meta['y1']; Hh,Ww=built.shape
trb=Transformer.from_crs(4326,5186,always_xy=True)
rows=[]
cells=set(zip(ri[ok],ci[ok]))
for (r,c) in cells:
    lo0,la0=xs[0]+c*dx, ys[0]+r*dy; lo1,la1=lo0+dx, la0+dy
    X,Y=trb.transform([lo0,lo1],[la0,la1]); xa,xb=sorted(X); ya,yb=sorted(Y)
    c0,c1=int(xa-x0r),int(xb-x0r); r0,r1=int(y1r-yb),int(y1r-ya)
    sub=built[max(r0,0):min(r1,Hh),max(c0,0):min(c1,Ww)]
    if sub.size: rows.append((r,c,sub.mean(),absT[r,c]))
B_=pd.DataFrame(rows,columns=['r','c','bf','T'])
rr_,pp_=spearmanr(B_.bf,B_['T']); print('LST vs built fraction (27 m cells): rho %.2f p %.3g n %d'%(rr_,pp_,len(B_)))
g=GG[1]; print('LST range over site cells %.1f–%.1f °C (p10–p90)'%tuple(np.percentile(g['T'],[10,90])), 'model AM UTCI p10–p90 %.1f–%.1f'%tuple(np.percentile(g['u'],[10,90])))
# ============================================================================
# notebook cell 527: Preview coarse vs fine mesh at iteration 200
# ============================================================================
Kf,tt=ped_ratio('d180f',180,'200')
d=Kf-Kc; print('iter',tt,'median |diff| %.3f, median rel %.1f%%, spearman %.2f, mean coarse %.3f fine %.3f'%(np.median(np.abs(d)),100*np.median(np.abs(d)/np.maximum(Kc,0.05)),pd.Series(Kc).corr(pd.Series(Kf),method='spearman'),Kc.mean(),Kf.mean()))
# ============================================================================
# notebook cell 529: Final coarse vs fine mesh comparison and effect on UTCI
# ============================================================================
Kf,tt=ped_ratio('d180f',180)
d=Kf-Kc
out=dict(iter=tt,med_abs=float(np.median(np.abs(d))),med_rel=float(np.median(np.abs(d)/np.maximum(Kc,0.05))),rho=float(pd.Series(Kc).corr(pd.Series(Kf),method='spearman')),mean_c=float(Kc.mean()),mean_f=float(Kf.mean()))
print(out)
exec(open(WD+'summer_utci.py').read())
ALT=G_['ALT']; secS=(np.abs(((HOT.WD.values-180)+180)%360-180)<=45)
pm=HOT.hr.isin([14,15,16]).values; sel=np.where(secS&pm)[0]; print('south-wind hot afternoon hours',len(sel))
Uc_,Uf_=[],[]
for i in sel:
    r=HOT.iloc[i]; Tr=tmrt(r.Tdb,r.GHI,r.DNI,r.DHI,r.IR,ALT[i],LIT[i],SVF)
    Uc_.append(utci(r.Tdb,Tr,r.WS*Kc,r.RH)); Uf_.append(utci(r.Tdb,Tr,r.WS*Kf,r.RH))
Uc_=np.array(Uc_); Uf_=np.array(Uf_); du=np.median(Uf_,0)-np.median(Uc_,0)
L=segL; sh=lambda m:(L*m).sum()/L.sum()
out.update(utci_med_abs=float(np.median(np.abs(du))),utci_p95_abs=float(np.percentile(np.abs(du),95)),share38_c=float(sh(np.median(Uc_,0)>=38)),share38_f=float(sh(np.median(Uf_,0)>=38)))
print({k:round(v,3) if isinstance(v,float) else v for k,v in out.items()})
json.dump(out,open(WD+'mesh_check.json','w'))
# ============================================================================
# notebook cell 518: Compare modelled heat with Landsat surface temperature (lon/lat)
# ============================================================================
from pyproj import Transformer
tr=Transformer.from_crs(5186,4326,always_xy=True); lon,lat=tr.transform(pts[:,0],pts[:,1])
ci=np.floor((lon-xs[0])/dx).astype(int); ri=np.floor((lat-ys[0])/dy).astype(int)
ok=(ci>=0)&(ci<absT.shape[1])&(ri>=0)&(ri<absT.shape[0])&np.isfinite(absT[np.clip(ri,0,absT.shape[0]-1),np.clip(ci,0,absT.shape[1]-1)]); print('points in grid',ok.mean().round(3))
res=[]; GG={}
for blk in (1,3,4):
    key=(ri//blk)*1000+(ci//blk)
    df=pd.DataFrame(dict(k=key[ok],u=SR['medAM'][ok],up=SR['medPM'][ok],lit=lit11[ok],svf=SVF[ok],T=absT[ri[ok],ci[ok]]))
    g=df.groupby('k').agg(u=('u','mean'),up=('up','mean'),lit=('lit','mean'),svf=('svf','mean'),T=('T','mean'),n=('u','size')); g=g[g.n>=4]; GG[blk]=g
    for col in ('u','up','lit','svf'):
        r,p=spearmanr(g[col],g['T']); res.append((blk*27,col,len(g),round(r,2),round(p,4)))
print(pd.DataFrame(res,columns=['block_m','model','n_blocks','spearman','p']))
g=GG[3]; hi=g['u']>=g['u'].quantile(0.75); lo=g['u']<=g['u'].quantile(0.25)
print('LST in hottest quarter of modelled blocks %.1f vs coolest quarter %.1f'%(g.T[hi].mean(),g.T[lo].mean()))
# ============================================================================
# notebook cell 534: Load shade context and check it reproduces summer reach
# ============================================================================
import time; t=time.time()
exec(open('mokpo/daeseong/shade_ctx.py').read())
am=HOT.hr.isin([10,11]).values; pm=HOT.hr.isin([14,15,16]).values
Uh=utci_pts(np.arange(len(pts)),LIT,SVF); print('utci',round(time.time()-t,1),'s')
def edge_frac(U,thr=38.0,hours=am):
    med=np.median(U[hours],0); hl=np.zeros(len(Es)); np.add.at(hl,eid,segL*(med>=thr)); tot=np.zeros(len(Es)); np.add.at(tot,eid,segL)
    f=np.where(tot>0,hl/np.maximum(tot,1e-9),np.nan); return np.where(np.isnan(f),np.where(Es.w.values>=12,1.0,np.nanmedian(f)),f)
f0=edge_frac(Uh); Gs0=make_graph(1+(2.0-1)*f0)
print('reach none %.3f revision %.3f (expected 0.469 / 0.521)'%(reach_rooms(Gs0,[]),reach_rooms(Gs0,r5)), round(time.time()-t,1))
# ============================================================================
# notebook cell 536: Model canopy effect per candidate alley
# ============================================================================
t=time.time()
Lt=Es.len.values
cand=[j for j in np.unique(eid) if ins[j] and 8<=Lt[j]<=80 and f0[j]>=0.5]
print('candidate edges',len(cand),'total m',round(Lt[cand].sum()))
# per-edge canopy effect: recompute UTCI for its points
f_can={}; pm_hot_can={}
medPM0=np.median(Uh[pm],0)
for j in cand:
    idx=np.where(eid==j)[0]
    Uc=utci_pts(idx,np.zeros((len(HOT),len(idx)),bool),SVF[idx]*0.3)
    medA=np.median(Uc[am],0); medP=np.median(Uc[pm],0)
    f_can[j]=(segL[idx]*(medA>=38)).sum()/segL[idx].sum(); pm_hot_can[j]=(idx,medP)
print('canopy utci done',round(time.time()-t),'s; mean AM frac before/after on cands %.2f / %.2f'%(np.mean([f0[j] for j in cand]),np.mean([f_can[j] for j in cand])))
def frac_with(sel):
    f=f0.copy()
    for j in sel: f[j]=f_can[j]
    return f
def reach_with(sel,rooms=r5,kh=2.0): return reach_rooms(make_graph(1+(kh-1)*frac_with(sel)),rooms)
def stud_minutes(sel):
    med=medPM0.copy()
    for j in sel:
        idx,mp=pm_hot_can[j]; med[idx]=mp
    hl=np.zeros(len(Es)); np.add.at(hl,eid,segL*(med>=38)); w_=hl*ins/60/1.2
    Ex=np.array([Ainc[k].T @ w_ for k in range(9)]).T; return float((Pr[stud.j.values]*Ex[stud.j.values]).sum(1).mean())
print('base reach rev %.3f, stud min %.2f'%(reach_with([]),stud_minutes([])), round(time.time()-t))
# ============================================================================
# notebook cell 538: Time one reach evaluation
# ============================================================================
t=time.time(); reach_with([cand[0]]); print('one eval',round(time.time()-t,3))
# ============================================================================
# notebook cell 540: Greedy canopy placement, 300 m budget, with revision rooms
# ============================================================================
def eval_sel(sel,rooms=r5,kh=2.0):
    Gx=make_graph(1+(kh-1)*frac_with(sel))
    dm=nx.multi_source_dijkstra_path_length(Gx,[n for n in main_nodes]+[cnode[c] for c in rooms],cutoff=400,weight='c')
    d2=np.array([min(dm.get(n,400),400) for n in hn_olds]); return reach_rooms(Gx,rooms), float((olds*d2).sum())
def greedy(budget, rooms=r5):
    sel=[]; used=0; r0,d0=eval_sel(sel,rooms); hist=[(0,r0)]
    while True:
        best=None
        for j in cand:
            if j in sel or used+Lt[j]>budget: continue
            r,d=eval_sel(sel+[j],rooms); sc=((r-r0)*1e4+(d0-d)/100)/Lt[j]
            if best is None or sc>best[0]: best=(sc,j,r,d)
        if best is None or best[0]<=0: break
        sel.append(best[1]); used+=Lt[best[1]]; r0,d0=best[2],best[3]; hist.append((used,r0)); print(round(used),round(r0,3),end=' | ')
    return sel,hist
t=time.time(); SEL,HIST=greedy(300); print('\ngreedy',round(time.time()-t),'s', len(SEL),'edges', round(Lt[SEL].sum()),'m, reach',HIST[-1][1])
pickle.dump(dict(SEL=SEL,HIST=HIST),open(WD+'shade_greedy.pkl','wb'))
# ============================================================================
# notebook cell 542: Compare targeted canopies with simple placement rules
# ============================================================================
def fill(order,budget):
    s=[];u=0
    for j in order:
        if u+Lt[j]<=budget: s.append(j); u+=Lt[j]
    return s
medAM0=np.median(Uh[am],0); edge_u=pd.Series(medAM0).groupby(eid).mean()
hot_order=sorted(cand,key=lambda j:-edge_u.get(j,0)); busy_order=sorted(cand,key=lambda j:-Es.flow.values[j])
rng=np.random.default_rng(4)
res={}
for b in (141,300):
    g=[j for j,(u,_) in zip(SEL,HIST[1:]) if u<=b+0.5] if b==141 else SEL
    rows={'targeted':g,'hottest first':fill(hot_order,b),'busiest first':fill(busy_order,b)}
    for nm,s in rows.items(): res[(b,nm)]=(round(Lt[s].sum()),reach_with(s),stud_minutes(s))
    rr=[reach_with(fill(list(rng.permutation(cand)),b)) for _ in range(15)]; res[(b,'random (mean of 15)')]=(b,float(np.mean(rr)),np.nan)
for k,v in res.items(): print(k, v[0], round(v[1],3), round(v[2],2) if v[2]==v[2] else '')
print('no canopy', reach_with([]), stud_minutes([]))
# ============================================================================
# notebook cell 544: Test canopy gains across heat weights and walking speeds
# ============================================================================
g141=[j for j,(u,_) in zip(SEL,HIST[1:]) if u<=141.5]
grid=[]
for kh in (1.5,2.0,3.0):
    for v in (0.7,0.9,1.1):
        lim=200*v/0.9
        f=lambda s: reach_rooms(make_graph(1+(kh-1)*frac_with(s)),r5,lim)
        grid.append((kh,v,f([]),f(g141),f(fill(hot_order,141))))
GR=pd.DataFrame(grid,columns=['kheat','v','none','targeted','hottest']); GR['gain_t']=GR.targeted-GR.none; GR['gain_h']=GR.hottest-GR.none
print(GR.round(3)); print('gain targeted min/median/max',GR.gain_t.min().round(3),GR.gain_t.median().round(3),GR.gain_t.max().round(3))
# where are targeted canopies? edges lengths, near rooms?
print('targeted edges',g141, Lt[g141].round(0))
SH=dict(SEL=SEL,HIST=HIST,g141=g141,res=res,grid=GR,hot_order=hot_order[:20],base_reach=reach_with([]),base_stud=stud_minutes([]),cand=cand,f0=f0,medAM0=medAM0,edge_u=edge_u.to_dict())
pickle.dump(SH,open(WD+'shade_results.pkl','wb'))
# ============================================================================
# notebook cell 546: Which homes gain from the targeted canopies
# ============================================================================
def reach_homes(Gx, rooms, lim=200.0):
    dm = nx.multi_source_dijkstra_path_length(Gx, [n for n in main_nodes if n in Gx], cutoff=lim, weight='c')
    r = np.array([dm.get(n, np.inf) <= lim for n in hn_olds])
    dr = {c: nx.single_source_dijkstra_path_length(Gx, cnode[c], cutoff=lim, weight='c') for c in rooms}
    okc = {c: dm.get(cnode[c], np.inf) <= lim for c in rooms}
    for _ in range(len(rooms)):
        for c in rooms:
            if not okc[c] and any(okc[o] and dr[c].get(cnode[o], np.inf) <= lim for o in rooms if o != c): okc[c] = True
    for c in rooms:
        if okc[c]: r |= np.array([dr[c].get(n, np.inf) <= lim for n in hn_olds])
    return r
h0=reach_homes(make_graph(1+frac_with([])),r5); h1=reach_homes(make_graph(1+frac_with(g141)),r5)
gain=(~h0)&h1&(olds>0); print('homes gaining',gain.sum(),'olds',olds[gain].sum(), 'check',(olds*h1).sum()/olds.sum())
SH=pickle.load(open(WD+'shade_results.pkl','rb')); SH.update(h0=h0,h1=h1,busy141=fill(busy_order,141),hot141=fill(hot_order,141),
   n_cand=len(cand),cand_m=float(Lt[cand].sum()))
pickle.dump(SH,open(WD+'shade_results.pkl','wb'))
# ============================================================================
# notebook cell 548: Before/after heat under the chosen canopies
# ============================================================================
idx=np.where(np.isin(eid,g141))[0]
Ub=np.median(Uh[am][:,idx],0); Uc=utci_pts(idx,np.zeros((len(HOT),len(idx)),bool),SVF[idx]*0.3); Ua=np.median(Uc[am],0)
G_=np.load(WD+'summer_geom.npz')
tm_b=[];tm_a=[]
i11=np.where(HOT.hr.values==11)[0]
for i in i11[:28]:
    r=HOT.iloc[i]; tm_b.append(tmrt(r.Tdb,r.GHI,r.DNI,r.DHI,r.IR,ALT[i],LIT[i][idx],SVF[idx])); tm_a.append(tmrt(r.Tdb,r.GHI,r.DNI,r.DHI,r.IR,ALT[i],np.zeros(len(idx),bool),SVF[idx]*0.3))
out=dict(utci_b=float(np.median(Ub)),utci_a=float(np.median(Ua)),tmrt_b=float(np.median(tm_b)),tmrt_a=float(np.median(tm_a)),svf=float(np.median(SVF[idx])),ta=float(HOT.Tdb.values[i11].mean()))
print({k:round(v,1) for k,v in out.items()}); json.dump(out,open(WD+'shade_section.json','w'))