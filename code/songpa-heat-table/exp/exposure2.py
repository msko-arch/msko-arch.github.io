import pandas as pd,numpy as np,json
from shapely.geometry import Polygon,box
from shapely.ops import transform
from pyproj import Transformer
G=pd.read_csv('grid_exposure.csv').dropna(subset=['Ta','tot_day'])
out={}
# population-weighted heat
for col in ['tot_day','a65_day','tot_night','a65_night']:
    w=G[col].fillna(0); out['wmeanTa_'+col]=float((w*G.Ta).sum()/w.sum())
# hottest quintile (by cell Ta among populated cells)
q=G.Ta.quantile(0.8); hot=G.Ta>=q
for col in ['tot_day','a65_day']:
    out['share_in_hottest20pct_'+col]=float(G.loc[hot,col].sum()/G[col].sum())
G['share65']=G.a65_day/G.tot_day
out['corr_share65_Ta_day']=float(G[G.tot_day>200][['share65','Ta']].corr().iloc[0,1])
# concentration index of elderly afternoon pop over heat rank
s=G.sort_values('Ta'); cp=np.cumsum(s.tot_day)/s.tot_day.sum(); ce=np.cumsum(s.a65_day.fillna(0))/s.a65_day.fillna(0).sum()
out['conc_index_elderly_vs_all']=float(2*np.trapezoid(cp-ce,cp))
# sites
Z=json.load(open('../sat/zones_tm.json'))
t=Transformer.from_crs(5186,5179,always_xy=True)
sites={}
for k,c in Z.items():
    P=transform(lambda x,y:t.transform(x,y),Polygon(c))
    cells=[(i,box(X-125,Y-125,X+125,Y+125).intersection(P).area/62500) for i,X,Y in zip(G.index,G.X,G.Y) if abs(X-P.centroid.x)<1500 and abs(Y-P.centroid.y)<1500]
    cells=[(i,f) for i,f in cells if f>0.25]
    sub=G.loc[[i for i,f in cells]]; f=np.array([f for i,f in cells])
    sites[k]=dict(cells=len(sub),Ta=float(np.average(sub.Ta,weights=f)),tot_day=float((sub.tot_day*f).sum()),a65_day=float((sub.a65_day.fillna(0)*f).sum()),tot_night=float((sub.tot_night*f).sum()),a65_night=float((sub.a65_night.fillna(0)*f).sum()))
    sites[k]['share65_day']=sites[k]['a65_day']/sites[k]['tot_day']; sites[k]['share65_night']=sites[k]['a65_night']/sites[k]['tot_night']
out['sites']=sites
# sensors inside/near sites
S=pd.read_csv('sensors_cv.csv'); tt=Transformer.from_crs(4326,5186,always_xy=True); sx,sy=tt.transform(S.lon.values,S.lat.values)
for k,c in Z.items():
    P=Polygon(c).buffer(300); from shapely import contains_xy
    m=contains_xy(P,sx,sy); out['sites'][k]['sensors_within300m']=S.loc[m,['serial','anom','addr']].to_dict('records')
json.dump(out,open('exposure_results.json','w'),indent=1,ensure_ascii=False)
print(json.dumps({k:v for k,v in out.items() if k!='sites'},indent=1))
for k,v in sites.items(): print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items() if a!='sensors_within300m'}, [(round(s['anom'],2),s['addr']) for s in out['sites'][k]['sensors_within300m']])
