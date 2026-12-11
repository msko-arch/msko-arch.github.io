
# --- notebook cell 551: Replay Daeseong base data and plan image
exec(open('replay.py').read()); RG=globals()
import os; print(os.getcwd())
run([65], quiet=False)
run([67])

# --- notebook cell 553: Write new boundary and replay buildings, flows, alleys, network
import geopandas as gpd, numpy as np
exec(open('mokpo/daeseong/plan_warp.py').read()); PW_tr=tr
site=gpd.read_file('mokpo/daeseong/site_v2_corrected.gpkg').geometry.iloc[0]
gpd.GeoDataFrame({'n':['대성 골목 캠퍼스']},geometry=[site],crs=5186).to_file('mokpo/daeseong/site.gpkg',driver='GPKG')
print('site area',round(site.area))
run([85,87,91,98,100])
TRP=("def tr(x,y): y=-y; return a*x-bb*y+tx, bb*x+a*y+ty","tr=PW_tr")
run([102],patches={102:[TRP]})
run([105,107,119,121])

# --- notebook cell 555: Replay corridor comparison, alleys, network, flows
run([89],stop=False)
print('E' in globals())
run([91,98,100])
run([102],patches={102:[TRP]})
run([105,107,119,121])

# --- notebook cell 557: Replay vworld network, flows, team corridor and hubs
TRP=("def tr(x,y): y=-y; return a*x-bb*y+tx, bb*x+a*y+ty","tr=PW_tr")
run([102],patches={102:[TRP]})
run([105,107,119,121])
run([125],patches={125:[TRP]})
run([127])
W_='mokpo/daeseong/'
_T=gpd.read_file(W_+'team_corridor_v3.gpkg'); _T.to_file(W_+'team_corridor_v4.gpkg')
_H=gpd.read_file(W_+'team_hubs.gpkg'); _H.to_file(W_+'team_hubs_v4.gpkg')
print('corridor v4 written from corrected plan georeference, no street snap', _T.length.round().tolist())
run([151])

# --- notebook cell 559: Replay team corridor, hubs, proximity matrices
exec(open('replay.py').read()); _REPLAY_G=globals()
run([125],patches={125:[TRP]})
run([127])
W_='mokpo/daeseong/'
_T=gpd.read_file(W_+'team_corridor_v3.gpkg'); _T.to_file(W_+'team_corridor_v4.gpkg')
_H=gpd.read_file(W_+'team_hubs.gpkg'); _H.to_file(W_+'team_hubs_v4.gpkg')
print('corridor v4 from corrected plan georeference', _T.length.round().tolist())
run([151,154,156,158])

# --- notebook cell 561: Replay population, proximity, surface heat, wellbeing, tool data, passages
run([161,163,169,171,173,175,177])
run([180,182,184,186,190,192,194])

# --- notebook cell 563: Replay surface heat, wellbeing, tool data, passages
run([165,167],stop=False)
print('lst' in globals())
run([169,171,173,175,177])
run([180,182,184,186,190,192,194])

# --- notebook cell 565: Replay 2035 simulation, futures, exposure, revision, synthesis
run([200,202,204,206,208,210,212])
run([215,217,219])

# --- notebook cell 567: Replay 2035 simulation, futures, exposure, revision, synthesis
exec(open('replay.py').read()); _REPLAY_G=globals()
RUN([196,198],stop=False)
print('a' in globals(), 'b' in globals())
RUN([200,202,204,206,208,210,212])
RUN([215,217,219])

# --- notebook cell 569: Replay sightlines, surveillance and sensor placement
RUN([225,227,229,231,233,235,237,239,241,245,247,249,251,253])

# --- notebook cell 571: Replay Sentinel-2 greening analysis
RUN([262,265,268,270,272,274,276,278,280],stop=True)

# --- notebook cell 573: Replay greening, evening walks and night/day tables
import json
WD='mokpo/daeseong/'
x0,y0,x1,y1,Wd,Hd=json.load(open(WD+'s2/s2_meta.json'))['grid']; print('reuse Sentinel-2 stack on grid',x0,y0,x1,y1)
RUN([272,274,276,278,280])
RUN([283,285,287,289,291,293,295,298,300,302])

# --- notebook cell 575: Replay winter sun, ice and rest-limited reach
RUN([378,380,382,384])

# --- notebook cell 577: Replay terrain grid, summer sun and sky view, model context
OLDC="143666.176690431,244863.39892524728"
RUN([400])
RUN([402],patches={402:[("cx,cy=site.centroid.x,site.centroid.y","cx,cy="+OLDC)]})
RUN([426,428,430],stop=True)
RUN([432,434,436,438],stop=False)

# --- notebook cell 579: Replay optimisation setup and CFD frame
RUN([446,448,450,452,454,456,458],stop=True)
RUN([463,465],stop=False)
RUN([467])
RUN([469],patches={469:[("site_c=(site.centroid.x,site.centroid.y)","site_c=("+OLDC+")")]})

# --- notebook cell 581: Replay optimisation setup and CFD frame
RUN([450,452,454,456,458],stop=True)
RUN([463,465],stop=False)
RUN([467])
RUN([469],patches={469:[("site_c=(site.centroid.x,site.centroid.y)","site_c=("+OLDC+")")]})

# --- notebook cell 583: Replay optimisation setup with new revision rooms
P448=[("r5=[279,315,153,269,215]","r5=[int(c) for c in SC['enc']]")]
P454=[("team_meet=416166.4463847871/2.776146380541192","team_meet=float((fs0[list(SC['team'])]*old5(list(SC['team']))).sum())")]
RUN([448],patches={448:P448})
print('team meet base', float((fs0[list(SC['team'])]*old5(list(SC['team']))).sum()), 'rev/team', (fs0[r5]*old5(r5)).sum()/float((fs0[list(SC['team'])]*old5(list(SC['team']))).sum()))
RUN([450,452])
RUN([454],patches={454:P454})
RUN([456,458])
RUN([463,465],stop=False)
RUN([467])

# --- notebook cell 585: Read CFD wind at new alley points (180°)
PC=[("site_c=(site.centroid.x,site.centroid.y)","site_c=("+OLDC+")")]
RUN([469],patches={469:PC},stop=False)

# --- notebook cell 587: Read CFD wind for four directions at new alley points and compute UTCI
RUN([525],patches={525:PC})
RUN([483,487,489])

# --- notebook cell 589: Read CFD wind for four directions at new alley points and compute UTCI
RUN([525],patches={525:PC+[("Kc,_=ped_ratio('d180',180); KCF=np.load(WD+'cfd_ped_ratio.npz'); print('reload check',np.abs(Kc-KCF['180']).max())","print('cfd readers ready', len(pts))")]})
_pr525=ped_ratio
def ped_ratio(theta,t=None,z_above=1.5):
    k,tt=_pr525('d%03d'%theta,theta,t,z_above); return k,tt,None
RUN([483,487,489])

# --- notebook cell 591: Replay summer reach, NSGA-III optimisation and robustness summary
RUN([491,493,495,497,499,501,503,505,507,509])

# --- notebook cell 593: Replay summer hours, robustness summary, Landsat and mesh checks
RUN([507],patches={507:[("SR2['para'][2]='they depend on heat costing older residents about twice the effort of a cool walk. Panels 28–30 look for placements that hold up across these futures.'\n","")]})
RUN([509])
RUN([514,516,520],stop=False)
ped_ratio=_pr525
RUN([527,529],stop=False)

# --- notebook cell 595: Replay Landsat check and canopy shade analysis
RUN([516],stop=False,quiet=True)
RUN([518],stop=False)
RUN([520],stop=False)
RUN([534,536,538,540,542,544,546,548])
