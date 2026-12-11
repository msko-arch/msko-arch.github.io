
# ============================================================================
# notebook cell 598: Daeseong: set up context and time one network precompute
# ============================================================================
import time, numpy as np, pandas as pd, pickle, networkx as nx, warnings; warnings.filterwarnings('ignore')
WD='mokpo/daeseong/'
exec(open(WD+'shade_ctx.py').read())
exec(open(WD+'ctx_night.py').read())
ow=olds
icy=WR['icy'].astype(bool)
def make_graph(mult):
    Gx=nx.Graph()
    for (a,b,d),j in zip(GE,gedge):
        m=1.0 if j<0 else mult[j]
        if np.isfinite(m): Gx.add_edge(a,b,c=d['len']*m)
    return Gx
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
PRE=pickle.load(open(WD+'opt_reach_pre.pkl','rb')); DN,DWi=PRE['DN'],PRE['DWi']
print('plans',plans); print('comp',OP['comp']); print('team',OP['team'])
print('check winter', reach_d(DWi,[]), reach_d(DWi,r5), 'normal', reach_d(DN,[]), reach_d(DN,r5))
t=time.time(); P1=precompute_d(make_graph(np.ones(len(Es)))); print('one precompute s',round(time.time()-t,1))
t=time.time(); b,_,_=walk_home(r5); print('walk_home',np.nanmean(b), round(time.time()-t,2)); print('sense',sense(r5))
FU=pd.read_pickle(WD+'futures.pkl'); print(FU[['m2','beta','se','ss','sd','wlo','whi','v','wsyn']].describe().loc[['min','max']].round(2))
print(len(C),len(H),olds.sum(), HOT.shape, len(pts))
# ============================================================================
# notebook cell 600: Daeseong: evaluate fixed plans and baselines in 1,000 fresh futures
# ============================================================================
from scipy.stats import qmc
t=time.time()
Uh=utci_pts(np.arange(len(pts)), LIT, SVF)
def edge_hot(Uh, thr, hours=(10,11)):
    sel=HOT.hr.isin(hours).values; med=np.median(Uh[sel],0)
    hotlen=np.zeros(len(Es)); np.add.at(hotlen,eid,segL*(med>=thr)); tot=np.zeros(len(Es)); np.add.at(tot,eid,segL)
    return med, np.where(tot>0,hotlen/np.maximum(tot,1e-9),np.nan)
def summer_pre(Uh,kheat,thr):
    med,frac=edge_hot(Uh,thr)
    f=np.where(np.isnan(frac), np.where(Es.w.values>=12,1.0,np.nanmedian(frac)), frac)
    return precompute_d(make_graph(1+(kheat-1)*f))
# check against stored central values
PSc=summer_pre(Uh,2.0,38.0); print('summer central none/rev', round(reach_d(PSc,[]),3), round(reach_d(PSc,r5),3), 'stored', {k:np.round(v,3) for k,v in pickle.load(open(WD+'summer_results.pkl','rb'))['table'].items()})
team_meet=416166.4463847871/2.776146380541192
# baselines chosen at central assumptions only (v=0.9), no futures
old300=np.array([(ow*(Mo[c]<=300)).sum() for c in range(len(C))])
dens=list(np.argsort(-old300)[:5])
cov=[]; covered=np.zeros(len(ow),bool)
for _ in range(5):
    gain=[(ow*((Mo[c]<=300)&~covered)).sum() if c not in cov else -1 for c in range(len(C))]; c=int(np.argmax(gain)); cov.append(c); covered|=Mo[c]<=300
PL={'team':plans['team'],'revision':plans['revision'],'balanced five':OP['comp'],'rooms for winter':plans['winter rest'],'rooms for summer':plans['summer rest'],'densest five':[int(x) for x in dens],'widest cover':cov}
rngr=np.random.default_rng(99); RAND=[list(rngr.choice(len(C),5,replace=False)) for _ in range(200)]
# fresh futures
u=qmc.LatinHypercube(d=6,seed=2027).random(1000)
NF=pd.DataFrame({'beta':1.5+u[:,0],'se':0.2+0.2*u[:,1],'ss':0.5+0.2*u[:,2],'v':0.7+0.4*u[:,3],'kheat':np.round(1.5+1.5*u[:,4],1),'uthr':np.array([36.0,38.0,40.0])[np.minimum((u[:,5]*3).astype(int),2)]})
cache={}
def PSfor(kh,thr):
    k=(kh,thr)
    if k not in cache: cache[k]=summer_pre(Uh,kh,thr)
    return cache[k]
rows=[]; RM=np.zeros((1000,200,3))
for i,r in enumerate(NF.itertuples()):
    P=PSfor(r.kheat,r.uthr); lim=200*r.v/0.9
    fs=flow_score(flows(beta=r.beta,se=r.se,ss=r.ss)); o5=(ow[None,:]*((Mo*(0.9/r.v))<=300)).sum(1)
    def ev(rr): return ((fs[rr]*o5[rr]).sum()/team_meet, reach_d(DWi,rr,lim), reach_d(P,rr,lim), (ow*((Mo[rr]*(0.9/r.v)).min(0)<=300)).sum()/ow.sum())
    row={'i':i,'none_w':reach_d(DWi,[],lim),'none_s':reach_d(P,[],lim)}
    for nm,rr in PL.items():
        m,w,s,a=ev(rr); row[nm+'|meet']=m; row[nm+'|winter']=w; row[nm+'|summer']=s; row[nm+'|five']=a
    for j,rr in enumerate(RAND[:60]): RM[i,j]=ev(rr)[:3]
    rows.append(row)
R=pd.concat([NF,pd.DataFrame(rows)],axis=1)
const={nm:(float(np.nanmean(walk_home(rr)[0])), float(sense(rr))) for nm,rr in PL.items()}
pickle.dump(dict(R=R,PL=PL,RM=RM[:,:60],RAND=RAND[:60],const=const),open(WD+'holdout_1000.pkl','wb'))
print('done',round(time.time()-t),'s; nets',len(cache))
print('baselines',PL['densest five'],PL['widest cover'])
summ=[]
for nm in PL:
    d={'plan':nm}
    for k in ['meet','winter','summer','five']:
        x=R[nm+'|'+k]; d[k+'_med']=x.median(); d[k+'_p10']=x.quantile(.1); d[k+'_below_team']=(x<R['team|'+k]-1e-9).mean()
    d['dark']=const[nm][0]; d['sense']=const[nm][1]; summ.append(d)
S=pd.DataFrame(summ).set_index('plan'); pd.set_option('display.width',250); print(S.round(3).to_string())
print('random60: meet med %.2f p10 %.2f; winter med %.3f; summer med %.3f'%(np.median(RM[:,:60,0]),np.percentile(RM[:,:60,0],10),np.median(RM[:,:60,1]),np.median(RM[:,:60,2])))
print('share of random plans beating revision on mean meet:',(RM[:,:60,0].mean(0)>R['revision|meet'].mean()).mean())
# old-futures comparison for revision
print('stored (40 futures, worst tenth) named:\n',OP['named'].round(3).to_string())
for nm in ['team','revision','balanced five']: print(nm,'fresh worst tenth: meet %.3f winter %.3f summer %.3f'%(R[nm+'|meet'].quantile(.1),R[nm+'|winter'].quantile(.1),R[nm+'|summer'].quantile(.1)))
R['vb']=pd.cut(R.v,[0.69,0.8,0.9,1.0,1.11])
print(R.groupby('vb',observed=True)[[n+'|five' for n in PL]].mean().round(3).to_string())
print(R.groupby('vb',observed=True)[[n+'|meet' for n in PL]].mean().round(2).to_string())
# ============================================================================
# notebook cell 602: Check that the stored 40-future meeting index is reproduced
# ============================================================================
FS=FU.sample(40,random_state=7).reset_index(drop=True)
FSC=np.array([flow_score(flows(beta=r.beta,se=r.se,ss=r.ss)) for r in FS.itertuples()])
OLD5=np.array([(ow[None,:]*((Mo*(0.9/r.v))<=300)).sum(1) for r in FS.itertuples()])
mf=lambda rooms:(FSC[:,rooms]*OLD5[:,rooms]).sum(1)/team_meet
for nm in ['team','revision']: print(nm, np.percentile(mf(PL[nm]),[10,50]).round(3))
f0=flow_score(flows()); o0=(ow[None,:]*(Mo<=300)).sum(1); print('base team raw',(f0[PL['team']]*o0[PL['team']]).sum(), 'rev',(f0[PL['revision']]*o0[PL['revision']]).sum(), 'team_meet',team_meet)
for nm in ['Mo_tobler','Mo_distance','Mo_access','prox_Mo']:
    M=np.load(WD+nm+'.npy'); o=(ow[None,:]*(M<=300)).sum(1); print(nm,M.shape,(f0[PL['team']]*o[PL['team']]).sum()/team_meet,(f0[PL['revision']]*o[PL['revision']]).sum()/team_meet)
# ============================================================================
# notebook cell 608: Daeseong: pick one representative student and one older resident, routes under team plan and revision
# ============================================================================
print(open(WD+'ctx_night.py').read()[1900:3600])
GT=pickle.load(open(WD+'gates.pkl','rb')); print(type(GT), list(GT.keys())[:12] if isinstance(GT,dict) else '')
RV=pickle.load(open(WD+'revised.pkl','rb')); print(list(RV.keys()))
print(Pp.columns.tolist(), len(Pp)); print(H.columns.tolist())
print('schools',[(s['name'] if 'name' in s else '?',round(s['size'])) for s,_ in schools])
# ============================================================================
# notebook cell 610: Daeseong: representative student walk home and older resident walk to a room, team plan vs revision
# ============================================================================
team=PL['team']; rev=PL['revision']; Le=Es.len.values
out={}
res={}
for nm,rooms in (('team',team),('rev',rev)):
    bad=edge_len(eve_bad(rooms)); k=Dm[rooms][:,sidx].argmin(0)
    B_,D_,R_=walk_home(rooms); res[nm]=dict(B=B_,D=D_,R=R_,k=k,bad=bad)
print('means dark',np.nanmean(res['team']['B']),np.nanmean(res['rev']['B']),'dist',np.nanmean(res['team']['D']),np.nanmean(res['rev']['D']),'n students',len(sidx))
sc=np.abs(res['team']['B']-np.nanmean(res['team']['B']))/50+np.abs(res['rev']['B']-np.nanmean(res['rev']['B']))/20+np.abs(res['team']['D']-np.nanmedian(res['team']['D']))/200+np.abs(res['rev']['D']-np.nanmedian(res['rev']['D']))/200
si=int(np.nanargmin(sc)); print('student',si,'age',int(stud.age.values[si]),{n:(round(res[n]['B'][si]),round(res[n]['D'][si]),round(res[n]['R'][si])) for n in res})
def edges_xy(e_): return [np.array(Es.geometry.iloc[j].coords) for j in e_]
S={}
for nm,rooms in (('team',team),('rev',rev)):
    c=rooms[res[nm]['k'][si]]; e_=Pe[(c,sidx[si])]; bl=res[nm]['bad'][e_]; ll=Le[e_]
    S[nm]=dict(room=c,room_xy=(C.geometry.centroid.x.iloc[c],C.geometry.centroid.y.iloc[c]),segs=edges_xy(e_),dark=(bl>0.5*ll),B=float(res[nm]['B'][si]),D=float(res[nm]['D'][si]),R=float(res[nm]['R'][si]))
S['home']=stud_home[si]
# older resident: weight by olds; nearest room metres-equivalent (Tobler) under each plan
dT=Mo[team].min(0); dR=Mo[rev].min(0); w=olds/olds.sum()
def wq(x,q): o=np.argsort(x); return x[o][np.searchsorted(np.cumsum(w[o]),q)]
print('older: nearest team room median',wq(dT,.5),'rev',wq(dR,.5),' within300 team',(w*(dT<=300)).sum(),'rev',(w*(dR<=300)).sum())
cand=np.where((olds>0)&np.isfinite(dT)&np.isfinite(dR))[0]
sc2=np.abs(dT[cand]-wq(dT,.5))/100+np.abs(dR[cand]-wq(dR,.5))/50
hi=int(cand[np.argmin(sc2)]); print('home',hi,'olds',olds[hi],'team',dT[hi],'rev',dR[hi])
Gm=make_graph(np.ones(len(Es)))
E_={}
for nm,rooms in (('team',team),('rev',rev)):
    c=rooms[int(np.argmin(Mo[rooms][:,hi]))]; p=nx.shortest_path(G,hn_olds[hi],cnode[c],weight='len'); L_=nx.shortest_path_length(G,hn_olds[hi],cnode[c],weight='len')
    E_[nm]=dict(room=c,room_xy=(C.geometry.centroid.x.iloc[c],C.geometry.centroid.y.iloc[c]),path=np.array(p),len=float(L_),tob=float(Mo[c,hi]))
# winter and summer reach for this home
lim=200.0
def home_ok(P,rooms):
    rooms=np.array(sorted(set(rooms)),int); okc=np.zeros(len(cnode),bool)
    if len(rooms):
        okr=P['dmc'][rooms]<=lim; sub=P['Dcc'][np.ix_(rooms,rooms)]<=lim
        for _ in range(len(rooms)):
            new=okr|(sub[:,okr].any(1))
            if (new==okr).all(): break
            okr=new
        okc[rooms]=okr
    return bool((P['dmh'][hi]<=lim)|((P['Dhc'][hi,okc]<=lim).any() if okc.any() else False)), float(P['dmh'][hi])
for nm,rooms in (('none',[]),('team',team),('rev',rev)): print(nm,'ordinary',home_ok(DN,rooms),'winter',home_ok(DWi,rooms),'summer',home_ok(PSc,rooms))
E_['home_xy']=hn_olds[hi]; E_['main']=float(DN['dmh'][hi]); E_['olds']=float(olds[hi])
E_['reach']={nm:dict(ordinary=home_ok(DN,rooms)[0],winter=home_ok(DWi,rooms)[0],summer=home_ok(PSc,rooms)[0]) for nm,rooms in (('none',[]),('team',team),('rev',rev))}
pickle.dump(dict(S=S,E=E_,team=team,rev=rev),open(WD+'two_people.pkl','wb'))
print(json.load(open(WD+'shade_section.json')))