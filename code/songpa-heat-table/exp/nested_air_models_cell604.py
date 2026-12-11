# notebook cell 604: Bangi-dong follow-up: nested air-temperature models with block CV and residuals by street type
import pandas as pd, numpy as np, json, pickle
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
E=''
g=pd.read_csv(E+'sensors_feat.csv'); g=g[~g.outlier].reset_index(drop=True)
y=g.anom.values; blk=(g.row//115)*20+(g.col//126); gkf=GroupKFold(n_splits=10)
lu=pd.get_dummies(g.landuse).astype(float)
sets={'A':['lst_1'],'B':['lst_1','ndvi_1'],'C':['lst_1','lst_3','lst_11','lst_33','ndvi_1','ndvi_3','ndvi_11','ndvi_33','dwater','lst_sd11']}
XD=np.c_[g[sets['C']].values,lu.values]
res={}; preds={}
def cv(X):
    p=np.zeros_like(y)
    for tr,te in gkf.split(X,y,blk):
        mu=X[tr].mean(0); sd=X[tr].std(0)+1e-9
        m=RidgeCV(alphas=np.logspace(-3,3,20)).fit((X[tr]-mu)/sd,y[tr]); p[te]=m.predict((X[te]-mu)/sd)
    return p
for k,X in [('A',g[sets['A']].values),('B',g[sets['B']].values),('C',g[sets['C']].values),('D',XD)]:
    p=cv(X); preds[k]=p; e=p-y
    res[k]=dict(r2=float(1-(e**2).sum()/((y-y.mean())**2).sum()),rmse=float(np.sqrt((e**2).mean())),mae=float(np.abs(e).mean()))
print(pd.DataFrame(res).round(3)); print('sd of y',y.std().round(3),'n',len(y), 'blocks',len(np.unique(blk)))
g['resC']=y-preds['C']; g['predC']=preds['C']; g['resA']=y-preds['A']
t=g.groupby('landuse').agg(n=('anom','size'),obs=('anom','mean'),lst=('lst_1','mean'),resA=('resA','mean'),resC=('resC','mean'),absC=('resC',lambda v:np.abs(v).mean())).sort_values('resC'); print(t.round(2))
print('corr(resC, lst_1)',np.corrcoef(g.resC,g.lst_1)[0,1].round(2),' corr(resC,ndvi_11)',np.corrcoef(g.resC,g.ndvi_11)[0,1].round(2))
# residual spatial clustering: mean |res| , share within 0.5
print('share |res|<0.5:',(np.abs(g.resC)<0.5).mean().round(2),' >1.0:',(np.abs(g.resC)>1).mean().round(3))
# Bangi sensors (within 300 m of site): find those near lat/lon of Bangi-dong 37.5145,127.118
d=np.hypot((g.lon-127.1185)*88.2,(g.lat-37.5135)*111.0); print(g[d<0.6][['lat','lon','anom','lst_1','predC','resC','landuse']].round(2))
g.to_csv(E+'sensors_nested.csv',index=False); json.dump(dict(res=res,by_lu=t.reset_index().to_dict('records')),open(E+'nested_results.json','w'))