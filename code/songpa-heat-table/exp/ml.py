import pandas as pd,numpy as np,json,shap
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
M=pd.read_csv('cells_seoul.csv')
M['ldwater']=np.log1p(M.dwater); M['ldaynight']=np.log(M.daynight.clip(0.1,20)); M['share65']=M.share65.clip(0,0.6)
F=['ndvi','ndvi_sd','alb','ndbi','ldwater','dens_night','ldaynight','share65']
M=M.dropna(subset=F+['lst']).reset_index(drop=True)
X=M[F].values; y=M.lst.values; blk=(M.cx//12)*1000+(M.cy//12)   # 3 km blocks
gkf=GroupKFold(n_splits=10); pred=np.zeros_like(y); predl=np.zeros_like(y)
mk=lambda: HistGradientBoostingRegressor(max_iter=600,learning_rate=0.03,max_depth=5,min_samples_leaf=30,l2_regularization=1.0)
for tr,te in gkf.split(X,y,blk):
    pred[te]=mk().fit(X[tr],y[tr]).predict(X[te]); predl[te]=LinearRegression().fit(X[tr],y[tr]).predict(X[te])
r2=lambda p:1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)
res=dict(n=len(y),gbm_r2_spatialcv=float(r2(pred)),gbm_rmse=float(np.sqrt(np.mean((pred-y)**2))),linear_r2_spatialcv=float(r2(predl)))
# physical-only vs +social
Fp=F[:5]; pp=np.zeros_like(y)
for tr,te in gkf.split(X,y,blk): pp[te]=mk().fit(M[Fp].values[tr],y[tr]).predict(M[Fp].values[te])
res['gbm_physical_only_r2']=float(r2(pp))
m=mk().fit(X,y)
ex=shap.TreeExplainer(m); idx=np.random.default_rng(0).choice(len(X),3000,replace=False)
sv=ex.shap_values(X[idx]); res['mean_abs_shap']=dict(zip(F,map(float,np.abs(sv).mean(0))))
iv=ex.shap_interaction_values(X[idx][:800]); I=np.abs(iv).mean(0); np.fill_diagonal(I,0)
pairs=sorted([(F[i],F[j],float(I[i,j]*2)) for i in range(len(F)) for j in range(i+1,len(F))],key=lambda t:-t[2])[:6]; res['top_interactions']=pairs
np.save('shap_vals.npy',sv); np.save('shap_X.npy',X[idx]); M.iloc[idx].to_csv('shap_cells.csv',index=False)
M['cv_pred']=pred; M.to_csv('cells_seoul_cv.csv',index=False)
json.dump(res,open('ml_results.json','w'),indent=1); print(json.dumps(res,indent=1))
