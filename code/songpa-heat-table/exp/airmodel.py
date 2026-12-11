import pandas as pd,numpy as np,json
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
g=pd.read_csv('sensors_feat.csv'); g=g[~g.outlier]
F=['lst_1','lst_3','lst_11','lst_33','ndvi_1','ndvi_3','ndvi_11','ndvi_33','dwater','lst_sd11']
X=g[F].values; y=g.anom.values
blk=(g.row//115)*20+(g.col//126)  # ~3.5 km blocks
gkf=GroupKFold(n_splits=10)
res={}
for name,mk in [('ridge',lambda:RidgeCV(alphas=np.logspace(-3,3,20))),('gbm',lambda:HistGradientBoostingRegressor(max_iter=300,learning_rate=0.04,max_depth=3,min_samples_leaf=20,l2_regularization=1.0))]:
    pred=np.zeros_like(y)
    for tr,te in gkf.split(X,y,blk):
        m=mk().fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
    rmse=np.sqrt(np.mean((pred-y)**2)); r2=1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)
    res[name]=dict(rmse=float(rmse),r2=float(r2)); g['cv_'+name]=pred
res['baseline_sd']=float(y.std()); res['n']=int(len(y))
print(res); json.dump(res,open('airmodel_cv.json','w'),indent=1)
g.to_csv('sensors_cv.csv',index=False)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,WhiteKernel,ConstantKernel as C
xy=np.c_[(g.lon.values-127)*88.2,(g.lat.values-37.55)*111.0]
pred=np.zeros_like(y); ls=[]
for tr,te in gkf.split(X,y,blk):
    m=RidgeCV(alphas=np.logspace(-3,3,20)).fit(X[tr],y[tr]); rtr=y[tr]-m.predict(X[tr])
    gp=GaussianProcessRegressor(C(0.1)*RBF(2.0,(0.2,20))+WhiteKernel(0.2),normalize_y=False).fit(xy[tr],rtr)
    pred[te]=m.predict(X[te])+gp.predict(xy[te]); ls.append(gp.kernel_)
rmse=np.sqrt(np.mean((pred-y)**2)); r2=1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)
res['ridge_plus_gp']=dict(rmse=float(rmse),r2=float(r2),kernel=str(ls[0]))
print(res['ridge_plus_gp']); json.dump(res,open('airmodel_cv.json','w'),indent=1)
g['cv_rk']=pred; g.to_csv('sensors_cv.csv',index=False)
