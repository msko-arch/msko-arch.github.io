import pandas as pd,numpy as np,json
from mgwr.gwr import MGWR
from mgwr.sel_bw import Sel_BW
M=pd.read_csv('cells_seoul_cv.csv').sample(1200,random_state=1)
F=['ndvi','ndbi','alb','dens_night','share65']
X=M[F].values; X=(X-X.mean(0))/X.std(0); y=((M.lst-M.lst.mean())/M.lst.std()).values.reshape(-1,1)
coords=list(zip(M.X,M.Y))
sel=Sel_BW(coords,y,X,multi=True); bws=sel.search(multi_bw_min=[30],max_iter_multi=60)
r=MGWR(coords,y,X,sel).fit()
out=dict(bandwidths=dict(zip(['intercept']+F,map(float,bws))),R2=float(r.R2),aicc=float(r.aicc))
P=pd.DataFrame(r.params,columns=['intercept']+F); P['X']=M.X.values; P['Y']=M.Y.values; P.to_csv('mgwr_params.csv',index=False)
out['param_sd']=dict(zip(['intercept']+F,map(float,P[['intercept']+F].std())))
json.dump(out,open('mgwr_results.json','w'),indent=1); print(out)
