import pandas as pd,numpy as np,json
A=pd.read_csv('DATA/asos_112_2017_2026_JJA.csv',encoding='utf-8-sig')
A['tm']=pd.to_datetime(A.tm); A=A.dropna(subset=['ta','ws','wd'])
A['hr']=A.tm.dt.hour; A['day']=A.tm.dt.date
sp={'A existing hall':{'NW':0.069,'SW':0.074},'B flat central mass':{'NW':0.112,'SW':0.196},'C hooded central mass':{'NW':0.170,'SW':0.182}}
Uref=2.64
wd=A.wd.values; sector=np.where((wd>=202.5)&(wd<247.5),'SW',np.where((wd>=292.5)&(wd<337.5),'NW',np.where((wd>=180)&(wd<292.5)|(wd>=270)&(wd<=360),'near','other')))
# near: directions within 45 deg of SW/NW but outside the 45deg core -> use nearest simulated
near_sw=(wd>=180)&(wd<270); near_nw=(wd>=270)&(wd<=360)
A['sector']=np.where(near_sw,'SW',np.where(near_nw,'NW','unsim'))
A['calm']=A.ws<0.5
occ=(A.hr>=9)&(A.hr<21)
res={'hours_total_occupied':int(occ.sum()),'share_SWsector':float((A.sector[occ]=='SW').mean()),'share_NWsector':float((A.sector[occ]=='NW').mean()),'share_unsim':float((A.sector[occ]=='unsim').mean()),'period':'%s to %s'%(A.tm.min().date(),A.tm.max().date())}
T=A.ta.values; RH=A.hm.values
for case,r in sp.items():
    ratio=np.where(A.sector=='SW',r['SW']/Uref,np.where(A.sector=='NW',r['NW']/Uref,np.nan))
    Vin=ratio*A.ws.values
    out={}
    rules={'always open':np.ones(len(A),bool),
           'open by thermostat (T_out 20-31 C)':(T>=20)&(T<=31),
           'open by sensors (T_out 20-31 C, wind >= 1.5 m/s from SW-NW)':(T>=20)&(T<=31)&(A.ws.values>=1.5)&(A.sector.values!='unsim')}
    for rn,op in rules.items():
        sim=occ.values&(A.sector.values!='unsim')
        useful=sim&op&(Vin>=0.2)&(T>=26)&(T<=31)
        warm=sim&(T>=26)&(T<=31)
        hot_in=sim&op&(T>31)
        out[rn]=dict(useful_breeze_hours=int(useful.sum()),warm_hours=int(warm.sum()),share_of_warm=float(useful.sum()/max(warm.sum(),1)),open_hours=int((sim&op).sum()),hot_air_admitted_hours=int(hot_in.sum()))
    out['mean_indoor_speed_when_open_simulated_sectors']=float(np.nanmean(Vin[occ.values&(A.sector.values!='unsim')]))
    res[case]=out
json.dump(res,open('vent_results.json','w'),indent=1)
print(json.dumps(res,indent=1))
