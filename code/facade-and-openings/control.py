import pandas as pd,numpy as np,json
D=pd.read_csv('DATA/DGP_Hourly_shaded_vs_unshaded.csv',encoding='utf-8-sig')
D=D[D.Sensor_condition=='1.2m_window']
E=pd.read_csv('WEATHER/KOR_SO_Seoul.WS.471080_TMYx.2009-2023.epw',skiprows=8,header=None)
hdr=open('WEATHER/KOR_SO_Seoul.WS.471080_TMYx.2009-2023.epw').readline().split(',')
lat,lon,tz=float(hdr[6]),float(hdr[7]),float(hdr[8])
DNI=E[14].values; GHI=E[13].values
def sunpos(hoy):
    doy=np.floor(hoy/24)+1; hr=hoy%24
    g=2*np.pi/365*(doy-1+(hr-12)/24)
    eqt=229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
    dec=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
    tst=hr*60+eqt+4*lon-60*tz; ha=np.radians(tst/4-180); la=np.radians(lat)
    cz=np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha); zen=np.arccos(np.clip(cz,-1,1))
    az=np.degrees(np.arctan2(np.sin(ha),np.cos(ha)*np.sin(la)-np.tan(dec)*np.cos(la)))+180
    return 90-np.degrees(zen),az%360
normals={'East':90,'South':180,'West':270,'North':0}
out={}; hourly={}
for o in ['East','South','West']:
    d=D[D.Window_orientation==o].sort_values('Sunup_HOY').reset_index(drop=True)
    hoy=d.Sunup_HOY.values; h=np.floor(hoy).astype(int)
    alt,az=sunpos(hoy); dni=DNI[h]
    day=np.floor(hoy/24).astype(int); hr=hoy%24; wd=(day%7)<5
    occ=wd&(hr>=9)&(hr<18)
    U=d.DGP_unshaded.values; Fx=d.DGP_with_design_shading.values
    rel=np.abs(((az-normals[o]+180)%360)-180)
    sunface=(alt>0)&(rel<90)&(dni>120)
    scen={'fixed fins':Fx,
          'responsive fins, glare sensor':np.where(U>0.35,Fx,U),
          'responsive fins, sky data':np.where(sunface,Fx,U),
          'no fins':U}
    deployed={'fixed fins':np.ones_like(U,bool),'responsive fins, glare sensor':U>0.35,'responsive fins, sky data':sunface,'no fins':np.zeros_like(U,bool)}
    res={}
    for name,dg in scen.items():
        # occupant blinds (Lightswitch-style): lower when DGP>0.40 while occupied; raise at next morning arrival
        down=np.zeros_like(dg,bool); state=False; lastday=-1
        glare=0; downh=0; view=0
        for i in np.where(occ)[0]:
            if day[i]!=lastday: state=False; lastday=day[i]
            if not state and dg[i]>0.40: state=True
            down[i]=state
        # automated blind: down only in hours with DGP>0.40, up otherwise
        auto=occ&(dg>0.40)
        g_auto=int(((dg>0.35)&occ&~auto).sum())
        g_noblind=int(((dg>0.35)&occ).sum())
        g_withblind=int(((dg>0.35)&occ&~down).sum())
        res[name]=dict(glare_hours_no_blinds=g_noblind,glare_hours_with_blinds=g_withblind,blind_down_hours=int((down&occ).sum()),
                       open_view_hours=int((occ&~down&~deployed[name]).sum()),fins_deployed_hours=int((occ&deployed[name]).sum()),occupied_hours=int(occ.sum()),auto_blind_down_hours=int(auto.sum()),glare_hours_auto_blind=g_auto,open_view_hours_auto=int((occ&~auto&~deployed[name]).sum()))
        hourly[(o,name)]=dict(day=day[occ],hr=hr[occ],dgp=dg[occ],down=down[occ],dep=deployed[name][occ])
    out[o]=res
    print(o); print(pd.DataFrame(res).T)
json.dump(out,open('control_results.json','w'),indent=1)
import pickle; pickle.dump(hourly,open('hourly.pkl','wb'))
