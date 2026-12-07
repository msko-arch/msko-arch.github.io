import numpy as np
W=[l.split() for l in open('occ.wea').read().splitlines()[6:]]
mo=np.array([int(w[0]) for w in W]); dy=np.array([int(w[1]) for w in W]); hr=np.array([float(w[2]) for w in W])
dni=np.array([float(w[3]) for w in W]); dhi=np.array([float(w[4]) for w in W])
doy=np.array([ (np.datetime64(f'2023-{m:02d}-{d:02d}')-np.datetime64('2023-01-01')).astype(int)+1 for m,d in zip(mo,dy)])
lat=np.radians(37.5714); lon=126.9658; tz=9
g=2*np.pi/365*(doy-1+(hr-12)/24)
eqt=229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
dec=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
tst=hr*60+eqt+4*lon-60*tz; ha=np.radians(tst/4-180)
cz=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha); zen=np.arccos(np.clip(cz,-1,1)); alt=90-np.degrees(zen)
az=np.degrees(np.arctan2(np.sin(ha),np.cos(ha)*np.sin(lat)-np.tan(dec)*np.cos(lat)))+180  # from north, clockwise
sx=np.cos(np.radians(alt))*np.sin(np.radians(az)); sy=np.cos(np.radians(alt))*np.cos(np.radians(az)); sz=np.sin(np.radians(alt))
np.savez('sun.npz',mo=mo,dy=dy,hr=hr,dni=dni,dhi=dhi,alt=alt,az=az,s=np.c_[sx,sy,sz],doy=doy)
print(len(W), alt.max().round(1), 'noon jun21', alt[(mo==6)&(dy==21)].round(1), az[(mo==6)&(dy==21)].round(0))
