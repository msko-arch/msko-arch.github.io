# summer geometry: 1 m surface (terrain from DEM + building heights), sky view factor and sun at alley points
import numpy as np, pandas as pd, geopandas as gpd, pickle, datetime as dt
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw
WD = 'mokpo/daeseong/'
Z = pickle.load(open(WD + 'eyes_sensors.pkl', 'rb')); pts, eid, segL = Z['pts'], Z['eid'], Z['segL']
meta = pickle.load(open(WD + 'raster_meta.pkl', 'rb')); built = np.load(WD + 'built.npy')
x0r, y1r = meta['x0'], meta['y1']; Hh, Ww = built.shape
B = pd.concat([gpd.read_file(WD + f).to_crs(5186) for f in ('buildings.gpkg', 'site_buildings.gpkg')], ignore_index=True)
h = pd.to_numeric(B.HEIGHT, errors='coerce'); fl = pd.to_numeric(B.GRND_FLR, errors='coerce')
B['h'] = np.where(h > 2, h, np.where(fl > 0, fl * 3.0 + 1, np.nan))
img = Image.new('F', (Ww, Hh), 0.0); dr = ImageDraw.Draw(img)
for g, hv in zip(B.geometry, B.h):
    if not np.isfinite(hv) or g is None: continue
    for p in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
        dr.polygon([(x - x0r, y1r - y) for x, y in p.exterior.coords], fill=float(hv))
known = np.array(img); Hgt = np.where(known > 0, known, np.where(built, 7.0, 0.0)).astype(np.float32)
Dz = np.load(WD + 'dem4m.npz'); dem = Dz['dem']; X0, Y1, RES = float(Dz['x0']), float(Dz['y1']), float(Dz['res'])
rr, cc = np.mgrid[0:Hh, 0:Ww]
Terr = map_coordinates(dem, [(Y1 - (y1r - rr - 0.5)) / RES, ((x0r + cc + 0.5) - X0) / RES], order=1, mode='nearest').astype(np.float32)
del rr, cc
SURF = Terr + Hgt
pc = (pts[:, 0] - x0r); pr = (y1r - pts[:, 1])
z0 = Terr[pr.astype(int), pc.astype(int)] + 1.2

def horizon(az, maxd=150, step=1.0):
    dx, dy = np.sin(np.radians(az)), np.cos(np.radians(az)); best = np.zeros(len(pts))
    for d in np.arange(2, maxd, step):
        c_ = (pc + dx * d).astype(int); r_ = (pr - dy * d).astype(int)
        ok = (c_ >= 0) & (c_ < Ww) & (r_ >= 0) & (r_ < Hh)
        s = np.where(ok, SURF[np.clip(r_, 0, Hh - 1), np.clip(c_, 0, Ww - 1)], -1e9)
        best = np.maximum(best, (s - z0) / d)
    return np.arctan(best)

def svf(n_az=36):
    acc = np.zeros(len(pts))
    for az in np.arange(0, 360, 360 / n_az):
        acc += np.cos(horizon(az)) ** 2
    return acc / n_az

def sunpos(when, lat=34.79, lon=126.38):
    utc = when - dt.timedelta(hours=9); doy = utc.timetuple().tm_yday; hr = utc.hour + utc.minute / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    tst = hr * 60 + eqt + 4 * lon; ha = np.radians(tst / 4 - 180); la = np.radians(lat)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(decl) * np.cos(la))) + 180
    return 90 - np.degrees(np.arccos(cz)), az % 360

def lit_at(alt, az, maxd=200):
    if alt <= 2: return np.zeros(len(pts), bool)
    dx, dy = np.sin(np.radians(az)), np.cos(np.radians(az)); t = np.tan(np.radians(alt)); lit = np.ones(len(pts), bool)
    for d in np.arange(2, maxd, 1.0):
        c_ = (pc + dx * d).astype(int); r_ = (pr - dy * d).astype(int)
        ok = (c_ >= 0) & (c_ < Ww) & (r_ >= 0) & (r_ < Hh)
        s = np.where(ok, SURF[np.clip(r_, 0, Hh - 1), np.clip(c_, 0, Ww - 1)], -1e9)
        lit &= ~(s > z0 + d * t)
    return lit
