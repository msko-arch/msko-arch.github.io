# winter sun on the alleys: hours of direct sun at each 5 m alley point (buildings + terrain), slope per edge
import numpy as np, pandas as pd, geopandas as gpd, pickle, datetime as dt
from scipy.interpolate import griddata
from scipy import ndimage as ndi
WD = 'mokpo/daeseong/'
Z = pickle.load(open(WD + 'eyes_sensors.pkl', 'rb')); pts, eid, segL = Z['pts'], Z['eid'], Z['segL']
G = pickle.load(open(WD + 'walk_graph3.pkl', 'rb'))
meta = pickle.load(open(WD + 'raster_meta.pkl', 'rb')); built = np.load(WD + 'built.npy')
x0r, y1r = meta['x0'], meta['y1']; Hh, Ww = built.shape
# building heights: 7 m default where built, registry height (or floors x 3 m) where known
Hgt = np.where(built, 7.0, 0.0)
from PIL import Image, ImageDraw
B = pd.concat([gpd.read_file(WD + f).to_crs(5186) for f in ('buildings.gpkg', 'site_buildings.gpkg')], ignore_index=True)
h = pd.to_numeric(B.HEIGHT, errors='coerce'); fl = pd.to_numeric(B.GRND_FLR, errors='coerce')
B['h'] = np.where(h > 2, h, np.where(fl > 0, fl * 3.0 + 1, np.nan))
img = Image.new('F', (Ww, Hh), 0.0); dr = ImageDraw.Draw(img)
for g, hv in zip(B.geometry, B.h):
    if not np.isfinite(hv) or g is None: continue
    for p in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
        dr.polygon([(x - x0r, y1r - y) for x, y in p.exterior.coords], fill=float(hv))
known = np.array(img); Hgt = np.where(known > 0, known, Hgt)
# terrain from graph node elevations
nodes = []; zs = []
for u, v, d in G.edges(data=True):
    nodes += [u, v]; zs += [d.get('zu', np.nan), d.get('zv', np.nan)]
nodes = np.array(nodes); zs = np.array(zs, float); ok = np.isfinite(zs)
cx0, cx1 = pts[:, 0].min() - 250, pts[:, 0].max() + 250; cy0, cy1 = pts[:, 1].min() - 250, pts[:, 1].max() + 250
c0, c1 = int(cx0 - x0r), int(cx1 - x0r); r0, r1 = int(y1r - cy1), int(y1r - cy0)
rr, cc = np.mgrid[r0:r1:4, c0:c1:4]
sel = ok & (nodes[:, 0] > cx0 - 200) & (nodes[:, 0] < cx1 + 200) & (nodes[:, 1] > cy0 - 200) & (nodes[:, 1] < cy1 + 200)
Tc = griddata(nodes[sel], zs[sel], (x0r + cc, y1r - rr), method='linear')
Tc = np.where(np.isfinite(Tc), Tc, np.nanmedian(Tc))
Terr = np.full(Hgt.shape, np.nan, np.float32)
Terr[r0:r1, c0:c1] = ndi.zoom(Tc, 4, order=1)[:r1 - r0, :c1 - c0]
Terr = np.where(np.isfinite(Terr), Terr, np.nanmedian(Tc))
SURF = Terr + Hgt
def sunpos(when, lat=34.79, lon=126.38):
    # NOAA approximation; when = local time KST
    utc = when - dt.timedelta(hours=9); doy = utc.timetuple().tm_yday
    hr = utc.hour + utc.minute / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    tst = hr * 60 + eqt + 4 * lon; ha = np.radians(tst / 4 - 180); la = np.radians(lat)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha); zen = np.arccos(cz)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(decl) * np.cos(la))) + 180
    return 90 - np.degrees(zen), az % 360
def lit_at(alt, az, maxd=220):
    if alt <= 2: return np.zeros(len(pts), bool)
    dx, dy = np.sin(np.radians(az)), np.cos(np.radians(az)); t = np.tan(np.radians(alt))
    c = (pts[:, 0] - x0r); r = (y1r - pts[:, 1])
    z0 = Terr[r.astype(int), c.astype(int)] + 1.2
    lit = np.ones(len(pts), bool)
    for d in np.arange(3, maxd, 1.0):
        cc_ = (c + dx * d).astype(int); rr_ = (r - dy * d).astype(int)
        okk = (cc_ >= 0) & (cc_ < Ww) & (rr_ >= 0) & (rr_ < Hh)
        s = np.where(okk, SURF[np.clip(rr_, 0, Hh - 1), np.clip(cc_, 0, Ww - 1)], -1e9)
        lit &= ~(s > z0 + d * t)
    return lit
def sun_hours(day, step=15):
    hrs = np.zeros(len(pts)); tlist = []
    t = dt.datetime(day.year, day.month, day.day, 7, 0)
    while t.hour < 18:
        alt, az = sunpos(t)
        if alt > 2: hrs += lit_at(alt, az) * step / 60
        t += dt.timedelta(minutes=step)
    return hrs
