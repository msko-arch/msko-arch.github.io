import numpy as np, pickle, geopandas as gpd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
import shapely
from shapely.geometry import Polygon
WD = 'mokpo/daeseong/'
im = np.array(Image.open(WD + 'plan_p15.png').convert('RGB')).astype(int)
S = gpd.read_file(WD + 'site.gpkg').to_crs(5186).geometry.iloc[0]
meta = pickle.load(open(WD + 'raster_meta.pkl', 'rb')); built = np.load(WD + 'built.npy')
ext = (meta['x0'], meta['x0'] + built.shape[1], meta['y1'] - built.shape[0], meta['y1'])
rd = gpd.read_file(WD + 'vworld_rdcl.gpkg').to_crs(5186)
fprop = font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
lm = {'산정동 성지': (143769, 245168), '목포여고': (143657, 244854), '정명여중고': (143555, 244641), '중앙초': (143794, 244603), '목포역신호소': (144151, 244756), '대성초': (143267, 245075)}
r_, g_, b_ = im[..., 0], im[..., 1], im[..., 2]
red = (r_ > 120) & (r_ < 200) & (g_ < 60) & (b_ < 70)
ys_, xs_ = np.nonzero(red)
hull_px = shapely.concave_hull(shapely.MultiPoint(np.c_[xs_[::3], ys_[::3]]), ratio=0.05)
