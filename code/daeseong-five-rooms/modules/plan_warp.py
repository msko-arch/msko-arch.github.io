# Corrected georeference of the team master plan (plan_p15.png pixels -> EPSG:5186).
# Affine fitted to ~750 building footprints traced from the plan, plus a smooth local
# offset field (thin-plate spline over 41 windows) for the plan's uneven stretch.
import pickle, numpy as np
from scipy.interpolate import RBFInterpolator
_W = pickle.load(open('mokpo/daeseong/plan_warp_v2.pkl', 'rb'))
_T = _W['T']; _lo = _W['off']
_f = RBFInterpolator(_lo[:, :2], _lo[:, 2:], kernel='thin_plate_spline', smoothing=50.0)
def plan_to_world(uv):
    uv = np.atleast_2d(np.asarray(uv, float)); w = np.c_[uv, np.ones(len(uv))] @ _T
    return w + _f(w)
def tr(x, y):
    X, Y = plan_to_world([[x, y]])[0]; return X, Y
