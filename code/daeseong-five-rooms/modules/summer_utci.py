# mean radiant temperature (SOLWEIG-style six-direction weighting) and UTCI at alley points
import numpy as np
from pythermalcomfort.models import utci as _utci
SIG = 5.67e-8; AK = 0.70; EP = 0.97; ALB_G = 0.15; ALB_W = 0.25; EMG = 0.95; EMW = 0.90

def tmrt(Ta, GHI, DNI, DHI, IR, alt, lit, svf):
    """Ta degC; radiation W/m2 from EPW; alt deg; lit bool per point; svf per point. Returns Tmrt degC."""
    lit = lit.astype(float); s = svf
    # surface temperatures: ground heats in sun (asphalt/concrete), walls a little
    Tg = Ta + lit * 0.019 * GHI + (1 - lit) * 1.5
    Tw = Ta + 0.006 * GHI
    # shortwave
    K_dn_sky = DHI * s + lit * DNI * max(np.sin(np.radians(alt)), 0)        # on ground
    K_up = DHI * s + ALB_W * (1 - s) * GHI * 0.5                             # onto upward face
    K_down = ALB_G * K_dn_sky                                                # reflected from ground
    K_side = 0.5 * DHI * s + 0.5 * ALB_W * (1 - s) * GHI * 0.5 + 0.5 * ALB_G * K_dn_sky
    # longwave
    L_up = s * IR + (1 - s) * EMW * SIG * (Tw + 273.15) ** 4
    L_down = EMG * SIG * (Tg + 273.15) ** 4
    L_side = 0.5 * L_up + 0.5 * L_down
    # direct beam on a standing person (Fanger projected-area factor)
    a = max(alt, 0); fp = 0.308 * np.cos(np.radians(a * (1 - a ** 2 / 48402)))
    S = AK * (0.06 * (K_up + K_down) + 0.88 * K_side) + EP * (0.06 * (L_up + L_down) + 0.88 * L_side) + AK * fp * DNI * lit
    return (S / (EP * SIG)) ** 0.25 - 273.15

def utci(Ta, Tr, v, RH):
    v = np.clip(v, 0.5, 17.0)
    r = _utci(tdb=np.broadcast_to(Ta, np.shape(Tr)).astype(float), tr=np.asarray(Tr, float), v=np.asarray(v, float), rh=np.broadcast_to(RH, np.shape(Tr)).astype(float), limit_inputs=False)
    return np.asarray(r.utci if hasattr(r, 'utci') else r['utci'])
