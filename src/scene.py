import glob
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation, center_of_mass, label, uniform_filter
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu

CHIP, HALF = 75, 37


def find_bands(safe):
    hh = glob.glob(f"{safe}/measurement/*-hh-*.tiff")[0]
    hv = glob.glob(f"{safe}/measurement/*-hv-*.tiff")[0]
    return hh, hv


def gcp_interpolators(tiff_path):
    """Pixel (row, col) -> (lon, lat), interpolated on the regular GCP grid."""
    with rasterio.open(tiff_path) as src:
        gcps, H, W = src.gcps[0], src.height, src.width
    lon = np.array([g.x for g in gcps]); lat = np.array([g.y for g in gcps])
    row = np.array([g.row for g in gcps]); col = np.array([g.col for g in gcps])
    rows_u, cols_u = np.unique(np.round(row)), np.unique(np.round(col))
    LON = np.full((len(rows_u), len(cols_u)), np.nan); LAT = LON.copy()
    ri = np.searchsorted(rows_u, np.round(row)); ci = np.searchsorted(cols_u, np.round(col))
    LON[ri, ci], LAT[ri, ci] = lon, lat
    f_lon = RegularGridInterpolator((rows_u, cols_u), LON, bounds_error=False, fill_value=None)
    f_lat = RegularGridInterpolator((rows_u, cols_u), LAT, bounds_error=False, fill_value=None)

    def rc_to_lonlat(r, c):
        pts = np.column_stack([np.atleast_1d(r), np.atleast_1d(c)])
        return f_lon(pts), f_lat(pts)

    return rc_to_lonlat, H, W


def find_pixel(rc_to_lonlat, H, W, lon0, lat0, step=50):
    """Pixel nearest a lon/lat (coarse grid search)."""
    rr, cc = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
    lo, la = rc_to_lonlat(rr.ravel(), cc.ravel())
    d = np.hypot((lo - lon0) * np.cos(np.radians(lat0)), la - lat0)
    k = d.argmin()
    return int(rr.ravel()[k]), int(cc.ravel()[k])


def to_sigma0_db(dn, safe, pol, r1, c1):
    """Digital numbers -> sigma0 in dB, using the scene calibration vectors."""
    f = glob.glob(f"{safe}/annotation/calibration/calibration-*-{pol}-*.xml")[0]
    vecs = ET.parse(f).getroot().findall(".//calibrationVector")
    lines = np.array([int(v.find("line").text) for v in vecs])
    pix = np.array(vecs[0].find("pixel").text.split(), dtype=int)
    sig = np.array([v.find("sigmaNought").text.split() for v in vecs], dtype="float32")
    h, w = dn.shape
    cols_, rows_ = np.arange(c1, c1 + w), np.arange(r1, r1 + h)
    tmp = np.stack([np.interp(cols_, pix, s) for s in sig])
    S = np.stack([np.interp(rows_, lines, tmp[:, j]) for j in range(w)], axis=1)
    db = 10 * np.log10(np.maximum(dn ** 2 / S ** 2, 1e-6))
    db[dn == 0] = np.nan
    return db.astype("float32")


def water_and_land(hv_db, big_region_px=100_000, buffer_px=15):
    """Land = large connected bright regions; water = everything else, away from the coast."""
    sm = uniform_filter(np.nan_to_num(hv_db, nan=-40), size=51)
    thr = threshold_otsu(sm[::4, ::4])
    lab, _ = label(sm >= thr)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    land = (sizes > big_region_px)[lab]
    water = ~binary_dilation(land, iterations=buffer_px) & ~np.isnan(hv_db)
    return water, land, thr


def detect_candidates(hh_db, hv_db, water, hh_margin=7, hv_margin=6, min_px=4):
    """Pixels well above the local sea background, merged into targets."""
    def local_bg(db):
        f = np.where(water & ~np.isnan(db), db, np.nanmedian(db[water]))
        return uniform_filter(f, size=201)

    cand0 = ((hh_db > local_bg(hh_db) + hh_margin) | (hv_db > local_bg(hv_db) + hv_margin)) & water
    lab0, _ = label(cand0)
    sz0 = np.bincount(lab0.ravel()); sz0[0] = 0
    cand = binary_dilation((sz0 >= min_px)[lab0], iterations=2)
    lab_c, nc = label(cand)
    cm = np.array(center_of_mass(cand, lab_c, range(1, nc + 1)))
    area = np.bincount(lab_c.ravel())[1:]
    return cm, area


def incidence_interpolator(safe):
    ann = glob.glob(f"{safe}/annotation/s1*-hh-*.xml")[0]
    pts = ET.parse(ann).getroot().findall(".//geolocationGridPoint")
    g_line = np.array([int(p.find("line").text) for p in pts])
    g_pix = np.array([int(p.find("pixel").text) for p in pts])
    g_inc = np.array([float(p.find("incidenceAngle").text) for p in pts])
    rows_a, cols_a = np.unique(g_line), np.unique(g_pix)
    INC = np.full((len(rows_a), len(cols_a)), np.nan)
    INC[np.searchsorted(rows_a, g_line), np.searchsorted(cols_a, g_pix)] = g_inc
    return RegularGridInterpolator((rows_a, cols_a), INC, bounds_error=False, fill_value=None)


def make_chips(hh_db, hv_db, water, cm):
    """75x75 chips [HH, HV, HH-HV] in dB around each candidate (raw dB, not normalised)."""
    h, w = hh_db.shape
    fill_hh, fill_hv = np.nanmedian(hh_db[water]), np.nanmedian(hv_db[water])
    chips, keep = [], []
    for i, (r, c) in enumerate(cm):
        r, c = int(round(r)), int(round(c))
        if r < HALF or c < HALF or r > h - HALF - 1 or c > w - HALF - 1:
            continue
        a = np.nan_to_num(hh_db[r - HALF:r + HALF + 1, c - HALF:c + HALF + 1], nan=fill_hh)
        b = np.nan_to_num(hv_db[r - HALF:r + HALF + 1, c - HALF:c + HALF + 1], nan=fill_hv)
        chips.append(np.stack([a, b, a - b])); keep.append(i)
    return np.array(chips, dtype="float32"), np.array(keep)


def target_features(chips, hh_db, water, rc, land):
    """Contrast, brightness share, crowding and land proximity for each chip."""
    bg = np.nanmedian(hh_db[water])
    hh = chips[:, 0]
    peak = hh[:, 30:45, 30:45].max(axis=(1, 2)) - bg
    bright = (hh > bg + 6).mean(axis=(1, 2))
    neighbors = np.array([len(t) - 1 for t in cKDTree(rc).query_ball_point(rc, HALF)])
    land_frac = uniform_filter(binary_dilation(land, iterations=10).astype("float32"), size=CHIP)
    ri, ci = rc[:, 0].round().astype(int), rc[:, 1].round().astype(int)
    ok = land_frac[ri, ci] < 0.02
    return dict(peak=peak, bright=bright, neighbors=neighbors, ok=ok,
                det=ok & (bright < 0.10), iso=ok & (neighbors == 0) & (bright < 0.10))


def process_window(hh_path, hv_path, safe, r1, c1, size=4000):
    """Full pipeline for one window of a Sentinel-1 IW GRD scene."""
    rc_to_lonlat, H, W = gcp_interpolators(hh_path)
    win = Window(c1, r1, size, size)
    with rasterio.open(hh_path) as s: hh_dn = s.read(1, window=win).astype("float32")
    with rasterio.open(hv_path) as s: hv_dn = s.read(1, window=win).astype("float32")
    hh_db, hv_db = to_sigma0_db(hh_dn, safe, "hh", r1, c1), to_sigma0_db(hv_dn, safe, "hv", r1, c1)
    water, land, thr = water_and_land(hv_db)
    cm, area = detect_candidates(hh_db, hv_db, water)
    chips, keep = make_chips(hh_db, hv_db, water, cm)
    rc, area = cm[keep], area[keep]
    lon, lat = rc_to_lonlat(r1 + rc[:, 0], c1 + rc[:, 1])
    inc = incidence_interpolator(safe)(np.column_stack([r1 + rc[:, 0], c1 + rc[:, 1]]))
    feats = target_features(chips, hh_db, water, rc, land)
    return dict(chips=chips, rc=rc, area=area, lon=lon, lat=lat, inc=inc,
                hh_db=hh_db, hv_db=hv_db, water=water, land=land, **feats)
