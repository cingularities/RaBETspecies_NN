# -*- coding: utf-8 -*-
"""
RaBET CNN classification at SRG and SRM  --  ONE set of training points, THREE data sets
=========================================================================================
  UAV_hyperspec : UAV hyperspectral (VNIR+SWIR) + UAV-LiDAR CHM   (SRER_UAV\\SRER_hyperspec_lidar)
  UAV_multispec : UAV multispectral (e.g. MicaSense) + UAV-LiDAR CHM (SRER_UAV\\SRER_multispec_lidar)
  NAIP_3DEP     : NAIP (R, G, B, NIR) + 3DEP LiDAR CHM            (NAIP_3DEP_fused)
  NEON_2022     : NEON AOP L3 index tiffs (NDVI, PRI, NDNI, ...) + NEON CHM tiffs  (NEON_DIR; year = NEON_YEAR)
                  ready-made tiffs: tiles mosaicked onto the site grid -> idx_<INDEX> + chm_* layers
                  (the RF script reuses this stack, so RF and CNN get the same NEON inputs)

The three classifications are made exactly the same way, so differences come from the data:
  * same training points (grass / mes shapefiles), same class codes
  * same grid at each site (RES, GRID_CRS, clipped to the site boundary)
  * same training pixels: with COMMON_PIXELS = True only pixels that have valid data in ALL
    data sets are used, and the woody CHM check uses one CHM (CHM_CHECK_FROM) for all of them
  * same spatial-block CV folds, same early-stopping blocks, same CNN, same random seed

Per data set and site, on the common grid:
  spectra_<res>m.tif  : hyperspectral -> 10 nm bins (water bands dropped)
                        multispectral / NAIP -> one band per colour (b_blue, b_green, b_red, b_rededge, b_nir)
  chm_<res>m.tif      : CHM mean / max / sd / cover
  features_<res>m.tif : hyperspectral: HS_FEATURES = "species" (default): the 12 species indices of
                        Norton et al. (2022, Remote Sensing 14:2896, Table 1) + CHM, NO PCA
                        (features_<res>m_species.tif); HS_FEATURES = "pca": PCs + indices + CHM
                        multispec / NAIP: bands + indices + CHM

Classes: 1 Bareground, 2 Grass, 3 Mesquite, 4 Lotebush (SRM), 5 Shadow. Shadow training is per site: each site
uses only its own shadow file (e.g. training_SRER_grass_shadow_hyperspec.shp at SRG). Maps with a Shadow class
also get <site>_<features>_<model>_shadow_mask_<date>.tif.

Validation (against the training points), for every data set:
  - CV out-of-fold: each held-out point predicted by the fold model that never saw its block
  - cross-site:     SRG model -> SRM points, SRM model -> SRG points
  - data-set comparison: the same held-out pixels classified with each data set, McNemar test
    (pixels are spatially autocorrelated, so read the p-values as optimistic)

Finding the inputs
  Hyperspectral: the paths in DATASETS["UAV_hyperspec"] (searched by name if moved).
  Multispectral and NAIP_3DEP: found automatically in their folders - rasters that overlap the
  site, with band names (blue/green/red/rededge/nir, R/G/B/N) or the band order in 'band_order',
  and a CHM (file or band named chm / ndsm / canopy height). Files or folders named after the
  site (SRG/grass, SRM/mes) are preferred; tiles of the same product are mosaicked.
  See what would be picked, without running anything:
      python rabet_cnn_3datasets.py --list
  To force files, set e.g. DATASETS["UAV_multispec"]["sites"]["SRG"] = dict(spectral=[...], chm=[...])

Outputs: OUT_DIR/
  <dataset>/<site>/spectra_*.tif, chm_*.tif, features_*.tif     (cached, reused next run)
  maps/<dataset>/<site>_<features>_<model>_class_<date>.tif, _prob, _quicklook.png
  models/<dataset>/<features>_<model>/fold*.pt + meta.json
  reports/classes.csv, summary_<date>.csv, dataset_comparison_<date>.csv,
          confusion_*.csv, oof_points_*.csv, log_<date>.txt

Run from the Windows Command Prompt:
  "C:\\Program Files\\Python312\\python.exe" rabet_cnn_3datasets.py
  "C:\\Program Files\\Python312\\python.exe" rabet_cnn_3datasets.py --list     (only show the inputs)

Setup: pip install numpy pandas scipy rasterio geopandas torch matplotlib
"""
import json
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

# "PROJ: Cannot find proj.db": another program (QGIS, ArcGIS, PostGIS, ...) has set PROJ_LIB/PROJ_DATA
# to a folder without proj.db. Drop it so rasterio/pyproj use the proj.db they ship with.
for _k in ("PROJ_DATA", "PROJ_LIB"):
    _v = os.environ.get(_k)
    if _v and not (Path(_v) / "proj.db").exists():
        os.environ.pop(_k)

# ---- WORK DRIVE: temp files (Python, GDAL), matplotlib and torch caches go here, NOT on C: (C: is full) ----
#   Same folder as rabet_crown_resnet.py. The feature stacks, models and maps go to OUT_DIR (below).
#   The first folder in the list that can be written to is used (same list as ResNet_V1.py).
_CANDIDATES = [os.environ.get("RABET_WORK_DIR", ""),                          # <-- or set RABET_WORK_DIR
               r"\\snre-gaea\projects\RaBET\RaBET_NN\RaBET_work",          # on gaea (same as the ResNet)
               r"D:/RaBET_work",
               r"E:/RaBET_work",
               str(Path(__file__).resolve().parent.parent / "RaBET_work"),    # next to the code folder
               str(Path.home() / "RaBET_work")]                               # last resort (C:)
WORK_DIR, _errs = None, []
for _c in [c for c in _CANDIDATES if c]:
    try:
        for _d in ("tmp", "torch", "matplotlib"):
            (Path(_c) / _d).mkdir(parents=True, exist_ok=True)
        _t = Path(_c) / "tmp" / ".write_test"
        _t.write_text("ok"); _t.unlink()
        WORK_DIR = Path(_c)
        break
    except OSError as _e:
        _errs.append(f"  {_c}: {_e}")
if WORK_DIR is None:
    sys.exit("No writable work folder found:\n" + "\n".join(_errs) + "\nSet RABET_WORK_DIR to a folder you can "
             "write to on a drive with free space.")
for _k in ("TMP", "TEMP", "TMPDIR", "CPL_TMPDIR"):
    os.environ[_k] = str(WORK_DIR / "tmp")
os.environ["TORCH_HOME"] = str(WORK_DIR / "torch")
os.environ["MPLCONFIGDIR"] = str(WORK_DIR / "matplotlib")
import tempfile  # noqa: E402
tempfile.tempdir = str(WORK_DIR / "tmp")

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from affine import Affine
from rasterio import features
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window
from shapely.geometry import box

import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# CONFIG  (<-- = check / set these)
# =====================================================================
DATA_DIR = Path(os.environ.get("RABET_DATA_DIR", r"//snre-gaea/projects/RaBET/RaBET_NN/data"))   # <--
HS_DIR   = DATA_DIR / "SRER_UAV" / "SRER_hyperspec_lidar"
MS_DIR   = DATA_DIR / "SRER_UAV" / "SRER_multispec_lidar"
NAIP_DIR = DATA_DIR / "NAIP_3DEP_fused"
NEON_YEAR = "2022"                                                                             # <-- NEON flight year
NEON_DS   = f"NEON_{NEON_YEAR}"                                                                # data set name (folder names, reports)
NEON_DIR = Path(os.environ.get("RABET_NEON_DIR", rf"Z:/RaBET_CLN/RaBET_species/NEON_SRER/{NEON_YEAR}"))  # <-- NEON index + CHM tiffs
OUT_DIR  = DATA_DIR / "classification"
# shifted feature stacks: every .tif under this folder with 'features_<res>m_shifted' in its path (a folder of
# that name or the file name) whose path also names the data set (UAV_hyperspec, NEON_2022, ...) and the site
#   (the first of these folders that exists: RABET_SHIFTED_DIR, the D: folder, then OUT_DIR on gaea)
def _can_see(p):
    try:
        return bool(p) and Path(p).exists()
    except OSError:                 # e.g. access denied on D: from this computer
        return False


SHIFTED_DIR = next((Path(p) for p in [os.environ.get("RABET_SHIFTED_DIR", ""),
                                      r"D:/projects/RaBET/RaBET_NN/data/classification",          # <--
                                      str(OUT_DIR)] if _can_see(p)), OUT_DIR)
# a file below that is not at its expected path is searched for by name in these folders (and subfolders)
SEARCH_DIRS = [HS_DIR, MS_DIR, NAIP_DIR, DATA_DIR / "SRER_UAV"]

# ---- Sites: boundary + training points (shared by all data sets) ----
SITES = {
    "SRG": dict(boundary=HS_DIR / "SRG_200m_square.shp",
                points=MS_DIR / "grass" / "training_SRER_grass.shp",
                shadow_points="training_SRER_grass_shadow_hyperspec.shp",   # <-- this site's OWN shadow training
                default_class=None,                 # <-- class for points with no class value, e.g. "Grass"
                aliases=["srg", "grass"]),          # names of files/folders that belong to this site
    "SRM": dict(boundary=HS_DIR / "SRM_350m_square.shp",
                points=MS_DIR / "mes" / "training_SRER_mes.shp",
                shadow_points=None,                 # <-- None = look for training_SRER_mes_shadow*.shp; none = no Shadow here
                default_class=None,                 # <-- e.g. "Mesquite"
                aliases=["srm", "mes"]),
}


def hs_site(name):
    g = HS_DIR / f"{name}.gpro"
    return dict(
        hyperspectral=[g / "spectral_outputs" / f"{name}_vnir_swir_combined.tif"],
        wavelengths=None,
        envi_hdr=[g / "products" / f"{name}_VNIR_Orthomosaic.hdr", g / "products" / f"{name}_SWIR_Orthomosaic.hdr"],
        chm=[g / "lidar_outputs" / f"{name}_CHM_HyperspecRes_Clipped.tif",
             g / "lidar_outputs" / f"{name}_CHM_1m_Clipped.tif"],
    )


HS_INDICES = ["NDVI", "EVI", "MSAVI", "NDRE", "CIre", "MCARI", "PRI", "mARI", "CRI", "PSRI",
              "WBI", "NDWI", "NDII", "MSI", "NDNI", "NDLI", "CAI", "NDTI"]
BROADBAND_INDICES = ["NDVI", "GNDVI", "SAVI", "MSAVI", "EVI", "NDRE", "CIre", "CIg"]

# ---- The three data sets ----
#   mode "hyperspectral": many narrow bands -> 10 nm bins -> PCA
#   mode "bands":         a few broad bands -> used as they are
#   sites {} = find the files automatically in 'dir'; or dict(spectral=[files], chm=[files])
#   band_wl:    nominal centre wavelength (nm) of each band, used for the indices
#   band_order: band order to assume when a multi-band file has no band names
DATASETS = {
    "UAV_hyperspec": dict(
        dir=HS_DIR, mode="hyperspectral",
        sites={"SRG": hs_site("SRG"), "SRM": hs_site("SRM")},
        indices=HS_INDICES, index_tol=12, scale="auto"),
    "UAV_multispec": dict(
        dir=MS_DIR, mode="bands",
        sites={"SRG": {}, "SRM": {}},
        band_wl=dict(blue=475, green=560, red=668, rededge=717, nir=842),     # MicaSense RedEdge / Altum
        band_order=["blue", "green", "red", "nir", "rededge"],                # MicaSense band numbering
        indices=BROADBAND_INDICES, index_tol=60, scale="auto"),
    "NAIP_3DEP": dict(
        dir=NAIP_DIR, mode="bands",
        sites={"SRG": {}, "SRM": {}},
        band_wl=dict(blue=470, green=555, red=640, nir=850),                  # NAIP (nominal)
        band_order=["red", "green", "blue", "nir"],                           # NAIP band order
        indices=BROADBAND_INDICES, index_tol=60, scale="auto"),
    # mode "tiffs": ready-made index tiffs + CHM tiffs (NEON AOP L3: one tif per index per 1 km tile).
    #   The index name is taken from the file name (names below + HS_INDICES); 'CHM' in the name = CHM.
    #   *_error.tif, weather / QA / DTM / DSM / slope / aspect files are skipped.
    NEON_DS: dict(
        dir=NEON_DIR, mode="tiffs",
        sites={"SRG": {}, "SRM": {}},
        indices=["ARVI", "EVI", "NDLI", "NDNI", "NDVI", "PRI", "SAVI",          # NEON vegetation indices
                 "MSI", "NDII", "NDWI", "WBI", "LAI", "fPAR", "Albedo"],         # NEON water indices etc.
        nodata=-9999),                                                         # used if a tif declares none
}
RUN_DATASETS   = ["UAV_hyperspec", "UAV_multispec", "NAIP_3DEP", NEON_DS]   # <-- a data set that does not cover a site
                                   #     (NAIP_3DEP: its CHM has 0% at SRM) is skipped at that site only
COMMON_PIXELS  = True              # train/validate every data set on the SAME pixels (valid in all of them)
CROSS_SITE     = False             # True = also map / test each site's model at the other site (SRG model -> SRM, ...)
MIN_SITE_DATA  = 0.05              # a data set with complete data at < 5% of a site's labelled pixels is left out there
CHM_CHECK_FROM = "UAV_hyperspec"   # CHM used for the woody check for all data sets; None = each its own CHM

# ---- Training points ----
CLASS_FIELD    = "Id"      # <-- attribute column holding the class (SRG: 1-3 + 5, SRM: 1-4)
CLASS_RENAME   = {"1": "Bareground", "2": "Grass", "3": "Mesquite", "4": "Lotebush",   # <-- code in the points -> class name
                  "5": "Shadow"}
# Shadow training is per site: each site uses ONLY its own shadow file (SITES[site]["shadow_points"], or found by
# name: <its points file name>_shadow*.shp). A shadow file with all classes replaces the site's points file; one
# with only Shadow points is added to it; no file = no Shadow class at that site.
SHADOW_CLASS   = "Shadow"  # trained like any class; maps also get a *_shadow_mask_*.tif and the mapped cover is
                           # reported with and without shadow (None = no special handling)
CLASS_COLORS   = {"Bareground": "#c8a46e", "Grass": "#9bc53d", "Mesquite": "#2e6b30", "Lotebush": "#4f81bd",
                  "Shadow": "#3a3a3a"}   # quicklook colours by class name (other classes get spare colours)
IGNORE_CLASSES = []        # <-- values to leave out, e.g. ["0"]
POINT_WIN_PX   = 1         # 1 = only the pixel under each point; 3 = 3x3 window (helps with GPS error / few points)
WOODY_CLASSES  = []            # CHM height check OFF. To turn on: ["Mesquite", "Lotebush"]. CHM check: Mesquite needs chm_max >= WOODY_MIN_CHM, others < NONWOODY_MAX_CHM ([] = off)
WOODY_MIN_CHM  = 0.75
NONWOODY_MAX_CHM = 0.75
N_PER_CLASS    = 4000      # max training pixels per class per site

# ---- Grid (the same for all data sets) ----
RES      = 1.0      # <-- output pixel size (m); NAIP (0.6 m) and the UAV data are averaged to this
GRID_CRS = None     # None = CRS of the hyperspectral file / site boundary (must be projected), e.g. "EPSG:26912"

# ---- Hyperspectral ----
HS_WL_RANGE  = (400, 2400)
HS_WL_STEP   = 10
HS_BAD_WL    = [(1340, 1460), (1790, 1980)]
HS_NODATA    = 0          # nodata used when a raster does not declare one
HS_MIN_VALID = 0.9
N_PCA        = 15         # only used when HS_FEATURES = "pca"
INDEX_TOL    = 12
HS_FEATURES  = "species"  # <-- "species" = Norton et al. 2022 indices, no PCA; "pca" = old PCs + indices
HS_KEEP_BANDS = False     # True = also use the reflectance at the 18 wavelengths the indices use (wl_ predictors)

# ---- CHM ----
CHM_SUB_MAX = 10
CHM_COVER_H = 0.5

# ---- Feature sets (band-name prefixes in features_*.tif; pc_ = hyperspectral PCs, b_ = broad bands) ----
FEATURE_SETS = {
    "SPEC_IDX_CHM": ["pc_", "b_", "wl_", "idx_", "chm_"],
    "IDX_CHM":      ["idx_", "chm_"],
    "SPEC_CHM":     ["pc_", "b_", "wl_", "chm_"],
    "SPEC_IDX":     ["pc_", "b_", "wl_", "idx_"],
}
RUN_FEATURE_SETS = ["SPEC_IDX_CHM"]           # <-- add others to compare (e.g. "SPEC_IDX" = no LiDAR)
TRAIN_ON         = ["SRG", "SRM"]     # one model per site (no pooled model); SRG has no Lotebush

# ---- CNN ----
PATCH        = 9
WIDTH        = 64
DROPOUT      = 0.3
K_FOLDS      = 5
FOLD_BLOCK_M = 25.0
RUN_FOLDS    = None
INNER_VAL    = 0.15
EPOCHS       = 80
BATCH        = 256
LR           = 1e-3
PATIENCE     = 12
SEED         = 99

# ---- Run / IO ----
REBUILD          = False   # False = a features_<res>m*.tif that exists at every site is used as it is (inputs
                           #         are not searched or re-read); True = rebuild the stacks from the inputs
PREFER_SHIFTED   = True    # True = use the features_<res>m_shifted stacks in SHIFTED_DIR wherever they exist,
                           #        for every data set (see shifted_candidates)
SAVE_CLASS_PROBS = False
QUICKLOOK        = True
BUILD_TILE       = 128
SAMPLE_TILE      = 512
PRED_TILE        = 512
PCA_SAMPLE       = 200_000
RASTER_EXT       = (".tif", ".tiff", ".img", ".vrt", ".jp2")
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"

DATE = datetime.now().strftime("%m%d%y")
CLASSES = []        # filled in main(): class names; map code = position + 1


# =====================================================================
# SMALL HELPERS
# =====================================================================
class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def free_gb(p):
    import shutil
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 1e9
    except OSError:
        return float("nan")


def tiles(H, W, size):
    for r0 in range(0, H, size):
        for c0 in range(0, W, size):
            yield r0, c0, min(size, H - r0), min(size, W - c0)


def read_boundary(path, crs):
    g = gpd.read_file(path)
    if g.crs is None:
        raise ValueError(f"{path} has no CRS (.prj missing)")
    g = g.to_crs(crs)
    return g.union_all() if hasattr(g, "union_all") else g.unary_union


def site_grid(geom, res):
    minx, miny, maxx, maxy = geom.bounds
    minx, miny = math.floor(minx / res) * res, math.floor(miny / res) * res
    maxx, maxy = math.ceil(maxx / res) * res, math.ceil(maxy / res) * res
    W, H = int(round((maxx - minx) / res)), int(round((maxy - miny) / res))
    return Affine(res, 0, minx, 0, -res, maxy), H, W


def native_res(src, crs):
    if src.crs == crs:
        return abs(src.transform.a)
    t, _, _ = calculate_default_transform(src.crs, crs, src.width, src.height, *src.bounds)
    return abs(t.a)


def overlaps(src, geom, crs):
    b = gpd.GeoSeries([box(*src.bounds)], crs=src.crs).to_crs(crs).iloc[0]
    return b.intersects(geom)


def aligned_vrt(src, crs, T, H, W, nodata=None, categorical=False, resampling=None):
    if src.crs is None:
        raise ValueError(f"{Path(src.name).name} has no CRS")
    nod = src.nodata if nodata is None else nodata
    finer = native_res(src, crs) < 0.75 * abs(T.a)
    if resampling:
        rs = Resampling[resampling]
    elif categorical:
        rs = Resampling.mode if finer else Resampling.nearest
    else:
        rs = Resampling.average if finer else Resampling.bilinear
    kw = dict(crs=crs, transform=T, width=W, height=H, resampling=rs)
    if nod is not None:
        kw.update(src_nodata=nod, nodata=nod)
    return WarpedVRT(src, **kw)


def read_window(ds, bands, r0, c0, nr, nc, H, W):
    out = np.full((len(bands), nr, nc), np.nan, np.float32)
    a0, b0 = max(r0, 0), max(c0, 0)
    a1, b1 = min(r0 + nr, H), min(c0 + nc, W)
    if a1 <= a0 or b1 <= b0:
        return out
    a = ds.read(list(bands), window=Window(b0, a0, b1 - b0, a1 - a0), masked=True)
    out[:, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = a.astype(np.float32).filled(np.nan)
    return out


def inside_mask(geom, nr, nc, T, r0=0, c0=0):
    return features.geometry_mask([geom], (nr, nc), T * Affine.translation(c0, r0), invert=True)


def grid_profile(T, H, W, crs, count, dtype="float32", nodata=np.nan):
    return dict(driver="GTiff", width=W, height=H, count=count, dtype=dtype, crs=crs, transform=T,
                nodata=nodata, compress="lzw", tiled=True, blockxsize=256, blockysize=256,
                BIGTIFF="IF_SAFER")


def cached(path, names):
    if REBUILD or not path.exists():
        return False
    try:
        with rasterio.open(path) as s:
            return list(s.descriptions) == list(names)
    except Exception:
        return False


def newer(path, *inputs):
    return path.exists() and all(path.stat().st_mtime > Path(p).stat().st_mtime for p in inputs if p is not None)


def class_name(code):
    code = int(code)
    return CLASSES[code - 1] if 1 <= code <= len(CLASSES) else f"class_{code}"


# layer names for stacks whose bands are unnamed (shifted stacks: Band_1, Band_2, ...), keyed by file;
# given to the layers whenever the stack is read
LAYER_NAMES = {}
LAYER_GRID = {}       # stacks to resample onto a site grid when read: key -> (crs, transform, H, W)


class Raster:
    def __init__(self, path):
        self.path = Path(path)
        self.ds = rasterio.open(self.path)
        g = LAYER_GRID.get(str(self.path.resolve()).lower())
        if g is not None:                     # read through a VRT on the site grid (nothing written to disk)
            self.ds = aligned_vrt(self.ds, g[0], g[1], g[2], g[3], resampling="bilinear")
        self.names = LAYER_NAMES.get(str(self.path.resolve()).lower()) or \
            [d if d else f"b{i + 1}" for i, d in enumerate(self.ds.descriptions)]
        self.H, self.W = self.ds.height, self.ds.width
        self.transform, self.crs = self.ds.transform, self.ds.crs
        self.res = abs(self.transform.a)

    def read(self, r0, c0, nr, nc, bands=None):
        bands = bands if bands is not None else range(1, self.ds.count + 1)
        return read_window(self.ds, bands, r0, c0, nr, nc, self.H, self.W)


def skip_dir(name):
    return name.lower().startswith("cnn")


_WALK = {}


def walk(d):
    """All files under d (walked once; CNN output folders skipped)."""
    d = Path(d)
    key = str(d).lower()
    if key not in _WALK:
        out = []
        if d.exists():
            for root, dirs, files in os.walk(d):
                dirs[:] = [x for x in dirs if not skip_dir(x)]
                out += [Path(root) / f for f in files]
        _WALK[key] = out
    return _WALK[key]


def all_files():
    seen, out = set(), []
    for d in SEARCH_DIRS:
        for f in walk(d):
            if str(f).lower() not in seen:
                seen.add(str(f).lower())
                out.append(f)
    return out


def fname(p):
    return re.split(r"[\\/]", str(p))[-1]


def find_file(expected, patterns):
    """expected path if it exists, else the first file under SEARCH_DIRS matching a pattern."""
    import fnmatch
    expected = Path(expected)
    if expected.exists():
        return expected
    for pat in patterns:
        hits = sorted({str(f) for f in all_files() if fnmatch.fnmatch(f.name.lower(), pat.lower())})
        if hits:
            if len(hits) > 1:
                print(f"    note: {len(hits)} files match '{pat}', using the first:\n      " + "\n      ".join(hits))
            return Path(hits[0])
    return None


def show_input(tag, what, p, exp, missing):
    flag = "ok   " if p is not None and Path(p) == Path(exp) else ("found" if p is not None else "MISSING")
    print(f"  [{tag}] {what:<13} {flag}  {p if p is not None else exp}")
    if p is None:
        missing.append(f"[{tag}] {what}: {fname(exp)}")


def find_shadow_file(site, cfg):
    """This site's OWN shadow training: the name in cfg['shadow_points'], else <points stem>_shadow*.shp.
    Another site's file never matches, because the name must start with this site's own points file name."""
    import fnmatch
    sp = cfg.get("shadow_points")
    if sp:
        p = Path(sp)
        cands = [p] if p.is_absolute() else [Path(cfg["points"]).parent / p] if cfg.get("points") else []
        f = find_file(cands[0] if cands else p, [fname(p)])
        if f is None:
            print(f"  WARNING [{site}]: shadow training {sp} not found - no Shadow class at {site}")
        return f
    if not cfg.get("points"):
        return None
    pat = f"{Path(cfg['points']).stem}_shadow*.shp".lower()
    roots = [Path(cfg["points"]).parent] + list(SEARCH_DIRS)
    hits = sorted({str(f) for r in roots for f in walk(r) if fnmatch.fnmatch(f.name.lower(), pat)})
    if len(hits) > 1:
        print(f"  note [{site}]: {len(hits)} shadow training files, using the first:\n      " + "\n      ".join(hits))
    return Path(hits[0]) if hits else None


def resolve_sites():
    """Boundaries + training points (shared by all data sets)."""
    print("Sites and training points:")
    missing = []
    for s, cfg in SITES.items():
        b = find_file(cfg["boundary"], [fname(cfg["boundary"]), f"{s}*square*.shp", f"{s}*bound*.shp"])
        show_input(s, "boundary", b, cfg["boundary"], missing)
        cfg["boundary"] = b
        p = find_file(cfg["points"], [fname(cfg["points"])])
        show_input(s, "points", p, cfg["points"], missing)
        cfg["points"] = p
        cfg["shadow_points"] = find_shadow_file(s, cfg)
        print(f"  [{s}] shadow training {cfg['shadow_points'] if cfg['shadow_points'] else '- none (no Shadow class here)'}")
    if missing:
        raise FileNotFoundError("Not found (also searched by name under "
                                + ", ".join(str(d) for d in SEARCH_DIRS) + "):\n  " + "\n  ".join(missing))


def resolve_hyperspectral(ds, cfg):
    """Find the hyperspectral + CHM files of a 'hyperspectral' data set (paths in its config)."""
    missing = []
    for s, sc in cfg["sites"].items():
        tag = f"{ds} {s}"
        hs = []
        for f in sc["hyperspectral"]:
            q = find_file(f, [fname(f), f"{s}*vnir*swir*combined*.tif", f"{s}*vnir*swir*.tif"])
            show_input(tag, "hyperspectral", q, f, missing)
            hs.append(q)
        sc["hyperspectral"] = [q for q in hs if q is not None]
        c = None
        for f in sc["chm"]:
            c = find_file(f, [fname(f)])
            if c is not None:
                break
        if c is None:
            c = find_file(sc["chm"][0], [f"{s}*chm*hyperspecres*.tif", f"{s}*chm*1m*.tif", f"{s}*chm*.tif"])
        show_input(tag, "CHM", c, sc["chm"][0], missing)
        sc["chm_files"] = [(c, 1)] if c is not None else []
        hdrs = [find_file(h, [fname(h)]) for h in sc.get("envi_hdr", [])]
        sc["envi_hdr"] = hdrs if all(h is not None for h in hdrs) else []
    if missing:
        raise FileNotFoundError("not found: " + "; ".join(missing))


def pick_grid_crs():
    if GRID_CRS:
        crs = CRS.from_user_input(GRID_CRS)
    else:
        crs = None
        for ds in RUN_DATASETS:
            cfg = DATASETS[ds]
            if cfg["mode"] != "hyperspectral":
                continue
            for sc in cfg["sites"].values():
                for f in sc.get("hyperspectral", []):
                    f = find_file(f, [fname(f)])
                    if f is not None:
                        with rasterio.open(f) as s:
                            if s.crs is not None and s.crs.is_projected:
                                crs = s.crs
                                break
                if crs is not None:
                    break
            if crs is not None:
                break
        if crs is None:
            for cfg in SITES.values():
                g = gpd.read_file(cfg["boundary"])
                if g.crs is not None and g.crs.is_projected:
                    crs = CRS.from_user_input(g.crs.to_wkt())
                    print(f"Grid CRS taken from boundary {Path(cfg['boundary']).name}")
                    break
        if crs is None:
            raise RuntimeError("Could not find a projected CRS - set GRID_CRS, e.g. 'EPSG:26912'")
    if not crs.is_projected:
        raise RuntimeError(f"Grid CRS {crs.to_string()} is not projected (metres) - set GRID_CRS, e.g. 'EPSG:26912'")
    return crs


# =====================================================================
# FINDING MULTISPECTRAL / NAIP / CHM RASTERS IN A FOLDER
# =====================================================================
ROLE_WORDS = [("rededge", "rededge"), ("redge", "rededge"), ("nearinfrared", "nir"), ("nearir", "nir"),
              ("infrared", "nir"), ("nir", "nir"), ("red", "red"), ("green", "green"), ("blue", "blue")]
ROLE_LETTERS = {"r": "red", "g": "green", "b": "blue", "n": "nir", "re": "rededge"}
CHM_WORDS = ["chm", "ndsm", "canopyheight", "vegheight", "vegetationheight"]
OTHER_TOKENS = {"lwir", "thermal", "tir", "alpha", "temp", "temperature", "panchro", "pan"}
EXCLUDE_FILE = re.compile(r"(class|prob|quicklook|cnn|uncert|confus|ndvi|savi|evi|index|indices|"
                          r"dsm|dtm|dem|intensity|density|slope|aspect|hillshade|count|return|mask)")


def band_role(text):
    """'red', 'nir', ... 'chm', 'other' or None from a band description or file name."""
    toks = [t for t in re.split(r"[^a-z0-9]+", str(text or "").lower()) if t]
    j = "".join(toks)
    if not j:
        return None
    if any(w in j for w in CHM_WORDS) or ("canopy" in toks and "height" in toks):
        return "chm"
    if any(t in OTHER_TOKENS for t in toks):
        return "other"
    for w, r in ROLE_WORDS:
        if w in j:
            return r
    for t in toks:
        if t in ROLE_LETTERS:
            return ROLE_LETTERS[t]
    return None


_INFO = {}


def file_info(p, crs):
    key = str(p).lower()
    if key not in _INFO:
        try:
            with rasterio.open(p) as s:
                if s.crs is None:
                    _INFO[key] = None
                else:
                    _INFO[key] = dict(path=Path(p), count=s.count, descs=list(s.descriptions),
                                      ci=[c.name for c in s.colorinterp], dtype=s.dtypes[0],
                                      res=native_res(s, crs),
                                      box=gpd.GeoSeries([box(*s.bounds)], crs=s.crs).to_crs(crs).iloc[0])
        except Exception:
            _INFO[key] = None
    return _INFO[key]


def file_roles(info, cfg):
    """band number -> role ('red', 'nir', ..., 'chm', 'other') for one raster."""
    if info["count"] == 1:
        r = band_role(info["descs"][0]) or band_role(Path(info["path"]).stem)
        return {1: r} if r else {}
    rs = [band_role(d) for d in info["descs"]]
    if any(rs):
        return {i + 1: r for i, r in enumerate(rs) if r}
    bands = [i + 1 for i, c in enumerate(info["ci"]) if c.lower() != "alpha"]
    order = cfg.get("band_order") or []
    if order and len(order) <= len(bands) <= len(order) + 1:      # +1: e.g. a thermal band at the end
        return dict(zip(bands, order))
    return {}


def path_tokens(p, root):
    try:
        rel = Path(p).relative_to(root)
    except ValueError:
        rel = Path(p)
    return [t for t in re.split(r"[^a-z0-9]+", str(rel).lower()) if t]


def site_hit(p, root, site):
    toks = path_tokens(p, root)
    return any(t == a or t.startswith(a) for t in toks for a in SITES[site]["aliases"])


def raster_candidates(cfg, site, geom, crs):
    root = Path(cfg["dir"])
    others = [s for s in SITES if s != site]
    out = []
    for f in walk(root):
        if f.suffix.lower() not in RASTER_EXT or EXCLUDE_FILE.search(f.stem.lower()) and band_role(f.stem) != "chm":
            continue
        if any(site_hit(f, root, o) for o in others) and not site_hit(f, root, site):
            continue                                     # belongs to the other site
        i = file_info(f, crs)
        if i is None or not i["box"].intersects(geom):
            continue
        i = dict(i)
        roles = file_roles(i, cfg)
        i["spec"] = {b: r for b, r in roles.items() if r in cfg["band_wl"]}
        i["chmb"] = [b for b, r in roles.items() if r == "chm"]
        i["roles"] = roles
        i["site"] = site_hit(f, root, site)
        out.append(i)
    return out


def discover(ds, cfg, site, geom, crs, verbose=True):
    """-> dict(spectral=[(path, {band: role})], chm=[(path, band)]) for a 'bands' data set."""
    sc = cfg["sites"].get(site, {})
    root = Path(cfg["dir"])
    if sc.get("spectral"):                              # files given in the config
        spec = []
        for f in sc["spectral"]:
            i = file_info(f, crs)
            if i is None:
                raise FileNotFoundError(f"[{ds} {site}] cannot open {f}")
            m = {b: r for b, r in file_roles(i, cfg).items() if r in cfg["band_wl"]}
            if not m:
                raise ValueError(f"[{ds} {site}] {Path(f).name}: band colours unknown - name the bands or set band_order")
            spec.append((Path(f), m))
        cands = []
    else:
        cands = raster_candidates(cfg, site, geom, crs)
        groups = {}
        for i in cands:
            n = len(i["spec"])
            if n >= 3:
                key = (str(i["path"].parent).lower(), i["count"], tuple(i["descs"]), round(i["res"], 2), "multi")
            elif n == 1 and i["count"] == 1:
                key = (str(i["path"].parent).lower(), round(i["res"], 2), "single")
            else:
                continue
            groups.setdefault(key, []).append(i)
        scored = []
        for key, g in groups.items():
            roles = {r for i in g for r in i["spec"].values()}
            if len(roles) < 3 or not {"red", "nir"} <= roles:
                continue
            reflect = any("refl" in i["path"].name.lower() for i in g)
            scored.append(((any(i["site"] for i in g), len(roles), reflect, -len(g)), g))
        if not scored:
            raise FileNotFoundError(f"[{ds} {site}] no multispectral raster with red + NIR found under {root} "
                                    f"(run with --list to see what is there, or set DATASETS['{ds}']['sites']['{site}'])")
        scored.sort(key=lambda x: x[0], reverse=True)
        spec = [(i["path"], i["spec"]) for i in sorted(scored[0][1], key=lambda i: str(i["path"]))]

    if sc.get("chm"):
        chm = []
        for f in sc["chm"]:
            i = file_info(f, crs)
            if i is None:
                raise FileNotFoundError(f"[{ds} {site}] cannot open CHM {f}")
            b = [k for k, r in file_roles(i, cfg).items() if r == "chm"] or [1]
            chm.append((Path(f), b[0]))
    else:
        cands = cands or raster_candidates(cfg, site, geom, crs)
        groups = {}
        for i in cands:
            if i["chmb"]:
                key = (str(i["path"].parent).lower(), i["count"], round(i["res"], 2))
                groups.setdefault(key, []).append(i)
        if not groups:
            raise FileNotFoundError(f"[{ds} {site}] no CHM (file or band named chm / ndsm / canopy height) found under {root}")
        best = max(groups.values(), key=lambda g: (any(i["site"] for i in g), g[0]["count"] == 1,
                                                   any("clip" in i["path"].name.lower() for i in g), -g[0]["res"]))
        chm = [(i["path"], i["chmb"][0]) for i in sorted(best, key=lambda i: str(i["path"]))]

    if verbose:
        for f, m in spec:
            print(f"  [{ds} {site}] spectral  {f}   bands: " + ", ".join(f"{b}={r}" for b, r in sorted(m.items())))
        for f, b in chm:
            print(f"  [{ds} {site}] CHM       {f}   band {b}")
    return dict(spectral=spec, chm=chm)


def list_inputs(crs, geoms):
    """--list: every raster each data set could use, and what would be picked."""
    for ds in RUN_DATASETS:
        cfg = DATASETS[ds]
        print(f"\n==== {ds}  ({cfg['dir']}) ====")
        if cfg["mode"] == "hyperspectral":
            try:
                resolve_hyperspectral(ds, cfg)
            except Exception as e:
                print(f"  !! {e}")
            continue
        if cfg["mode"] == "tiffs":
            inv = tiff_inventory(cfg)
            cnt = pd.Series([i["var"] for i in inv], dtype=object).value_counts().sort_index()
            print(f"  {len(inv)} usable tiffs: " + (", ".join(f"{k}={v}" for k, v in cnt.items()) or "none"))
            for s in SITES:
                f = tiff_files_for_site(inv, geoms[s], crs)
                print(f"  -- {s}: " + (", ".join(f"{v}={len(x)} tile(s)" for v, x in sorted(f.items()))
                                       or "nothing overlaps the site"))
                for v, x in sorted(f.items()):
                    print(f"       {v:<8} " + "\n                ".join(str(p) for p in x))
            continue
        for s in SITES:
            print(f"  -- {s}: rasters overlapping the site")
            for i in raster_candidates(cfg, s, geoms[s], crs):
                print(f"     {i['path']}\n        {i['count']} band(s) {i['dtype']} {i['res']:.3f} m  roles: "
                      + (", ".join(f"{b}={r}" for b, r in sorted(i['roles'].items())) or "-")
                      + ("   [site name]" if i["site"] else ""))
            try:
                print(f"  -- {s}: picked")
                discover(ds, cfg, s, geoms[s], crs)
            except Exception as e:
                print(f"  !! {e}")


# =====================================================================
# WAVELENGTHS (hyperspectral)
# =====================================================================
NUM = r"\d+(?:\.\d+)?"


def to_nm(wl, units=None):
    wl = np.asarray(wl, float)
    if (units and units.lower().startswith("micro")) or (np.nanmax(wl) < 5):
        wl = wl * 1000
    return wl


def parse_hdr_wavelengths(hdr):
    hdr = Path(hdr)
    if not hdr.exists():
        return None
    txt = hdr.read_text(errors="ignore")
    m = re.search(r"\bwavelength\s*=\s*\{([^}]*)\}", txt, re.I)
    if not m:
        return None
    wl = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))]
    u = re.search(r"wavelength\s+units\s*=\s*(\w+)", txt, re.I)
    return to_nm(wl, u.group(1) if u else None)


def looks_like_index(wl):
    return np.allclose(wl, np.round(wl)) and np.all(np.diff(wl) == 1)


def wavelengths_from_file(src, path):
    n = src.count
    wl, units = [], None
    for i in range(1, n + 1):
        t = {k.lower(): v for k, v in src.tags(i).items()}
        units = units or t.get("wavelength_units")
        v = re.findall(NUM, t.get("wavelength", "") or t.get("center_wavelength", ""))
        wl.append(float(v[0]) if v else np.nan)
    if np.isfinite(wl).all():
        return to_nm(wl, units)
    wl = []
    for d in src.descriptions:
        nums = [float(x) for x in re.findall(NUM, d or "")]
        nums = [x * (1000 if x < 3 else 1) for x in nums if 350 <= x <= 2600 or 0.35 <= x <= 2.6]
        wl.append(nums[-1] if nums else np.nan)
    wl = np.asarray(wl)
    if np.isfinite(wl).all() and not looks_like_index(wl):
        return wl
    p = Path(path)
    for h in (p.with_suffix(".hdr"), Path(str(p) + ".hdr")):
        wl = parse_hdr_wavelengths(h)
        if wl is not None and len(wl) == n:
            return wl
    return None


def wavelengths_from_r_combined(cfg, n):
    if not cfg.get("envi_hdr") or len(cfg["envi_hdr"]) != 2:
        return None
    wv, ws = (parse_hdr_wavelengths(h) for h in cfg["envi_hdr"])
    if wv is None or ws is None:
        return None
    nV, nS = len(wv), len(ws)
    badV = {*range(1, 4), *range(nV - 2, nV + 1)}
    badS = {*range(1, 4), *range(162, 197), *range(280, 331), *range(nS - 2, nS + 1)}
    keepV = [wv[i - 1] for i in range(1, nV + 1) if i not in badV]
    keepS = [ws[i - 1] for i in range(1, nS + 1) if i not in badS]
    wl = np.asarray(keepV + keepS)
    return wl if len(wl) == n else None


def load_wavelength_override(v):
    if isinstance(v, (str, Path)):
        p = Path(v)
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            col = [c for c in df.columns if "wave" in c.lower()] or [df.columns[0]]
            return to_nm(df[col[0]].to_numpy(float))
        return to_nm(np.loadtxt(p))
    return to_nm(v)


def spectral_targets():
    lo, hi = HS_WL_RANGE
    t = np.arange(lo + HS_WL_STEP / 2, hi, HS_WL_STEP)
    bad = np.zeros(len(t), bool)
    for a, b in HS_BAD_WL:
        bad |= (t >= a) & (t <= b)
    return t[~bad]


def bin_weights(wl, targets):
    Wm = np.zeros((len(targets), len(wl)), np.float32)
    for j, t in enumerate(targets):
        inbin = np.abs(wl - t) <= HS_WL_STEP / 2
        if inbin.any():
            Wm[j, inbin] = 1
            continue
        lo = np.where((wl < t) & (wl >= t - 1.5 * HS_WL_STEP))[0]
        hi = np.where((wl > t) & (wl <= t + 1.5 * HS_WL_STEP))[0]
        if len(lo) and len(hi):
            a, b = lo[np.argmax(wl[lo])], hi[np.argmin(wl[hi])]
            f = (t - wl[a]) / (wl[b] - wl[a])
            Wm[j, a], Wm[j, b] = 1 - f, f
    return Wm


def bin_names(targets):
    return [f"wl_{t:g}" for t in targets]


# =====================================================================
# 1a. SPECTRA on the site grid
# =====================================================================
def detect_scale(src, band, geom, crs, nod, setting="auto"):
    if setting != "auto":
        return float(setting)
    if src.dtypes[band - 1] == "uint8":
        print(f"    {Path(src.name).name}: 8-bit -> reflectance scale x1/255")
        return 1 / 255
    T, H, W = site_grid(geom, max(RES * 5, 5.0))
    with aligned_vrt(src, crs, T, H, W, nod, resampling="nearest") as v:
        a = read_window(v, [band], 0, 0, H, W, H, W)[0]
    a = a[np.isfinite(a) & (a > 0)]
    if not len(a):
        return 1.0
    med = float(np.median(a))
    s = 1.0 if med <= 1.5 else (0.01 if med <= 150 else 1e-4)
    print(f"    {Path(src.name).name}: median NIR value {med:.3g} -> reflectance scale x{s:g}")
    if s == 1.0 and med < 0.02:
        print("    WARNING: values look very low - is this radiance instead of reflectance?")
    return s


def open_hyperspectral(site, cfg, geom, crs, T, H, W, targets, scale_setting, verbose=True):
    parts = []
    for k, f in enumerate(cfg["hyperspectral"]):
        f = Path(f)
        if not f.exists():
            print(f"    hyperspectral file not found: {f}")
            continue
        src = rasterio.open(f)
        if not overlaps(src, geom, crs):
            print(f"    {f.name} does not cover {site}")
            continue
        if cfg.get("wavelengths"):
            wl = load_wavelength_override(cfg["wavelengths"][k])
        else:
            wl = wavelengths_from_file(src, f)
            if wl is None:
                wl = wavelengths_from_r_combined(cfg, src.count)
                if wl is not None and verbose:
                    print(f"    wavelengths of {f.name} recovered from the ENVI .hdr files (R bad-band rule)")
        if wl is None or len(wl) != src.count:
            raise ValueError(f"{f.name}: no wavelengths found for its {src.count} bands. Set the site's "
                             f"'wavelengths' (list or .csv), or point 'envi_hdr' at the raw .hdr files")
        Wm = bin_weights(wl, targets)
        used = Wm.any(0)
        if not used.any():
            print(f"    {f.name}: no bands within {HS_WL_RANGE} nm - skipped")
            continue
        nod = src.nodata if src.nodata is not None else HS_NODATA
        if verbose:
            print(f"    {f.name}: {src.count} bands {wl.min():.0f}-{wl.max():.0f} nm, {src.dtypes[0]}, "
                  f"{native_res(src, crs):.3f} m, {src.crs.to_string()}, nodata={nod}")
        scale = detect_scale(src, int(np.argmin(np.abs(wl - 850))) + 1, geom, crs, nod, scale_setting)
        vrt = aligned_vrt(src, crs, T, H, W, nod)
        parts.append((vrt, list(np.where(used)[0] + 1), Wm[:, used], scale))
    if not parts:
        raise FileNotFoundError(f"No hyperspectral data for {site}")
    return parts


def write_spectra(tag, parts, n_out, names, geom, crs, T, H, W, path, min_valid, expected):
    """parts: (vrt, bands, weights [n_out x len(bands)], scale). Weighted average of all parts per output band."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_in = n_ok = 0
    tl = list(tiles(H, W, BUILD_TILE))
    t0 = time.time()
    with rasterio.open(path, "w", **grid_profile(T, H, W, crs, n_out)) as dst:
        for i, (r0, c0, nr, nc) in enumerate(tl):
            ins = inside_mask(geom, nr, nc, T, r0, c0)
            spec = np.full((n_out, nr, nc), np.nan, np.float32)
            if ins.any():
                num = np.zeros((n_out, nr, nc), np.float32)
                den = np.zeros_like(num)
                for vrt, idx, Wm, scale in parts:
                    a = read_window(vrt, idx, r0, c0, nr, nc, H, W) * scale
                    ok = np.isfinite(a)
                    num += np.einsum("tb,bhw->thw", Wm, np.where(ok, a, 0))
                    den += np.einsum("tb,bhw->thw", Wm, ok.astype(np.float32))
                with np.errstate(invalid="ignore", divide="ignore"):
                    spec = np.where(den > 0, num / den, np.nan).astype(np.float32)
                good = np.isfinite(spec[expected]).mean(0) >= min_valid
                spec[:, ~(good & ins)] = np.nan
                n_in += ins.sum()
                n_ok += (good & ins).sum()
            dst.write(spec, window=Window(c0, r0, nc, nr))
            if len(tl) > 4 and ((i + 1) % 10 == 0 or i + 1 == len(tl)):
                el = time.time() - t0
                print(f"    tile {i + 1}/{len(tl)}, {el / 60:.1f} min so far, "
                      f"~{el / (i + 1) * (len(tl) - i - 1) / 60:.0f} min to go")
        dst.descriptions = tuple(names)
    print(f"    [{tag}] spectral coverage: {n_ok / max(n_in, 1) * 100:.1f}% of the site")
    return path


def build_spectra_hs(ds, cfg, site, sc, geom, crs, targets, path):
    names = bin_names(targets)
    if cached(path, names):
        print(f"  [{ds} {site}] using cached {path.name}")
        return path
    T, H, W = site_grid(geom, RES)
    print(f"  [{ds} {site}] hyperspectral -> {len(targets)} bins of {HS_WL_STEP} nm on a {RES} m grid ({H} x {W} px)")
    parts = open_hyperspectral(site, sc, geom, crs, T, H, W, targets, cfg.get("scale", "auto"))
    expected = np.zeros(len(targets), bool)
    for p in parts:
        expected |= p[2].any(1)
    print(f"    bins with data: {expected.sum()} of {len(targets)}")
    return write_spectra(f"{ds} {site}", parts, len(targets), names, geom, crs, T, H, W, path, HS_MIN_VALID, expected)


def build_spectra_bands(ds, cfg, site, inp, roles, geom, crs, path):
    names = [f"b_{r}" for r in roles]
    if cached(path, names) and newer(path, *[f for f, _ in inp["spectral"]]):
        print(f"  [{ds} {site}] using cached {path.name}")
        return path
    T, H, W = site_grid(geom, RES)
    print(f"  [{ds} {site}] bands {', '.join(roles)} -> {RES} m grid ({H} x {W} px)")
    parts = []
    for f, m in inp["spectral"]:
        src = rasterio.open(f)
        if not overlaps(src, geom, crs):
            continue
        use = sorted(b for b, r in m.items() if r in roles)
        if not use:
            continue
        nod = src.nodata if src.nodata is not None else HS_NODATA
        nir = next((b for b in use if m[b] == "nir"), use[-1])
        scale = detect_scale(src, nir, geom, crs, nod, cfg.get("scale", "auto"))
        Wm = np.zeros((len(roles), len(use)), np.float32)
        for k, b in enumerate(use):
            Wm[roles.index(m[b]), k] = 1
        parts.append((aligned_vrt(src, crs, T, H, W, nod), use, Wm, scale))
    if not parts:
        raise FileNotFoundError(f"[{ds} {site}] no spectral data covers the site")
    return write_spectra(f"{ds} {site}", parts, len(roles), names, geom, crs, T, H, W, path, 1.0,
                         np.ones(len(roles), bool))


# =====================================================================
# 1b. CHM metrics on the site grid
# =====================================================================
CHM_NAMES = ["chm_mean", "chm_max", "chm_sd", "chm_cover"]


def build_chm(tag, files, geom, crs, path, nodata=None):
    """files: [(path, band)] - tiles are mosaicked (first file with data wins).
    nodata: used for files that do not declare one (e.g. NEON -9999)."""
    if cached(path, CHM_NAMES) and newer(path, *[f for f, _ in files]):
        print(f"  [{tag}] using cached {path.name}")
        return path
    files = [(Path(f), b) for f, b in files if Path(f).exists()]
    if not files:
        raise FileNotFoundError(f"No CHM for {tag}")
    T, H, W = site_grid(geom, RES)
    srcs = [(rasterio.open(f), b) for f, b in files]
    srcs = [(s, b) for s, b in srcs if overlaps(s, geom, crs)]
    if not srcs:
        raise FileNotFoundError(f"[{tag}] no CHM covers the site")
    nat = min(native_res(s, crs) for s, _ in srcs)
    sub = int(np.clip(round(RES / nat), 1, CHM_SUB_MAX))
    print(f"  [{tag}] CHM {', '.join(Path(s.name).name for s, _ in srcs)}: {nat:.3f} m -> "
          f"{sub}x{sub} sub-pixels per {RES} m pixel")
    Tf = T * Affine.scale(1 / sub)
    vrts = [(aligned_vrt(s, crs, Tf, H * sub, W * sub, s.nodata if s.nodata is not None else nodata), b)
            for s, b in srcs]
    path.parent.mkdir(parents=True, exist_ok=True)
    n_in = n_ok = 0
    hmax = []
    with rasterio.open(path, "w", **grid_profile(T, H, W, crs, 4)) as dst, \
            warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for r0, c0, nr, nc in tiles(H, W, BUILD_TILE):
            ins = inside_mask(geom, nr, nc, T, r0, c0)
            out = np.full((4, nr, nc), np.nan, np.float32)
            if ins.any():
                a = None
                for v, b in vrts:
                    x = read_window(v, [b], r0 * sub, c0 * sub, nr * sub, nc * sub, H * sub, W * sub)[0]
                    a = x if a is None else np.where(np.isfinite(a), a, x)
                a = np.where(a < 0, 0, a).reshape(nr, sub, nc, sub).transpose(0, 2, 1, 3).reshape(nr, nc, -1)
                ok = np.isfinite(a)
                out[0] = np.nanmean(a, -1)
                out[1] = np.nanmax(a, -1)
                out[2] = np.nanstd(a, -1)
                out[3] = np.where(ok.any(-1), (a > CHM_COVER_H).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan)
                out[:, ~ins] = np.nan
                n_in += ins.sum()
                n_ok += (np.isfinite(out[0]) & ins).sum()
                hmax.append(out[1][np.isfinite(out[1])])
            dst.write(out, window=Window(c0, r0, nc, nr))
        dst.descriptions = tuple(CHM_NAMES)
    hm = np.concatenate(hmax) if hmax else np.zeros(0)
    p99 = np.percentile(hm, 99) if len(hm) else float("nan")
    print(f"    CHM coverage: {n_ok / max(n_in, 1) * 100:.1f}% of the site; 99th percentile of chm_max = {p99:.2f}"
          + ("   <-- WARNING: looks like feet or cm, not metres" if p99 > 25 else ""))
    return path


# =====================================================================
# 1c. READY-MADE INDEX + CHM TIFFS  (mode "tiffs", e.g. NEON AOP L3)
#     -> <dataset>/<site>/indices_<res>m.tif, chm_<res>m.tif, features_<res>m.tif
#        features = idx_<INDEX> layers + chm_mean / chm_max / chm_sd / chm_cover
# =====================================================================
TIFF_SKIP_TOKENS = {"ERROR", "WEATHER", "QA", "ASPECT", "SLOPE", "DTM", "DSM", "DEM", "RGB", "CAMERA", "MASK"}
NEON_TILE_M = 1000


def tiff_inventory(cfg):
    """Every .tif under cfg['dir'] -> dict(path, var, e, n); var = index name or 'CHM' (from the file name),
    e / n = lower-left corner of a NEON tile (from names like ..._515000_3519000_NDVI.tif), else None."""
    known = {n.upper(): n for n in list(cfg.get("indices") or []) + HS_INDICES + BROADBAND_INDICES}
    inv = []
    for f in walk(cfg["dir"]):
        if f.suffix.lower() not in (".tif", ".tiff"):
            continue
        tok = [t for t in re.split(r"[^A-Za-z0-9]+", f.stem.upper()) if t]
        if any(t in TIFF_SKIP_TOKENS for t in tok):
            continue
        if "CHM" in tok or "canopy" in f.stem.lower():
            var = "CHM"
        else:
            k = [t for t in tok if t in known]
            nn = [t for t in tok if not t.isdigit()]
            var = known[k[-1]] if k else (nn[-1] if nn else None)
        if not var:
            continue
        m = re.search(r"_(\d{6})_(\d{7})(?:_|$)", f.stem)
        inv.append(dict(path=f, var=var, e=float(m.group(1)) if m else None, n=float(m.group(2)) if m else None))
    return inv


def tiff_files_for_site(inv, geom, crs):
    """var -> [files overlapping the site]. NEON tile names are used as a quick pre-filter."""
    out = {}
    if not inv:
        return out
    with rasterio.open(inv[0]["path"]) as s0:
        tcrs = s0.crs
    bx = gpd.GeoSeries([geom], crs=crs).to_crs(tcrs).total_bounds if tcrs is not None else None
    for i in inv:
        if bx is not None and i["e"] is not None and not (
                i["e"] < bx[2] + 50 and i["e"] + NEON_TILE_M > bx[0] - 50 and
                i["n"] < bx[3] + 50 and i["n"] + NEON_TILE_M > bx[1] - 50):
            continue
        info = file_info(i["path"], crs)
        if info is None or not info["box"].intersects(geom):
            continue
        out.setdefault(i["var"], []).append(i["path"])
    return out


def build_index_stack(tag, files, geom, crs, path, nodata):
    """files: {index: [tiles]} -> one layer per index on the site grid (tiles mosaicked, first with data wins)."""
    vars_ = sorted(files)
    names = [f"idx_{v}" for v in vars_]
    allf = [f for v in vars_ for f in files[v]]
    if cached(path, names) and newer(path, *allf):
        print(f"  [{tag}] using cached {path.name}")
        return path
    T, H, W = site_grid(geom, RES)
    print(f"  [{tag}] {len(vars_)} indices ({len(allf)} files) -> {RES} m grid ({H} x {W} px)")
    vrts = {}
    for v in vars_:
        vrts[v] = []
        for f in files[v]:
            src = rasterio.open(f)
            vrts[v].append(aligned_vrt(src, crs, T, H, W, src.nodata if src.nodata is not None else nodata))
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **grid_profile(T, H, W, crs, len(names))) as dst, np.errstate(invalid="ignore"):
        for r0, c0, nr, nc in tiles(H, W, BUILD_TILE):
            ins = inside_mask(geom, nr, nc, T, r0, c0)
            out = np.full((len(vars_), nr, nc), np.nan, np.float32)
            if ins.any():
                for k, v in enumerate(vars_):
                    a = None
                    for vrt in vrts[v]:
                        x = read_window(vrt, [1], r0, c0, nr, nc, H, W)[0]
                        a = x if a is None else np.where(np.isfinite(a), a, x)
                    a = np.where(a <= -9990, np.nan, a)
                    out[k] = np.clip(a, -IDX_CLIP, IDX_CLIP)
                out[:, ~ins] = np.nan
            dst.write(out, window=Window(c0, r0, nc, nr))
        dst.descriptions = tuple(names)
    return path


def layer_coverage(path, geom):
    """Fraction of the site with data, per layer."""
    r = Raster(path)
    a = r.read(0, 0, r.H, r.W)
    ins = inside_mask(geom, r.H, r.W, r.transform)
    cov = {n: float(np.isfinite(a[i][ins]).mean()) if ins.any() else 0.0 for i, n in enumerate(r.names)}
    r.ds.close()
    return cov


# the Random Forest (RaBET_02_RF_classification.R) builds the same NEON stack from the same tiffs; when the
# tiffs cannot be read from this computer (e.g. Z: not mapped), that stack is put on the CNN grid and used
RF_STACK_DIRS = [DATA_DIR / "SRER_UAV" / "RF_3datasets"]


def rf_stack_fallback(ds, geoms, crs):
    rtag = f"{RES:g}m"
    for d in RF_STACK_DIRS:
        src_p = {s: d / ds / s / f"features_{rtag}.tif" for s in SITES}
        src_p = {s: p for s, p in src_p.items() if p.exists()}
        if not src_p:
            continue
        print(f"  [{ds}] NEON tiffs not readable here - using the Random Forest's {ds} stacks in {d / ds}")
        out = {}
        for s, p in src_p.items():
            path = OUT_DIR / ds / s / f"features_{rtag}.tif"
            if path.exists() and newer(path, p):
                print(f"  [{ds} {s}] using cached {path.name}")
                out[s] = path
                continue
            T, H, W = site_grid(geoms[s], RES)
            with rasterio.open(p) as src:
                names = [x if x else f"neon_b{i + 1}" for i, x in enumerate(src.descriptions)]
                with aligned_vrt(src, crs, T, H, W, src.nodata, resampling="nearest") as v:
                    a = v.read().astype(np.float32)
                    if v.nodata is not None and np.isfinite(v.nodata):
                        a[a == v.nodata] = np.nan
            a[:, ~inside_mask(geoms[s], H, W, T)] = np.nan
            path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(path, "w", **grid_profile(T, H, W, crs, len(names))) as dst:
                dst.write(a)
                dst.descriptions = tuple(names)
            print(f"  [{ds} {s}] {len(names)} layers ({', '.join(names)}) from {p} -> {path}")
            out[s] = path
        return out
    return None


def build_tiff_dataset(ds, cfg, geoms, crs):
    """Feature stacks of a 'tiffs' data set -> {site: features path}. Layers that are missing at a site
    or cover < HS_MIN_VALID of it are left out, so every site has the same layers."""
    rtag = f"{RES:g}m"
    d = OUT_DIR / ds
    inv = tiff_inventory(cfg)
    if not inv:
        fb = rf_stack_fallback(ds, geoms, crs)
        if fb:
            return fb
        why = ("the folder does not exist on this computer - a mapped drive letter (Z:) may not be mapped here; "
               "set RABET_NEON_DIR to the \\\\server\\share path of the NEON folder"
               if not Path(cfg["dir"]).exists() else "the folder has no index / CHM .tif files")
        raise FileNotFoundError(f"no usable .tif files under {cfg['dir']} ({why}); no RF stack to fall back on in "
                                + ", ".join(str(d / ds) for d in RF_STACK_DIRS))
    cnt = pd.Series([i["var"] for i in inv]).value_counts().sort_index()
    print(f"  [{ds}] {len(inv)} tiffs under {cfg['dir']}: " + ", ".join(f"{k}={v}" for k, v in cnt.items()))
    nod = cfg.get("nodata", -9999)
    parts, cover = {}, {}
    print(f"\n#### {ds}: indices + CHM on the site grids ####")
    for s in SITES:
        files = tiff_files_for_site(inv, geoms[s], crs)
        chm_files = files.pop("CHM", [])
        if not files and not chm_files:
            print(f"  !! [{ds} {s}] no tiff overlaps the site - {ds} skipped at {s}")
            continue
        cover[s], idx_p, chm_p = {}, None, None
        if files:
            idx_p = build_index_stack(f"{ds} {s}", files, geoms[s], crs, d / s / f"indices_{rtag}.tif", nod)
            cover[s].update(layer_coverage(idx_p, geoms[s]))
        if chm_files:
            chm_p = build_chm(f"{ds} {s}", [(f, 1) for f in chm_files], geoms[s], crs, d / s / f"chm_{rtag}.tif", nod)
            cover[s].update(layer_coverage(chm_p, geoms[s]))
        else:
            print(f"  WARNING [{ds} {s}]: no CHM tiff overlaps the site (file names need 'CHM' in them)")
        parts[s] = [p for p in (idx_p, chm_p) if p is not None]
        print(f"  [{ds} {s}] coverage of the site: " + ", ".join(f"{n}={v * 100:.0f}%" for n, v in cover[s].items()))
    here = [s for s in SITES if s in cover]
    if not here:
        raise FileNotFoundError(f"{ds}: no tiff overlaps any site")
    keep = [n for n in cover[here[0]] if all(n in cover[s] and cover[s][n] >= HS_MIN_VALID for s in here)]
    drop = sorted(set().union(*(set(c) for c in cover.values())) - set(keep))
    if drop:
        print(f"  [{ds}] left out (missing at a site or < {HS_MIN_VALID * 100:.0f}% coverage): {', '.join(drop)}")
    if not keep:
        raise RuntimeError(f"{ds}: no layer covers every site")
    out = {}
    for s in here:
        path = d / s / f"features_{rtag}.tif"
        out[s] = path
        if cached(path, keep) and newer(path, *parts[s]):
            print(f"  [{ds} {s}] using cached {path.name}")
            continue
        rs = [Raster(p) for p in parts[s]]
        sel = [next((r, r.names.index(n) + 1) for r in rs if n in r.names) for n in keep]
        with rasterio.open(path, "w", **grid_profile(rs[0].transform, rs[0].H, rs[0].W, rs[0].crs, len(keep))) as dst:
            for k, (r, b) in enumerate(sel):
                dst.write(r.read(0, 0, r.H, r.W, [b])[0], k + 1)
            dst.descriptions = tuple(keep)
        for r in rs:
            r.ds.close()
        print(f"  [{ds} {s}] features: {len(keep)} layers -> {path}")
    print(f"  [{ds}] layers: {', '.join(keep)}")
    return out


# =====================================================================
# 2. PCA of the spectra (both sites pooled; hyperspectral only)
# =====================================================================
class PCA:
    def __init__(self, n):
        self.n = n

    def fit(self, X):
        X = X[np.isfinite(X).any(1)]
        good = (np.isfinite(X).mean(0) > 0.99) & (np.nanstd(X, 0) > 0)
        X = X[:, good]
        X = X[np.isfinite(X).all(1)]
        if len(X) < self.n * 10:
            raise RuntimeError(f"Too few valid pixels ({len(X)}) to fit the PCA")
        self.good = good
        self.mu, self.sd = X.mean(0), X.std(0)
        _, s, vt = np.linalg.svd((X - self.mu) / self.sd, full_matrices=False)
        self.n = min(self.n, len(s))
        self.comp = vt[:self.n]
        ev = s ** 2 / (s ** 2).sum()
        print(f"    PCA: {good.sum()} of {len(good)} bins, {len(X):,} px, {self.n} PCs explain "
              f"{ev[:self.n].sum() * 100:.1f}% of variance")
        return self

    def transform(self, a):
        _, h, w = a.shape
        px = a[self.good].reshape(self.good.sum(), -1).T
        ok = np.isfinite(px).all(1)
        out = np.full((px.shape[0], self.n), np.nan, np.float32)
        out[ok] = ((px[ok] - self.mu) / self.sd) @ self.comp.T
        return out.T.reshape(self.n, h, w)

    def save(self, p):
        np.savez(p, n=self.n, good=self.good, mu=self.mu, sd=self.sd, comp=self.comp)

    @classmethod
    def load(cls, p):
        z = np.load(p)
        o = cls(int(z["n"]))
        o.good, o.mu, o.sd, o.comp = z["good"], z["mu"], z["sd"], z["comp"]
        return o


def fit_pca(spectra_paths, path, rng):
    if not REBUILD and newer(path, *spectra_paths.values()):
        print(f"  using cached PCA {path.name}")
        return PCA.load(path)
    print("  fitting PCA on both sites")
    samples = []
    for site, p in spectra_paths.items():
        r = Raster(p)
        prob = min(1.0, PCA_SAMPLE / len(spectra_paths) / (r.H * r.W))
        for r0, c0, nr, nc in tiles(r.H, r.W, SAMPLE_TILE):
            a = r.read(r0, c0, nr, nc)
            pick = (rng.random((nr, nc)) < prob) & np.isfinite(a).any(0)
            samples.append(a[:, pick].T)
    pca = PCA(N_PCA).fit(np.concatenate(samples))
    pca.save(path)
    return pca


# =====================================================================
# 3. SPECTRAL INDICES
# =====================================================================
def _nd(a, b):
    return (a - b) / (a + b)


def _lg(a):
    return np.log(1.0 / np.clip(a, 1e-4, None))


INDICES = [
    ("NDVI",  (800, 670),        lambda r: _nd(r[800], r[670])),
    ("GNDVI", (800, 550),        lambda r: _nd(r[800], r[550])),
    ("SAVI",  (800, 670),        lambda r: 1.5 * (r[800] - r[670]) / (r[800] + r[670] + 0.5)),
    ("EVI",   (800, 670, 470),   lambda r: 2.5 * (r[800] - r[670]) / (r[800] + 6 * r[670] - 7.5 * r[470] + 1)),
    ("MSAVI", (800, 670),        lambda r: (2 * r[800] + 1 - np.sqrt(np.clip((2 * r[800] + 1) ** 2 - 8 * (r[800] - r[670]), 0, None))) / 2),
    ("NDRE",  (790, 720),        lambda r: _nd(r[790], r[720])),
    ("CIre",  (790, 720),        lambda r: r[790] / r[720] - 1),
    ("CIg",   (800, 550),        lambda r: r[800] / r[550] - 1),
    ("MCARI", (700, 670, 550),   lambda r: ((r[700] - r[670]) - 0.2 * (r[700] - r[550])) * (r[700] / r[670])),
    ("PRI",   (531, 570),        lambda r: _nd(r[531], r[570])),
    ("mARI",  (550, 700, 800),   lambda r: (1 / r[550] - 1 / r[700]) * r[800]),
    ("CRI",   (510, 550),        lambda r: 1 / r[510] - 1 / r[550]),
    ("PSRI",  (680, 500, 750),   lambda r: (r[680] - r[500]) / r[750]),
    ("WBI",   (900, 970),        lambda r: r[900] / r[970]),
    ("NDWI",  (860, 1240),       lambda r: _nd(r[860], r[1240])),
    ("NDII",  (850, 1650),       lambda r: _nd(r[850], r[1650])),
    ("MSI",   (1600, 820),       lambda r: r[1600] / r[820]),
    ("NDNI",  (1510, 1680),      lambda r: (_lg(r[1510]) - _lg(r[1680])) / (_lg(r[1510]) + _lg(r[1680]))),
    ("NDLI",  (1754, 1680),      lambda r: (_lg(r[1754]) - _lg(r[1680])) / (_lg(r[1754]) + _lg(r[1680]))),
    ("CAI",   (2000, 2100, 2200), lambda r: 100 * (0.5 * (r[2000] + r[2200]) - r[2100])),
    ("NDTI",  (1650, 2215),      lambda r: _nd(r[1650], r[2215])),
]
IDX_CLIP = 50.0

# Species indices of Norton et al. (2022), Remote Sensing 14:2896, Table 1 (NEON NIS wavelengths; here
# taken from the nearest UAV 10 nm bins). Reflectance 0-1, so SAVI's L = 0.5 (the paper's +5000 is for
# NEON reflectance x 10000). MTCI denominator R711 - R671 (Dash & Curran; same as the NEON R script).
SPECIES_INDICES = [
    ("NDVI",   (862, 661),         lambda r: _nd(r[862], r[661])),
    ("NDWI",   (1242, 862),        lambda r: _nd(r[1242], r[862])),
    ("PRI",    (551, 531),         lambda r: _nd(r[551], r[531])),
    ("PRI2",   (531, 564),         lambda r: _nd(r[531], r[564])),
    ("SWIRI",  (1648, 1548),       lambda r: _nd(r[1648], r[1548])),
    ("SAVI",   (862, 661),         lambda r: 1.5 * (r[862] - r[661]) / (r[862] + r[661] + 0.5)),
    ("CACTI",  (862, 970),         lambda r: _nd(r[862], r[970])),
    ("CACTI2", (1070, 970),        lambda r: _nd(r[1070], r[970])),
    ("MTCI",   (751, 711, 671),    lambda r: (r[751] - r[711]) / (r[711] - r[671])),
    ("CI",     (751, 711),         lambda r: r[751] / (r[711] + r[751]) - 1),
    ("CAI",    (2000, 2210, 2134), lambda r: (0.5 * (r[2000] + r[2210]) - r[2134]) * 10),
    ("NDNI",   (1508, 1678),       lambda r: (_lg(r[1508]) - _lg(r[1678])) / (_lg(r[1508]) + _lg(r[1678]))),
]


def usable_indices(tag, targets, good, allowed=None, tol=INDEX_TOL, defs=None):
    avail = np.where(good)[0]
    out, skipped = [], []
    for name, wls, fn in (INDICES if defs is None else defs):
        if allowed is not None and name not in allowed:
            continue
        m = {}
        for w in wls:
            j = avail[np.argmin(np.abs(targets[avail] - w))]
            if abs(targets[j] - w) > tol:
                break
            m[w] = j
        if len(m) == len(wls) and len(set(m.values())) == len(wls):
            out.append((name, m, fn))
        else:
            skipped.append(name)
    print(f"  [{tag}] indices: {', '.join(n for n, _, _ in out)}"
          + (f"   (skipped, no matching bands: {', '.join(skipped)})" if skipped else ""))
    return out


def compute_indices(spec, idx_defs):
    out = np.empty((len(idx_defs), *spec.shape[1:]), np.float32)
    with np.errstate(all="ignore"):
        for k, (_, m, fn) in enumerate(idx_defs):
            v = fn({w: spec[j].astype(np.float64) for w, j in m.items()})
            v = np.where(np.isfinite(v), v, np.nan)
            out[k] = np.clip(v, -IDX_CLIP, IDX_CLIP)
    return out


# =====================================================================
# 4. FEATURE STACK  (PCs or bands + indices + CHM)
# =====================================================================
def bins_with_data(paths):
    """Which spectral bins have any valid value at any site (replaces pca.good when there is no PCA)."""
    good = None
    for p in paths:
        r = Raster(p)
        g = np.zeros(r.ds.count, bool)
        for r0, c0, nr, nc in tiles(r.H, r.W, SAMPLE_TILE):
            g |= np.isfinite(r.read(r0, c0, nr, nc)).any(axis=(1, 2))
        good = g if good is None else (good | g)
    return good


def build_features(tag, spectra_path, chm_path, pca, idx_defs, path, pca_path=None, bands=None):
    """bands: None = all spectra bands (multispec / NAIP); [] = no bands; [i, ...] = only these bins."""
    all_names = list(Raster(spectra_path).names)
    if pca is not None:
        spec_names = [f"pc_{i + 1}" for i in range(pca.n)]
    elif bands is None:
        spec_names = all_names
    else:
        spec_names = [all_names[i] for i in bands]
    names = spec_names + [f"idx_{n}" for n, _, _ in idx_defs] + CHM_NAMES
    if cached(path, names) and newer(path, spectra_path, chm_path, pca_path):
        print(f"  [{tag}] using cached {path.name}")
        return path
    sp, ch = Raster(spectra_path), Raster(chm_path)
    print(f"  [{tag}] features: {len(spec_names)} {'PCs' if pca is not None else 'bands'} + "
          f"{len(idx_defs)} indices + {len(CHM_NAMES)} CHM metrics")
    n_ok = n_in = 0
    with rasterio.open(path, "w", **grid_profile(sp.transform, sp.H, sp.W, sp.crs, len(names))) as dst:
        for r0, c0, nr, nc in tiles(sp.H, sp.W, SAMPLE_TILE):
            s = sp.read(r0, c0, nr, nc)
            spec = pca.transform(s) if pca is not None else (s if bands is None else s[list(bands)])
            a = np.concatenate([spec, compute_indices(s, idx_defs), ch.read(r0, c0, nr, nc)])
            n_in += (np.isfinite(s).any(0) | np.isfinite(a[-4])).sum()
            n_ok += np.isfinite(a).all(0).sum()
            dst.write(a, window=Window(c0, r0, nc, nr))
        dst.descriptions = tuple(names)
    print(f"    pixels with spectra AND CHM: {n_ok:,} (of {n_in:,} with either)")
    return path


# ---- feature stacks that already exist (plain or shifted) ----
def features_name(ds):
    """File name of a data set's feature stack (the hyperspectral 'species' stack has its own name)."""
    rtag = f"{RES:g}m"
    if DATASETS[ds]["mode"] == "hyperspectral" and HS_FEATURES == "species":
        return f"features_{rtag}{'_species_bands' if HS_KEEP_BANDS else '_species'}.tif"
    return f"features_{rtag}.tif"


def on_grid(path, geom, crs):
    T, H, W = site_grid(geom, RES)
    try:
        with rasterio.open(path) as s:
            return s.crs == crs and (s.height, s.width) == (H, W) and s.transform.almost_equals(T)
    except Exception:
        return False


FEATURE_PREFIXES = sorted({p for v in FEATURE_SETS.values() for p in v})


def has_feature_names(names):
    return any(n and n.startswith(tuple(FEATURE_PREFIXES)) for n in names)


def unshifted_reference(ds, site, shifted, n):
    """The unshifted stack of the same data set + site with layer names and n layers (next to the shifted
    file first, then OUT_DIR, SHIFTED_DIR, the RF folder) - or None."""
    pat = re.compile(rf"^features_{RES:g}m(_species|_species_bands)?\.tif$", re.I)
    dirs = list(dict.fromkeys([Path(shifted).parent, OUT_DIR / ds / site, Path(SHIFTED_DIR) / ds / site,
                               *[d / ds / site for d in RF_STACK_DIRS]]))
    cand = [OUT_DIR / ds / site / features_name(ds)]
    for d in dirs:
        if d.exists():
            cand += sorted(f for f in d.iterdir() if pat.match(f.name))
    for p in dict.fromkeys(cand):
        if not p.exists():
            continue
        try:
            with rasterio.open(p) as src:
                if src.count == n and has_feature_names(src.descriptions):
                    return p
        except Exception:
            pass
    return None


def put_on_grid(path, out, geom, crs, names=None):
    """A stack -> the site grid (bilinear if it is not on it already), with the given layer names, cached as 'out'."""
    if out.exists() and newer(out, path):
        return out
    T, H, W = site_grid(geom, RES)
    with rasterio.open(path) as src:
        names = names or [x if x else f"b{i + 1}" for i, x in enumerate(src.descriptions)]
        with aligned_vrt(src, crs, T, H, W, src.nodata, resampling="bilinear") as v:
            a = v.read().astype(np.float32)
            if v.nodata is not None and np.isfinite(v.nodata):
                a[a == v.nodata] = np.nan
    a[:, ~inside_mask(geom, H, W, T)] = np.nan
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **grid_profile(T, H, W, crs, len(names))) as dst:
        dst.write(a)
        dst.descriptions = tuple(names)
    return out


def shifted_candidates(ds, site):
    """Shifted stacks of one data set + site: .tif files under SHIFTED_DIR (then OUT_DIR, the RF folder) with
    'features_<res>m_shifted' in the path, the data set name in the path, and the site (or an alias) as a
    word in the path. Handles e.g.
        <dir>/<dataset>/<site>/features_1m_shifted.tif
        <dir>/features_1m_shifted/<dataset>/<site>/features_1m.tif
        <dir>/<dataset>/<site>/features_1m_shifted/<anything>.tif
        <dir>/features_1m_shifted/<dataset>_<site>.tif"""
    tag = f"features_{RES:g}m_shifted"
    mine = {a.lower() for a in [site, *SITES[site]["aliases"]]}
    theirs = {a.lower() for o in SITES if o != site for a in [o, *SITES[o]["aliases"]]}
    want_species = DATASETS[ds]["mode"] == "hyperspectral" and HS_FEATURES == "species"
    hits, seen = [], set()
    for k, root in enumerate(dict.fromkeys([Path(SHIFTED_DIR), OUT_DIR, *RF_STACK_DIRS])):
        if not root.exists():
            continue
        for f in walk(root):
            if f.suffix.lower() not in (".tif", ".tiff") or str(f).lower() in seen:
                continue
            rel = str(f.relative_to(root)).replace("\\", "/").lower()
            if tag not in rel or f.stem.lower().endswith("_grid") or ds.lower() not in rel:
                continue
            toks = set(re.split(r"[^a-z0-9]+", rel))
            if not (toks & mine) or (toks & theirs):
                continue
            seen.add(str(f).lower())
            hits.append(((k, ("species" in f.name.lower()) != want_species, len(rel)), f))
    return [f for _, f in sorted(hits, key=lambda x: x[0])]


def shifted_features(ds, geoms, crs):
    """{site: features_<res>m_shifted.tif} for the sites that have one, used as they are (no copy is written):
    unnamed layers (Band_1, ...) get the names of the unshifted stack, and a stack off the site grid is
    resampled onto it in memory, whenever it is read (Raster)."""
    if not PREFER_SHIFTED:
        return {}
    out = {}
    for s in SITES:
        cand = shifted_candidates(ds, s)
        if not cand:
            continue
        if len(cand) > 1:
            print(f"  note [{ds} {s}]: {len(cand)} shifted stacks found, using the first:\n      "
                  + "\n      ".join(str(p) for p in cand))
        p = cand[0]
        with rasterio.open(p) as src:
            nb, names = src.count, list(src.descriptions)
        named = has_feature_names(names)
        if not named:                 # shifting tools often drop the band names: take them from the unshifted stack
            ref = unshifted_reference(ds, s, p, nb)
            if ref is None:
                print(f"  WARNING [{ds} {s}]: {p} has no layer names and no unshifted features_{RES:g}m*.tif with "
                      f"the same {nb} layers was found to take them from - the shifted stack is NOT used at {s}")
                continue
            with rasterio.open(ref) as src:
                names = list(src.descriptions)
            print(f"  [{ds} {s}] {p.name} has no layer names - taking the {nb} names of {ref}: {', '.join(names)}")
        # nothing is written: names (and, if needed, the site grid) are applied whenever the stack is read (Raster)
        key = str(Path(p).resolve()).lower()
        if not named:
            LAYER_NAMES[key] = names
        if not on_grid(p, geoms[s], crs):
            LAYER_GRID[key] = (crs, *site_grid(geoms[s], RES))
            print(f"  [{ds} {s}] {Path(p).name} is not exactly on the site's {RES:g} m grid - "
                  f"resampled onto it in memory (bilinear) when read")
        out[s] = p
    return out


def matching_stacks(ds, sh, geoms, crs):
    """Sites WITHOUT a shifted stack -> the unshifted features_<res>m*.tif with exactly the layers of the shifted
    stack (e.g. the PCA stack, not the species stack), so both sites keep the same predictors."""
    if not sh:
        return {}
    want = Raster(next(iter(sh.values()))).names
    pat = re.compile(rf"^features_{RES:g}m.*\.tif$", re.I)
    out = {}
    for s in SITES:
        if s in sh:
            continue
        for d in dict.fromkeys([OUT_DIR / ds / s, Path(SHIFTED_DIR) / ds / s, *[x / ds / s for x in RF_STACK_DIRS]]):
            if not _can_see(d):
                continue
            for f in sorted(d.iterdir()):
                if not pat.match(f.name) or "shifted" in f.name.lower():
                    continue
                try:
                    with rasterio.open(f) as src:
                        nm = list(src.descriptions)
                except Exception:
                    continue
                if nm == want:
                    if not on_grid(f, geoms[s], crs):
                        LAYER_GRID[str(f.resolve()).lower()] = (crs, *site_grid(geoms[s], RES))
                    out[s] = f
                    break
            if s in out:
                break
        if s in out:
            print(f"  [{ds} {s}] no shifted stack here - using the unshifted stack with the same {len(want)} layers: {out[s]}")
        else:
            print(f"  WARNING [{ds}]: no shifted stack at {s} and no unshifted stack with the same layers")
    return out


def check_layers(ds, feats):
    """Every site of a data set must have the same layers in the same order (one model is used at both)."""
    names = {s: list(Raster(p).names) for s, p in feats.items()}
    if len({tuple(n) for n in names.values()}) > 1:
        print(f"  WARNING [{ds}]: the stacks have different layers at "
              + " and ".join(f"{s} ({Path(feats[s]).name}: {len(n)} layers)" for s, n in names.items())
              + " - the cross-site maps / transfer will be wrong; make the stacks match")


def prepare_dataset(ds, geoms, crs, rng):
    """Feature stacks of one data set at every site -> {site: features path}.
    Stacks that already exist are used as they are (shifted ones first); otherwise they are built."""
    sh = shifted_features(ds, geoms, crs)
    same = matching_stacks(ds, sh, geoms, crs)       # sites without a shifted stack: same layers, unshifted
    if not REBUILD:
        have = {}
        for s in SITES:
            plain = OUT_DIR / ds / s / features_name(ds)
            if s in sh:
                have[s] = sh[s]
            elif s in same:
                have[s] = same[s]
            elif plain.exists() and on_grid(plain, geoms[s], crs):
                have[s] = plain
        if all(s in have for s in SITES):
            print(f"\n#### {ds}: using the existing feature stacks (nothing rebuilt; REBUILD = False) ####")
            for s, p in have.items():
                print(f"  [{ds} {s}] {p}")
            check_layers(ds, have)
            return have
        print(f"\n  [{ds}] no feature stack at {', '.join(s for s in SITES if s not in have)} - building")
    out = build_dataset(ds, geoms, crs, rng)
    for s, p in {**same, **sh}.items():
        if s in out:
            print(f"  [{ds} {s}] using {p}")
            out[s] = p
    check_layers(ds, out)
    return out


def build_dataset(ds, geoms, crs, rng):
    """Build spectra, CHM and feature stacks of one data set at every site -> {site: features path}."""
    cfg = DATASETS[ds]
    rtag = f"{RES:g}m"
    site_names = list(SITES)
    d = OUT_DIR / ds
    print(f"\n#### {ds}: inputs ####")
    if cfg["mode"] == "tiffs":
        return build_tiff_dataset(ds, cfg, geoms, crs)
    if cfg["mode"] == "hyperspectral":
        resolve_hyperspectral(ds, cfg)
        targets = spectral_targets()
        spectra, chms = {}, {}
        print(f"\n#### {ds}: spectra + CHM on the site grids ####")
        for s in site_names:
            sc = cfg["sites"][s]
            spectra[s] = build_spectra_hs(ds, cfg, s, sc, geoms[s], crs, targets, d / s / f"spectra_{rtag}.tif")
            chms[s] = build_chm(f"{ds} {s}", sc["chm_files"], geoms[s], crs, d / s / f"chm_{rtag}.tif")
        if HS_FEATURES == "species":
            # Norton et al. (2022) species indices, no PCA
            print(f"\n#### {ds}: species indices (Norton et al. 2022), features - no PCA ####")
            good = bins_with_data([spectra[s] for s in site_names])
            idx_defs = usable_indices(ds, targets, good, None, cfg.get("index_tol", INDEX_TOL), SPECIES_INDICES)
            if len(idx_defs) < len(SPECIES_INDICES):
                print(f"    WARNING: {len(SPECIES_INDICES) - len(idx_defs)} species index(es) could not be made (bins missing)")
            used = sorted({j for _, m, _ in idx_defs for j in m.values()})
            print(f"    10 nm bins used: {', '.join(f'{targets[j]:g}' for j in used)} nm")
            tag = "_species_bands" if HS_KEEP_BANDS else "_species"
            return {s: build_features(f"{ds} {s}", spectra[s], chms[s], None, idx_defs,
                                      d / s / f"features_{rtag}{tag}.tif", None,
                                      bands=used if HS_KEEP_BANDS else [])
                    for s in site_names}
        print(f"\n#### {ds}: PCA, indices, features ####")
        pca_path = d / f"pca_{rtag}.npz"
        pca = fit_pca(spectra, pca_path, rng)
        idx_defs = usable_indices(ds, targets, pca.good, cfg.get("indices"), cfg.get("index_tol", INDEX_TOL))
    else:
        inp = {}
        for s in site_names:                     # a site this data set does not cover is skipped (not the whole data set)
            try:
                inp[s] = discover(ds, cfg, s, geoms[s], crs)
            except Exception as e:
                print(f"  !! [{ds} {s}] skipped at this site: {e}")
        site_names = [s for s in site_names if s in inp]
        if not site_names:
            raise FileNotFoundError(f"{ds}: no site has usable inputs")
        per_site = [{r for _, m in inp[s]["spectral"] for r in m.values()} for s in site_names]
        roles = sorted(set.intersection(*per_site), key=lambda r: cfg["band_wl"][r])
        dropped = set.union(*per_site) - set(roles)
        if dropped:
            print(f"  [{ds}] bands not at every site, left out: {', '.join(sorted(dropped))}")
        spectra, chms = {}, {}
        print(f"\n#### {ds}: bands + CHM on the site grids ####")
        for s in list(site_names):
            try:
                spectra[s] = build_spectra_bands(ds, cfg, s, inp[s], roles, geoms[s], crs, d / s / f"spectra_{rtag}.tif")
                chms[s] = build_chm(f"{ds} {s}", inp[s]["chm"], geoms[s], crs, d / s / f"chm_{rtag}.tif")
            except Exception as e:
                print(f"  !! [{ds} {s}] skipped at this site: {e}")
                spectra.pop(s, None); site_names.remove(s)
        if not site_names:
            raise RuntimeError(f"{ds}: no site could be built")
        print(f"\n#### {ds}: indices, features ####")
        pca, pca_path = None, None
        wl = np.asarray([cfg["band_wl"][r] for r in roles], float)
        idx_defs = usable_indices(ds, wl, np.ones(len(wl), bool), cfg.get("indices"), cfg.get("index_tol", 60))
    return {s: build_features(f"{ds} {s}", spectra[s], chms[s], pca, idx_defs,
                              d / s / f"features_{rtag}.tif", pca_path) for s in site_names}


# =====================================================================
# 5. TRAINING POINTS -> LABELLED PIXELS
# =====================================================================
def clean_code(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        v = int(v)
    s = str(v).strip()
    return s or None


def clean_label(v):
    s = clean_code(v)
    if s is None:
        return None
    s = CLASS_RENAME.get(s, s)
    return None if s in IGNORE_CLASSES else s


def find_class_field(g, path):
    """Column whose (non-empty) values are all codes listed in CLASS_RENAME (e.g. 1-3); None if there is none."""
    want = set(CLASS_RENAME)
    hits = []
    for col in g.columns:
        if col == "geometry":
            continue
        vals = {clean_code(v) for v in g[col]} - {None}
        if vals and vals <= want:
            hits.append((len(vals), col))
    if not hits:
        return None
    hits.sort(reverse=True)
    if len(hits) > 1 and hits[0][0] == hits[1][0]:
        raise KeyError(f"{path.name}: several columns could hold the class {[c for _, c in hits]} - set CLASS_FIELD")
    print(f"    class column in {path.name}: '{hits[0][1]}'")
    return hits[0][1]


NAME_GUESS = [("bare", "Bareground"), ("soil", "Bareground"), ("grass", "Grass"), ("gras", "Grass"),
              ("mesq", "Mesquite"), ("mes", "Mesquite")]


def default_class(cfg, path):
    d = cfg.get("default_class")
    if d:
        return CLASS_RENAME.get(str(d), str(d))
    stem = Path(path).stem.lower()
    for key, name in NAME_GUESS:
        if key in stem:
            return name
    return None


def load_points(site, cfg, geom, crs):
    """Training points of a site: its own shadow file (all classes) or its points file + its shadow points."""
    shp = cfg.get("shadow_points")
    if not shp:
        g = read_points(site, cfg, Path(cfg["points"]), geom, crs)
        used = [cfg["points"]]
    else:
        g = read_points(site, cfg, Path(shp), geom, crs)
        used = [shp]
        if SHADOW_CLASS and set(g["label"]) <= {SHADOW_CLASS}:      # shadow points only: add this site's other classes
            print(f"    {Path(shp).name} holds only {SHADOW_CLASS} points - adding the classes of {Path(cfg['points']).name}")
            q = read_points(site, cfg, Path(cfg["points"]), geom, crs)
            g = pd.concat([g[["label", "geometry"]], q[["label", "geometry"]]], ignore_index=True)
            g = gpd.GeoDataFrame(g, geometry="geometry", crs=crs)
            used.append(cfg["points"])
        else:
            print(f"    {Path(shp).name} holds all classes - used instead of {Path(cfg['points']).name}")
        if SHADOW_CLASS and SHADOW_CLASS not in set(g["label"]):
            print(f"  WARNING [{site}]: {Path(shp).name} has no {SHADOW_CLASS} points - check '{CLASS_FIELD}' (5 = {SHADOW_CLASS})")
    print(f"  [{site}] {' + '.join(Path(u).name for u in used)}: {len(g)} features; "
          + ", ".join(f"{k}={v}" for k, v in g["label"].value_counts().sort_index().items()))
    return g


def read_points(site, cfg, p, geom, crs):
    g = gpd.read_file(p)
    if g.crs is None:
        raise ValueError(f"{p} has no CRS (.prj missing)")
    cols = [c for c in g.columns if c != "geometry"]
    if CLASS_FIELD and CLASS_FIELD not in g.columns:
        print(f"    {p.name} has no column '{CLASS_FIELD}' (columns: {cols})")
    field = CLASS_FIELD if (CLASS_FIELD and CLASS_FIELD in g.columns) else find_class_field(g, p)
    g = g.to_crs(crs)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    n_all = len(g)
    g = g[g.intersects(geom)].copy()
    labels = [clean_label(v) for v in g[field]] if field else [None] * len(g)
    n_blank = sum(v is None for v in labels)
    if n_blank:
        d = default_class(cfg, p)
        if d is None:
            raise ValueError(f"[{site}] {p.name}: {n_blank} points have no class "
                             + (f"in '{field}'" if field else f"(no class column; columns: {cols})")
                             + f" and none could be guessed from the file name. Set SITES['{site}']['default_class']")
        print(f"    {n_blank} of {len(labels)} points in {p.name} have no class "
              + (f"in '{field}'" if field else "column") + f" -> labelled '{d}'")
        labels = [d if v is None else v for v in labels]
    g["label"] = labels
    odd_vals = sorted({str(v) for v in g["label"].dropna()} - set(CLASS_RENAME.values()))
    if CLASS_RENAME and odd_vals:
        print(f"  WARNING [{site}]: classes not in CLASS_RENAME (kept as their own classes): {odd_vals}")
    g = g[g["label"].notna()].reset_index(drop=True)
    print(f"    {p.name}: {len(g)} of {n_all} features inside the site ({', '.join(sorted(set(g.geom_type)))}); "
          + ", ".join(f"{k}={v}" for k, v in g["label"].value_counts().sort_index().items()))
    return g


def label_pixels(pts, T, H, W, geom):
    """-> rows, cols, code, feature id of every labelled pixel (conflicting pixels dropped)."""
    inv, hw = ~T, POINT_WIN_PX // 2
    R, C, Y, Fd = [], [], [], []

    def add(r, c, code, fid):
        R.append(r); C.append(c); Y.append(code); Fd.append(fid)

    for fid, (g, code) in enumerate(zip(pts.geometry, pts["code"])):
        if g.geom_type in ("Point", "MultiPoint"):
            for p in getattr(g, "geoms", [g]):
                c, r = inv * (p.x, p.y)
                r, c = int(math.floor(r)), int(math.floor(c))
                for dr in range(-hw, hw + 1):
                    for dc in range(-hw, hw + 1):
                        add(r + dr, c + dc, code, fid)
        else:
            minx, miny, maxx, maxy = g.bounds
            c0, r0 = inv * (minx, maxy)
            c1, r1 = inv * (maxx, miny)
            r0, c0 = int(math.floor(r0)), int(math.floor(c0))
            nr, nc = int(math.ceil(r1)) - r0, int(math.ceil(c1)) - c0
            m = inside_mask(g, max(nr, 1), max(nc, 1), T, r0, c0) if nr > 0 and nc > 0 else np.zeros((1, 1), bool)
            if m.any():
                for rr, cc in zip(*np.nonzero(m)):
                    add(r0 + rr, c0 + cc, code, fid)
            else:
                p = g.representative_point()
                c, r = inv * (p.x, p.y)
                add(int(math.floor(r)), int(math.floor(c)), code, fid)

    df = pd.DataFrame(dict(r=R, c=C, y=Y, f=Fd))
    df = df[(df.r >= 0) & (df.r < H) & (df.c >= 0) & (df.c < W)]
    ins = inside_mask(geom, H, W, T)
    df = df[ins[df.r.to_numpy(), df.c.to_numpy()]]
    nuniq = df.groupby(["r", "c"])["y"].transform("nunique")
    n_conf = df.loc[nuniq > 1, ["r", "c"]].drop_duplicates().shape[0]
    df = df[nuniq == 1].drop_duplicates(["r", "c"])
    return df.r.to_numpy(), df.c.to_numpy(), df.y.to_numpy(), df.f.to_numpy(), n_conf


class Folds:
    def __init__(self, si, H, W, res):
        self.bpx = max(1, int(round(FOLD_BLOCK_M / res)))
        nbr, nbc = math.ceil(H / self.bpx), math.ceil(W / self.bpx)
        rng = np.random.default_rng(SEED + 1000 * si)
        self.fold = (rng.permutation(nbr * nbc) % K_FOLDS).reshape(nbr, nbc)
        self.inner = (rng.random((nbr, nbc)) < INNER_VAL)
        self.H, self.W = H, W

    def at(self, rows, cols, which="fold"):
        g = self.fold if which == "fold" else self.inner
        rows = np.clip(rows, 0, self.H - 1) // self.bpx
        cols = np.clip(cols, 0, self.W - 1) // self.bpx
        return g[rows, cols]


def site_labels(si, site, geom, pts):
    """Labelled pixels, CV folds and early-stopping blocks of a site - the same for every data set."""
    T, H, W = site_grid(geom, RES)
    folds = Folds(si, H, W, RES)
    h = PATCH // 2
    R, C, y, fid, n_conf = label_pixels(pts, T, H, W, geom)
    if n_conf:
        print(f"  [{site}] {n_conf} pixels claimed by two different classes - dropped")
    if not len(R):
        raise RuntimeError(f"{site}: no training points fall inside the site grid")
    rep = pd.DataFrame(dict(r=R, c=C, f=fid)).groupby("f")[["r", "c"]].median().round().astype(int)
    fr, fc = rep.loc[fid, "r"].to_numpy(), rep.loc[fid, "c"].to_numpy()
    fmat = np.stack([folds.at(fr, fc), folds.at(R, C),
                     folds.at(R - h, C - h), folds.at(R - h, C + h),
                     folds.at(R + h, C - h), folds.at(R + h, C + h)], 1)
    inner = folds.at(fr, fc, "inner")
    print(f"  [{site}] {len(R):,} labelled pixels: "
          + ", ".join(f"{class_name(c)}={n}" for c, n in zip(*np.unique(y, return_counts=True))))
    return dict(R=R, C=C, y=y, fid=fid, fmat=fmat, inner=inner, folds=folds, T=T, H=H, W=W, si=si)


def read_stack(feat_path, L):
    """Whole feature stack of a site, padded by PATCH//2 (the UAV sites are small)."""
    fs = Raster(feat_path)
    if (fs.H, fs.W) != (L["H"], L["W"]):
        raise RuntimeError(f"{feat_path.name} is {fs.H} x {fs.W} px, the site grid is {L['H']} x {L['W']} "
                           f"(delete it and rerun)")
    h = PATCH // 2
    return fs.read(-h, -h, fs.H + 2 * h, fs.W + 2 * h), fs.names


def pixel_checks(a, names, L):
    """-> (has complete data, passes the woody CHM check) for every labelled pixel of a site."""
    h = PATCH // 2
    R, C, y = L["R"], L["C"], L["y"]
    valid = np.isfinite(a[:, R + h, C + h]).all(0)
    woody = [i + 1 for i, n in enumerate(CLASSES) if n in WOODY_CLASSES]
    if not woody:
        return valid, np.ones(len(R), bool)
    chm = a[names.index("chm_max"), R + h, C + h]
    w = np.isin(y, woody)
    with np.errstate(invalid="ignore"):
        bad = (w & ~(chm >= WOODY_MIN_CHM)) | (~w & ~(chm < NONWOODY_MAX_CHM))
    return valid, ~bad


def subsample(ok, y, rng, site):
    keep = []
    for c in np.unique(y[ok]):
        i = np.where(ok & (y == c))[0]
        keep.append(rng.choice(i, N_PER_CLASS, replace=False) if len(i) > N_PER_CLASS else i)
    if not keep:
        raise RuntimeError(f"{site}: no labelled pixels left")
    return np.sort(np.concatenate(keep))


def make_sample(L, keep, a, names, T):
    h = PATCH // 2
    R, C = L["R"][keep], L["C"][keep]
    X = np.lib.stride_tricks.sliding_window_view(a, (PATCH, PATCH), axis=(1, 2))[:, R, C].transpose(1, 0, 2, 3)
    return dict(X=X.astype(np.float32), y=L["y"][keep], f=L["fmat"][keep], inner=L["inner"][keep],
                site=np.full(len(keep), L["si"]), rc=np.stack([R, C], 1), fid=L["fid"][keep], names=names,
                folds=L["folds"], transform=T)


def build_samples(ready, feats, labels, site_names):
    """Training samples of every data set; with COMMON_PIXELS the same pixels for all of them."""
    samples = {ds: {} for ds in ready}
    ref = CHM_CHECK_FROM if CHM_CHECK_FROM in ready else None
    if CHM_CHECK_FROM and ref is None:
        print(f"  note: CHM_CHECK_FROM '{CHM_CHECK_FROM}' was not built - each data set uses its own CHM")
    all_ready = ready
    for s in site_names:
        ready = [ds for ds in all_ready if s in feats[ds]]     # data sets that cover this site
        if not ready:
            print(f"  !! [{s}] no data set covers this site")
            continue
        ref = CHM_CHECK_FROM if CHM_CHECK_FROM in ready else None
        L = labels[s]
        stacks, valid, chm_ok = {}, {}, {}
        for ds in list(ready):
            a, names = read_stack(feats[ds][s], L)
            v, ck = pixel_checks(a, names, L)
            print(f"  [{s}] {ds:<14} labelled pixels with complete data: {v.sum():,} of {len(v):,}; "
                  f"failing its own CHM check: {(v & ~ck).sum():,}")
            if v.sum() < max(10, MIN_SITE_DATA * len(v)):
                # no data here (e.g. NAIP_3DEP: its 3DEP CHM has 0% at SRM) -> left out at this site only
                print(f"  !! [{s}] {ds} has (almost) no data at the training points here - left out at {s} "
                      f"(no {ds} model, map or comparison at {s})")
                ready.remove(ds)
                feats[ds].pop(s, None)
                continue
            stacks[ds] = (a, names)
            valid[ds], chm_ok[ds] = v, ck
        if not ready:
            print(f"  !! [{s}] no data set has data at the training points")
            continue
        ref = CHM_CHECK_FROM if CHM_CHECK_FROM in ready else None
        rng = np.random.default_rng(SEED + 7 * L["si"])
        if COMMON_PIXELS:
            ok = np.logical_and.reduce([valid[ds] for ds in ready])
            chk = chm_ok[ref] if ref else np.logical_and.reduce([chm_ok[ds] for ds in ready])
            n0 = ok.sum()
            ok &= chk
            print(f"  [{s}] common pixels (data in all {len(ready)} data sets at this site: {', '.join(ready)}): {n0:,}; "
                  f"after the CHM check ({ref or 'every CHM'}): {ok.sum():,}")
            keep = subsample(ok, L["y"], rng, s)
            for ds in ready:
                a, names = stacks[ds]
                samples[ds][s] = make_sample(L, keep, a, names, L["T"])
        else:
            for ds in ready:
                ok = valid[ds] & (chm_ok[ref] if ref else chm_ok[ds])
                keep = subsample(ok, L["y"], np.random.default_rng(SEED + 7 * L["si"]), s)
                a, names = stacks[ds]
                samples[ds][s] = make_sample(L, keep, a, names, L["T"])
        for ds in ready:
            smp = samples[ds][s]
            if COMMON_PIXELS and ds != ready[0]:
                continue
            fpc = pd.Series(smp["f"][:, 0]).value_counts().sort_index()
            print(f"  [{s}] training pixels{'' if COMMON_PIXELS else ' (' + ds + ')'}: "
                  + ", ".join(f"{class_name(c)}={n}" for c, n in zip(*np.unique(smp["y"], return_counts=True)))
                  + "   | per fold: " + ", ".join(f"{k}:{v}" for k, v in fpc.items()))
            for c in np.unique(smp["y"]):
                nf = len(np.unique(smp["fid"][smp["y"] == c]))
                if nf < 15:
                    print(f"  WARNING [{s}]: {class_name(c)} has only {nf} training features")
        del stacks
    return samples


# =====================================================================
# 6. MODEL
# =====================================================================
class FCN(nn.Module):
    def __init__(self, in_ch, n_class, patch, width=64, drop=0.3):
        super().__init__()
        n = (patch - 1) // 2
        layers, ch = [], in_ch
        for i in range(n):
            o = width if i < n // 2 else width * 2
            layers += [nn.Conv2d(ch, o, 3), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            ch = o
        layers += [nn.Dropout2d(drop), nn.Conv2d(ch, n_class, 1)]
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


def augment(x):
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    k = int(torch.randint(0, 4, (1,)))
    return torch.rot90(x, k, (2, 3)) if k else x


def predict_idx(model, Xt, idx, yt=None, loss_fn=None):
    """-> mean loss, softmax probabilities [n, K]."""
    model.eval()
    tot, prb = 0.0, []
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            b = torch.as_tensor(idx[i:i + 2048])
            out = model(Xt[b].to(DEVICE)).flatten(1)
            if loss_fn is not None:
                tot += loss_fn(out, yt[b].to(DEVICE)).item() * len(b)
            prb.append(F.softmax(out, 1).cpu().numpy())
    return tot / max(len(idx), 1), (np.concatenate(prb) if prb else np.zeros((0, 1)))


def train_model(Xt, yt, tr, es, C, K, rng):
    torch.manual_seed(SEED)
    model = FCN(C, K, PATCH, WIDTH, DROPOUT).to(DEVICE)
    cnt = np.bincount(yt[torch.as_tensor(tr)].numpy(), minlength=K)
    w = len(tr) / (K * np.maximum(cnt, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    yes = yt[torch.as_tensor(es)].numpy()
    best, wait, state = math.inf, 0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm, tl = rng.permutation(tr), 0.0
        for i in range(0, len(perm), BATCH):
            b = torch.as_tensor(perm[i:i + BATCH])
            if len(b) < 2:
                continue
            xb, yb = augment(Xt[b]).to(DEVICE), yt[b].to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb).flatten(1), yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
        vl, vp = predict_idx(model, Xt, es, yt, loss_fn)
        sched.step(vl)
        if ep == 1 or ep % 5 == 0:
            print(f"      epoch {ep:3d}  train {tl / len(tr):.4f}  early-stop set {vl:.4f}  "
                  f"acc {(vp.argmax(1) == yes).mean():.3f}")
        if vl < best - 1e-4:
            best, wait = vl, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"      early stop at epoch {ep} (best {best:.4f})")
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return model


# =====================================================================
# 7. ACCURACY
# =====================================================================
def acc_report(cm, names, label, csv_path=None):
    n, d = cm.sum(), np.diag(cm)
    oa = d.sum() / n
    pe = (cm.sum(1) * cm.sum(0)).sum() / n ** 2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        pa, ua = d / cm.sum(1), d / cm.sum(0)
        f1 = 2 * pa * ua / (pa + ua)
    per = pd.DataFrame({"class": names, "n_ref": cm.sum(1), "producers": pa, "users": ua, "F1": f1})
    print(f"\n    ---- {label} ----  (rows = training points, cols = CNN)")
    print("    " + pd.DataFrame(cm, index=names, columns=names).to_string().replace("\n", "\n    "))
    print(f"    OA = {oa:.3f}   kappa = {kappa:.3f}   macro F1 = {np.nanmean(f1):.3f}   (n = {n:,} px)")
    print("    " + per.round(3).to_string(index=False).replace("\n", "\n    "))
    if csv_path is not None:
        pd.DataFrame(cm, index=[f"ref_{x}" for x in names], columns=[f"cnn_{x}" for x in names]).to_csv(csv_path)
    return dict(OA=oa, kappa=kappa, macroF1=np.nanmean(f1), per=per, n=int(n))


def ensemble_on_sample(m, smp):
    X = smp["X"][:, m["chan"]]
    X = np.nan_to_num((X - m["mu"][None, :, None, None]) / m["sd"][None, :, None, None], nan=0.0)
    Xt = torch.from_numpy(X.astype(np.float32))
    idx = np.arange(len(Xt))
    return np.mean([predict_idx(mod, Xt, idx)[1] for mod in m["models"]], 0)


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value (b, c = discordant counts)."""
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n, 0.5).pvalue)
    except Exception:
        z = (abs(b - c) - 1) / math.sqrt(n)
        return math.erfc(max(z, 0) / math.sqrt(2))


def compare_datasets(oof_store, path):
    """Same held-out pixels, classified with each data set: OA side by side + McNemar test."""
    rows = []
    for (fset, model), d in oof_store.items():
        for a, b in combinations(list(d), 2):
            m = d[a].merge(d[b], on=["site", "row", "col", "reference"], suffixes=("_A", "_B"))
            m = m[(m.cnn_A != "") & (m.cnn_B != "")]
            for scope in ["all"] + sorted(m.site.unique()):
                sub = m if scope == "all" else m[m.site == scope]
                if scope != "all" and sub.site.nunique() == m.site.nunique():
                    continue
                ca, cb = (sub.cnn_A == sub.reference).to_numpy(), (sub.cnn_B == sub.reference).to_numpy()
                n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                rows.append(dict(feature_set=fset, model=model, points=scope, dataset_A=a, dataset_B=b,
                                 n_pixels=len(sub), OA_A=ca.mean() if len(sub) else np.nan,
                                 OA_B=cb.mean() if len(sub) else np.nan,
                                 A_right_B_wrong=n01, B_right_A_wrong=n10, mcnemar_p=mcnemar_p(n01, n10)))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print("\n############ DATA SET COMPARISON (same held-out CV pixels; McNemar test) ############")
    print("  p-values are optimistic: neighbouring pixels are not independent.")
    print(df.round(4).to_string(index=False))
    print(f"\nComparison -> {path}")


# =====================================================================
# 8. MAPPING
# =====================================================================
def predict_site(m, feat_path, geom, cls_path, prob_path):
    fs = Raster(feat_path)
    h, K = PATCH // 2, len(m["codes"])
    bands = [fs.names.index(n) + 1 for n in m["predictors"]]
    mu, sd = m["mu"][:, None, None], m["sd"][:, None, None]
    lut = np.asarray(m["codes"], np.uint8)
    area = np.zeros(K, np.int64)
    prof = grid_profile(fs.transform, fs.H, fs.W, fs.crs, 1, "uint8", 255)
    pprof = grid_profile(fs.transform, fs.H, fs.W, fs.crs, 1)
    kprof = grid_profile(fs.transform, fs.H, fs.W, fs.crs, K)
    kp = None
    with rasterio.open(cls_path, "w", **prof) as dc, rasterio.open(prob_path, "w", **pprof) as dp:
        if SAVE_CLASS_PROBS:
            kp = rasterio.open(str(prob_path).replace("_prob", "_classprobs"), "w", **kprof)
            kp.descriptions = tuple(m["names"])
        for r0, c0, nr, nc in tiles(fs.H, fs.W, PRED_TILE):
            win = Window(c0, r0, nc, nr)
            a = fs.read(r0 - h, c0 - h, nr + 2 * h, nc + 2 * h, bands)
            ok = np.isfinite(a[:, h:h + nr, h:h + nc]).all(0) & inside_mask(geom, nr, nc, fs.transform, r0, c0)
            cls = np.full((nr, nc), 255, np.uint8)
            prb = np.full((nr, nc), np.nan, np.float32)
            if ok.any():
                x = torch.from_numpy(np.nan_to_num((a - mu) / sd, nan=0.0).astype(np.float32))[None].to(DEVICE)
                with torch.no_grad():
                    ens = torch.stack([F.softmax(mod(x), 1)[0] for mod in m["models"]]).mean(0).cpu().numpy()
                pi = ens.argmax(0)
                cls[ok] = lut[pi][ok]
                prb[ok] = ens.max(0)[ok]
                area += np.bincount(pi[ok], minlength=K)
                if kp is not None:
                    kp.write(np.where(ok, ens, np.nan).astype(np.float32), window=win)
            elif kp is not None:
                kp.write(np.full((K, nr, nc), np.nan, np.float32), window=win)
            dc.write(cls, 1, window=win)
            dp.write(prb, 1, window=win)
        dc.descriptions = ("CNN class (see reports/classes.csv)",)
        dp.descriptions = ("ensemble probability of the mapped class",)
    if kp is not None:
        kp.close()
    tot = max(area.sum(), 1)
    print("    mapped cover: " + ", ".join(f"{n}={v / tot * 100:.1f}%" for n, v in zip(m["names"], area)))
    if SHADOW_CLASS and SHADOW_CLASS in m["names"]:          # shadow mask + cover of the sunlit pixels only
        sc = int(m["codes"][m["names"].index(SHADOW_CLASS)])
        mpath = Path(str(cls_path).replace("_class_", "_shadow_mask_"))
        with rasterio.open(cls_path) as src:
            c = src.read(1)
        with rasterio.open(mpath, "w", **grid_profile(fs.transform, fs.H, fs.W, fs.crs, 1, "uint8", 255)) as dst:
            dst.write(np.where(c == 255, 255, (c == sc).astype(np.uint8)), 1)
            dst.descriptions = ("shadow (1) / not shadow (0)",)
        si = m["names"].index(SHADOW_CLASS)
        rest = max(tot - area[si], 1)
        print(f"    shadow = {area[si] / tot * 100:.1f}% of the site; cover without shadow: "
              + ", ".join(f"{n}={v / rest * 100:.1f}%" for n, v in zip(m["names"], area) if n != SHADOW_CLASS)
              + f"   (mask -> {mpath.name})")


def quicklook(cls_path, prob_path, smp, png, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap, BoundaryNorm
        from matplotlib.patches import Patch
    except ImportError:
        return
    with rasterio.open(cls_path) as s:
        new = s.read(1)
    with rasterio.open(prob_path) as s:
        prob = s.read(1)
    K = len(CLASSES)
    base = plt.get_cmap("tab10" if K <= 10 else "tab20").colors
    spare = iter(base[i % len(base)] for i in range(2 * K))
    cols = [CLASS_COLORS.get(n) or next(spare) for n in CLASSES]
    cmap, norm = ListedColormap(cols), BoundaryNorm(np.arange(K + 1) + 0.5, K)
    img = np.where(new == 255, np.nan, new).astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
    ax[0].imshow(img, cmap=cmap, norm=norm, interpolation="nearest")
    ax[0].scatter(smp["rc"][:, 1], smp["rc"][:, 0], c=[cols[c - 1] for c in smp["y"]],
                  s=10, edgecolors="black", linewidths=0.4)
    ax[0].set_title("CNN map + training points")
    im = ax[1].imshow(prob, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax[1].set_title("Ensemble probability")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_axis_off()
    fig.legend(handles=[Patch(color=cols[i], label=n) for i, n in enumerate(CLASSES)],
               loc="lower center", ncol=min(K, 7), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(png, dpi=150)
    plt.close(fig)


# =====================================================================
# 9. TRAIN ONE MODEL (one data set, one feature set, one training set)
# =====================================================================
def train_set(ds, fset, train_on, samples, site_names, rows, oof_store):
    rng = np.random.default_rng(SEED)             # same random stream for every data set
    prefixes = FEATURE_SETS[fset]
    all_names = samples[site_names[0]]["names"]
    chan = [i for i, n in enumerate(all_names) if any(n.startswith(p) for p in prefixes)]
    if not chan:
        raise RuntimeError(f"no features with prefixes {prefixes}")
    pred = [all_names[i] for i in chan]
    use = site_names if train_on == "POOLED" else [train_on]
    S = [samples[s] for s in use]
    y_code = np.concatenate([s["y"] for s in S])
    codes = np.unique(y_code)
    names = [class_name(c) for c in codes]
    if len(codes) < 2:
        raise RuntimeError(f"{'+'.join(use)} has only one class ({names[0]}) - a classifier needs at least 2")
    y = np.searchsorted(codes, y_code)
    fm = np.concatenate([s["f"] for s in S])
    inner = np.concatenate([s["inner"] for s in S])
    site_id = np.concatenate([s["site"] for s in S])
    X = np.concatenate([s["X"][:, chan] for s in S])
    K, C, h = len(codes), len(chan), PATCH // 2
    mu = np.nanmean(X[:, :, h, h], 0)
    sd = np.nanstd(X[:, :, h, h], 0)
    sd[(sd == 0) | ~np.isfinite(sd)] = 1.0
    X = np.nan_to_num((X - mu[None, :, None, None]) / sd[None, :, None, None], nan=0.0)
    Xt, yt = torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y).long()
    del X
    tag = f"{ds}_{fset}_{train_on}"
    mdir = OUT_DIR / "models" / ds / f"{fset}_{train_on}"
    mdir.mkdir(parents=True, exist_ok=True)
    print(f"\n========== {tag}: {C} predictors, {K} classes, {len(y):,} training pixels, {DEVICE} ==========")

    models, fold_ids = [], []
    oof = np.full(len(y), -1)
    oof_p = np.full(len(y), np.nan)
    oof_f = np.full(len(y), -1)
    for k in (RUN_FOLDS if RUN_FOLDS is not None else range(K_FOLDS)):
        va = np.where(fm[:, 0] == k)[0]
        clear = (fm != k).all(1)
        tr = np.where(clear & ~inner)[0]
        es = np.where(clear & inner)[0]
        if len(es) < 50:
            es = rng.choice(tr, max(1, len(tr) // 10), replace=False)
            tr = np.setdiff1d(tr, es)
        if not len(va) or not len(tr):
            print(f"    fold {k}: no validation or training pixels - skipped")
            continue
        print(f"    fold {k}: {len(tr):,} train / {len(es):,} early-stop / {len(va):,} held-out "
              f"({len(y) - len(tr) - len(es) - len(va):,} dropped as buffer)")
        mod = train_model(Xt, yt, tr, es, C, K, rng)
        _, P = predict_idx(mod, Xt, va)
        oof[va], oof_p[va], oof_f[va] = P.argmax(1), P.max(1), k
        torch.save(mod.state_dict(), mdir / f"fold{k}.pt")
        models.append(mod)
        fold_ids.append(k)
    if not models:
        raise RuntimeError("no fold trained")
    json.dump(dict(dataset=ds, predictors=pred, mu=mu.tolist(), sd=sd.tolist(), codes=codes.tolist(), names=names,
                   patch=PATCH, width=WIDTH, dropout=DROPOUT, folds=fold_ids, res=RES, trained_on=use,
                   feature_set=fset, class_field=CLASS_FIELD, common_pixels=COMMON_PIXELS, date=DATE),
              open(mdir / "meta.json", "w"), indent=1)

    rep = OUT_DIR / "reports"
    base = dict(dataset=ds, feature_set=fset, model=train_on, n_predictors=C, n_train=len(y), res_m=RES)

    def add(map_site, ev, r):
        rows.append({**base, "map_site": map_site, "evaluation": ev, "OA": r["OA"], "kappa": r["kappa"],
                     "macro_F1": r["macroF1"], "n_pixels": r["n"],
                     **{f"F1_{c}": v for c, v in zip(r["per"]["class"], r["per"]["F1"])}})

    recs = []
    for s in use:
        sel = site_id == site_names.index(s)
        smp = samples[s]
        xs, ys = smp["transform"] * (smp["rc"][:, 1] + 0.5, smp["rc"][:, 0] + 0.5)
        recs.append(pd.DataFrame(dict(site=s, feature_id=smp["fid"], row=smp["rc"][:, 0], col=smp["rc"][:, 1],
                                      x=xs, y=ys, fold=oof_f[sel], reference=[names[i] for i in y[sel]],
                                      cnn=[names[i] if i >= 0 else "" for i in oof[sel]], prob=oof_p[sel])))
    oof_df = pd.concat(recs)
    oof_df.to_csv(rep / f"oof_points_{tag}_{DATE}.csv", index=False)
    oof_store.setdefault((fset, train_on), {})[ds] = oof_df[["site", "row", "col", "reference", "cnn"]]

    done = oof >= 0
    cm = np.zeros((K, K), np.int64)
    np.add.at(cm, (y[done], oof[done]), 1)
    add("+".join(use), "1 CV held-out points",
        acc_report(cm, names, f"{tag}: CV out-of-fold, held-out training points", rep / f"confusion_{tag}_CV_{DATE}.csv"))
    if len(use) > 1:
        for s in use:
            sel = done & (site_id == site_names.index(s))
            cms = np.zeros((K, K), np.int64)
            np.add.at(cms, (y[sel], oof[sel]), 1)
            if cms.sum():
                add(s, "1 CV held-out points",
                    acc_report(cms, names, f"{tag}: CV out-of-fold, {s} points only",
                               rep / f"confusion_{s}_{tag}_CV_{DATE}.csv"))

    m = dict(models=models, folds=fold_ids, predictors=pred, chan=chan, mu=mu, sd=sd, codes=codes, names=names)
    return m, add


# =====================================================================
# MAIN
# =====================================================================
def main():
    global CLASSES
    list_only = "--list" in sys.argv
    for d in ("maps", "models", "reports"):
        (OUT_DIR / d).mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT_DIR / "reports" / f"log_{DATE}.txt")
    print(f"\n#### RaBET CNN, 3 data sets  {datetime.now():%Y-%m-%d %H:%M}  device={DEVICE}  res={RES} m ####")
    print("Data sets: " + ", ".join(f"{ds} ({DATASETS[ds]['dir']})" for ds in RUN_DATASETS))
    print(f"Work drive (temp, caches):              {WORK_DIR}  {free_gb(WORK_DIR):.1f} GB free")
    print(f"Outputs (feature stacks, models, maps): {OUT_DIR}  {free_gb(OUT_DIR):.1f} GB free")
    print(f"Shifted feature stacks looked for in:  {SHIFTED_DIR}" + ("" if PREFER_SHIFTED else "  (PREFER_SHIFTED = False)"))
    if free_gb(WORK_DIR) < 2:
        print("  WARNING: less than 2 GB free on the work drive")
    if str(OUT_DIR.resolve()).upper().startswith("C:"):
        print("  WARNING: OUT_DIR is on C: - set RABET_DATA_DIR (or OUT_DIR) to another drive")
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    resolve_sites()
    crs = pick_grid_crs()
    print(f"Grid CRS: {crs.to_string()}")
    site_names = list(SITES)
    geoms = {s: read_boundary(SITES[s]["boundary"], crs) for s in site_names}
    for s, g in geoms.items():
        print(f"Site {s}: {g.area / 1e4:.1f} ha")
    if list_only:
        list_inputs(crs, geoms)
        return

    # ---- training points + one class list for both sites (shared by all data sets)
    print("\n#### Training points ####")
    pts = {s: load_points(s, SITES[s], geoms[s], crs) for s in site_names}
    labs = set().union(*(set(p["label"]) for p in pts.values()))
    # map code = the Id in the points (CLASS_RENAME order: 1 Bareground, 2 Grass, 3 Mesquite, 4 Lotebush, 5 Shadow),
    # not alphabetical; every class in CLASS_RENAME keeps its code even if no site has it; other labels follow
    CLASSES = list(CLASS_RENAME.values()) + sorted(labs - set(CLASS_RENAME.values()))
    if len(CLASSES) > 254:
        raise RuntimeError("more than 254 classes")
    code_of = {n: i + 1 for i, n in enumerate(CLASSES)}
    for p in pts.values():
        p["code"] = p["label"].map(code_of)
    tab = pd.DataFrame({"code": range(1, len(CLASSES) + 1), "class": CLASSES,
                        **{f"n_features_{s}": [int((pts[s]["label"] == n).sum()) for n in CLASSES] for s in site_names}})
    tab.to_csv(OUT_DIR / "reports" / "classes.csv", index=False)
    print("  map codes:\n    " + tab.to_string(index=False).replace("\n", "\n    "))
    one = [s for s, p in pts.items() if p["label"].nunique() < 2]
    if one:
        print(f"  WARNING: only one class at {', '.join(one)} -> no {'/'.join(one)}-only model.")
        if len(one) == len(pts):
            print("  WARNING: every site has a single class, so in the POOLED model class = site.")
    for n in WOODY_CLASSES:
        if n not in CLASSES:
            print(f"WARNING: WOODY_CLASSES entry '{n}' is not a class in the points")
    labels = {s: site_labels(si, s, geoms[s], pts[s]) for si, s in enumerate(site_names)}

    # ---- 1-4. per data set: spectra, CHM, (PCA), indices, features
    feats, ready = {}, []
    for ds in RUN_DATASETS:
        try:
            feats[ds] = prepare_dataset(ds, geoms, crs, np.random.default_rng(SEED))
            ready.append(ds)
        except Exception as e:
            print(f"\n  !! {ds} skipped: {e}")
    if not ready:
        raise RuntimeError("no data set could be built (run with --list to see the inputs)")
    if len(ready) < len(RUN_DATASETS):
        print(f"\n  NOTE: running with {', '.join(ready)} only")

    # ---- 5. training samples (same pixels for every data set)
    print("\n#### 5. Training pixels ####")
    samples = build_samples(ready, feats, labels, site_names)

    # ---- 6-8. models, maps, validation
    rows, oof_store = [], {}
    summary = OUT_DIR / "reports" / f"summary_{DATE}.csv"
    rep = OUT_DIR / "reports"
    for ds in ready:
        (OUT_DIR / "maps" / ds).mkdir(parents=True, exist_ok=True)
        for fset in RUN_FEATURE_SETS:
            for train_on in TRAIN_ON:
                if train_on != "POOLED" and train_on not in samples[ds]:
                    continue
                try:
                    m, add = train_set(ds, fset, train_on, samples[ds], [x for x in site_names if x in samples[ds]],
                                       rows, oof_store)
                except Exception as e:
                    print(f"  !! {ds}/{fset}/{train_on} failed: {e}")
                    continue
                tag = f"{ds}_{fset}_{train_on}"
                trained_sites = site_names if train_on == "POOLED" else [train_on]
                for s in site_names:
                    if s not in feats[ds] or s not in samples[ds]:
                        print(f"\n    {ds} does not cover {s} - not mapped there")
                        continue
                    own = s in trained_sites
                    if not own and not CROSS_SITE:              # cross-site maps / transfer off
                        continue
                    cls_p = OUT_DIR / "maps" / ds / f"{s}_{fset}_{train_on}_class_{DATE}.tif"
                    prob_p = OUT_DIR / "maps" / ds / f"{s}_{fset}_{train_on}_prob_{DATE}.tif"
                    print(f"\n    mapping {s} with {tag} ...")
                    predict_site(m, feats[ds][s], geoms[s], cls_p, prob_p)
                    if not own:
                        smp = samples[ds][s]
                        known = np.isin(smp["y"], m["codes"])
                        if (~known).any():
                            miss = sorted({class_name(c) for c in smp["y"][~known]})
                            print(f"    {s} points of classes the model never saw (left out): {', '.join(miss)}")
                        if known.any():
                            P = ensemble_on_sample(m, smp)
                            yi = np.searchsorted(m["codes"], smp["y"][known])
                            cm = np.zeros((len(m["codes"]),) * 2, np.int64)
                            np.add.at(cm, (yi, P[known].argmax(1)), 1)
                            add(s, "2 cross-site transfer",
                                acc_report(cm, m["names"], f"{tag} -> {s}: cross-site transfer, {s} points",
                                           rep / f"confusion_{s}_{tag}_transfer_{DATE}.csv"))
                    if QUICKLOOK:
                        quicklook(cls_p, prob_p, samples[ds][s],
                                  OUT_DIR / "maps" / ds / f"{s}_{fset}_{train_on}_quicklook_{DATE}.png",
                                  f"{s} - {ds} - model {fset}_{train_on}" + ("" if own else " (cross-site)"))
                    print(f"    map -> {cls_p}")
                    pd.DataFrame(rows).to_csv(summary, index=False)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(summary, index=False)
        print("\n############ SUMMARY (OA vs training points) ############")
        print(df.pivot_table(index=["feature_set", "model", "map_site", "evaluation"], columns="dataset",
                             values="OA", aggfunc="first").round(3).to_string())
        print(f"\nSummary -> {summary}")
    if len(ready) > 1:
        compare_datasets(oof_store, rep / f"dataset_comparison_{DATE}.csv")


if __name__ == "__main__":
    main()
