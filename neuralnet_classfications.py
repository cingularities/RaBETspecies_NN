# -*- coding: utf-8 -*-
"""
RaBET crown classification with a ResNet  (step 2 of the crown workflow)
=========================================================================
Step 1 (srer_uav_crowns_labels.R) segmented shrub/tree crowns from the high-resolution UAV-LiDAR CHM
and matched the training points to them. This script:

  1. cuts an image chip around every sample, from the high-resolution UAV hyperspectral image and CHM
       - woody samples   : labelled crowns (Mesquite, Lotebush), chip centred on the crown
       - non-woody samples (INCLUDE_NONWOODY): Bareground / Grass points that are not inside a crown,
                           chip centred on the point
       - shadow samples   (INCLUDE_SHADOW): each site's OWN shadow training points (class 5), chip centred
                           on the point (e.g. training_SRER_grass_shadow_hyperspec.shp at SRG)
     chip = CHIP_PX x CHIP_PX pixels at CHIP_RES m (default 64 x 0.10 m = 6.4 m), channels:
       - reflectance at the 18 wavelengths of the Norton et al. (2022) species indices
       - the 12 species indices (NDVI, NDWI, PRI, PRI2, SWIRI, SAVI, CACTI, CACTI2, MTCI, CI, CAI, NDNI)
       - CHM height (and optionally a crown mask)
  2. trains a ResNet-18 (ImageNet weights, first layer adapted to the number of channels) per site,
     with spatial-block cross-validation (FOLD_BLOCK_M blocks, same idea as CNN_V2.py)
  3. on the SAME chips, folds, normalisation, augmentation and early stopping it also trains
       - a plain CNN (CNN_CLASSIFIER: 4 conv blocks, no pretrained weights), and
       - a Random Forest on the values AT THE TRAINING POINT (RF_FEATURES = "point": every channel at the point's
         location - for a crown sample, the training point that labelled the crown), like the pixel RF,
     so the three classifiers differ only in the classifier; every pair is compared on the same held-out
     samples with an exact McNemar test
  4. classifies every segmented crown with the fold-model ensemble -> crowns_pred_<site>_<model>.gpkg

Data sets (DATASETS):
  UAV_hyperspec : chips from the UAV hyperspectral + UAV CHM (above)
  UAV_multispec, NAIP_3DEP, NEON_2022 (STACK_DATASETS): chips from the 1 m feature stacks CNN_V2.py builds
                  (OUT_DIR/<data set>/<site>/features_1m.tif - the SAME layers the CNN and RF use).
                  A 64 x 0.10 m chip holds ~6 x 6 of their 1 m pixels (each repeated 10 x 10).
                  A data set without a stack at a site (NAIP_3DEP at SRM) is left out at that site only.
  With COMMON_SAMPLES every data set uses the same samples (valid in all of them) and the same folds;
  the data sets are compared on the same held-out samples (McNemar) -> reports/dataset_comparison_crowns.csv

Settings, class names, site paths and the species-index definitions are taken from CNN_V2.py, which
must be in the same folder, so both scripts always use the same classes and indices.

Run:   python rabet_crown_resnet.py
       python rabet_crown_resnet.py --chips-only     (cut and cache the chips, report counts, stop)
       python rabet_crown_resnet.py --map-only       (map every crown with the saved fold models, no training)
       python rabet_crown_resnet.py --map-only --map-site SRM   (only that site)
       python ResNet_V1.py --map-only     (raster maps from the saved fold models, no training)
       python ResNet_V1.py --plot-only    (only the comparison figure, from the maps already written:
                                           maps/<site>_classifier_comparison.png / .pdf)
"""
import os
import sys
import warnings
import json
import math
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ---- WORK DRIVE: everything big or temporary goes here, NOT on C: (C: is full) ----
#   temp files (Python, GDAL), the ImageNet weights download (torch cache) and the chip caches
#   (the 0.10 m hyperspectral stack is ~1 GB per site). Set before torch / GDAL are imported.
WORK_DIR = os.environ.get("RABET_WORK_DIR", r"\\snre-gaea\projects\RaBET\RaBET_NN\RaBET_work")   # <-- work folder on gaea
_CANDIDATES = [WORK_DIR] if WORK_DIR else []
_CANDIDATES += [r"//snre-gaea/projects/RaBET/RaBET_work",                 # local drive, if this computer has it
                str(HERE.parent / "RaBET_work"),                  # next to the code folder (e.g. on \\snre-gaea\projects)
                str(Path(os.environ.get("RABET_DATA_DIR", r"//snre-gaea/projects/RaBET/RaBET_NN/data")).parent / "RaBET_work"),
                r"E:/RaBET_work",
                str(Path.home() / "RaBET_work")]                  # last resort (C:, which is nearly full)
WORK_DIR, _errs = None, []
for _c in _CANDIDATES:
    try:
        for _d in ("tmp", "torch", "crown_resnet_chips"):
            (Path(_c) / _d).mkdir(parents=True, exist_ok=True)
        _t = Path(_c) / "tmp" / ".write_test"               # make sure we can actually write there
        _t.write_text("ok"); _t.unlink()
        WORK_DIR = Path(_c)
        break
    except OSError as _e:
        _errs.append(f"  {_c}: {_e}")
if WORK_DIR is None:
    sys.exit("No writable work folder found:\n" + "\n".join(_errs) + "\nSet RABET_WORK_DIR (or WORK_DIR at the "
             "top of this script) to a folder you can write to on a drive with free space.")
for _k in ("TMP", "TEMP", "TMPDIR", "CPL_TMPDIR"):
    os.environ[_k] = str(WORK_DIR / "tmp")
os.environ["TORCH_HOME"] = str(WORK_DIR / "torch")
import tempfile                # noqa: E402
tempfile.tempdir = str(WORK_DIR / "tmp")
CHIP_DIR = WORK_DIR / "crown_resnet_chips"

import CNN_V2 as base         # noqa: E402  (paths, classes, SPECIES_INDICES, wavelength readers)

import numpy as np             # noqa: E402
import pandas as pd            # noqa: E402
import geopandas as gpd        # noqa: E402
import rasterio                # noqa: E402
from rasterio import features  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.windows import Window, from_bounds  # noqa: E402
from affine import Affine      # noqa: E402
import torch                   # noqa: E402
import torch.nn as nn          # noqa: E402
import torch.nn.functional as F  # noqa: E402

# =====================================================================
# CONFIG  (<-- = check / set these)
# =====================================================================
CROWN_DIR = base.DATA_DIR / "SRER_UAV" / "crowns"          # <-- output folder of srer_uav_crowns_labels.R
# where else crowns_<site>.gpkg may be (first folder that has it wins; set RABET_CROWN_DIR to point at it directly)
CROWN_DIRS = [Path(p) for p in [os.environ.get("RABET_CROWN_DIR", ""),
                                 str(CROWN_DIR),
                                 r"D:/projects/RaBET/RaBET_NN/data/SRER_UAV/crowns",
                                 r"//snre-gaea/projects/RaBET/RaBET_NN/data/SRER_UAV/crowns",
                                 r"D:/projects/RaBET/RaBET_NN/data/classification/crowns",
                                 r"//snre-gaea/projects/RaBET/RaBET_NN/data/classification/crowns"] if p]
CROWN_SEARCH_ROOTS = [base.DATA_DIR / "SRER_UAV", Path(r"D:/projects/RaBET/RaBET_NN/data/SRER_UAV")]
OUT_DIR   = base.DATA_DIR / "SRER_UAV" / "crown_resnet"
# ---- unit and resolution ----
#   "1m"   : every data set - the hyperspectral too - is read from its 1 m feature stack (the same stacks the pixel RF
#            and CNN use) and every sample is a 1 m training pixel (the pixel under a training point), so the ResNet,
#            CNN and RF here are directly comparable with each other and with the 1 m pixel classifications
#   "crown": 0.1 m chips centred on segmented crowns / points (the earlier crown workflow)
MODE     = os.environ.get("RABET_RESNET_MODE", "1m")      # <--
PIXEL_1M = MODE == "1m"
if PIXEL_1M:
    OUT_DIR = base.DATA_DIR / "SRER_UAV" / "resnet_1m"   # separate outputs, the crown results stay where they are
SITE_LIST = list(base.SITES)                               # SRG, SRM
HS        = {s: base.hs_site(s) for s in SITE_LIST}        # hyperspectral + CHM paths (same as CNN_V2.py)

# ---- data sets ----
NEON_DS        = getattr(base, "NEON_DS", "NEON_2022")   # NEON data set name (NEON_YEAR in CNN_V2.py)
# data sets read from the feature stacks CNN_V2.py builds (OUT_DIR/<data set>/<site>/features_1m.tif: bands /
# indices + CHM at 1 m) - the SAME layers the CNN and the RF use. A 64 x 0.10 m chip holds ~6 x 6 of their pixels.
STACK_DATASETS = ["UAV_multispec", "NAIP_3DEP", NEON_DS]  # <-- run CNN_V2.py with these in RUN_DATASETS first
DATASETS       = ["UAV_hyperspec"] + STACK_DATASETS      # <-- data sets to classify the crowns with
if PIXEL_1M:                  # the hyperspectral is read from its 1 m stack too (the one the pixel RF / CNN use)
    STACK_DATASETS = ["UAV_hyperspec"] + STACK_DATASETS
COMMON_SAMPLES = True         # same samples for every data set that covers a site (chip centre has data in all)
# shifted stacks: <SHIFTED_DIR>/<data set>/<site>/features_1m_shifted.tif is used instead of features_1m.tif
# wherever it exists (read as it is, nothing is copied). Its unnamed layers (Band_1, Band_2, ...) get the names
# of the unshifted features_1m.tif of the same data set + site (same layers, same order).
SHIFTED_DIR    = Path(os.environ.get("RABET_SHIFTED_DIR", str(getattr(base, "SHIFTED_DIR",
                      r"D:/projects/RaBET/RaBET_NN/data/classification"))))                 # <--
PREFER_SHIFTED = True         # False = always the unshifted features_1m.tif
_RTAG = f"{getattr(base, 'RES', 1.0):g}m"
FEATURE_PREFIXES = ("pc_", "b_", "wl_", "idx_", "chm")


STACK_ADD_CHM  = True         # add the data set's ACTUAL CHM raster (its own LiDAR CHM file, averaged to CHM_RES) as a
                              # channel "chm" to the stack data sets, next to the 1 m chm_mean / chm_max / ... metrics
                              # (UAV_multispec: its UAV-LiDAR CHM; NAIP_3DEP: the 3DEP CHM; NEON: the NEON CHM tiles)
CHM_RES        = 1.0          # m: the actual CHM is averaged to this (1 m = the stack grid); the chips repeat each
                              # 1 m value 10 x 10, like the other stack layers
if PIXEL_1M:
    STACK_ADD_CHM = False     # 1 m: the stacks' own CHM metrics only - the same inputs as the pixel RF and CNN
CROSS_SITE     = False        # True = also test each site's model on the other site's samples
MIN_SITE_DATA  = 0.05         # a data set with data at < 5% of a site's samples is left out THERE (NAIP_3DEP at
                              # SRM), so it does not empty the common samples of the other data sets


def _exists(p):
    try:
        return Path(p).exists()
    except OSError:                 # e.g. access denied on D: from this computer
        return False


def stack_path(ds, site):
    """The feature stack a data set uses at a site: the shifted one if there is one, else features_1m.tif."""
    if PREFER_SHIFTED:
        for d in dict.fromkeys([Path(SHIFTED_DIR), Path(base.OUT_DIR)]):
            p = d / ds / site / f"features_{_RTAG}_shifted.tif"
            if _exists(p):
                return p
    return Path(base.OUT_DIR) / ds / site / f"features_{_RTAG}.tif"


def stack_names(ds, site, path):
    """Layer names of a stack (for an unnamed shifted stack: those of its unshifted features_1m.tif), or None."""
    with rasterio.open(path) as src:
        nm, n = list(src.descriptions), src.count
    if any(x and x.startswith(FEATURE_PREFIXES) for x in nm):
        return nm
    got = unshifted_names(ds, site, path, n)
    return got[0] if got else None


def matching_stack(ds, site, want):
    """An unshifted features_1m*.tif of this data set + site with exactly the layers 'want', or None."""
    dirs = [Path(SHIFTED_DIR) / ds / site, Path(base.OUT_DIR) / ds / site,
            *[Path(d) / ds / site for d in getattr(base, "RF_STACK_DIRS", [])]]
    for d in dict.fromkeys(dirs):
        if not _exists(d):
            continue
        for f in sorted(d.glob(f"features_{_RTAG}*.tif")):
            if "shifted" in f.name.lower():
                continue
            try:
                with rasterio.open(f) as src:
                    if list(src.descriptions) == want:
                        return f
            except Exception:
                pass
    return None


def pick_stacks():
    """At a site without a shifted stack, use the unshifted stack with the SAME layers as the shifted one at the
    other site (e.g. the PCA stack, not the species stack), so one model works at both sites."""
    for ds in STACK_DATASETS:
        paths = STACK_FEATURES[ds]
        sh = {s: p for s, p in paths.items() if Path(p).name.endswith("_shifted.tif")}
        if not sh or len(sh) == len(paths):
            continue
        s0 = next(iter(sh))
        want = stack_names(ds, s0, sh[s0])
        if not want:
            continue
        for s in paths:
            if s in sh:
                continue
            m = matching_stack(ds, s, want)
            if m is not None:
                paths[s] = m
                log(f"  [{s}] {ds}: no shifted stack here - using the unshifted stack with the same {len(want)} "
                    f"layers: {m}")
            else:
                log(f"  WARNING [{s}] {ds}: no shifted stack here and no unshifted stack with the same layers as "
                    f"{sh[s0].name} at {s0} - {paths[s]} is used (if its layers differ, {ds} is left out at {s})")


def unshifted_names(ds, site, shifted, n):
    """Layer names of the unshifted features_1m.tif (next to the shifted file first, then base.OUT_DIR)
    when it has the same n layers - or None."""
    for d in dict.fromkeys([Path(shifted).parent, Path(SHIFTED_DIR) / ds / site, Path(base.OUT_DIR) / ds / site]):
        p = d / f"features_{_RTAG}.tif"
        if not _exists(p):
            continue
        with rasterio.open(p) as src:
            nm = list(src.descriptions)
        if src.count == n and any(x and x.startswith(FEATURE_PREFIXES) for x in nm):
            return nm, p
    return None


STACK_FEATURES = {ds: {s: stack_path(ds, s) for s in SITE_LIST} for ds in STACK_DATASETS}

WOODY_CLASSES    = ["Mesquite", "Lotebush"]
WOODY_POINTS     = True       # a woody class (e.g. Lotebush) with fewer than MIN_PER_CLASS labelled crowns at a site is
                              # learned from its training points instead (chip centred on each point)
INCLUDE_NONWOODY = True       # also learn Bareground / Grass from chips centred on those points
SHADOW_CLASS     = getattr(base, "SHADOW_CLASS", "Shadow")   # class 5
INCLUDE_SHADOW   = True       # add each site's OWN shadow training points (CNN_V2.SITES[site]["shadow_points"], or
                              # <points file name>_shadow*.shp) as point samples; a site without one has no Shadow

# ---- chips ----
CHIP_RES   = 0.10             # m per chip pixel (the hyperspectral is averaged to this)
CHIP_PX    = 64               # chip size in pixels (64 x 0.10 m = 6.4 m)
SHIFT_PX   = 6                # random shift for augmentation (chips are cut CHIP_PX + 2 * SHIFT_PX wide)
HALF_BW    = 5.0              # nm: source bands within +-HALF_BW of a wavelength are averaged
CHANNELS   = "both"           # "bands" (18 wavelengths) | "indices" (12 indices) | "both"
USE_CHM    = True
USE_MASK   = False            # crown-mask channel. Off by default: non-woody chips have no crown, so a mask
                              # would let the network tell woody from non-woody without looking at the data
MIN_VALID  = 0.5              # drop a sample when less than this share of the central 1 m has spectra
                              # (SRG hyperspectral covers only part of the site)

# ---- model / training ----
PRETRAINED = True             # ImageNet weights for ResNet-18 (downloaded once by torchvision)
SMALL_STEM = False            # True = 3x3 stride-1 first layer, no max-pool (keeps more detail, 16x slower)
if PIXEL_1M:                  # 1 m: a 17 x 17 m patch of 1 m pixels around each training pixel (the pixel CNN of
    CHIP_RES, CHIP_PX, SHIFT_PX, SMALL_STEM = 1.0, 17, 1, True     # CNN_V2.py sees 9 x 9); small first layer
EPOCHS     = 60
BATCH      = 32
LR         = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT    = 0.3
PATIENCE   = 12               # early stopping on the inner validation blocks
K_FOLDS    = 5
FOLD_BLOCK_M = 25.0           # spatial blocks for CV (m)
INNER_VAL  = 0.2              # share of training blocks held out for early stopping
SEED       = 42
TRAIN_ON   = ["SRG", "SRM"]   # one model per site; add "POOLED" for one model on both
MIN_PER_CLASS = 5             # classes with fewer samples than this at a site are left out (with a warning)

CNN_CLASSIFIER = True         # also train a plain CNN on the same chips (same training loop as the ResNet)
CNN_WIDTHS     = (32, 64, 128, 256)   # channels of its 4 conv blocks (2 x 3x3 conv + BN + ReLU, then 2x2 max-pool)
RF_BASELINE  = True
RF_FEATURES  = "point"        # "point": the value of every channel at the training point itself (mean of the 0.1 m
                              #          cells within RF_POINT_RADIUS_M of it), like the pixel RF on the training points
                              # "disc":  mean / sd of every channel within RF_RADIUS_M of the chip centre (old)
RF_POINT_RADIUS_M = 0.15      # 0.15 m = the 3 x 3 chip cells (0.3 m) around the point
if PIXEL_1M:
    RF_POINT_RADIUS_M = 0.0   # 1 m: the training pixel's own values, exactly what the pixel RF sees
RF_RADIUS_M  = 1.0            # only for RF_FEATURES = "disc"
RF_TREES     = 500

MAP_ALL_CROWNS = not PIXEL_1M          # crown maps (.gpkg, one class per segmented crown), alongside the raster map below
MAP_CROWNS_CNN = True         # ... and the CNN class (cnn_class)
MAP_CROWNS_RF  = True         # also classify every crown with the Random Forest baseline (same folds, same chips):
                              # the crown .gpkg then has the ResNet class (pred_class) AND the RF class (rf_class)
MAP_RASTER     = True         # wall-to-wall raster map: every RASTER_RES cell of the site boundary is classified from
                              # the chip centred on it -> maps/<site>_<model>_class.tif, _prob.tif, _shadow_mask.tif
RASTER_RES     = 1.0          # m; 1 m = the RF / CNN map grid (same CRS and boundary as CNN_V2.py)
RASTER_METHODS = ["ResNet", "CNN", "RF"]   # <-- classifiers to map (one pass over the image; the RF is fast, the
                                           #     CNN adds about as much time as the ResNet)
RASTER_SITES   = ["SRG"]      # <-- sites to map (None = every site); a site takes ~1-3 h per data set on a CPU
RASTER_TTA     = False        # average over the 4 rotations when mapping (4x slower; the CV accuracies used it)
RASTER_TILE    = 64 if PIXEL_1M else 16           # cells per tile side read at once (memory: about 16 x 16 chips)
MAP_BATCH      = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NONWOODY_CLASSES = [c for c in base.CLASS_RENAME.values() if c not in WOODY_CLASSES]


# =====================================================================
# helpers
# =====================================================================
def log(*a):
    print(*a, flush=True)


def chip_file(name):
    """Chip cache path on the work drive. A cache cut by an earlier run in OUT_DIR/chips is still used
    (move it to CHIP_DIR to free that space), so nothing has to be cut again."""
    new, old = CHIP_DIR / name, OUT_DIR / "chips" / name
    return old if (old.exists() and not new.exists()) else new


def free_gb(p):
    import shutil
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 1e9
    except OSError:
        return float("nan")


def species_wavelengths():
    return sorted({w for _, wls, _ in base.SPECIES_INDICES for w in wls})


class HSImage:
    """High-resolution hyperspectral image of one site: band groups for the 18 wavelengths + scale."""

    def __init__(self, site):
        cfg = HS[site]
        p = next((Path(f) for f in cfg["hyperspectral"] if Path(f).exists()), None)
        if p is None:
            raise FileNotFoundError(f"[{site}] hyperspectral file not found: {cfg['hyperspectral']}")
        log(f"  [{site}] opening {p} ...")
        self.path, self.src = p, rasterio.open(p)
        log(f"  [{site}] {self.src.width} x {self.src.height} px, {self.src.count} bands; reading wavelengths ...")
        wl = base.wavelengths_from_file(self.src, p)
        if wl is None:
            wl = base.wavelengths_from_r_combined(cfg, self.src.count)
        if wl is None:
            raise ValueError(f"[{site}] no wavelengths for {p.name}")
        self.wl = np.asarray(wl, float)
        self.targets = species_wavelengths()
        self.groups = []
        for t in self.targets:
            j = np.where(np.abs(self.wl - t) <= HALF_BW)[0]
            if not len(j):
                k = int(np.argmin(np.abs(self.wl - t)))
                if abs(self.wl[k] - t) > 2 * HALF_BW:
                    raise ValueError(f"[{site}] no band within {2 * HALF_BW} nm of {t} nm")
                j = np.array([k])
            self.groups.append(j + 1)                       # 1-based band numbers
        self.bands = sorted({int(b) for g in self.groups for b in g})
        self.pos = {b: i for i, b in enumerate(self.bands)}
        log(f"  [{site}] {p.name}: {self.src.count} bands {self.wl.min():.0f}-{self.wl.max():.0f} nm, "
            f"{abs(self.src.transform.a):.3f} m; {len(self.bands)} bands needed for {len(self.targets)} wavelengths")
        # the 4-7 cm, 294-band image is far too slow to read chip by chip over the network (every tile holds
        # all bands). It is read ONCE, tile by tile, into a local CHIP_RES stack of the 18 wavelengths.
        self.local_path = chip_file(f"hs_{site}_{CHIP_RES:g}m_{len(self.targets)}wl.tif")
        if not self.local_path.exists() or base.REBUILD:
            self._build_local(site)
        self.local = rasterio.open(self.local_path)
        self.scale = self._scale()
        log(f"  [{site}] local stack {self.local_path.name}: {self.local.width} x {self.local.height} px; "
            f"reflectance scale x{self.scale:g}")

    def _build_local(self, site):
        src, res = self.src, CHIP_RES
        L, B, R, T = src.bounds
        W, H = int(math.ceil((R - L) / res)), int(math.ceil((T - B) / res))
        tr = Affine(res, 0, L, 0, -res, T)
        prof = dict(driver="GTiff", width=W, height=H, count=len(self.targets), dtype="float32", crs=src.crs,
                    transform=tr, nodata=np.nan, tiled=True, blockxsize=256, blockysize=256, compress="deflate",
                    interleave="band", BIGTIFF="IF_SAFER")
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.local_path.with_suffix(".partial.tif")
        n = 512
        jobs = [(r0, c0) for r0 in range(0, H, n) for c0 in range(0, W, n)]
        log(f"  [{site}] building the local {res:g} m stack ({W} x {H} px, {len(jobs)} tiles) - "
            f"reads the hyperspectral image once; this is the slow step ...")
        t0 = time.time()
        with rasterio.open(tmp, "w", **prof) as dst:
            for k, (r0, c0) in enumerate(jobs):
                nr, nc = min(n, H - r0), min(n, W - c0)
                x0, y1 = L + c0 * res, T - r0 * res
                win = from_bounds(x0, y1 - nr * res, x0 + nc * res, y1, src.transform)
                with np.errstate(all="ignore"):
                    a = src.read(self.bands, window=win, out_shape=(len(self.bands), nr, nc),
                                 resampling=Resampling.average, boundless=False).astype(np.float32)
                bad = ~np.isfinite(a) | (a == 0)
                if src.nodata is not None and np.isfinite(src.nodata):
                    bad |= a == src.nodata
                a[bad] = np.nan
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out = np.stack([np.nanmean(a[[self.pos[int(b)] for b in g]], 0) for g in self.groups])
                dst.write(out.astype(np.float32), window=Window(c0, r0, nc, nr))
                if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                    el = time.time() - t0
                    log(f"    tile {k + 1}/{len(jobs)}, {el / 60:.1f} min so far, "
                        f"~{el / (k + 1) * (len(jobs) - k - 1) / 60:.0f} min to go")
            dst.descriptions = tuple(f"wl_{t:g}" for t in self.targets)
        os.replace(tmp, self.local_path)

    def _scale(self):
        k = int(np.argmin(np.abs(np.array(self.targets) - 850))) + 1
        f = max(1, int(max(self.local.height, self.local.width) / 1000))
        a = self.local.read(k, out_shape=(max(1, self.local.height // f), max(1, self.local.width // f)))
        a = a[np.isfinite(a) & (a > 0)]
        if not len(a):
            return 1.0
        med = float(np.median(a))
        return 1.0 if med <= 1.5 else (0.01 if med <= 150 else 1e-4)

    def chip(self, cx, cy, npx, res):
        """-> (18, npx, npx) reflectance, NaN where there are no data."""
        a = read_chip(self.local, list(range(1, len(self.targets) + 1)), cx, cy, npx, res, zero_is_nodata=True)
        return (a * self.scale).astype(np.float32)


def read_chip(src, bands, cx, cy, npx, res, zero_is_nodata=False):
    half = npx * res / 2
    # read only the part of the chip inside the image (no boundless/VRT read: much faster over the network),
    # then place it in a NaN chip
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    L, B, R, T = src.bounds
    ix0, ix1, iy0, iy1 = max(x0, L), min(x1, R), max(y0, B), min(y1, T)
    a = np.full((len(bands), npx, npx), np.nan, np.float32)
    c0, c1 = int(round((ix0 - x0) / res)), int(round((ix1 - x0) / res))
    r0, r1 = int(round((y1 - iy1) / res)), int(round((y1 - iy0) / res))
    if c1 <= c0 or r1 <= r0:
        return a
    win = from_bounds(x0 + c0 * res, y1 - r1 * res, x0 + c1 * res, y1 - r0 * res, src.transform)
    with np.errstate(all="ignore"):
        a[:, r0:r1, c0:c1] = src.read(bands, window=win, out_shape=(len(bands), r1 - r0, c1 - c0),
                                      resampling=Resampling.average).astype(np.float32)
    nod = src.nodata
    bad = ~np.isfinite(a)
    if nod is not None and np.isfinite(nod):
        bad |= a == nod
    if zero_is_nodata:
        bad |= a == 0
    a[bad] = np.nan
    return a


def chip_transform(cx, cy, npx, res):
    half = npx * res / 2
    return Affine(res, 0, cx - half, 0, -res, cy + half)


def channel_names():
    names = []
    if CHANNELS in ("bands", "both"):
        names += [f"wl_{t:g}" for t in species_wavelengths()]
    if CHANNELS in ("indices", "both"):
        names += [f"idx_{n}" for n, _, _ in base.SPECIES_INDICES]
    if USE_CHM:
        names.append("chm")
    if USE_MASK:
        names.append("crown_mask")
    return names


def make_chip(hs, chm_src, cx, cy, geom=None, npx=None):
    npx = npx or CHIP_PX + 2 * SHIFT_PX
    refl = hs.chip(cx, cy, npx, CHIP_RES)
    parts = []
    if CHANNELS in ("bands", "both"):
        parts.append(refl)
    if CHANNELS in ("indices", "both"):
        r = {t: refl[k].astype(np.float64) for k, t in enumerate(hs.targets)}
        with np.errstate(all="ignore"):
            ix = [np.clip(np.where(np.isfinite(v := fn(r)), v, np.nan), -base.IDX_CLIP, base.IDX_CLIP)
                  for _, _, fn in base.SPECIES_INDICES]
        parts.append(np.stack(ix).astype(np.float32))
    if USE_CHM:
        h = read_chip(chm_src, [1], cx, cy, npx, CHIP_RES)
        parts.append(np.clip(h, 0, None))
    if USE_MASK:
        m = np.zeros((1, npx, npx), np.float32)
        if geom is not None:
            m[0] = features.rasterize([(geom, 1)], out_shape=(npx, npx),
                                      transform=chip_transform(cx, cy, npx, CHIP_RES), fill=0)
        parts.append(m)
    return np.concatenate(parts).astype(np.float32), refl


def centre_valid(refl):
    """Share of the central 1 m with spectra."""
    npx = refl.shape[1]
    c = npx // 2
    if CHIP_RES >= 0.75:                         # 1 m chips: the training pixel itself
        return float(np.isfinite(refl[:, c, c]).all())
    k = max(1, int(round(0.5 / CHIP_RES)))
    return float(np.isfinite(refl[:, c - k:c + k, c - k:c + k]).all(0).mean())


def chm_path(site):
    p = next((Path(f) for f in HS[site]["chm"] if Path(f).exists()), None)
    if p is None:
        raise FileNotFoundError(f"[{site}] CHM not found: {HS[site]['chm']}")
    return p


def chm_sources(ds, site, crs, geom):
    """The data set's own CHM file(s), found the way CNN_V2.py finds them: (path, band) list."""
    cfg = base.DATASETS.get(ds, {})
    if cfg.get("mode") == "bands":
        inp = base.discover(ds, cfg, site, geom, crs, verbose=False)
        return [(Path(f), int(b)) for f, b in inp["chm"]]
    if cfg.get("mode") == "tiffs":
        return [(Path(i["path"]), 1) for i in base.tiff_inventory(cfg) if i["var"] == "CHM"]
    return []


def local_chm(ds, site, crs):
    """The actual CHM of a data set over the site, averaged to CHM_RES (1 m), written once to the work drive."""
    path = chip_file(f"chm_{ds}_{site}_{CHM_RES:g}m.tif")
    if path.exists() and not base.REBUILD:
        return path
    geom = site_boundary(site, crs)
    srcs = chm_sources(ds, site, crs, geom)
    if not srcs:
        raise FileNotFoundError("no CHM file found")
    from rasterio.warp import transform_bounds
    res, pad = CHM_RES, (CHIP_PX + 2 * SHIFT_PX) * CHIP_RES
    L, B, R_, T_ = geom.bounds
    L, B = math.floor((L - pad) / res) * res, math.floor((B - pad) / res) * res
    R_, T_ = math.ceil((R_ + pad) / res) * res, math.ceil((T_ + pad) / res) * res
    W, H = int(round((R_ - L) / res)), int(round((T_ - B) / res))
    tr = Affine(res, 0, L, 0, -res, T_)
    vrts = []
    for f, b in srcs:
        src = rasterio.open(f)
        try:
            l, bo, r, t = transform_bounds(src.crs, crs, *src.bounds)
        except Exception:
            continue
        if r < L or l > R_ or t < B or bo > T_:
            continue                                         # tile does not touch the site
        nod = src.nodata if src.nodata is not None else -9999
        vrts.append((base.aligned_vrt(src, crs, tr, H, W, nod), b))
    if not vrts:
        raise FileNotFoundError(f"none of the {len(srcs)} CHM files covers the site")
    out = np.full((H, W), np.nan, np.float32)
    for v, b in vrts:                                        # first file with data wins (tiles)
        a = v.read(b).astype(np.float32)
        bad = ~np.isfinite(a) | (a <= -9990)
        if v.nodata is not None and np.isfinite(v.nodata):
            bad |= a == v.nodata
        a[bad] = np.nan
        out = np.where(np.isfinite(out), out, a)
    out = np.clip(out, 0, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=1, dtype="float32", crs=crs, transform=tr,
                       nodata=np.nan, tiled=True, blockxsize=256, blockysize=256, compress="deflate") as d:
        d.write(out, 1)
        d.descriptions = ("chm",)
    log(f"  [{site}] {ds}: actual CHM from {', '.join(str(f) for f, _ in srcs[:3])}{' ...' if len(srcs) > 3 else ''} "
        f"-> {path.name} ({100 * np.isfinite(out).mean():.0f}% with data)")
    return path


class StackImage:
    """1 m feature stack of a data set at a site (built by CNN_V2.py: multispectral / NAIP bands + indices + CHM,
    or NEON indices + CHM); chips are cut on the CHIP_RES chip grid."""

    def __init__(self, ds, site, crs):
        self.path = Path(STACK_FEATURES[ds][site])
        if not self.path.exists():
            raise FileNotFoundError(f"[{site}] {ds} stack not found: {self.path} - run CNN_V2.py with "
                                    f"'{ds}' in RUN_DATASETS first")
        self.src = rasterio.open(self.path)
        self.names = [d if d else f"neon_b{i + 1}" for i, d in enumerate(self.src.descriptions)]
        self.shifted = self.path.name.endswith("_shifted.tif")
        if not any(n.startswith(FEATURE_PREFIXES) for n in self.names):     # e.g. Band_1, Band_2, ... (shifted)
            got = unshifted_names(ds, site, self.path, self.src.count)
            if got is None:
                raise ValueError(f"[{site}] {ds}: {self.path} has no layer names ({', '.join(self.names[:3])}, ...) "
                                 f"and no unshifted features_{_RTAG}.tif with the same {self.src.count} layers was "
                                 f"found to take them from")
            self.names = got[0]
            log(f"  [{site}] {ds}: {self.path.name} has no layer names - taking the {len(self.names)} names of {got[1]}")
        self.tf = None
        if self.src.crs != crs:
            from pyproj import Transformer
            self.tf = Transformer.from_crs(crs, self.src.crs, always_xy=True)
        self.chm = None
        if STACK_ADD_CHM:
            try:
                self.chm = rasterio.open(local_chm(ds, site, crs))
            except Exception as e:
                log(f"  WARNING [{site}] {ds}: actual CHM not added ({e}) - only the stack's CHM metrics are used")
        log(f"  [{site}] {ds} stack {self.path}: {len(self.names)} layers ({', '.join(self.names)}), "
            f"{abs(self.src.transform.a):.2f} m")

    def channel_names(self):
        return self.names + (["chm"] if self.chm is not None else []) + (["crown_mask"] if USE_MASK else [])

    def chip(self, cx, cy, geom=None, npx=None):
        npx = npx or CHIP_PX + 2 * SHIFT_PX
        x, y = self.tf.transform(cx, cy) if self.tf is not None else (cx, cy)
        a = read_chip(self.src, list(range(1, self.src.count + 1)), x, y, npx, CHIP_RES)
        for i, n in enumerate(self.names):
            if n.startswith("chm"):
                a[i] = np.clip(a[i], 0, None)
        parts = [a]
        if self.chm is not None:                      # the actual CHM at CHIP_RES (site CRS = cx, cy)
            parts.append(np.clip(read_chip(self.chm, [1], cx, cy, npx, CHIP_RES), 0, None))
        if USE_MASK:
            m = np.zeros((1, npx, npx), np.float32)
            if geom is not None:
                m[0] = features.rasterize([(geom, 1)], out_shape=(npx, npx),
                                          transform=chip_transform(cx, cy, npx, CHIP_RES), fill=0)
            parts.append(m)
        return np.concatenate(parts).astype(np.float32), a


def uav_maker(hs, chm_src):
    def make(x, y, geom):
        c, refl = make_chip(hs, chm_src, x, y, geom)
        return c, centre_valid(refl) >= MIN_VALID
    return make


def stack_maker(neon):
    def make(x, y, geom):
        c, a = neon.chip(x, y, geom)
        return c, centre_valid(a) >= MIN_VALID
    return make


def uav_tiler(hs, chm_src):
    """(cx, cy, npx) -> (channels, reflectance) of an npx x npx area: one read for a whole tile of chips."""
    return lambda cx, cy, npx: make_chip(hs, chm_src, cx, cy, None, npx)


def stack_tiler(st):
    return lambda cx, cy, npx: st.chip(cx, cy, None, npx)


def model_tag(ds, train_on):
    # UAV keeps the old names, so models saved by earlier runs still load with --map-only
    return f"resnet18_{train_on}" if ds == "UAV_hyperspec" else f"resnet18_{ds}_{train_on}"


# =====================================================================
# 1. samples + chips
# =====================================================================
_CROWN_FILES = {}


def find_crowns(site):
    """crowns_<site>.gpkg from srer_uav_crowns_labels.R: the CROWN_DIRS first, then a search (3 levels) under
    CROWN_SEARCH_ROOTS. Nothing is written or copied."""
    if site in _CROWN_FILES:
        return _CROWN_FILES[site]
    name = f"crowns_{site}.gpkg"
    hit = next((d / name for d in CROWN_DIRS if _exists(d / name)), None)
    if hit is None:
        for root in CROWN_SEARCH_ROOTS:
            if not _exists(root):
                continue
            for pat in (name, f"*/{name}", f"*/*/{name}", f"*/*/*/{name}"):
                try:
                    found = sorted(root.glob(pat))
                except OSError:
                    found = []
                if found:
                    hit = found[0]
                    break
            if hit is not None:
                break
    if hit is None:
        looked = "\n    ".join(str(d) for d in CROWN_DIRS) + "\n    (and 3 folder levels under " + \
                 ", ".join(str(r) for r in CROWN_SEARCH_ROOTS) + ")"
        raise FileNotFoundError(
            f"{name} not found. Looked in:\n    {looked}\n"
            f"  The ResNet classifies the crowns segmented by srer_uav_crowns_labels.R - run that script first "
            f"(it writes crowns_SRG.gpkg / crowns_SRM.gpkg with layers 'crowns' and 'points'), or, if the files are "
            f"somewhere else, set RABET_CROWN_DIR to that folder:  set RABET_CROWN_DIR=D:\\path\\to\\crowns")
    log(f"  [{site}] crowns: {hit}")
    _CROWN_FILES[site] = hit
    return hit


def load_site(site):
    gpkg = find_crowns(site)
    crowns = gpd.read_file(gpkg, layer="crowns")
    pts = gpd.read_file(gpkg, layer="points")
    return crowns, pts


def pixel_rows(site, crs):
    """1 m mode: every training point of the site (all classes, from its training shapefile, plus its own shadow
    points) -> the 1 m pixel under it, like the pixel RF: chip centred on that pixel's centre; a pixel claimed by two
    classes is dropped, a pixel with several points of one class is used once."""
    cfg = dict(base.SITES[site])
    shp = base.find_file(cfg["points"], [base.fname(cfg["points"])])
    if shp is None:
        raise FileNotFoundError(f"[{site}] training points not found: {cfg['points']}")
    if hasattr(base, "read_points"):
        g = base.read_points(site, cfg, Path(shp), site_boundary(site, crs), crs)
    else:                                         # older CNN_V2.py
        cfg["points"] = str(shp)
        g = base.load_points(site, cfg, site_boundary(site, crs), crs)
    g = g[g["label"].isin(base.CLASS_RENAME.values()) & (g["label"] != SHADOW_CLASS)]
    pts = []
    for i, (lb, geom) in enumerate(zip(g["label"], g.geometry)):
        q = geom if geom.geom_type == "Point" else geom.representative_point()
        pts.append(dict(kind="pixel", sid=i, label=lb, x=q.x, y=q.y))
    if INCLUDE_SHADOW and SHADOW_CLASS:
        try:
            _, cp = load_site(site)
            cp = cp.to_crs(crs)
        except Exception:
            cp = gpd.GeoDataFrame({"label": [], "point_id": []}, geometry=[], crs=crs)
        for r in shadow_rows(site, crs, cp):
            pts.append(dict(kind="pixel", sid=100000 + int(r["sid"]) % 100000, label=r["label"], x=r["x"], y=r["y"]))
    # snap to the centres of the 1 m grid of the hyperspectral stack (all stacks of a site share it)
    with rasterio.open(STACK_FEATURES["UAV_hyperspec"][site]) as src:
        T, scrs = src.transform, src.crs
    to_s = fr_s = None
    if scrs != crs:
        from pyproj import Transformer
        to_s = Transformer.from_crs(crs, scrs, always_xy=True)
        fr_s = Transformer.from_crs(scrs, crs, always_xy=True)
    cells = {}
    for r in pts:
        x, y = to_s.transform(r["x"], r["y"]) if to_s else (r["x"], r["y"])
        col, row = int(np.floor((x - T.c) / T.a)), int(np.floor((y - T.f) / T.e))
        cells.setdefault((row, col), []).append(r)
    rows, n_conf = [], 0
    for (row, col), rs in cells.items():
        if len({r["label"] for r in rs}) > 1:
            n_conf += 1
            continue
        cx, cy = T.c + (col + 0.5) * T.a, T.f + (row + 0.5) * T.e
        if fr_s:
            cx, cy = fr_s.transform(cx, cy)
        r = dict(rs[0]); r.update(x=cx, y=cy, px=cx, py=cy, geom=None)
        rows.append(r)
    rows.sort(key=lambda r: (r["label"], r["sid"]))
    log(f"  [{site}] {len(pts)} training points -> {len(rows)} labelled 1 m pixels"
        + (f" ({n_conf} pixels claimed by two classes dropped)" if n_conf else ""))
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "geom"} for r in rows])
    meta["site"] = site
    return rows, meta


def sample_rows(site, crs):
    """Every sample of a site (labelled woody crowns + non-woody points) -> rows (with geometry), meta."""
    if PIXEL_1M:
        return pixel_rows(site, crs)
    crowns, pts = load_site(site)
    crowns = crowns.to_crs(crs)
    pts = pts.to_crs(crs)
    rows = []
    lab = crowns[(crowns["status"] == "labelled") & crowns["label"].isin(WOODY_CLASSES)]
    for _, c in lab.iterrows():
        p = c.geometry.representative_point()
        # the training point that labelled this crown (for the RF on the training points)
        tp = pts[(pts["crown_id"] == c["crown_id"]) & (pts["label"] == c["label"])] if "crown_id" in pts else pts.iloc[:0]
        q = tp.geometry.iloc[0] if len(tp) else p
        q = q if q.geom_type == "Point" else q.representative_point()
        rows.append(dict(kind="crown", sid=int(c["crown_id"]), label=c["label"], x=p.x, y=p.y, px=q.x, py=q.y,
                         geom=c.geometry))
    if WOODY_POINTS:
        rows += woody_point_rows(site, crs, pts, lab)
    if INCLUDE_NONWOODY:
        nw = pts[pts["label"].isin([c for c in NONWOODY_CLASSES if c != SHADOW_CLASS])]
        inside = nw["crown_id"].notna()
        if inside.any():
            log(f"  [{site}] {int(inside.sum())} non-woody points inside a crown - left out")
        for _, r in nw[~inside].iterrows():
            rows.append(dict(kind="point", sid=int(r["point_id"]), label=r["label"], x=r.geometry.x,
                             y=r.geometry.y, geom=None))
    if INCLUDE_SHADOW and SHADOW_CLASS:
        rows += shadow_rows(site, crs, pts)
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "geom"} for r in rows])
    if "px" not in meta:
        meta["px"], meta["py"] = np.nan, np.nan
    miss = meta["px"].isna()                     # point samples: the chip is centred on the training point
    meta.loc[miss, "px"], meta.loc[miss, "py"] = meta.loc[miss, "x"], meta.loc[miss, "y"]
    meta["site"] = site
    return rows, meta


def woody_point_rows(site, crs, pts, lab):
    """Woody classes with (almost) no labelled crowns (e.g. Lotebush when the crown file has none) -> point samples
    from the site's training points: from the crown file's points layer, or else from the training shapefile."""
    n_crowns = lab["label"].value_counts()
    short = [c for c in WOODY_CLASSES if n_crowns.get(c, 0) < MIN_PER_CLASS]
    if not short:
        return []
    src = pts[pts["label"].isin(short)][["label", "geometry"]]
    where = "the crown file's points"
    if src.empty:
        cfg = dict(base.SITES[site])
        shp = base.find_file(cfg["points"], [base.fname(cfg["points"])])
        if shp is None:
            log(f"  [{site}] {', '.join(short)}: no labelled crowns and the training points were not found"); return []
        g = base.read_points(site, cfg, Path(shp), site_boundary(site, crs), crs)
        src, where = g[g["label"].isin(short)][["label", "geometry"]], Path(shp).name
    out = []
    for i, (lb, geom) in enumerate(zip(src["label"], src.geometry)):
        p = geom if geom.geom_type == "Point" else geom.representative_point()
        out.append(dict(kind="woodypoint", sid=800000 + i, label=lb, x=p.x, y=p.y, geom=None))
    log(f"  [{site}] {', '.join(f'{c} ({n_crowns.get(c, 0)} labelled crowns)' for c in short)}: using "
        + ", ".join(f"{k}={v}" for k, v in src["label"].value_counts().items()) + f" training points from {where} "
        f"instead (chip centred on each point)")
    return out


def shadow_rows(site, crs, pts):
    """This site's OWN shadow training points -> point samples (kind 'shadow'). Shadow points already in the crown
    file (if step 1 was rerun with them) are used from there instead."""
    if (pts["label"] == SHADOW_CLASS).any():
        sh = pts[pts["label"] == SHADOW_CLASS]
        log(f"  [{site}] {len(sh)} {SHADOW_CLASS} points from the crown file")
        return [dict(kind="shadow", sid=int(r["point_id"]), label=SHADOW_CLASS, x=r.geometry.x, y=r.geometry.y,
                     geom=None) for _, r in sh.iterrows()]
    cfg = dict(base.SITES[site])
    cfg["points"] = base.find_file(cfg["points"], [base.fname(cfg["points"])]) or cfg["points"]
    shp = base.find_shadow_file(site, cfg)
    if shp is None:
        log(f"  [{site}] no shadow training file for this site - no {SHADOW_CLASS} class here")
        return []
    g = gpd.read_file(shp)
    if g.crs is None:
        raise ValueError(f"{shp} has no CRS (.prj missing)")
    field = base.CLASS_FIELD if base.CLASS_FIELD in g.columns else base.find_class_field(g, Path(shp))
    g = g.to_crs(crs)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    lab = [base.clean_label(v) for v in g[field]] if field else [None] * len(g)
    g = g[[v == SHADOW_CLASS for v in lab]]           # only the Shadow points: the other classes come from step 1
    b = base.find_file(cfg["boundary"], [base.fname(cfg["boundary"])])
    if b is not None:
        g = g[g.intersects(base.read_boundary(b, crs))]
    out = []
    for i, geom in enumerate(g.geometry):
        p = geom if geom.geom_type == "Point" else geom.representative_point()
        out.append(dict(kind="shadow", sid=900000 + i, label=SHADOW_CLASS, x=p.x, y=p.y, geom=None))
    log(f"  [{site}] {len(out)} {SHADOW_CLASS} points from {Path(shp).name}")
    return out


def cut_chips(site, ds, rows, meta, make, cache, n_ch, inputs=()):
    """make(x, y, geom) -> (chip, ok). -> keep (bool per row), X (chips of the kept rows). Cached."""
    fresh = all(cache.exists() and cache.stat().st_mtime > Path(p).stat().st_mtime for p in inputs)
    if cache.exists() and fresh and not base.REBUILD:
        z = np.load(cache, allow_pickle=True)
        same_xy = ("x" in z and len(z["x"]) == len(meta) and np.allclose(z["x"], meta["x"].to_numpy(), atol=0.01)
                   and np.allclose(z["y"], meta["y"].to_numpy(), atol=0.01))
        if list(z["kind"]) == list(meta["kind"]) and list(z["sid"]) == list(meta["sid"]) and same_xy:
            log(f"  [{site} {ds}] using cached chips {cache.name}")
            return z["keep"].astype(bool), z["X"].astype(np.float32)
    log(f"  [{site} {ds}] cutting {len(rows)} chips ...")
    X, keep = [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        x, ok = make(r["x"], r["y"], r["geom"])
        keep.append(ok)
        if ok:
            X.append(x.astype(np.float16))
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            el = time.time() - t0
            log(f"    {i + 1}/{len(rows)} chips, {el:.0f} s so far, ~{el / (i + 1) * (len(rows) - i - 1) / 60:.1f} min to go")
    keep = np.array(keep, bool)
    X = np.stack(X) if X else np.zeros((0, n_ch, CHIP_PX + 2 * SHIFT_PX, CHIP_PX + 2 * SHIFT_PX), np.float16)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, keep=keep, kind=meta["kind"].to_numpy(), sid=meta["sid"].to_numpy(),
                        x=meta["x"].to_numpy(float), y=meta["y"].to_numpy(float))
    if (~keep).any():
        dropped = meta[~keep]["label"].value_counts()
        log(f"  [{site} {ds}] {int((~keep).sum())} samples without data at the chip centre - dropped: "
            + ", ".join(f"{k}={v}" for k, v in dropped.items()))
    return keep, X.astype(np.float32)


def assign_folds(meta, si):
    bx = np.floor(meta["x"] / FOLD_BLOCK_M).astype(int)
    by = np.floor(meta["y"] / FOLD_BLOCK_M).astype(int)
    blocks = pd.Series(list(zip(bx, by)))
    uniq = sorted(set(blocks))
    rng = np.random.default_rng(SEED + 1000 * si)
    perm = rng.permutation(len(uniq))
    fold = {b: int(perm[k] % K_FOLDS) for k, b in enumerate(uniq)}
    inner = {b: bool(rng.random() < INNER_VAL) for b in uniq}
    meta["fold"] = [fold[b] for b in blocks]
    meta["inner"] = [inner[b] for b in blocks]
    meta["block"] = [f"{b[0]}_{b[1]}" for b in blocks]
    return meta


# =====================================================================
# 2. ResNet-18
# =====================================================================
_WEIGHTS_FAILED = False


def build_resnet(C, K):
    global _WEIGHTS_FAILED
    from torchvision.models import resnet18
    weights = None
    if PRETRAINED and not _WEIGHTS_FAILED:
        try:
            from torchvision.models import ResNet18_Weights
            weights = ResNet18_Weights.IMAGENET1K_V1
        except Exception:
            weights = None
    try:
        m = resnet18(weights=weights)
    except Exception as e:          # no internet for the weights download
        log(f"    could not load ImageNet weights ({e}) - training from scratch (set PRETRAINED = False to skip)")
        _WEIGHTS_FAILED = True
        m, weights = resnet18(weights=None), None
    old = m.conv1.weight.data
    if SMALL_STEM:
        m.conv1 = nn.Conv2d(C, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    else:
        m.conv1 = nn.Conv2d(C, 64, 7, 2, 3, bias=False)
        if weights is not None:     # spread the mean RGB filter over all channels
            m.conv1.weight.data = old.mean(1, keepdim=True).repeat(1, C, 1, 1) * (3.0 / C)
    m.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(m.fc.in_features, K))
    return m


class ChipCNN(nn.Module):
    """Plain CNN for the same chips: CNN_WIDTHS conv blocks (2 x [3x3 conv, BN, ReLU] + 2x2 max-pool),
    global average pooling, dropout, linear layer. Trained from scratch."""

    def __init__(self, C, K):
        super().__init__()
        layers, ch = [], C
        for w in CNN_WIDTHS:
            layers += [nn.Conv2d(ch, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            ch = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(DROPOUT), nn.Linear(ch, K))

    def forward(self, x):
        return self.head(self.features(x))


def build_cnn(C, K):
    return ChipCNN(C, K)


def cnn_tag(tag):
    return tag.replace("resnet18", "cnn", 1)


def norm_stats(X):
    c = X.shape[2] // 2
    k = CHIP_PX // 2
    v = X[:, :, c - k:c + k, c - k:c + k]
    mu = np.nanmean(v, axis=(0, 2, 3))
    sd = np.nanstd(v, axis=(0, 2, 3))
    mu = np.where(np.isfinite(mu), mu, 0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1)
    return mu.astype(np.float32), sd.astype(np.float32)


def normalise(X, mu, sd):
    Z = (X - mu[None, :, None, None]) / sd[None, :, None, None]
    return np.clip(np.nan_to_num(Z, nan=0.0), -10, 10).astype(np.float32)


def crop(xb, train):
    s = SHIFT_PX
    if not train or s == 0:
        return xb[:, :, s:s + CHIP_PX, s:s + CHIP_PX]
    out = torch.empty((xb.shape[0], xb.shape[1], CHIP_PX, CHIP_PX), dtype=xb.dtype)
    for i in range(xb.shape[0]):
        r, c = np.random.randint(0, 2 * s + 1, 2)
        t = xb[i, :, r:r + CHIP_PX, c:c + CHIP_PX]
        if np.random.rand() < 0.5:
            t = t.flip(1)
        if np.random.rand() < 0.5:
            t = t.flip(2)
        out[i] = torch.rot90(t, int(np.random.randint(4)), (1, 2))
    return out


def predict(model, Z, tta=True):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Z), MAP_BATCH):
            xb = crop(torch.from_numpy(Z[i:i + MAP_BATCH]), False).to(DEVICE)
            p = F.softmax(model(xb), 1)
            # test-time augmentation: average over the 4 rotations
            if tta:
                for k in (1, 2, 3):
                    p = p + F.softmax(model(torch.rot90(xb, k, (2, 3))), 1)
                p = p / 4
            out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def train_resnet(Z, y, tr, es, K, builder=None):
    """Training loop shared by the ResNet and the CNN (builder = build_resnet or build_cnn)."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = (builder or build_resnet)(Z.shape[1], K).to(DEVICE)
    cnt = np.bincount(y[tr], minlength=K).astype(float)
    w = torch.tensor(np.where(cnt > 0, cnt.sum() / (K * np.maximum(cnt, 1)), 0), dtype=torch.float32).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    Xt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.int64))
    best, best_state, wait = np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        idx = np.random.permutation(tr)
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            if len(b) < 2:
                continue
            xb = crop(Xt[b], True).to(DEVICE)
            loss = loss_fn(model(xb), yt[b].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if len(es):
            p = predict(model, Z[es])
            vl = float(F.nll_loss(torch.log(torch.from_numpy(p) + 1e-8), yt[es], weight=w.cpu()))
            if vl < best - 1e-4:
                best, best_state, wait = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, ep + 1


# =====================================================================
# 3. Random Forest baseline (per-sample features)
# =====================================================================
def rf_features(X, names, meta=None):
    """RF predictors per sample. RF_FEATURES = "point": every channel at the training point (meta px / py; without
    meta - e.g. mapping a crown - at the chip centre). "disc": mean / sd within RF_RADIUS_M of the chip centre."""
    if RF_FEATURES == "point":
        c = X.shape[2] // 2
        k = max(0, int(round(RF_POINT_RADIUS_M / CHIP_RES)))
        if meta is not None and "px" in meta:
            dc = np.round((meta["px"].to_numpy(float) - meta["x"].to_numpy(float)) / CHIP_RES).astype(int)
            dr = np.round((meta["y"].to_numpy(float) - meta["py"].to_numpy(float)) / CHIP_RES).astype(int)
        else:
            dc = dr = np.zeros(len(X), int)
        lim = c - k - 1
        far = (np.abs(dc) > lim) | (np.abs(dr) > lim)
        if far.any():                            # training point outside the chip (very large crown): chip centre
            log(f"    {int(far.sum())} training points outside their chip - RF uses the chip centre for them")
            dc[far] = 0; dr[far] = 0
        F_ = np.empty((len(X), X.shape[1]), np.float32)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(len(X)):
                r0, c0 = c + dr[i], c + dc[i]
                F_[i] = np.nanmean(X[i, :, r0 - k:r0 + k + 1, c0 - k:c0 + k + 1].reshape(X.shape[1], -1), 1)
        return F_, list(names)
    c = X.shape[2] // 2
    r = RF_RADIUS_M / CHIP_RES
    yy, xx = np.mgrid[:X.shape[2], :X.shape[3]]
    disc = (yy - c + 0.5) ** 2 + (xx - c + 0.5) ** 2 <= r ** 2
    v = X[:, :, disc]                                      # (N, C, n_px)
    with np.errstate(all="ignore"):
        mean, sd = np.nanmean(v, 2), np.nanstd(v, 2)
    cols = [f"{n}_mean" for n in names] + [f"{n}_sd" for n in names]
    F_ = np.concatenate([mean, sd], 1)
    if "chm" in names:
        h = v[:, names.index("chm")]
        with np.errstate(all="ignore"):
            F_ = np.concatenate([F_, np.nanpercentile(h, 90, 1)[:, None], np.nanmax(h, 1)[:, None]], 1)
        cols += ["chm_p90", "chm_max"]
    return F_, cols


def fit_rf(Ftr, ytr):
    from sklearn.ensemble import RandomForestClassifier
    med = np.nanmedian(Ftr, 0)
    med = np.where(np.isfinite(med), med, 0)
    rf = RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced_subsample", n_jobs=-1,
                                random_state=SEED)
    rf.fit(np.where(np.isfinite(Ftr), Ftr, med), ytr)
    return rf, med


def rf_predict(rf, med, F_, K):
    p = np.zeros((len(F_), K))
    p[:, rf.classes_] = rf.predict_proba(np.where(np.isfinite(F_), F_, med))
    return p


# =====================================================================
# 4. accuracy
# =====================================================================
def report(y, pred, names, label, csv=None):
    K = len(names)
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    n, d = cm.sum(), np.diag(cm)
    oa = d.sum() / n if n else float("nan")
    pe = (cm.sum(1) * cm.sum(0)).sum() / n ** 2 if n else float("nan")
    kappa = (oa - pe) / (1 - pe) if n and pe < 1 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        pa, ua = d / cm.sum(1), d / cm.sum(0)
        f1 = 2 * pa * ua / (pa + ua)
    # a class with reference samples that is never predicted right has F1 = 0 (not NaN, which macro F1 would skip)
    f1 = np.where(cm.sum(1) > 0, np.nan_to_num(f1), np.nan)
    log(f"\n    ---- {label} ----  (rows = reference, cols = predicted)")
    log("    " + pd.DataFrame(cm, index=names, columns=names).to_string().replace("\n", "\n    "))
    log(f"    OA = {oa:.3f}   kappa = {kappa:.3f}   macro F1 = {np.nanmean(f1):.3f}   (n = {n})")
    if csv:
        pd.DataFrame(cm, index=[f"ref_{x}" for x in names], columns=[f"pred_{x}" for x in names]).to_csv(csv)
    return dict(OA=oa, kappa=kappa, macro_F1=np.nanmean(f1), n=int(n),
                **{f"F1_{c}": f for c, f in zip(names, f1)})


# =====================================================================
# 5. run one model (site or pooled)
# =====================================================================
def run_model(ds, train_on, data, rows, rep, oofs):
    use = [s for s in SITE_LIST if s in data] if train_on == "POOLED" else [train_on]
    if not use or any(s not in data for s in use):
        log(f"\n  {ds} does not cover {train_on} - no {model_tag(ds, train_on)} model")
        return None
    meta = pd.concat([data[s]["meta"] for s in use], ignore_index=True)
    X = np.concatenate([data[s]["X"] for s in use])
    counts = meta["label"].value_counts()
    small = counts[counts < MIN_PER_CLASS]
    if len(small):
        log(f"  WARNING [{ds} {train_on}]: too few samples, left out: " + ", ".join(f"{k}={v}" for k, v in small.items()))
    sel = ~meta["label"].isin(small.index)
    meta, X = meta[sel].reset_index(drop=True), X[sel.to_numpy()]
    names = [c for c in base.CLASS_RENAME.values() if c in set(meta["label"])]
    if len(names) < 2:
        log(f"  !! {ds} {train_on}: only {names} - a classifier needs at least 2 classes, skipped")
        return None
    K = len(names)
    y = meta["label"].map({c: i for i, c in enumerate(names)}).to_numpy()
    tag = model_tag(ds, train_on)
    rf_tag = tag.replace("resnet18", "RF")
    log(f"\n========== {tag}: {len(y)} samples, {K} classes ("
        + ", ".join(f"{c}={int((y == i).sum())}" for i, c in enumerate(names)) + f"), {X.shape[1]} channels ==========")
    folds = meta["fold"].to_numpy()
    oof_nn = np.full((len(y), K), np.nan)
    oof_rf = np.full((len(y), K), np.nan)
    oof_cnn = np.full((len(y), K), np.nan)
    cnn_models = []
    Fall, fcols = rf_features(X, data[use[0]]["names"], meta) if RF_BASELINE else (None, None)
    models, rf_models = [], []
    for k in range(K_FOLDS):
        te = np.where(folds == k)[0]
        trn = np.where(folds != k)[0]
        if not len(te) or len(np.unique(y[trn])) < 2:
            continue
        es = trn[meta["inner"].to_numpy()[trn]]
        tr = trn[~meta["inner"].to_numpy()[trn]]
        if len(np.unique(y[tr])) < 2:
            tr, es = trn, np.array([], int)
        mu, sd = norm_stats(X[tr])
        Zall = normalise(X, mu, sd)
        model, n_ep = train_resnet(Zall, y, tr, es, K)
        oof_nn[te] = predict(model, Zall[te])
        models.append(dict(model=model, mu=mu, sd=sd))
        msg = f"    fold {k}: {len(tr)} train / {len(es)} early-stop / {len(te)} held-out, ResNet {n_ep} epochs"
        if CNN_CLASSIFIER:                       # same chips, normalisation, folds, augmentation, early stopping
            cm_, n_ep2 = train_resnet(Zall, y, tr, es, K, build_cnn)
            oof_cnn[te] = predict(cm_, Zall[te])
            cnn_models.append(dict(model=cm_, mu=mu, sd=sd))
            msg += f", CNN {n_ep2} epochs"
            torch.save(dict(state=cm_.state_dict(), mu=mu, sd=sd, names=names, channels=data[use[0]]["names"],
                            widths=list(CNN_WIDTHS)), OUT_DIR / "models" / f"{cnn_tag(tag)}_fold{k}.pt")
        if RF_BASELINE:
            rf, med = fit_rf(Fall[trn], y[trn])
            oof_rf[te] = rf_predict(rf, med, Fall[te], K)
            rf_models.append(dict(rf=rf, med=med))
            try:
                import joblib
                joblib.dump(dict(rf=rf, med=med, names=names, channels=data[use[0]]["names"]),
                            OUT_DIR / "models" / f"{rf_tag}_fold{k}.joblib", compress=3)
            except Exception as e:
                log(f"    (RF fold model not saved: {e})")
        log(msg)
        torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, names=names, channels=data[use[0]]["names"]),
                   OUT_DIR / "models" / f"{tag}_fold{k}.pt")
    done = np.isfinite(oof_nn).all(1)
    pred_nn = np.argmax(np.nan_to_num(oof_nn), 1)
    a = report(y[done], pred_nn[done], names, f"{tag}: CV out-of-fold", rep / f"confusion_{tag}_CV.csv")
    rows.append(dict(dataset=ds, model="ResNet-18", train_on=train_on, evaluation="1 CV held-out", **a))
    out = meta[["site", "kind", "sid", "label", "x", "y", "fold", "block"]].copy()
    out["resnet"] = [names[i] if ok else None for i, ok in zip(pred_nn, done)]
    out["resnet_prob"] = np.where(done, np.nanmax(oof_nn, 1), np.nan)
    preds = {"ResNet-18": pred_nn}
    if CNN_CLASSIFIER:
        pred_cnn = np.argmax(np.nan_to_num(oof_cnn), 1)
        c = report(y[done], pred_cnn[done], names, f"{cnn_tag(tag)}: CV out-of-fold (same folds, same chips)",
                   rep / f"confusion_{cnn_tag(tag)}_CV.csv")
        rows.append(dict(dataset=ds, model="CNN", train_on=train_on, evaluation="1 CV held-out", **c))
        out["cnn"] = [names[i] if ok else None for i, ok in zip(pred_cnn, done)]
        out["cnn_prob"] = np.where(done, np.nanmax(np.nan_to_num(oof_cnn), 1), np.nan)
        preds["CNN"] = pred_cnn
    if RF_BASELINE:
        pred_rf = np.argmax(np.nan_to_num(oof_rf), 1)
        b = report(y[done], pred_rf[done], names, f"{rf_tag}: CV out-of-fold (same folds)",
                   rep / f"confusion_{rf_tag}_CV.csv")
        rows.append(dict(dataset=ds, model="Random Forest", train_on=train_on, evaluation="1 CV held-out", **b))
        out["rf"] = [names[i] if ok else None for i, ok in zip(pred_rf, done)]
        preds["RF"] = pred_rf
    # every pair of classifiers on the same held-out samples
    from itertools import combinations
    for a_, b_ in combinations(preds, 2):
        ca, cb = preds[a_][done] == y[done], preds[b_][done] == y[done]
        bb, cc = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = base.mcnemar_p(bb, cc)
        log(f"\n    {a_} vs {b_} on the same held-out samples: {a_} right / {b_} wrong = {bb}, "
            f"{b_} right / {a_} wrong = {cc}, exact McNemar p = {p:.3g} (optimistic: samples are not independent)")
        rows.append(dict(dataset=ds, model=f"{a_} vs {b_}", train_on=train_on, evaluation="McNemar",
                         n=int(done.sum()), A_right_B_wrong=bb, B_right_A_wrong=cc, mcnemar_p=p))
    out.to_csv(rep / f"oof_{tag}.csv", index=False)
    oofs[(ds, train_on)] = out

    # cross-site: this model's fold ensemble on the other site's samples (classes it knows)
    for s in (SITE_LIST if CROSS_SITE else []):
        if s in use or s not in data or not len(data[s]["meta"]):
            continue
        m2 = data[s]["meta"]
        known = m2["label"].isin(names).to_numpy()
        if (~known).any():
            log(f"    {s} samples of classes the model never saw (left out): "
                + ", ".join(sorted(set(m2.loc[~known, 'label']))))
        if not known.any():
            continue
        X2 = data[s]["X"][known]
        p = np.mean([predict(m["model"], normalise(X2, m["mu"], m["sd"])) for m in models], 0)
        y2 = m2.loc[known, "label"].map({c: i for i, c in enumerate(names)}).to_numpy()
        a = report(y2, p.argmax(1), names, f"{tag} -> {s}: cross-site", rep / f"confusion_{tag}_to_{s}.csv")
        rows.append(dict(dataset=ds, model="ResNet-18", train_on=train_on, evaluation=f"2 cross-site -> {s}", **a))
        if cnn_models:
            p = np.mean([predict(m["model"], normalise(X2, m["mu"], m["sd"])) for m in cnn_models], 0)
            a = report(y2, p.argmax(1), names, f"{cnn_tag(tag)} -> {s}: cross-site",
                       rep / f"confusion_{cnn_tag(tag)}_to_{s}.csv")
            rows.append(dict(dataset=ds, model="CNN", train_on=train_on, evaluation=f"2 cross-site -> {s}", **a))
    return dict(models=models, names=names, use=use, tag=tag, rf_models=rf_models, cnn_models=cnn_models,
                channels=data[use[0]]["names"])


def compare_datasets(oofs, path):
    """Same held-out samples classified with each data set: OA side by side + exact McNemar test."""
    from itertools import combinations
    out = []
    for t in TRAIN_ON:
        dss = [ds for ds in DATASETS if (ds, t) in oofs]
        for a, b in combinations(dss, 2):
            m = oofs[(a, t)].merge(oofs[(b, t)], on=["site", "kind", "sid", "label"], suffixes=("_A", "_B"))
            for col, model in (("resnet", "ResNet-18"), ("cnn", "CNN"), ("rf", "Random Forest")):
                if f"{col}_A" not in m or f"{col}_B" not in m:
                    continue
                sub = m[m[f"{col}_A"].notna() & m[f"{col}_B"].notna()]
                ca = (sub[f"{col}_A"] == sub["label"]).to_numpy()
                cb = (sub[f"{col}_B"] == sub["label"]).to_numpy()
                n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                out.append(dict(model=model, train_on=t, dataset_A=a, dataset_B=b, n=len(sub),
                                OA_A=ca.mean() if len(sub) else np.nan, OA_B=cb.mean() if len(sub) else np.nan,
                                A_right_B_wrong=n01, B_right_A_wrong=n10, mcnemar_p=base.mcnemar_p(n01, n10)))
    if not out:
        return
    df = pd.DataFrame(out)
    df.to_csv(path, index=False)
    log("\n############ DATA SET COMPARISON (same held-out samples; exact McNemar, optimistic) ############")
    log(df.round(4).to_string(index=False))


# =====================================================================
# 6. map every crown
# =====================================================================
def map_crowns(site, fitted, make, crs):
    crowns, _ = load_site(site)
    crowns = crowns.to_crs(crs)
    log(f"\n  mapping {len(crowns)} crowns at {site} with {fitted['tag']} ...")
    names = fitted["names"]
    prob = np.full((len(crowns), len(names)), np.nan)
    use_rf = MAP_CROWNS_RF and bool(fitted.get("rf_models"))
    use_cnn = MAP_CROWNS_CNN and bool(fitted.get("cnn_models"))
    prob_cnn = np.full((len(crowns), len(names)), np.nan)
    prob_rf = np.full((len(crowns), len(names)), np.nan)
    t0 = time.time()
    for i0 in range(0, len(crowns), MAP_BATCH):
        part = crowns.iloc[i0:i0 + MAP_BATCH]
        Xb, ok = [], []
        for _, c in part.iterrows():
            p = c.geometry.representative_point()
            x, good = make(p.x, p.y, c.geometry)
            Xb.append(x)
            ok.append(good)
        Xb, ok = np.stack(Xb), np.array(ok)
        if ok.any():
            pr = np.mean([predict(m["model"], normalise(Xb[ok], m["mu"], m["sd"])) for m in fitted["models"]], 0)
            prob[i0 + np.where(ok)[0]] = pr
            if use_cnn:
                prob_cnn[i0 + np.where(ok)[0]] = np.mean(
                    [predict(m["model"], normalise(Xb[ok], m["mu"], m["sd"])) for m in fitted["cnn_models"]], 0)
            if use_rf:                                # RF baseline on the same chips (same features as in the CV)
                Fb, _ = rf_features(Xb[ok], fitted["channels"])
                prob_rf[i0 + np.where(ok)[0]] = np.mean([rf_predict(m["rf"], m["med"], Fb, len(names))
                                                         for m in fitted["rf_models"]], 0)
        log(f"    {min(i0 + MAP_BATCH, len(crowns))}/{len(crowns)} crowns, {time.time() - t0:.0f} s")
    have = np.isfinite(prob).all(1)
    crowns["pred_class"] = [names[i] if h else None for i, h in zip(np.nan_to_num(prob).argmax(1), have)]
    pmax = np.full(len(prob), np.nan)
    pmax[have] = prob[have].max(1)                # crowns without data stay NaN (no all-NaN warning)
    crowns["pred_prob"] = pmax
    for j, c in enumerate(names):
        crowns[f"p_{c}"] = prob[:, j]
    if use_cnn:
        hc = np.isfinite(prob_cnn).all(1)
        crowns["cnn_class"] = [names[i] if h else None for i, h in zip(np.nan_to_num(prob_cnn).argmax(1), hc)]
        pc = np.full(len(prob_cnn), np.nan)
        pc[hc] = prob_cnn[hc].max(1)
        crowns["cnn_prob"] = pc
        for j, c in enumerate(names):
            crowns[f"cnn_p_{c}"] = prob_cnn[:, j]
        crowns["resnet_cnn_agree"] = [(a == b) if (a is not None and b is not None) else None
                                      for a, b in zip(crowns["pred_class"], crowns["cnn_class"])]
    if use_rf:
        have_rf = np.isfinite(prob_rf).all(1)
        crowns["rf_class"] = [names[i] if h else None for i, h in zip(np.nan_to_num(prob_rf).argmax(1), have_rf)]
        prf = np.full(len(prob_rf), np.nan)
        prf[have_rf] = prob_rf[have_rf].max(1)
        crowns["rf_prob"] = prf
        for j, c in enumerate(names):
            crowns[f"rf_p_{c}"] = prob_rf[:, j]
        crowns["resnet_rf_agree"] = [(a == b) if (a is not None and b is not None) else None
                                     for a, b in zip(crowns["pred_class"], crowns["rf_class"])]
    out = OUT_DIR / "maps" / f"crowns_pred_{site}_{fitted['tag']}.gpkg"
    crowns.to_file(out, layer="crowns", driver="GPKG")
    vc = crowns["pred_class"].value_counts()
    log(f"    predicted crowns (ResNet): " + ", ".join(f"{k}={v}" for k, v in vc.items())
        + f"; {int((~have).sum())} without data at the chip centre -> {out.name}")
    if use_cnn:
        vcn = crowns["cnn_class"].value_counts()
        agc = crowns["resnet_cnn_agree"].dropna()
        log(f"    predicted crowns (CNN):    " + ", ".join(f"{k}={v}" for k, v in vcn.items())
            + (f"; ResNet and CNN agree on {100 * agc.astype(bool).mean():.0f}% of crowns" if len(agc) else ""))
    if use_rf:
        vr = crowns["rf_class"].value_counts()
        ag = crowns["resnet_rf_agree"].dropna()
        log(f"    predicted crowns (RF):     " + ", ".join(f"{k}={v}" for k, v in vr.items())
            + (f"; ResNet and RF agree on {100 * ag.astype(bool).mean():.0f}% of crowns" if len(ag) else ""))
    if any(c in vc.index for c in NONWOODY_CLASSES):
        log("    (crowns predicted Bareground/Grass/Shadow are probably not shrubs: tall grass, rocks, shade, or LiDAR noise)")


def site_boundary(site, crs):
    cfg = base.SITES[site]
    b = base.find_file(cfg["boundary"], [base.fname(cfg["boundary"])])
    if b is None:
        raise FileNotFoundError(f"[{site}] site boundary not found: {cfg['boundary']}")
    return base.read_boundary(b, crs)


def map_raster(site, fitted, tiler, crs, methods=None):
    """Wall-to-wall maps: every RASTER_RES cell inside the site boundary is classified from the 6.4 m chip centred
    on it, by every classifier in `methods` in ONE pass over the image (chips read once):
      ResNet / CNN : mean softmax of the fold models on the chip
      RF           : mean probability of the RF fold models on the cell's own values (RF_FEATURES = "point")
    Writes, per classifier, maps/<site>_<tag>_class.tif (codes 1 Bareground, 2 Grass, 3 Mesquite, 4 Lotebush,
    5 Shadow; 0 = no data), _prob.tif and, with a Shadow class, _shadow_mask.tif.
    Tags: resnet18_<..>, cnn_<..>, RF_<..> (e.g. SRG_resnet18_SRG_class.tif, SRG_cnn_SRG_class.tif, SRG_RF_SRG_class.tif)."""
    methods = methods or RASTER_METHODS
    tag = fitted["tag"]
    runs = {}
    if "ResNet" in methods:
        runs["ResNet"] = (tag, fitted["models"])
    if "CNN" in methods and fitted.get("cnn_models"):
        runs["CNN"] = (cnn_tag(tag), fitted["cnn_models"])
    if "RF" in methods and fitted.get("rf_models"):
        runs["RF"] = (tag.replace("resnet18", "RF", 1), fitted["rf_models"])
    if not runs:
        return
    geom = site_boundary(site, crs)
    T, H, W = base.site_grid(geom, RASTER_RES)
    inside = features.geometry_mask([geom], (H, W), T, invert=True)
    names = fitted["names"]
    codes = {c: i + 1 for i, c in enumerate(base.CLASS_RENAME.values())}
    lut = np.array([codes.get(c, 0) for c in names], np.uint8)
    cls = {m: np.zeros((H, W), np.uint8) for m in runs}
    pmax = {m: np.full((H, W), np.nan, np.float32) for m in runs}
    npx = CHIP_PX + 2 * SHIFT_PX
    step = int(round(RASTER_RES / CHIP_RES))
    if abs(step * CHIP_RES - RASTER_RES) > 1e-6:
        raise ValueError(f"RASTER_RES ({RASTER_RES}) must be a multiple of CHIP_RES ({CHIP_RES})")
    n_tot, done, n_tiles, t0 = int(inside.sum()), 0, 0, time.time()
    log(f"\n  raster maps of {site} ({', '.join(f'{m}: {t}' for m, (t, _) in runs.items())}): {H} x {W} cells of "
        f"{RASTER_RES:g} m, {n_tot} inside the boundary{', 4 rotations' if RASTER_TTA else ''} ...")
    for r0, c0, nr, nc in base.tiles(H, W, RASTER_TILE):
        ins = inside[r0:r0 + nr, c0:c0 + nc]
        if not ins.any():
            continue
        # one read covering every chip of the tile; cell (i, j) centre -> chip at offset (i*step, j*step)
        big = (max(nr, nc) - 1) * step + npx
        x_first = T.c + (c0 + 0.5) * RASTER_RES          # centre of the tile's first cell
        y_first = T.f - (r0 + 0.5) * RASTER_RES
        bx = x_first - npx * CHIP_RES / 2 + big * CHIP_RES / 2
        by = y_first + npx * CHIP_RES / 2 - big * CHIP_RES / 2
        A, Rf = tiler(bx, by, big)
        ii, jj = np.where(ins)
        X = np.stack([A[:, i * step:i * step + npx, j * step:j * step + npx] for i, j in zip(ii, jj)])
        ok = np.array([centre_valid(Rf[:, i * step:i * step + npx, j * step:j * step + npx]) >= MIN_VALID
                       for i, j in zip(ii, jj)])
        if ok.any():
            for m, (_, models) in runs.items():
                if m == "RF":
                    Fb, _ = rf_features(X[ok], fitted["channels"])      # the cell's own values (chip centre)
                    pr = np.mean([rf_predict(q["rf"], q["med"], Fb, len(names)) for q in models], 0)
                else:
                    pr = np.mean([predict(q["model"], normalise(X[ok], q["mu"], q["sd"]), RASTER_TTA)
                                  for q in models], 0)
                cls[m][r0 + ii[ok], c0 + jj[ok]] = lut[pr.argmax(1)]
                pmax[m][r0 + ii[ok], c0 + jj[ok]] = pr.max(1)
        done += len(ii)
        n_tiles += 1
        if n_tiles == 1 or n_tiles % 25 == 0 or done >= n_tot:
            el = time.time() - t0
            log(f"    {done}/{n_tot} cells, {el / 60:.1f} min so far, ~{el / done * (n_tot - done) / 60:.0f} min to go")
    sh = getattr(base, "SHADOW_CLASS", "Shadow")
    for m, (t, _) in runs.items():
        c_, p_ = cls[m], pmax[m]
        out = OUT_DIR / "maps" / f"{site}_{t}_class.tif"
        with rasterio.open(out, "w", **base.grid_profile(T, H, W, crs, 1, "uint8", 0)) as d:
            d.write(c_, 1)
            d.update_tags(1, **{str(v): k for k, v in codes.items()})
            cols = getattr(base, "CLASS_COLORS", {})
            if cols:
                d.write_colormap(1, {v: tuple(int(cols[k].lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
                                     for k, v in codes.items() if k in cols})
        with rasterio.open(str(out).replace("_class.tif", "_prob.tif"), "w", **base.grid_profile(T, H, W, crs, 1)) as d:
            d.write(p_, 1)
        n = (c_ > 0).sum()
        cover = {c: 100 * (c_ == codes[c]).sum() / max(n, 1) for c in names if c in codes}
        log(f"    {m:<6} mapped cover: " + ", ".join(f"{c}={v:.1f}%" for c, v in cover.items())
            + f"; {int(inside.sum() - n)} cells without data -> {out}")
        if sh in names:
            with rasterio.open(str(out).replace("_class.tif", "_shadow_mask.tif"), "w",
                               **base.grid_profile(T, H, W, crs, 1, "uint8", 255)) as d:
                d.write(np.where(c_ == 0, 255, c_ == codes[sh]).astype(np.uint8), 1)
            rest = {c: v for c, v in cover.items() if c != sh}
            tot = sum(rest.values()) or 1
            log(f"           shadow = {cover.get(sh, 0):.1f}% of the site; cover without shadow: "
                + ", ".join(f"{c}={100 * v / tot:.1f}%" for c, v in rest.items()))



# =====================================================================
# 7. comparison figure: classifiers (columns) x data sets (rows), cropped to the hyperspectral footprint
# =====================================================================
PLOT_COMPARISON = True        # after the raster maps: maps/<site>_classifier_comparison.png (300 dpi) + .pdf
PLOT_BUFFER_M   = 5.0         # m shown around the UAV hyperspectral footprint
PLOT_WHITE      = ["Bareground", "Grass", "Shadow"]   # classes drawn white in the comparison figure
_DEFAULT_COLORS = {"Bareground": "#d9c39a", "Grass": "#b5d66b", "Mesquite": "#2e6b30", "Lotebush": "#7b4fa0",
                   "Shadow": "#3a3a3a"}


def plot_comparison(site, maps=None):
    """One panel per classifier (ResNet-18, CNN, RF) and data set, cropped to the area the UAV hyperspectral image
    covers (outlined in red), with each panel's class cover inside that footprint (shadow excluded)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from rasterio.warp import reproject
    maps = Path(maps or OUT_DIR / "maps")
    dsets = [(ds, ds.replace("UAV_hyperspec", "UAV hyperspectral").replace("UAV_multispec", "UAV multispectral")
              .replace("NAIP_3DEP", "NAIP + 3DEP").replace("_", " ")) for ds in DATASETS]
    methods = [("resnet18", "ResNet-18"), ("cnn", "CNN"), ("RF", "Random Forest")]
    files = {(ds, m): maps / f"{site}_{model_tag(ds, site).replace('resnet18', m, 1)}_class.tif"
             for ds, _ in dsets for m, _ in methods}
    have = {k: q for k, q in files.items() if q.exists()}
    if not have:
        log(f"  (no class maps of {site} in {maps} - no comparison figure)")
        return
    rows = [(ds, lab) for ds, lab in dsets if any((ds, m) in have for m, _ in methods)]
    with rasterio.open(next(iter(have.values()))) as ref:
        crs, T, shape = ref.crs, ref.transform, (ref.height, ref.width)
    hp = stack_path("UAV_hyperspec", site)
    if not _exists(hp):
        log(f"  (no UAV_hyperspec 1 m stack for {site} ({hp}) - no footprint, no comparison figure)")
        return
    with rasterio.open(hp) as src:
        a = src.read(1).astype(np.float32)
        if src.nodata is not None and np.isfinite(src.nodata):
            a[a == src.nodata] = np.nan
        fp = np.zeros(shape, np.uint8)
        reproject(np.isfinite(a).astype(np.uint8), fp, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=T, dst_crs=crs, resampling=Resampling.nearest)
    fp = fp.astype(bool)
    if not fp.any():
        log("  (the hyperspectral footprint does not overlap the maps - no comparison figure)")
        return
    rr, cc = np.where(fp)
    b = int(np.ceil(PLOT_BUFFER_M / abs(T.a)))
    r0, r1 = max(0, rr.min() - b), min(shape[0], rr.max() + b + 1)
    c0, c1 = max(0, cc.min() - b), min(shape[1], cc.max() + b + 1)
    ext = (T.c + c0 * T.a, T.c + c1 * T.a, T.f + r1 * T.e, T.f + r0 * T.e)
    outline = [g for g, v in features.shapes(fp.astype(np.uint8), mask=fp, transform=T) if v == 1]
    classes = list(base.CLASS_RENAME.values())
    codes = {c: i + 1 for i, c in enumerate(classes)}
    colors = dict(getattr(base, "CLASS_COLORS", {}))
    white = {w.lower() for w in PLOT_WHITE} | ({SHADOW_CLASS.lower()} if SHADOW_CLASS else set())
    is_white = lambda c: c.lower() in white
    cols = ["#ffffff" if is_white(c) else colors.get(c, _DEFAULT_COLORS.get(c, "#999999")) for c in classes]
    cmap = ListedColormap(["#ffffff"] + cols)
    norm = BoundaryNorm(np.arange(-0.5, len(classes) + 1.5), cmap.N)
    shadow = codes.get(SHADOW_CLASS) if SHADOW_CLASS else None
    # classifiers down the side (rows), data sets across the top (columns)
    nr, nc = len(methods), len(rows)
    fig = plt.figure(figsize=(3.2 * nc, 3.2 * nr + 1.3), constrained_layout=True)
    gs = fig.add_gridspec(nr + 1, nc, height_ratios=[1] * nr + [0.42])
    axes = np.array([[fig.add_subplot(gs[r, c]) for r in range(nr)] for c in range(nc)])   # axes[data set, method]
    foot = [fig.add_subplot(gs[nr, 0])]
    foot.append(fig.add_subplot(gs[nr, 1:nc - 1]) if nc > 2 else fig.add_subplot(gs[nr, min(1, nc - 1)]))
    foot.append(fig.add_subplot(gs[nr, nc - 1]) if nc > 1 else foot[-1])
    present = set()
    for i, (ds, dlab) in enumerate(rows):
        for j, (m, mlab) in enumerate(methods):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            if (ds, m) not in have:
                ax.text(0.5, 0.5, "no map", ha="center", va="center", transform=ax.transAxes, color="0.5")
                ax.set_facecolor("0.95")
            else:
                c = np.zeros(shape, np.uint8)
                with rasterio.open(have[(ds, m)]) as src:
                    reproject(src.read(1), c, src_transform=src.transform, src_crs=src.crs, dst_transform=T,
                              dst_crs=crs, resampling=Resampling.nearest)
                ax.imshow(c[r0:r1, c0:c1], cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
                present |= set(np.unique(c[fp]).tolist()) - {0}
            for g in outline:
                for ring in g["coordinates"]:
                    xy = np.asarray(ring)
                    ax.plot(xy[:, 0], xy[:, 1], color="red", lw=0.8)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            if j == 0:
                ax.set_title(dlab, fontsize=12, fontweight="bold")
            if i == 0:
                ax.set_ylabel(mlab, fontsize=12, fontweight="bold")
    W = ext[1] - ext[0]
    nice = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000]
    L = max([n for n in nice if n <= 0.4 * W] or [nice[0]])
    for a in foot:
        a.set_axis_off()
    # scale bar (left cell: same width as a map panel, so map units are true to scale)
    sb = foot[0]
    sb.set_xlim(ext[0], ext[1]); sb.set_ylim(0, 1)
    x0 = ext[0] + 0.1 * W
    sb.add_patch(plt.Rectangle((x0, 0.45), L / 2, 0.12, facecolor="black", edgecolor="black", lw=0.8))
    sb.add_patch(plt.Rectangle((x0 + L / 2, 0.45), L / 2, 0.12, facecolor="white", edgecolor="black", lw=0.8))
    for xv, lab in ((x0, "0"), (x0 + L / 2, f"{L / 2:g}"), (x0 + L, f"{L:g} m")):
        sb.text(xv, 0.65, lab, ha="center", va="bottom", fontsize=10)
    # legend (middle cell)
    handles = [Patch(facecolor=cols[codes[c] - 1], edgecolor="0.4", label=c) for c in classes
               if codes[c] in present and not is_white(c)]
    wl = [c for c in classes if is_white(c) and codes[c] in present]
    if wl:
        handles.append(Patch(facecolor="white", edgecolor="0.4",
                             label=", ".join(c.replace("Bareground", "Bare ground") for c in wl)))
    handles.append(Patch(facecolor="none", edgecolor="red", label="UAV hyperspectral footprint"))
    foot[1].legend(handles=handles, loc="center", ncol=2 if len(handles) > 2 else 1, frameon=True, edgecolor="0.3", fontsize=10,
                                title="Legend", title_fontsize=11, handlelength=2.2, handleheight=1.2)
    # north arrow (right cell)
    na = foot[-1]
    na.set_xlim(0, 1); na.set_ylim(0, 1)
    na.annotate("", xy=(0.5, 0.8), xytext=(0.5, 0.2),
                arrowprops=dict(facecolor="black", edgecolor="black", width=4, headwidth=14, headlength=14))
    na.text(0.5, 0.84, "N", ha="center", va="bottom", fontsize=13, fontweight="bold")
    fig.suptitle(f"{site}: classifier comparison at {abs(T.a):g} m, cropped to the UAV hyperspectral footprint\n"
                 f"(bare ground, grass and shadow in white)", fontsize=12)
    out = maps / f"{site}_classifier_comparison"
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"  comparison figure -> {out}.png / .pdf")


# =====================================================================
# main
# =====================================================================
def main():
    for d in ("models", "maps", "reports"):
        (OUT_DIR / d).mkdir(parents=True, exist_ok=True)
    rep = OUT_DIR / "reports"
    if "--plot-only" in sys.argv:                 # only the comparison figure, from maps already written
        for s_ in (RASTER_SITES or SITE_LIST):
            plot_comparison(s_)
        return
    sys.stdout = base.Tee(rep / "log_crown_resnet.txt")
    log(f"Work drive (temp, torch cache, chips): {WORK_DIR}  {free_gb(WORK_DIR):.1f} GB free")
    log(f"Outputs (models, maps, reports):        {OUT_DIR}  {free_gb(OUT_DIR):.1f} GB free")
    if free_gb(WORK_DIR) < 5:
        log("  WARNING: less than 5 GB free on the work drive - the hyperspectral chip stacks need ~1 GB per site")
    if str(OUT_DIR.resolve()).upper().startswith("C:"):
        log("  WARNING: OUT_DIR is on C: - set RABET_DATA_DIR (or OUT_DIR) to another drive")
    log(f"\n#### RaBET {'1 m pixel' if PIXEL_1M else 'crown'} ResNet / CNN / RF  {datetime.now():%Y-%m-%d %H:%M}  "
        f"device={DEVICE}  chips {CHIP_PX} px x {CHIP_RES:g} m"
        + ("  (every data set from its 1 m stack; samples = 1 m training pixels)" if PIXEL_1M else
           f", UAV channels={CHANNELS}{'+chm' if USE_CHM else ''}") + " ####")
    pick_stacks()
    dsets, cover = [], {}
    for ds in DATASETS:
        if ds == "UAV_hyperspec" and not PIXEL_1M:
            cover[ds] = list(SITE_LIST)
        else:
            cover[ds] = [s for s in SITE_LIST if _exists(STACK_FEATURES[ds][s])]
            miss = [s for s in SITE_LIST if s not in cover[ds]]
            if miss:
                log(f"  !! {ds}: no CNN_V2.py stack for {', '.join(miss)} ({STACK_FEATURES[ds][miss[0]]})"
                    + (" - left out there" if cover[ds] else f" - {ds} left out (run CNN_V2.py with '{ds}' in RUN_DATASETS)"))
        if cover[ds]:
            dsets.append(ds)
    log("Data sets: " + ", ".join(f"{ds} ({', '.join(cover[ds])})" for ds in dsets))
    data = {ds: {} for ds in dsets}
    chan, makers, crss, tilers = {}, {}, {}, {}
    for si, s in enumerate(SITE_LIST):
        if PIXEL_1M:                               # 1 m: everything from the 1 m stacks, no 0.1 m image needed
            if not any(s in cover[ds] for ds in dsets):
                continue
            hs = chm_src = None
            with rasterio.open(STACK_FEATURES["UAV_hyperspec"][s]) as _src:
                crs_s = _src.crs
        else:
            hs = HSImage(s)
            chm_src = rasterio.open(chm_path(s))
            log(f"  [{s}] CHM {chm_path(s).name}: {abs(chm_src.transform.a):.3f} m")
            if chm_src.crs != hs.src.crs:
                raise ValueError(f"[{s}] CHM and hyperspectral are in different CRSs ({chm_src.crs} vs {hs.src.crs})")
            crs_s = hs.src.crs
        crss[s] = crs_s
        rows_s, meta = sample_rows(s, crs_s)
        meta = assign_folds(meta, si)            # folds from ALL samples -> the same for every data set
        here = [ds for ds in dsets if s in cover[ds]]          # data sets that cover this site
        makers[s], keeps, Xs = {}, {}, {}
        tilers.setdefault(s, {})
        for ds in here:
            if ds == "UAV_hyperspec" and not PIXEL_1M:
                make, names = uav_maker(hs, chm_src), channel_names()
                tiler = uav_tiler(hs, chm_src)
                inputs = ()
                cache = chip_file(f"chips_{s}_{CHIP_PX}px_{CHIP_RES:g}m_{CHANNELS}"
                                  f"{'_chm' if USE_CHM else ''}{'_mask' if USE_MASK else ''}.npz")
            elif ds in STACK_DATASETS:
                st = StackImage(ds, s, crs_s)
                make, names = stack_maker(st), st.channel_names()
                tiler = stack_tiler(st)
                inputs = (st.path,) + ((Path(st.chm.name),) if st.chm is not None else ())
                cache = chip_file(f"chips_{s}_{ds}{'_shifted' if st.shifted else ''}_{CHIP_PX}px_{CHIP_RES:g}m"
                                  f"{'_chm' if st.chm is not None else ''}{'_mask' if USE_MASK else ''}.npz")
            else:
                raise ValueError(f"unknown data set {ds}")
            if chan.setdefault(ds, names) != names:
                log(f"  !! [{s}] {ds}: the stack here has other layers than at the other site ({len(names)} vs "
                    f"{len(chan[ds])}) - {ds} left out at {s}")
                continue
            kp, Xd = cut_chips(s, ds, rows_s, meta, make, cache, len(names), inputs)
            if kp.sum() < max(10, MIN_SITE_DATA * len(kp)):
                log(f"  !! [{s}] {ds}: data at only {int(kp.sum())} of {len(kp)} samples - left out at {s} "
                    f"(no model, map or comparison there)")
                continue
            makers[s][ds] = make
            tilers[s][ds] = tiler
            keeps[ds], Xs[ds] = kp, Xd
        here = [ds for ds in here if ds in keeps]
        for ds in dsets:
            if s in cover[ds] and ds not in here:
                cover[ds].remove(s)
        if not here:
            log(f"  !! [{s}] no data set has data at the samples here")
            continue
        common = np.logical_and.reduce([keeps[ds] for ds in here])
        if COMMON_SAMPLES and len(here) > 1:
            log(f"  [{s}] samples with data in every data set at this site: {int(common.sum())} of {len(meta)} ("
                + ", ".join(f"{ds}: {int(keeps[ds].sum())}" for ds in here) + ")")
        for ds in here:
            k = common if COMMON_SAMPLES else keeps[ds]
            pos = np.cumsum(keeps[ds]) - 1             # row -> position among the cached (kept) chips
            m = meta[k].reset_index(drop=True)
            data[ds][s] = dict(meta=m, X=Xs[ds][pos[k]], names=chan[ds])
            if ds == here[0] or not COMMON_SAMPLES:
                log(f"  [{s}] samples{'' if COMMON_SAMPLES else ' (' + ds + ')'}: "
                    + ", ".join(f"{a}={b}" for a, b in m["label"].value_counts().items())
                    + f"   | per fold: " + ", ".join(f"{a}:{b}" for a, b in m["fold"].value_counts().sort_index().items()))
    pd.concat([d[s]["meta"].assign(dataset=ds) for ds, d in data.items() for s in d]) \
        .groupby(["dataset", "site", "label"]).size().rename("samples").to_csv(rep / "samples_per_class.csv")
    if "--chips-only" in sys.argv:
        log("\n--chips-only: chips cut and counted, nothing trained")
        return
    rows, fitted, oofs = [], {}, {}
    if "--map-only" in sys.argv:
        # reuse the fold models saved by an earlier run (models/<tag>_fold<k>.pt): no retraining
        for ds in dsets:
            for t in TRAIN_ON:
                if t != "POOLED" and t not in cover[ds]:
                    continue
                tag = model_tag(ds, t)
                files = sorted((OUT_DIR / "models").glob(f"{tag}_fold*.pt"))
                if not files:
                    log(f"  !! no saved models for {tag} - run without --map-only first"); continue
                models = []
                for fp in files:
                    ck = torch.load(fp, map_location=DEVICE, weights_only=False)
                    if list(ck["channels"]) != chan[ds]:
                        raise ValueError(f"{fp.name} was trained on other channels - retrain")
                    m = build_resnet(len(chan[ds]), len(ck["names"]))
                    m.load_state_dict(ck["state"]); m.to(DEVICE).eval()
                    models.append(dict(model=m, mu=ck["mu"], sd=ck["sd"]))
                cnn_models = []
                for fp in sorted((OUT_DIR / "models").glob(f"{cnn_tag(tag)}_fold*.pt")):
                    ck2 = torch.load(fp, map_location=DEVICE, weights_only=False)
                    if list(ck2["channels"]) != chan[ds] or tuple(ck2.get("widths", CNN_WIDTHS)) != tuple(CNN_WIDTHS):
                        log(f"    {fp.name}: other channels / CNN_WIDTHS - not used"); continue
                    m2 = build_cnn(len(chan[ds]), len(ck2["names"]))
                    m2.load_state_dict(ck2["state"]); m2.to(DEVICE).eval()
                    cnn_models.append(dict(model=m2, mu=ck2["mu"], sd=ck2["sd"]))
                rf_models = []
                for fp in sorted((OUT_DIR / "models").glob(f"{tag.replace('resnet18', 'RF')}_fold*.joblib")):
                    try:
                        import joblib
                        z = joblib.load(fp)
                        rf_models.append(dict(rf=z["rf"], med=z["med"]))
                    except Exception as e:
                        log(f"    could not load {fp.name}: {e}")
                fitted[(ds, t)] = dict(models=models, names=list(ck["names"]), tag=tag, rf_models=rf_models,
                                       cnn_models=cnn_models, channels=chan[ds])
                log(f"  [{tag}] loaded {len(models)} saved fold models, {len(cnn_models)} CNN fold models"
                    + (f" + {len(rf_models)} RF fold models" if rf_models else
                       " (no saved RF fold models - crowns get no RF class; run without --map-only once)"))
    else:
        for ds in dsets:
            for t in TRAIN_ON:
                f = run_model(ds, t, data[ds], rows, rep, oofs)
                if f is not None:
                    fitted[(ds, t)] = f
                pd.DataFrame(rows).to_csv(rep / "summary_crown_resnet.csv", index=False)
        log("\n############ SUMMARY ############")
        log(pd.DataFrame(rows).round(3).to_string(index=False))
        if len(dsets) > 1:
            compare_datasets(oofs, rep / "dataset_comparison_crowns.csv")
    if MAP_RASTER:
        for (ds, t), f in fitted.items():
            for s in (SITE_LIST if t == "POOLED" else [t]):
                if ds not in tilers.get(s, {}) or (RASTER_SITES and s not in RASTER_SITES):
                    continue
                if "--map-site" in sys.argv and s != sys.argv[sys.argv.index("--map-site") + 1]:
                    continue
                map_raster(s, f, tilers[s][ds], crss[s])        # ResNet, CNN and RF in one pass
    if MAP_ALL_CROWNS:
        for (ds, t), f in fitted.items():
            for s in (SITE_LIST if t == "POOLED" else [t]):
                if ds not in makers.get(s, {}):
                    continue
                if "--map-site" in sys.argv and s != sys.argv[sys.argv.index("--map-site") + 1]:
                    continue
                map_crowns(s, f, makers[s][ds], crss[s])
    if MAP_RASTER and PLOT_COMPARISON:
        for s_ in (RASTER_SITES or SITE_LIST):
            try:
                plot_comparison(s_)
            except Exception as e:                # a figure problem must not cost the run
                log(f"  !! comparison figure of {s_} failed: {e}")
    json.dump(dict(datasets=dsets, channels=chan, chip_px=CHIP_PX, chip_res=CHIP_RES, train_on=TRAIN_ON,
                   common_samples=COMMON_SAMPLES, pretrained=PRETRAINED),
              open(OUT_DIR / "models" / "settings.json", "w"), indent=1)
    log(f"\nOutputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
