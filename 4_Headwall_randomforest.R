#Code originally written by Cynthia L. Norton, University of Arizona, 2020
#RaBET STEP 2 -- RANDOM FOREST CLASSIFICATION of the three data sets, ONE set of training points
#
#Reads the feature stacks made by RaBET_01_indices_features.R (OUT_DIR/features_manifest.csv).
#NEON_<year> (index + CHM tiffs, mode = "tiffs"; years set in NEON_YEARS) is built into a feature stack by
#this script (section 4), or taken from the CNN script when it has built the same stack.
#The three classifications are made the same way, so differences come from the data:
#  * same training points (grass / mes shapefiles) and class codes
#  * same 1 m grid at each site, clipped to the site boundary
#  * same training pixels: with COMMON_PIXELS = TRUE only pixels with valid data in ALL
#    data sets are used, and the woody CHM check uses one CHM (CHM_CHECK_FROM)
#  * same spatial-block CV folds (25 m blocks), same Random Forest settings, same seed
#
#Classes: 1 Bareground, 2 Grass, 3 Mesquite, 4 Lotebush (SRM), 5 Shadow.
#Shadow training is per site: each site uses ONLY its own shadow file (SITES$<site>$shadow_points, or found by name:
#<its points file name>_shadow*.shp, e.g. training_SRER_grass_shadow_hyperspec.shp for SRG). A shadow file with all
#classes replaces the site's points file; a file with only Shadow points is added to it. No file = no Shadow class there.
#Shadow is trained like any other class; maps also get <site>_RF_<model>_shadow_mask.tif and the mapped cover is
#reported with and without shadow.
#
#Validation (against the training points), for every data set:
#  - spatial-block CV out-of-fold accuracy (each point predicted by a model that never saw its block)
#  - cross-site: SRG model -> SRM points, SRM model -> SRG points
#  - data set comparison: same held-out pixels, McNemar test (optimistic: pixels are autocorrelated)
#
#Outputs: OUT_DIR/
#  maps/<dataset>/<site>_RF_<model>_class.tif, _prob.tif, _quicklook.png
#  models/<dataset>_RF_<model>.rds, reports/importance_<dataset>_<model>.csv/.png
#  reports/classes.csv, summary_RF.csv, dataset_comparison_RF.csv, confusion_*.csv, oof_*.csv, log_RF.txt
#
#Settings are at the top of this script (section 0) and are the same as in RaBET_01_indices_features.R.

##############################################################################
# 0. SETTINGS -- the SAME block is at the top of RaBET_01_indices_features.R and
#    RaBET_02_RF_classification.R. If you change one, copy it to the other.
#    (<-- = check / set these)
##############################################################################

library(terra)
library(randomForest)
library(caret)
options(width = 200)


DATA_DIR <- Sys.getenv("RABET_DATA_DIR", "D:/projects/RaBET/RaBET_NN/data")   # <--
HS_DIR   <- file.path(DATA_DIR, "SRER_UAV", "SRER_hyperspec_lidar")
MS_DIR   <- file.path(DATA_DIR, "SRER_UAV", "SRER_multispec_lidar")
NAIP_DIR <- file.path(DATA_DIR, "NAIP_3DEP_fused")
# NEON: one folder per year under NEON_ROOT (NEON_ROOT/2024, NEON_ROOT/2021, ...) with index + CHM tiffs.
# Every year in NEON_YEARS becomes its own data set NEON_<year>, so years can be compared side by side.
NEON_ROOT  <- Sys.getenv("RABET_NEON_ROOT", "Z:/RaBET_CLN/RaBET_species/NEON_SRER")   # <--
NEON_YEARS <- c("2022")   # <-- e.g. c("2019", "2021", "2024"); the log lists the years found in NEON_ROOT
OUT_DIR  <- file.path(DATA_DIR, "SRER_UAV", "RF_3datasets")

USE_PYTHON_FEATURES <- TRUE                                                  # reuse the CNN script's features
PY_FEATURES_DIR     <- file.path(DATA_DIR, "classification")   # <-- = OUT_DIR of rabet_cnn_3datasets.py
# shifted feature stacks: every .tif under this folder with 'features_<RES>m_shifted' in its path (a folder of
# that name or the file name) whose path also names the data set (UAV_hyperspec, NEON_2022, ...) and the site
SHIFTED_DIR         <- Sys.getenv("RABET_SHIFTED_DIR", "D:/projects/RaBET/RaBET_NN/data/classification")   # <--

# ---- WORK DRIVE: terra and GDAL temp files go here, NOT on C: (C: is full) ----
#   Same folder as the CNN and ResNet scripts. terra spills big rasters (project / merge / predict) to
#   its temp folder; those files are deleted at the end of the run.
#   The first folder in the list that can be written to is used.
WORK_DIR_CANDIDATES <- c(Sys.getenv("RABET_WORK_DIR", ""),                        # <-- or set RABET_WORK_DIR
                         "D:/RaBET_work",
                         "//snre-gaea/projects/RaBET/RaBET_NN/RaBET_work",          # on gaea (same as the ResNet)
                         file.path(dirname(DATA_DIR), "RaBET_work"))
WORK_DIR <- NA
for (wd in WORK_DIR_CANDIDATES[nzchar(WORK_DIR_CANDIDATES)]) {
  ok <- suppressWarnings(dir.create(file.path(wd, "terra_tmp"), FALSE, TRUE) | dir.exists(file.path(wd, "terra_tmp")))
  tf <- file.path(wd, "terra_tmp", ".write_test")
  if (ok && suppressWarnings(file.create(tf))) { unlink(tf); WORK_DIR <- wd; break }
}
if (is.na(WORK_DIR))
  stop("No writable work folder in: ", paste(WORK_DIR_CANDIDATES[nzchar(WORK_DIR_CANDIDATES)], collapse = ", "),
       ". Set the RABET_WORK_DIR environment variable to a folder you can write to.")
TERRA_TEMP <- file.path(WORK_DIR, "terra_tmp")
dir.create(file.path(WORK_DIR, "tmp"), FALSE, TRUE)
Sys.setenv(CPL_TMPDIR = file.path(WORK_DIR, "tmp"))         # GDAL temp files
terraOptions(tempdir = TERRA_TEMP, memfrac = 0.6, progress = 0)

# ---- Sites: boundary + training points (shared by all data sets) ----
SITES <- list(
  SRG = list(boundary = file.path(HS_DIR, "SRG_200m_square.shp"),
             points   = file.path(MS_DIR, "grass", "training_SRER_grass.shp"),
             shadow_points = "training_SRER_grass_shadow_hyperspec.shp",   # <-- this site's OWN shadow training
             default_class = NA,                # <-- class for points without one, e.g. "Grass"
             aliases  = c("srg", "grass")),     # file/folder names that belong to this site
  SRM = list(boundary = file.path(HS_DIR, "SRM_350m_square.shp"),
             points   = file.path(MS_DIR, "mes", "training_SRER_mes.shp"),
             shadow_points = NA,   # <-- NA = look for training_SRER_mes_shadow*.shp; none found = no Shadow class here
             default_class = NA,                # <-- e.g. "Mesquite"
             aliases  = c("srm", "mes"))
)

hs_site <- function(name) {
  g <- file.path(HS_DIR, paste0(name, ".gpro"))
  list(hyperspectral = file.path(g, "spectral_outputs", paste0(name, "_vnir_swir_combined.tif")),
       wavelengths   = NULL,              # optional: numeric vector of band wavelengths (nm)
       envi_hdr      = file.path(g, "products", paste0(name, c("_VNIR_Orthomosaic.hdr", "_SWIR_Orthomosaic.hdr"))),
       chm           = file.path(g, "lidar_outputs", paste0(name, c("_CHM_HyperspecRes_Clipped.tif", "_CHM_1m_Clipped.tif"))))
}

HS_INDICES        <- c("NDVI","EVI","MSAVI","NDRE","CIre","MCARI","PRI","mARI","CRI","PSRI",
                       "WBI","NDWI","NDII","MSI","NDNI","NDLI","CAI","NDTI")
BROADBAND_INDICES <- c("NDVI","GNDVI","SAVI","MSAVI","EVI","NDRE","CIre","CIg")

# ---- The three data sets ----
#   sites = list() -> files found automatically in 'dir'; or list(spectral = c(files), chm = c(files))
#   band_wl: nominal centre wavelength (nm) of each band, for the indices
#   band_order: band order assumed when a multi-band file has no band names
DATASETS <- list(
  UAV_hyperspec = list(dir = HS_DIR, mode = "hyperspectral",
                       sites = list(SRG = hs_site("SRG"), SRM = hs_site("SRM")),
                       indices = HS_INDICES, index_tol = 12),
  UAV_multispec = list(dir = MS_DIR, mode = "bands",
                       sites = list(SRG = list(), SRM = list()),
                       band_wl = c(blue = 475, green = 560, red = 668, rededge = 717, nir = 842),  # MicaSense
                       band_order = c("blue", "green", "red", "nir", "rededge"),
                       indices = BROADBAND_INDICES, index_tol = 60),
  NAIP_3DEP     = list(dir = NAIP_DIR, mode = "bands",
                       sites = list(SRG = list(), SRM = list()),
                       band_wl = c(blue = 470, green = 555, red = 640, nir = 850),               # NAIP
                       band_order = c("red", "green", "blue", "nir"),
                       indices = BROADBAND_INDICES, index_tol = 60)
)
# ready-made tiffs (NEON AOP L3: one tif per index per 1 km tile + CHM tiles, or multi-band tifs with band
# names). Built into a feature stack by THIS script (section 4), not by step 1. indices = names to look for
# in the file / band names.
for (yr in NEON_YEARS)
  DATASETS[[paste0("NEON_", yr)]] <- list(dir = file.path(NEON_ROOT, yr), mode = "tiffs",
                                          sites = list(SRG = list(), SRM = list()),
                                          indices = c("ARVI","EVI","NDLI","NDNI","NDVI","PRI","SAVI",   # veg indices
                                                      "MSI","NDII","NDWI","WBI", "LAI", "fPAR", "Albedo"))
RUN_DATASETS   <- c("UAV_hyperspec", "UAV_multispec", "NAIP_3DEP", paste0("NEON_", NEON_YEARS))   # <-- a data set
#   that does not cover a site (NAIP_3DEP: its CHM has 0% at SRM) is used at the other site only
COMMON_PIXELS  <- TRUE              # same pixels for every data set (valid in all of them)
CROSS_SITE     <- FALSE             # TRUE = also map / test each site's model at the other site (SRG model -> SRM, ...)
MIN_SITE_DATA  <- 0.05              # a data set with complete data at < 5% of a site's labelled pixels is left out
# THERE (NAIP_3DEP at SRM), so it does not empty the common pixels
CHM_CHECK_FROM <- "UAV_hyperspec"   # CHM used for the woody check for all data sets; NA = each its own

# ---- Training points ----
CLASS_FIELD      <- "Id"          # <-- attribute column with the class; NA = find the column whose values are all 1-3
CLASS_RENAME     <- c("1" = "Bareground", "2" = "Grass", "3" = "Mesquite", "4" = "Lotebush",   # <-- SRM has 4 = Lotebush
                      "5" = "Shadow")                                                          # SRG has 5 = Shadow
SHADOW_CLASS     <- "Shadow"        # trained like any class; its pixels are also written as a shadow mask and
# left out of the "mapped cover" percentages (NA = no special handling)
CLASS_COLS       <- c(Bareground = "#c8a46e", Grass = "#9bc53d", Mesquite = "#2e6b30", Lotebush = "#4f81bd",
                      Shadow = "#3a3a3a")   # map colours by class name (other classes get spare colours)
IGNORE_CLASSES   <- character(0)
WOODY_CLASSES    <- character(0)    # CHM height check OFF. To turn on: c("Mesquite", "Lotebush")
WOODY_MIN_CHM    <- 0.75
NONWOODY_MAX_CHM <- 0.75
N_PER_CLASS      <- 4000            # max training pixels per class per site

# ---- Grid / spectra / CHM ----
RES          <- 1.0       # <-- pixel size (m), the same for all data sets
GRID_CRS     <- "EPSG:26912"        # NA = CRS of the site boundary (must be projected), e.g. "EPSG:26912"
HS_WL_RANGE  <- c(400, 2400)
HS_WL_STEP   <- 10
HS_BAD_WL    <- list(c(1340, 1460), c(1790, 1980))
HS_MIN_VALID <- 0.9
N_PCA        <- 15        # only used when HS_FEATURES = "pca"
HS_FEATURES  <- "species" # <-- "species" = Norton et al. 2022 indices (no PCA); "pca" = old PCs + indices
HS_KEEP_BANDS <- FALSE    # TRUE = also use the reflectance at the 18 wavelengths the indices use (as wl_ predictors)
CHM_COVER_H  <- 0.5
IDX_CLIP     <- 50

# ---- Feature sets (band-name prefixes; pc_ = hyperspectral PCs, b_ = broad bands) ----
FEATURE_SETS <- list(
  SPEC_IDX_CHM = c("pc_", "b_", "wl_", "idx_", "chm_"),
  IDX_CHM      = c("idx_", "chm_"),
  SPEC_CHM     = c("pc_", "b_", "wl_", "chm_"),
  SPEC_IDX     = c("pc_", "b_", "wl_", "idx_")
)
RUN_FEATURE_SETS <- c("SPEC_IDX_CHM")       # <-- add others to compare (e.g. "SPEC_IDX" = no LiDAR)
TRAIN_ON         <- c("SRG", "SRM")      # one model per site, no pooled model (SRG has no Lotebush)

# ---- Random Forest / CV ----
NTREE        <- 500
MTRY         <- NA       # NA = randomForest default (sqrt of n predictors)
BALANCE      <- TRUE     # balanced bootstrap (same number of pixels per class in every tree)
BALANCE_MIN  <- 30       # ...but never fewer than this many pixels per class per tree: a rare class (2 Lotebush
# points, a few Shadow points) is drawn in full and the others get BALANCE_MIN, instead of
# every tree seeing only as many pixels of each class as the rarest class has
K_FOLDS      <- 5
FOLD_BLOCK_M <- 25
SEED         <- 42
REBUILD      <- FALSE    # TRUE = rebuild the NEON feature stacks from the tiffs even if they exist
# FALSE = an existing features_<RES>m*.tif is used as it is (nothing is rebuilt)
PREFER_SHIFTED <- TRUE   # TRUE = use the features_<RES>m_shifted stacks in SHIFTED_DIR wherever they exist,
# for every data set (see shifted_candidates)

##############################################################################
# 1. SHARED HELPERS
##############################################################################

for (d in c("maps", "models", "reports")) dir.create(file.path(OUT_DIR, d), FALSE, TRUE)
log_con <- NULL
open_log <- function(name, title) {
  log_con <<- file(file.path(OUT_DIR, "reports", name), open = "at")
  say("\n#### ", title, "  ", format(Sys.time(), "%Y-%m-%d %H:%M"), "  res = ", RES, " m ####")
}
say <- function(...) { s <- paste0(...); cat(s, "\n"); if (!is.null(log_con)) cat(s, "\n", file = log_con) }

find_file <- function(path, search_dirs = c(HS_DIR, MS_DIR, NAIP_DIR, file.path(DATA_DIR, "SRER_UAV"))) {
  for (p in path) if (file.exists(p)) return(normalizePath(p, "/"))
  for (p in path) for (d in search_dirs) {
    hits <- list.files(d, pattern = paste0("^", gsub("\\.", "\\\\.", basename(p)), "$"),
                       recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
    hits <- hits[!grepl("/(cnn|rf_)[^/]*/", tolower(hits))]
    if (length(hits)) { say("    found ", basename(p), " at ", hits[1]); return(hits[1]) }
  }
  NA_character_
}

site_template <- function(geom) {
  e <- as.vector(ext(geom))
  e <- c(floor(e[1] / RES) * RES, ceiling(e[2] / RES) * RES, floor(e[3] / RES) * RES, ceiling(e[4] / RES) * RES)
  rast(ext(e), resolution = RES, crs = crs(geom))
}

native_res <- function(r, crs_to) {
  if (same.crs(r, crs_to)) return(res(r)[1])
  e <- ext(project(as.polygons(ext(r), crs = crs(r)), crs_to))
  (xmax(e) - xmin(e)) / ncol(r)
}

overlaps_site <- function(r, geom) {
  if (crs(r) == "") return(FALSE)
  p <- project(as.polygons(ext(r), crs = crs(r)), crs(geom))
  any(is.related(p, geom, "intersects"))
}

# project a source raster onto the site grid: averaging when the source is finer, bilinear otherwise
to_grid <- function(r, tmpl, geom, method_fine = "average") {
  cut <- project(buffer(geom, 3 * RES), crs(r))
  r <- crop(r, cut, snap = "out")
  m <- if (native_res(r, crs(tmpl)) < 0.75 * RES) method_fine else "bilinear"
  project(r, tmpl, method = m)
}

rbind_fill <- function(...) {
  l <- list(...); cols <- unique(unlist(lapply(l, names)))
  do.call(rbind, lapply(l, function(d) { for (c in setdiff(cols, names(d))) d[[c]] <- NA; d[, cols] }))
}

finite <- function(x) ifel(is.na(x) | is.infinite(x), NA, x)

# ---- sites + 1 m grid (sets SITES paths, grid_crs, geoms, tmpls) ----
# this site's own shadow training file: the name set in SITES$<site>$shadow_points, else <points stem>_shadow*.shp
# found next to the points file or anywhere under the search folders. Another site's file never matches,
# because the name starts with this site's own points file name.
find_shadow_file <- function(s) {
  cfg <- SITES[[s]]
  if (!is.null(cfg$shadow_points) && !is.na(cfg$shadow_points)) {
    f <- find_file(c(cfg$shadow_points, file.path(dirname(cfg$points), basename(cfg$shadow_points))))
    if (is.na(f)) say("  WARNING [", s, "]: shadow training ", cfg$shadow_points, " not found - no Shadow class at ", s)
    return(f)
  }
  if (is.na(cfg$points)) return(NA_character_)
  stem <- sub("\\.shp$", "", basename(cfg$points), ignore.case = TRUE)
  pat  <- paste0("^", gsub("([.()+^$])", "\\\\\\1", stem), "_shadow.*\\.shp$")
  dirs <- unique(c(dirname(cfg$points), HS_DIR, MS_DIR, NAIP_DIR, file.path(DATA_DIR, "SRER_UAV")))
  hits <- unlist(lapply(dirs[dir.exists(dirs)], list.files, pattern = pat, recursive = TRUE, full.names = TRUE,
                        ignore.case = TRUE))
  hits <- unique(hits[!grepl("/(cnn|rf_)[^/]*/", tolower(hits))])
  if (length(hits) > 1) say("  note [", s, "]: ", length(hits), " shadow training files, using the first: ",
                            paste(hits, collapse = ", "))
  if (length(hits)) hits[1] else NA_character_
}

setup_sites <- function() {
  for (s in names(SITES)) {
    SITES[[s]]$boundary <<- find_file(SITES[[s]]$boundary)
    SITES[[s]]$points   <<- find_file(SITES[[s]]$points)
    SITES[[s]]$shadow_points <<- find_shadow_file(s)
    if (is.na(SITES[[s]]$boundary)) stop("[", s, "] site boundary not found")
  }
  b0 <- vect(SITES[[1]]$boundary)
  grid_crs <<- if (!is.na(GRID_CRS)) GRID_CRS else crs(b0)
  if (is.lonlat(rast(crs = grid_crs))) stop("Grid CRS is not projected - set GRID_CRS, e.g. 'EPSG:26912'")
  geoms <<- list(); tmpls <<- list()
  for (s in names(SITES)) {
    geoms[[s]] <<- aggregate(project(vect(SITES[[s]]$boundary), grid_crs))
    tmpls[[s]] <<- site_template(geoms[[s]])
    say("Site ", s, ": ", round(expanse(geoms[[s]]) / 1e4, 1), " ha, grid ", nrow(tmpls[[s]]), " x ", ncol(tmpls[[s]]), " px")
  }
}

# ---- where the feature stacks live (written by 01, read by 02) ----
MANIFEST <- file.path(OUT_DIR, "features_manifest.csv")

own_feature_paths <- function(ds) {
  hs_species <- DATASETS[[ds]]$mode == "hyperspectral" && HS_FEATURES == "species"
  ftag <- if (hs_species) paste0("_species", if (HS_KEEP_BANDS) "_bands" else "") else ""
  setNames(file.path(OUT_DIR, ds, names(SITES), paste0("features_", RES, "m", ftag, ".tif")), names(SITES))
}

# the CNN script's stacks (multispec / NAIP / NEON, or hyperspectral with HS_FEATURES = "pca"), if usable.
# Returns the sites that have one (NAIP_3DEP: SRG only), or NULL.
py_feature_paths <- function(ds) {
  if (!USE_PYTHON_FEATURES || (DATASETS[[ds]]$mode == "hyperspectral" && HS_FEATURES == "species")) return(NULL)
  py <- setNames(file.path(PY_FEATURES_DIR, ds, names(SITES), paste0("features_", RES, "m.tif")), names(SITES))
  py <- py[file.exists(py)]
  if (!length(py)) return(NULL)
  same <- sapply(names(py), function(s) compareGeom(rast(py[s]), tmpls[[s]], stopOnError = FALSE))
  for (s in names(py)[!same]) {                  # CNN grid (its own CRS / origin): resampled onto the RF grid when read
    LAYER_GRID[[norm_path(py[s])]] <- s
    say("  [", ds, " ", s, "] CNN feature stack ", py[s], " is on another grid - resampled onto the RF's ", RES,
        " m grid in memory (bilinear) when read")
  }
  py
}

# Shifted stacks of one data set + site: .tif files under SHIFTED_DIR (then OUT_DIR, PY_FEATURES_DIR) with
# 'features_<RES>m_shifted' in the path, the data set name in the path, and the site (or an alias) as a
# word in the path. Handles e.g.
#   <dir>/<dataset>/<site>/features_1m_shifted.tif
#   <dir>/features_1m_shifted/<dataset>/<site>/features_1m.tif
#   <dir>/<dataset>/<site>/features_1m_shifted/<anything>.tif
#   <dir>/features_1m_shifted/<dataset>_<site>.tif
.tif_list <- new.env()
shifted_candidates <- function(ds, s) {
  tag  <- tolower(paste0("features_", RES, "m_shifted"))
  mine <- unique(tolower(c(s, SITES[[s]]$aliases)))
  oth  <- unique(tolower(unlist(lapply(setdiff(names(SITES), s), function(o) c(o, SITES[[o]]$aliases)))))
  want_species <- DATASETS[[ds]]$mode == "hyperspectral" && HS_FEATURES == "species"
  roots <- unique(normalizePath(c(SHIFTED_DIR, OUT_DIR, PY_FEATURES_DIR), "/", mustWork = FALSE))
  hits <- data.frame(f = character(0), k = numeric(0), sp = logical(0), n = numeric(0))
  for (k in seq_along(roots)) {
    rt <- roots[k]
    if (!dir.exists(rt)) next
    if (is.null(.tif_list[[rt]]))
      .tif_list[[rt]] <- list.files(rt, pattern = "\\.tiff?$", recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
    f   <- .tif_list[[rt]]
    rel <- tolower(substring(f, nchar(rt) + 2))
    ok  <- grepl(tag, rel, fixed = TRUE) & !grepl("_grid\\.tiff?$", rel) & grepl(tolower(ds), rel, fixed = TRUE)
    if (!any(ok)) next
    f <- f[ok]; rel <- rel[ok]
    toks <- strsplit(rel, "[^a-z0-9]+")
    sel  <- sapply(toks, function(t) any(t %in% mine) && !any(t %in% oth))
    if (any(sel)) hits <- rbind(hits, data.frame(f = f[sel], k = k,
                                                 sp = grepl("species", tolower(basename(f[sel]))) != want_species,
                                                 n = nchar(rel[sel])))
  }
  hits <- hits[!duplicated(tolower(hits$f)), ]
  hits$f[order(hits$k, hits$sp, hits$n)]
}

# The shifted stack per site (see shifted_candidates), used as it is - no copy is written. Unnamed layers
# (Band_1, Band_2, ...) get the names of the unshifted features_<RES>m.tif, and a stack that is not exactly on
# the site's 1 m grid is resampled onto it in memory, whenever it is read (feat_rast). NULL = none found.
# layer names for stacks whose bands are unnamed (shifted stacks: Band_1, Band_2, ...), keyed by file
LAYER_NAMES <- new.env()
norm_path <- function(p) tolower(normalizePath(p, "/", mustWork = FALSE))
LAYER_GRID  <- new.env()             # stacks to resample onto a site's grid when read (value = site)
feat_rast <- function(p) {            # rast() of a feature stack, with its proper layer names, on the site grid
  r <- rast(p); k <- norm_path(p)
  nm <- LAYER_NAMES[[k]]
  if (!is.null(nm)) names(r) <- nm
  s <- LAYER_GRID[[k]]
  if (!is.null(s)) { r <- project(r, tmpls[[s]], method = "bilinear"); if (!is.null(nm)) names(r) <- nm }
  r
}

has_feature_names <- function(nm) any(sapply(nm, function(n) any(startsWith(n, unique(unlist(FEATURE_SETS))))))

# the unshifted stack of the same data set + site, with layer names and the same number of layers:
# next to the shifted file first, then the RF's own folder, then the CNN script's folder
unshifted_reference <- function(ds, s, shifted, n) {
  pat  <- paste0("^features_", RES, "m(_species|_species_bands)?\\.tif$")
  dirs <- unique(c(dirname(shifted), file.path(OUT_DIR, ds, s), file.path(PY_FEATURES_DIR, ds, s), file.path(SHIFTED_DIR, ds, s)))
  cand <- unique(c(own_feature_paths(ds)[s],
                   unlist(lapply(dirs[dir.exists(dirs)], function(d) list.files(d, pattern = pat, full.names = TRUE, ignore.case = TRUE)))))
  for (p in cand[file.exists(cand)]) {
    nm <- tryCatch(names(rast(p)), error = function(e) NULL)
    if (length(nm) == n && has_feature_names(nm)) return(p)
  }
  NA_character_
}

# At a site WITHOUT a shifted stack: the unshifted features_<RES>m*.tif with exactly the layers of the shifted
# stack (e.g. the CNN script's PCA stack in SHIFTED_DIR, not the RF's species stack), so both sites keep the
# same predictors. A stack off the 1 m grid is resampled onto it in memory when read. NA = none.
matching_stack <- function(ds, s, want) {
  pat  <- paste0("^features_", RES, "m.*\\.tif$")
  dirs <- unique(c(file.path(SHIFTED_DIR, ds, s), file.path(OUT_DIR, ds, s), file.path(PY_FEATURES_DIR, ds, s)))
  cand <- unlist(lapply(dirs[dir.exists(dirs)], list.files, pattern = pat, full.names = TRUE, ignore.case = TRUE))
  cand <- cand[!grepl("shifted", basename(cand), ignore.case = TRUE)]
  for (p in cand) {
    nm <- tryCatch(names(rast(p)), error = function(e) NULL)
    if (identical(nm, want)) {
      if (!compareGeom(rast(p), tmpls[[s]], stopOnError = FALSE)) LAYER_GRID[[norm_path(p)]] <- s
      return(p)
    }
  }
  NA_character_
}

shifted_feature_paths <- function(ds) {
  if (!PREFER_SHIFTED) return(NULL)
  out <- character(0)
  for (s in names(SITES)) {
    cand <- shifted_candidates(ds, s)
    if (!length(cand)) next
    if (length(cand) > 1) say("  note [", ds, " ", s, "]: ", length(cand), " shifted stacks found, using the first: ",
                              paste(cand, collapse = ", "))
    f <- cand[1]; r <- rast(f)
    nm <- names(r)
    named <- has_feature_names(nm)
    if (!named) {                     # shifting tools often drop the band names: take them from the unshifted stack
      ref <- unshifted_reference(ds, s, f, nlyr(r))
      if (is.na(ref)) {
        say("  WARNING [", ds, " ", s, "]: ", f, " has no layer names (", paste(head(nm, 3), collapse = ", "),
            ", ...) and no unshifted features_", RES, "m*.tif with the same ", nlyr(r),
            " layers was found to take them from - the shifted stack is NOT used at ", s)
        next
      }
      nm <- names(rast(ref))
      say("  [", ds, " ", s, "] ", basename(f), " has no layer names - taking the ", length(nm),
          " names of ", ref, ": ", paste(nm, collapse = ", "))
    }
    # nothing is written: names (and, if needed, the 1 m grid) are applied whenever the stack is read (feat_rast)
    if (!named) LAYER_NAMES[[norm_path(f)]] <- nm
    if (!compareGeom(r, tmpls[[s]], stopOnError = FALSE)) {
      LAYER_GRID[[norm_path(f)]] <- s
      say("  [", ds, " ", s, "] ", basename(f), " is not exactly on the site's ", RES,
          " m grid - resampled onto it in memory (bilinear) when read")
    }
    out[s] <- f
  }
  if (length(out)) out else NULL
}

##############################################################################
# 4. DATA SETS GIVEN AS READY-MADE TIFFS (mode = "tiffs", e.g. NEON AOP L3)
#    Every .tif under the folder is sorted by name into an index (NDVI, PRI, ...) or the CHM.
#    Tiles of the same variable are mosaicked, put on the site's 1 m grid, and stacked:
#      idx_<INDEX>  (averaged if the source is finer than RES, bilinear otherwise; clipped to +-IDX_CLIP)
#      chm_max, chm_mean, chm_sd, chm_cover (fraction >= CHM_COVER_H)
#    Written to OUT_DIR/<dataset>/<site>/features_<RES>m.tif and added to features_manifest.csv.
##############################################################################

TIFF_SKIP_TOKENS <- c("ERROR", "WEATHER", "QA", "ASPECT", "SLOPE", "DTM", "DSM", "DEM", "RGB", "CAMERA", "MASK")
# words in NEON file names that are not a variable name (site, domain, product level, ...)
TIFF_NAME_NOISE  <- c("NEON", "SRER", "D14", "DP1", "DP2", "DP3", "L1", "L2", "L3", "AOP", "MOSAIC", "TILE",
                      "SRG", "SRM", "GRASS", "MES", "CLIP", "CLIPPED", "SITE", "FULLSITE")

tiff_inventory <- function(ds) {
  cfg <- DATASETS[[ds]]
  if (!dir.exists(cfg$dir)) { say("  !! ", ds, ": folder not found: ", cfg$dir); return(NULL) }
  f <- list.files(cfg$dir, pattern = "\\.tiff?$", recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
  f <- f[!grepl("/(cnn|rf_)[^/]*/", tolower(f))]
  known <- unique(c(cfg$indices, HS_INDICES, BROADBAND_INDICES)); known <- setNames(known, toupper(known))
  tiff_var <- function(text) {                       # index name or "CHM" from a file or band name; NA = skip
    tok <- toupper(strsplit(as.character(text), "[^A-Za-z0-9]+")[[1]]); tok <- tok[tok != ""]
    if (!length(tok) || any(tok %in% TIFF_SKIP_TOKENS)) return(NA_character_)   # NEON *_error.tif etc.
    if ("CHM" %in% tok || grepl("CANOPY", paste(tok, collapse = ""))) return("CHM")
    k <- tok[tok %in% names(known)]
    if (length(k)) return(known[[tail(k, 1)]])
    nn <- tok[!grepl("^[0-9]+$", tok) & !tok %in% TIFF_NAME_NOISE]
    if (length(nn)) tail(nn, 1) else "LAYER"
  }
  inv <- do.call(rbind, lapply(f, function(p) {
    stem <- sub("\\.tiff?$", "", basename(p), ignore.case = TRUE)
    fvar <- tiff_var(stem)
    if (is.na(fvar)) return(NULL)
    xy <- regmatches(stem, regexec("_([0-9]{6})_([0-9]{7})(_|$)", stem))[[1]]   # NEON tile corner
    e <- if (length(xy)) as.numeric(xy[2]) else NA; n <- if (length(xy)) as.numeric(xy[3]) else NA
    r <- tryCatch(rast(p), error = function(err) NULL)
    if (is.null(r)) return(NULL)
    if (nlyr(r) == 1) return(data.frame(file = p, band = 1, var = fvar, e = e, n = n))
    # multi-band tif (e.g. several indices stacked): one variable per band, named from the band name
    bn <- names(r)                                      # terra calls unnamed bands <file>_1, <file>_2, ...
    generic <- bn == "" | bn == stem | bn == paste0(stem, "_", seq_along(bn))
    do.call(rbind, lapply(seq_len(nlyr(r)), function(b) {
      v <- if (generic[b]) paste0(fvar, "_b", b) else tiff_var(bn[b])
      if (is.na(v)) return(NULL)
      data.frame(file = p, band = b, var = v, e = e, n = n)
    }))
  }))
  if (is.null(inv)) return(NULL)
  inv[!is.na(inv$var) & inv$var != "", ]
}

set_manifest <- function(ds, files) {
  man <- if (file.exists(MANIFEST)) read.csv(MANIFEST, stringsAsFactors = FALSE) else NULL
  new <- data.frame(dataset = ds, site = names(files), file = unname(files))
  man <- if (is.null(man)) new else rbind_fill(man[man$dataset != ds, , drop = FALSE], new)
  write.csv(man, MANIFEST, row.names = FALSE)
}

build_tiff_features <- function(ds) {
  out <- own_feature_paths(ds)
  # ---- stacks that already exist are used as they are: nothing is re-read or rebuilt ----
  if (!REBUILD) {
    all_sites <- function(p) !is.null(p) && all(names(SITES) %in% names(p)) && all(file.exists(p[names(SITES)]))
    sh <- shifted_feature_paths(ds)
    if (all_sites(sh)) {
      say("  [", ds, "] using the existing shifted stacks: ", paste(sh, collapse = ", "))
      set_manifest(ds, sh[names(SITES)]); return(invisible(sh))
    }
    py <- py_feature_paths(ds)
    if (all_sites(py)) {
      say("  [", ds, "] using the existing CNN script stacks: ", paste(py, collapse = ", "))
      set_manifest(ds, py[names(SITES)]); return(invisible(py))
    }
    if (all(file.exists(out))) {
      say("  [", ds, "] using the existing stacks (REBUILD = FALSE): ", paste(out, collapse = ", "))
      set_manifest(ds, out); return(invisible(out))
    }
    say("  [", ds, "] no complete feature stack found - building it from the tiffs")
  }
  inv <- tiff_inventory(ds)
  if (is.null(inv) || !nrow(inv)) { say("  !! ", ds, ": no usable .tif files in ", DATASETS[[ds]]$dir); return(NULL) }
  say("  [", ds, "] ", length(unique(inv$file)), " tiffs in ", DATASETS[[ds]]$dir, ", layers found: ",
      paste(names(table(inv$var)), table(inv$var), sep = "=", collapse = ", "))
  expect <- c(paste0("idx_", setdiff(unique(inv$var), "CHM")),
              if ("CHM" %in% inv$var) c("chm_mean", "chm_max", "chm_sd", "chm_cover"))
  # a stack is up to date when it is newer than the tiffs and has no layer the tiffs would not give
  # (an old stack made before multi-band tiffs were split into their bands is rebuilt)
  current <- function(f) {
    have <- names(feat_rast(f[1]))
    ok <- all(have %in% expect) && all(file.mtime(f) > max(file.mtime(unique(inv$file))))
    if (!ok) say("  [", ds, "] ", dirname(dirname(f[1])), ": stack out of date (", paste(have, collapse = ", "), ")")
    ok
  }
  # the CNN script (rabet_cnn_3datasets.py) builds the same stack: use it when it is there, so RF and CNN
  # classify exactly the same NEON layers
  py <- py_feature_paths(ds)
  if (!is.null(py) && current(py)) {
    say("  [", ds, "] using the CNN script's stacks (same inputs as the CNN): ", paste(py, collapse = ", "))
    set_manifest(ds, py)
    return(invisible(py))
  }
  if (!is.null(py)) say("  [", ds, "] -> building the RF's own stack; rerun the CNN script to update its stack too")
  if (all(file.exists(out)) && !REBUILD && current(out)) {
    say("  [", ds, "] feature stacks exist (REBUILD = FALSE): ", paste(names(feat_rast(out[1])), collapse = ", "))
    set_manifest(ds, out)
    return(invisible(out))
  }
  if (!"CHM" %in% inv$var) say("  WARNING [", ds, "]: no CHM tiff found (file names need 'CHM' in them)")
  layers <- setNames(lapply(names(SITES), function(s) list()), names(SITES))
  cover  <- setNames(lapply(names(SITES), function(s) numeric(0)), names(SITES))
  for (s in names(SITES)) {
    geom <- geoms[[s]]; tmpl <- tmpls[[s]]
    inside <- rasterize(geom, tmpl)
    te <- as.vector(ext(project(as.polygons(ext(tmpl), crs = crs(tmpl)), crs(rast(inv$file[1])))))
    for (v in unique(inv$var)) {
      fi <- inv[inv$var == v, ]
      near <- is.na(fi$e) | (fi$e < te[2] + 50 & fi$e + 1000 > te[1] - 50 & fi$n < te[4] + 50 & fi$n + 1000 > te[3] - 50)
      fi <- fi[near, , drop = FALSE]
      rs <- lapply(seq_len(nrow(fi)), function(i) rast(fi$file[i])[[fi$band[i]]])
      rs <- Filter(function(r) overlaps_site(r, geom), rs)
      if (!length(rs)) next
      rs <- lapply(rs, function(r) crop(r, project(buffer(geom, 3 * RES), crs(r)), snap = "out"))
      r <- if (length(rs) == 1) rs[[1]] else merge(sprc(rs))
      r <- ifel(r <= -9990, NA, finite(r))                                   # NEON nodata = -9999
      fine <- native_res(r, crs(tmpl)) < 0.75 * RES
      if (v == "CHM") {                          # same metrics as build_chm() in the CNN script
        r <- ifel(r < 0, 0, r)
        if (fine) {                              # sub-pixel statistics
          mn <- project(r, tmpl, method = "average")
          mx <- project(r, tmpl, method = "max")
          d  <- project(r^2, tmpl, method = "average") - mn^2
          sd <- sqrt(ifel(d < 0, 0, d))
          cv <- project(r > CHM_COVER_H, tmpl, method = "average")
        } else {                                 # CHM as coarse as the grid (NEON 1 m): one value per pixel
          mn <- project(r, tmpl, method = "bilinear")
          mx <- mn
          sd <- ifel(is.na(mn), NA, 0)
          cv <- ifel(is.na(mn), NA, mn > CHM_COVER_H)
        }
        x <- c(mn, mx, sd, cv); names(x) <- c("chm_mean", "chm_max", "chm_sd", "chm_cover")
      } else {
        x <- project(r, tmpl, method = if (fine) "average" else "bilinear")
        x <- clamp(x, -IDX_CLIP, IDX_CLIP, values = TRUE)
        names(x) <- paste0("idx_", v)
      }
      for (i in seq_len(nlyr(x))) {
        nm <- names(x)[i]
        layers[[s]][[nm]] <- x[[i]]
        cover[[s]][nm] <- global(mask(!is.na(x[[i]]), inside), "mean", na.rm = TRUE)[1, 1]
      }
    }
    say("  [", s, "] ", ds, " coverage of the site: ", if (!length(cover[[s]])) "NO tiffs overlap this site" else
      paste0(names(cover[[s]]), "=", round(100 * cover[[s]]), "%", collapse = ", "))
  }
  nms  <- Reduce(intersect, lapply(cover, names))
  # a layer is left out only when it is missing at a site or covers clearly less of it than the best layer
  # there (< HS_MIN_VALID x best). Partial coverage of the whole data set is fine: pixels without data are
  # left out of training by the complete-data / COMMON_PIXELS check.
  best <- sapply(cover, function(cv) if (length(cv)) max(cv) else 0)
  for (s in names(best)) if (best[[s]] < 0.5)
    say("  WARNING [", ds, " ", s, "]: the data cover only ", round(100 * best[[s]]), "% of the site")
  keep <- nms[sapply(nms, function(n) all(sapply(names(cover), function(s)
    cover[[s]][[n]] > 0 && cover[[s]][[n]] >= HS_MIN_VALID * best[[s]])))]
  drop <- setdiff(unique(unlist(lapply(cover, names))), keep)
  if (length(drop)) say("  [", ds, "] dropped (missing at a site, or covering < ", 100 * HS_MIN_VALID,
                        "% of what the best layer covers): ",
                        paste(drop, collapse = ", "))
  if (!length(keep)) { say("  !! ", ds, ": no layer covers both sites"); return(NULL) }
  for (s in names(SITES)) {
    dir.create(dirname(out[s]), FALSE, TRUE)
    writeRaster(rast(layers[[s]][keep]), out[s], overwrite = TRUE, names = keep, gdal = "COMPRESS=LZW")
  }
  say("  [", ds, "] wrote ", length(keep), " layers: ", paste(keep, collapse = ", "))
  set_manifest(ds, out)
  invisible(out)
}

##############################################################################
# 5. TRAINING POINTS -> LABELLED PIXELS (shared by all data sets)
##############################################################################

clean_code <- function(v) { v <- trimws(as.character(v)); v <- sub("\\.0+$", "", v); v[v == "" | v == "NA"] <- NA; v }

load_points <- function(site, crs_to, geom) {
  cfg <- SITES[[site]]
  shp <- cfg$shadow_points
  if (is.null(shp) || is.na(shp)) {                      # no shadow training at this site
    p <- read_points(cfg$points, crs_to, geom, cfg$default_class); used <- cfg$points
    say("    [", site, "] no shadow training file for this site - no ", SHADOW_CLASS, " class here")
  } else {
    p <- read_points(shp, crs_to, geom, cfg$default_class); used <- shp
    if (all(p$label %in% c(SHADOW_CLASS, NA))) {         # shadow points only: add this site's own other classes
      say("    ", basename(shp), " holds only ", SHADOW_CLASS, " points - adding the classes of ", basename(cfg$points))
      q <- read_points(cfg$points, crs_to, geom, cfg$default_class)
      p <- rbind(p[, "label"], q[, "label"])
      used <- c(used, cfg$points)
    } else say("    ", basename(shp), " holds all classes - used instead of ", basename(cfg$points))
  }
  say("  [", site, "] ", paste(basename(used), collapse = " + "), ": ", nrow(p),
      " features inside the site; ", paste(names(table(p$label)), table(p$label), sep = "=", collapse = ", "))
  if (!is.null(shp) && !is.na(shp) && !SHADOW_CLASS %in% p$label)
    say("  WARNING [", site, "]: ", basename(shp), " has no ", SHADOW_CLASS, " points - check the class column (5 = ",
        SHADOW_CLASS, ")")
  p
}

read_points <- function(file, crs_to, geom, default_class = NA) {
  cfg <- list(points = file, default_class = default_class)
  p <- vect(file)
  if (crs(p) == "") stop(cfg$points, " has no CRS (.prj missing)")
  p <- project(p, crs_to)
  n_all <- nrow(p)
  p <- p[is.related(p, geom, "intersects"), ]
  df <- as.data.frame(p)
  field <- CLASS_FIELD
  if (is.na(field) || !field %in% names(df)) {
    hits <- names(df)[sapply(df, function(v) { u <- unique(na.omit(clean_code(v))); length(u) && all(u %in% names(CLASS_RENAME)) })]
    nu <- sapply(hits, function(h) length(unique(na.omit(clean_code(df[[h]])))))
    field <- if (length(hits)) hits[which.max(nu)] else NA
    if (!is.na(field)) say("    class column in ", basename(cfg$points), ": '", field, "'")
  }
  lab <- if (is.na(field)) rep(NA_character_, nrow(df)) else clean_code(df[[field]])
  odd <- setdiff(unique(na.omit(lab)), names(CLASS_RENAME))
  if (length(odd)) say("    WARNING ", basename(file), ": class codes not in CLASS_RENAME (kept as their own class): ",
                       paste(odd, collapse = ", "))
  lab <- ifelse(lab %in% names(CLASS_RENAME), CLASS_RENAME[lab], lab)
  lab[lab %in% IGNORE_CLASSES] <- NA
  if (any(is.na(lab))) {
    d <- cfg$default_class
    if (is.na(d)) {
      stem <- tolower(basename(cfg$points))
      d <- if (grepl("bare|soil", stem)) "Bareground" else if (grepl("gras", stem)) "Grass" else if (grepl("mes", stem)) "Mesquite" else NA
    }
    if (is.na(d)) stop(basename(file), ": ", sum(is.na(lab)), " points have no class (check CLASS_FIELD / CLASS_RENAME)")
    say("    ", sum(is.na(lab)), " points without a class -> '", d, "'")
    lab[is.na(lab)] <- d
  }
  p$label <- lab
  say("    ", basename(file), ": ", nrow(p), " of ", n_all, " features inside the site; ",
      paste(names(table(lab)), table(lab), sep = "=", collapse = ", "))
  p
}

site_labels <- function(si, site, pts, geom, tmpl) {
  code <- match(pts$label, CLASSES)
  if (geomtype(pts) == "points") {
    cell <- cellFromXY(tmpl, crds(pts)); fid <- seq_len(nrow(pts))
  } else {
    e <- extract(tmpl, pts, cells = TRUE)
    cell <- e$cell; fid <- e$ID
  }
  df <- data.frame(cell = cell, y = code[fid], fid = fid)
  df <- df[!is.na(df$cell), ]
  inside <- !is.na(rasterize(geom, tmpl)[df$cell][, 1])
  df <- df[inside, ]
  nuniq <- tapply(df$y, df$cell, function(v) length(unique(v)))
  conf <- as.numeric(names(nuniq)[nuniq > 1])
  if (length(conf)) say("  [", site, "] ", length(conf), " pixels claimed by two different classes - dropped")
  df <- df[!df$cell %in% conf & !duplicated(df$cell), ]
  # spatial blocks -> CV folds (one fold per training feature)
  rc <- rowColFromCell(tmpl, df$cell)
  bpx <- max(1, round(FOLD_BLOCK_M / RES))
  nbc <- ceiling(ncol(tmpl) / bpx); nbr <- ceiling(nrow(tmpl) / bpx)
  set.seed(SEED + 1000 * si)
  block_fold <- sample(rep(seq_len(K_FOLDS), length.out = nbr * nbc))
  med <- aggregate(cbind(r = rc[, 1], c = rc[, 2]) ~ fid, data = data.frame(fid = df$fid, r = rc[, 1], c = rc[, 2]), FUN = median)
  m <- med[match(df$fid, med$fid), ]
  df$fold <- block_fold[(floor((round(m$r) - 1) / bpx)) * nbc + floor((round(m$c) - 1) / bpx) + 1]
  df$site <- site
  df$x <- xFromCell(tmpl, df$cell); df$yc <- yFromCell(tmpl, df$cell)
  say("  [", site, "] ", nrow(df), " labelled pixels: ",
      paste(CLASSES[as.integer(names(table(df$y)))], table(df$y), sep = "=", collapse = ", "))
  df
}

build_samples <- function(ready, feats, labels) {
  samples <- setNames(lapply(ready, function(x) list()), ready)
  all_ready <- ready
  woody <- match(WOODY_CLASSES, CLASSES); woody <- woody[!is.na(woody)]
  for (s in names(labels)) {
    ready <- all_ready[sapply(all_ready, function(ds) s %in% names(feats[[ds]]))]   # data sets that cover this site
    if (!length(ready)) { say("  !! [", s, "] no data set covers this site"); next }
    ref <- if (!is.na(CHM_CHECK_FROM) && CHM_CHECK_FROM %in% ready) CHM_CHECK_FROM else NA
    L <- labels[[s]]
    vals <- list(); valid <- list(); chm_ok <- list()
    for (ds in ready) {
      v <- feat_rast(feats[[ds]][[s]])[L$cell]
      v[] <- lapply(v, function(z) ifelse(is.finite(z), z, NA))
      vals[[ds]] <- v
      valid[[ds]] <- complete.cases(v)
      ok <- rep(TRUE, nrow(L))
      if (length(woody)) {
        h <- v$chm_max; w <- L$y %in% woody
        ok <- (w & !is.na(h) & h >= WOODY_MIN_CHM) | (!w & !is.na(h) & h < NONWOODY_MAX_CHM)
      }
      chm_ok[[ds]] <- ok
      say("  [", s, "] ", sprintf("%-14s", ds), " labelled pixels with complete data: ", sum(valid[[ds]]),
          " of ", nrow(L), "; failing its own CHM check: ", sum(valid[[ds]] & !ok))
    }
    low <- ready[sapply(ready, function(ds) sum(valid[[ds]]) < max(10, MIN_SITE_DATA * nrow(L)))]
    if (length(low)) {
      say("  !! [", s, "] (almost) no data at the training points: ", paste(low, collapse = ", "),
          " - left out at ", s, " (no model, map or comparison there)")
      ready <- setdiff(ready, low)
      if (!length(ready)) next
      ref <- if (!is.na(CHM_CHECK_FROM) && CHM_CHECK_FROM %in% ready) CHM_CHECK_FROM else NA
      valid <- valid[ready]; chm_ok <- chm_ok[ready]
    }
    pick <- function(ok) {
      set.seed(SEED + 7 * match(s, names(labels)))
      keep <- unlist(lapply(split(which(ok), L$y[ok]), function(i) if (length(i) > N_PER_CLASS) sample(i, N_PER_CLASS) else i))
      sort(keep)
    }
    if (COMMON_PIXELS) {
      ok <- Reduce(`&`, valid)
      n0 <- sum(ok)
      ok <- ok & (if (!is.na(ref)) chm_ok[[ref]] else Reduce(`&`, chm_ok))
      say("  [", s, "] common pixels (data in all ", length(ready), " data sets at this site: ",
          paste(ready, collapse = ", "), "): ", n0,
          "; after the CHM check (", if (is.na(ref)) "every CHM" else ref, "): ", sum(ok))
      keep <- pick(ok)
      for (ds in ready) samples[[ds]][[s]] <- cbind(L[keep, ], vals[[ds]][keep, , drop = FALSE])
    } else {
      for (ds in ready) {
        keep <- pick(valid[[ds]] & (if (!is.na(ref)) chm_ok[[ref]] else chm_ok[[ds]]))
        samples[[ds]][[s]] <- cbind(L[keep, ], vals[[ds]][keep, , drop = FALSE])
      }
    }
    sm <- samples[[ready[1]]][[s]]
    say("  [", s, "] training pixels: ", paste(CLASSES[as.integer(names(table(sm$y)))], table(sm$y), sep = "=", collapse = ", "),
        "   | per fold: ", paste(names(table(sm$fold)), table(sm$fold), sep = ":", collapse = ", "))
    for (k in unique(sm$y)) {
      nf <- length(unique(sm$fid[sm$y == k]))
      if (nf < 15) say("  WARNING [", s, "]: ", CLASSES[k], " has only ", nf, " training features")
    }
  }
  samples
}

##############################################################################
# 6. RANDOM FOREST, ACCURACY, MAPS
##############################################################################

fit_rf <- function(X, y) {
  y <- droplevels(y)
  args <- list(x = X, y = y, ntree = NTREE, importance = TRUE)
  if (!is.na(MTRY)) args$mtry <- MTRY
  if (BALANCE) {
    tab <- table(y); n <- max(min(tab), BALANCE_MIN)
    args$strata <- y; args$sampsize <- as.vector(pmin(tab, n))     # rare classes in full, the rest n each
  }
  do.call(randomForest, args)
}

acc_report <- function(pred, ref, levels, label, csv = NULL) {
  pred <- factor(pred, levels = levels); ref <- factor(ref, levels = levels)
  cm <- table(reference = ref, RF = pred)
  n <- sum(cm); oa <- sum(diag(cm)) / n
  pe <- sum(rowSums(cm) * colSums(cm)) / n^2
  kappa <- (oa - pe) / (1 - pe)
  pa <- diag(cm) / rowSums(cm); ua <- diag(cm) / colSums(cm); f1 <- 2 * pa * ua / (pa + ua)
  say("\n    ---- ", label, " ----  (rows = training points, cols = RF)")
  out <- capture.output(print(cm)); for (l in out) say("    ", l)
  say(sprintf("    OA = %.3f   kappa = %.3f   macro F1 = %.3f   (n = %d px)", oa, kappa, mean(f1, na.rm = TRUE), n))
  per <- data.frame(class = levels, n_ref = as.vector(rowSums(cm)), producers = round(pa, 3), users = round(ua, 3), F1 = round(f1, 3))
  for (l in capture.output(print(per, row.names = FALSE))) say("    ", l)
  if (!is.null(csv)) write.csv(as.data.frame.matrix(cm), csv)
  list(OA = oa, kappa = kappa, macroF1 = mean(f1, na.rm = TRUE), n = n, F1 = setNames(f1, levels))
}

map_site <- function(rf, feat_file, geom, predictors, cls_file, prob_file) {
  f <- feat_rast(feat_file)[[predictors]]
  p <- predict(f, rf, type = "prob", na.rm = TRUE)
  lv <- colnames(rf$votes)
  idx <- which.max(p)
  cls <- subst(idx, seq_along(lv), match(lv, CLASSES))
  cls <- mask(cls, geom)
  prb <- mask(max(p), geom)
  writeRaster(cls, cls_file, overwrite = TRUE, datatype = "INT1U", NAflag = 255, gdal = "COMPRESS=LZW",
              names = "RF_class")
  writeRaster(prb, prob_file, overwrite = TRUE, NAflag = -9999, gdal = "COMPRESS=LZW", names = "RF_prob")
  fr <- freq(cls)
  say("    mapped cover: ", paste0(CLASSES[fr$value], "=", round(100 * fr$count / sum(fr$count), 1), "%", collapse = ", "))
  sh <- match(SHADOW_CLASS, CLASSES)
  if (!is.na(sh) && SHADOW_CLASS %in% lv) {             # shadow mask + cover of the sunlit pixels only
    writeRaster(ifel(is.na(cls), NA, cls == sh), sub("_class\\.tif$", "_shadow_mask.tif", cls_file), overwrite = TRUE,
                datatype = "INT1U", NAflag = 255, gdal = "COMPRESS=LZW", names = "shadow")
    f2 <- fr[fr$value != sh, ]
    say("    shadow = ", round(100 * sum(fr$count[fr$value == sh]) / sum(fr$count), 1), "% of the site; cover without shadow: ",
        paste0(CLASSES[f2$value], "=", round(100 * f2$count / sum(f2$count), 1), "%", collapse = ", "))
  }
  cls
}

quicklook <- function(cls, smp, png_file, title) {
  spare <- c("#e15759", "#76b7b2", "#edc948", "#b07aa1")
  cols <- ifelse(CLASSES %in% names(CLASS_COLS), CLASS_COLS[CLASSES], spare[cumsum(!CLASSES %in% names(CLASS_COLS))])
  png(png_file, width = 1300, height = 1100, res = 150)
  K <- length(CLASSES)
  plot(cls, col = cols, type = "interval", breaks = seq(0.5, K + 0.5), legend = FALSE,
       main = title, axes = FALSE, mar = c(1, 1, 2, 7))
  legend("topright", inset = c(-0.16, 0), legend = CLASSES, fill = cols, bty = "n", xpd = NA)
  points(smp$x, smp$yc, pch = 21, bg = cols[smp$y], col = "black", cex = 0.6)
  dev.off()
}

##############################################################################
# 7. RUN
##############################################################################

open_log("log_RF.txt", "RaBET step 2: Random Forest, 3 data sets")
neon_found <- sort(grep("^[0-9]{4}$", basename(list.dirs(NEON_ROOT, recursive = FALSE)), value = TRUE))
say("NEON years in ", NEON_ROOT, ": ", if (length(neon_found)) paste(neon_found, collapse = ", ") else "none found",
    "   | running: ", paste(NEON_YEARS, collapse = ", "), "  (set NEON_YEARS)")
for (yr in setdiff(NEON_YEARS, neon_found)) say("  WARNING: no folder ", file.path(NEON_ROOT, yr))
say("Work drive (terra / GDAL temp): ", TERRA_TEMP)
say("Outputs (stacks, models, maps): ", OUT_DIR)
if (grepl("^C:", normalizePath(OUT_DIR, "/", mustWork = FALSE), ignore.case = TRUE))
  say("  WARNING: OUT_DIR is on C: - set RABET_DATA_DIR (or OUT_DIR) to another drive")
if (grepl("^C:", normalizePath(tempdir(), "/"), ignore.case = TRUE))
  say("  note: R's own session temp folder is on C: (", tempdir(), "). It is small here, but to move it ",
      "add the line  TMPDIR=", WORK_DIR, "/tmp  to the file ", normalizePath("~/.Renviron", "/", mustWork = FALSE),
      " and restart R")
setup_sites()
pts <- list()
for (s in names(SITES)) if (is.na(SITES[[s]]$points)) stop("[", s, "] training points not found")

say("\n#### Training points ####")
for (s in names(SITES)) pts[[s]] <- load_points(s, grid_crs, geoms[[s]])
labs    <- unique(unlist(lapply(pts, function(p) p$label)))
# map code = the Id in the points (CLASS_RENAME order: 1 Bareground, 2 Grass, 3 Mesquite, 4 Lotebush, 5 Shadow), not
# alphabetical; every class in CLASS_RENAME keeps its code even if a site has none; other labels follow, sorted
CLASSES <- c(unname(CLASS_RENAME), sort(setdiff(labs, CLASS_RENAME)))
classes_tab <- data.frame(code = seq_along(CLASSES), class = CLASSES,
                          sapply(names(pts), function(s) sapply(CLASSES, function(k) sum(pts[[s]]$label == k))))
names(classes_tab)[-(1:2)] <- paste0("n_features_", names(pts))
write.csv(classes_tab, file.path(OUT_DIR, "reports", "classes.csv"), row.names = FALSE)
for (l in capture.output(print(classes_tab, row.names = FALSE))) say("    ", l)
labels <- lapply(setNames(names(SITES), names(SITES)), function(s)
  site_labels(match(s, names(SITES)), s, pts[[s]], geoms[[s]], tmpls[[s]]))

# ---- data sets given as ready-made tiffs (NEON): build their stacks here ----
for (ds in RUN_DATASETS) if (identical(DATASETS[[ds]]$mode, "tiffs")) {
  say("\n#### Feature stack from tiffs: ", ds, " ####")
  build_tiff_features(ds)
}

# ---- feature stacks from step 1 (or the CNN script) ----
# A data set may have stacks for only some sites (NAIP_3DEP: SRG); it is then used at those sites only.
man <-if (file.exists(MANIFEST)) read.csv(MANIFEST, stringsAsFactors = FALSE) else data.frame(dataset = character(0), site = character(0), file = character(0))
feats <- list()
for (ds in RUN_DATASETS) {
  m <- man[man$dataset == ds, ]
  f <- setNames(m$file, m$site)[names(SITES)]
  names(f) <- names(SITES)
  sh <- shifted_feature_paths(ds)                        # features_1m_shifted.tif wins wherever it exists
  if (!is.null(sh)) {
    f[names(sh)] <- sh
    say("  [", ds, "] shifted stacks: ", paste0(names(sh), "=", sh, collapse = ", "))
    want <- names(feat_rast(sh[1]))
    for (s in setdiff(names(SITES), names(sh))) {
      m <- matching_stack(ds, s, want)
      if (!is.na(m)) {
        f[s] <- m
        say("  [", ds, " ", s, "] no shifted stack here - using the unshifted stack with the same ", length(want),
            " layers: ", m)
      } else say("  WARNING [", ds, "]: no shifted stack at ", s, " and no unshifted stack with the same layers - ",
                 "the usual stack is used there (if its layers differ, ", ds, " is left out)")
    }
  }
  miss <- is.na(f) | !file.exists(f)
  if (any(miss)) {                                       # not in the manifest: look in the standard folders
    own <- own_feature_paths(ds); py <- py_feature_paths(ds)
    for (s in names(SITES)[miss]) {
      if (file.exists(own[s])) { f[s] <- own[s]; next }
      if (!is.null(py) && s %in% names(py)) { f[s] <- py[s]; say("  [", ds, " ", s, "] using the CNN script's stack ", py[s]); next }
      alt <- list.files(file.path(OUT_DIR, ds, s), pattern = paste0("^features_", RES, "m.*\\.tif$"), full.names = TRUE)
      if (length(alt)) { f[s] <- alt[1]; say("  [", ds, " ", s, "] using ", alt[1]) } else f[s] <- NA
    }
  }
  f <- f[!is.na(f) & file.exists(f)]
  if (!length(f)) {
    say("  !! ", ds, ": no feature stacks at any site - run RaBET_01_indices_features.R (or CNN_V2.py) for it"); next
  }
  same <- sapply(names(f), function(s) compareGeom(feat_rast(f[s]), tmpls[[s]], stopOnError = FALSE))
  for (s in names(f)[!same]) {                    # another grid (e.g. the CNN's CRS): resample when read, keep it
    LAYER_GRID[[norm_path(f[s])]] <- s
    say("  [", ds, " ", s, "] ", f[s], " is not on the RF's ", RES, " m grid (", GRID_CRS,
        ") - resampled onto it in memory (bilinear) when read")
  }
  if (!length(f)) next
  if (length(f) > 1 && length(unique(lapply(f, function(x) sort(names(feat_rast(x)))))) > 1) {
    say("  !! ", ds, ": the stacks have different layers at ", paste(names(f), collapse = " and "),
        " (", paste(basename(f), collapse = " vs "), ") - rerun RaBET_01_indices_features.R"); next
  }
  gone <- setdiff(names(SITES), names(f))
  say("  [", ds, "] features: ", paste0(names(f), "=", basename(f), collapse = ", "), "  (", nlyr(rast(f[1])), " layers: ", paste(names(feat_rast(f[1])), collapse = ", "), ")",
      if (length(gone)) paste0("   -- no stack at ", paste(gone, collapse = ", "), ": ", ds, " left out there") else "")
  feats[[ds]] <- as.list(f)
}
ready <- names(feats)
if (!length(ready)) stop("no feature stacks to classify - run RaBET_01_indices_features.R first")
if (length(ready) < length(RUN_DATASETS))
  say("\n  NOTE: running with ", paste(ready, collapse = ", "), " only - left out: ",
      paste(setdiff(RUN_DATASETS, ready), collapse = ", "), " (see the '!!' lines above for why)")

say("\n#### Training pixels ####")
samples <- build_samples(ready, feats, labels)

# ---- models, CV, maps ----
rows <- list(); oof_store <- list()
rep_dir <- file.path(OUT_DIR, "reports")
add_row <- function(ds, fset, model, map_site, ev, a, n_pred, n_train) {
  rows[[length(rows) + 1]] <<- data.frame(dataset = ds, feature_set = fset, model = model, map_site = map_site,
                                          evaluation = ev, OA = a$OA, kappa = a$kappa, macro_F1 = a$macroF1,
                                          n_pixels = a$n, n_predictors = n_pred, n_train = n_train,
                                          t(setNames(a$F1, paste0("F1_", names(a$F1)))), check.names = FALSE)
}

for (ds in ready) {
  dir.create(file.path(OUT_DIR, "maps", ds), FALSE, TRUE)
  for (fset in RUN_FEATURE_SETS) {
    for (train_on in TRAIN_ON) {
      use <- if (train_on == "POOLED") names(samples[[ds]]) else train_on
      if (!length(use) || !all(use %in% names(samples[[ds]]))) {
        say("\n  ", ds, " does not cover ", train_on, " - no ", ds, "_", fset, "_", train_on, " model"); next
      }
      d <- do.call(rbind, samples[[ds]][use])
      allp <- setdiff(names(d), c("cell", "y", "fid", "fold", "site", "x", "yc"))
      predictors <- allp[sapply(allp, function(n) any(startsWith(n, FEATURE_SETS[[fset]])))]
      y <- factor(CLASSES[d$y], levels = CLASSES[sort(unique(d$y))])
      if (nlevels(y) < 2) { say("  !! ", ds, "/", train_on, ": only one class - skipped"); next }
      tag <- paste(ds, fset, train_on, sep = "_")
      say("\n========== ", tag, ": RF, ", length(predictors), " predictors, ", nlevels(y), " classes, ",
          nrow(d), " training pixels ==========")
      if (!length(predictors)) {
        say("  !! ", tag, ": 0 predictors - no layer name starts with ", paste(FEATURE_SETS[[fset]], collapse = " / "),
            ". Layers in ", feats[[ds]][[train_on]], ": ", paste(head(allp, 10), collapse = ", "), " - skipped")
        next
      }
      X <- d[, predictors, drop = FALSE]          # drop = FALSE: stays a table even with 1 predictor
      if (length(predictors) < 3)
        say("  WARNING [", ds, "]: only ", length(predictors), " predictor(s): ", paste(predictors, collapse = ", "),
            " - see the '#### Feature stack' / 'features:' lines above for the layers this data set has")
      
      # spatial-block CV: each fold's pixels predicted by a model trained without their blocks
      oof <- rep(NA_character_, nrow(d))
      for (k in sort(unique(d$fold))) {
        te <- d$fold == k
        if (length(unique(y[!te])) < 2) next
        rf_k <- fit_rf(X[!te, , drop = FALSE], y[!te])
        oof[te] <- as.character(predict(rf_k, X[te, , drop = FALSE]))
        say("    fold ", k, ": ", sum(!te), " train / ", sum(te), " held-out")
      }
      done <- !is.na(oof)
      a <- acc_report(oof[done], y[done], levels(y), paste0(tag, ": CV out-of-fold, held-out training points"),
                      file.path(rep_dir, paste0("confusion_", tag, "_CV.csv")))
      add_row(ds, fset, train_on, paste(use, collapse = "+"), "1 CV held-out points", a, length(predictors), nrow(d))
      if (length(use) > 1) for (s in use) {
        sel <- done & d$site == s
        a <- acc_report(oof[sel], y[sel], levels(y), paste0(tag, ": CV out-of-fold, ", s, " points only"),
                        file.path(rep_dir, paste0("confusion_", s, "_", tag, "_CV.csv")))
        add_row(ds, fset, train_on, s, "1 CV held-out points", a, length(predictors), nrow(d))
      }
      oof_df <- data.frame(site = d$site, cell = d$cell, x = d$x, y = d$yc, fold = d$fold,
                           reference = as.character(y), RF = oof)
      write.csv(oof_df, file.path(rep_dir, paste0("oof_", tag, ".csv")), row.names = FALSE)
      oof_store[[paste(fset, train_on, sep = "|")]][[ds]] <- oof_df
      
      # final model on all training pixels -> maps
      set.seed(SEED)
      rf <- fit_rf(X, y)
      say("    final model (all pixels): OOB error = ", round(100 * tail(rf$err.rate[, "OOB"], 1), 2), "%")
      saveRDS(rf, file.path(OUT_DIR, "models", paste0(tag, ".rds")))
      imp <- importance(rf)
      write.csv(imp[order(-imp[, "MeanDecreaseAccuracy"]), ], file.path(rep_dir, paste0("importance_", tag, ".csv")))
      png(file.path(rep_dir, paste0("importance_", tag, ".png")), width = 1400, height = 900, res = 130)
      varImpPlot(rf, main = tag, n.var = min(30, length(predictors)))
      dev.off()
      
      for (s in intersect(names(feats[[ds]]), names(samples[[ds]]))) {   # only the sites this data set covers
        own <- s %in% use
        if (!own && !CROSS_SITE) next                   # cross-site maps / transfer off
        say("\n    mapping ", s, " with ", tag, " ...")
        cls <- map_site(rf, feats[[ds]][[s]], geoms[[s]], predictors,
                        file.path(OUT_DIR, "maps", ds, paste0(s, "_RF_", fset, "_", train_on, "_class.tif")),
                        file.path(OUT_DIR, "maps", ds, paste0(s, "_RF_", fset, "_", train_on, "_prob.tif")))
        smp <- samples[[ds]][[s]]
        if (!own) {                                      # cross-site transfer on the other site's points
          known <- CLASSES[smp$y] %in% levels(y)
          if (any(!known)) say("    ", s, " points of classes the model never saw (left out): ",
                               paste(unique(CLASSES[smp$y[!known]]), collapse = ", "))
          if (any(known)) {
            pr <- predict(rf, smp[known, predictors, drop = FALSE])
            a <- acc_report(as.character(pr), CLASSES[smp$y[known]], levels(y),
                            paste0(tag, " -> ", s, ": cross-site transfer, ", s, " points"),
                            file.path(rep_dir, paste0("confusion_", s, "_", tag, "_transfer.csv")))
            add_row(ds, fset, train_on, s, "2 cross-site transfer", a, length(predictors), nrow(d))
          }
        }
        quicklook(cls, smp, file.path(OUT_DIR, "maps", ds, paste0(s, "_RF_", fset, "_", train_on, "_quicklook.png")),
                  paste0(s, " - ", ds, " - RF ", train_on, if (own) "" else " (cross-site)"))
      }
      write.csv(do.call(rbind_fill, rows), file.path(rep_dir, "summary_RF.csv"), row.names = FALSE)
    }
  }
}

##############################################################################
# 8. SUMMARY + DATA SET COMPARISON (same held-out pixels, McNemar)
##############################################################################

summary_df <- do.call(rbind_fill, rows)
write.csv(summary_df, file.path(rep_dir, "summary_RF.csv"), row.names = FALSE)
say("\n############ SUMMARY (OA vs training points) ############")
wide <- reshape(summary_df[, c("dataset", "feature_set", "model", "map_site", "evaluation", "OA")],
                idvar = c("feature_set", "model", "map_site", "evaluation"), timevar = "dataset", direction = "wide")
names(wide) <- sub("^OA\\.", "", names(wide))
for (l in capture.output(print(wide, row.names = FALSE, digits = 3))) say(l)

if (length(ready) > 1) {
  comp <- list()
  for (key in names(oof_store)) {
    st <- oof_store[[key]]; fset <- strsplit(key, "\\|")[[1]][1]; model <- strsplit(key, "\\|")[[1]][2]
    for (pr in combn(names(st), 2, simplify = FALSE)) {
      m <- merge(st[[pr[1]]], st[[pr[2]]], by = c("site", "cell", "reference"), suffixes = c("_A", "_B"))
      m <- m[!is.na(m$RF_A) & !is.na(m$RF_B), ]
      scopes <- c("all", if (length(unique(m$site)) > 1) sort(unique(m$site)))
      for (sc in scopes) {
        sub <- if (sc == "all") m else m[m$site == sc, ]
        ca <- sub$RF_A == sub$reference; cb <- sub$RF_B == sub$reference
        b <- sum(ca & !cb); c <- sum(!ca & cb)
        p <- if (b + c > 0) binom.test(b, b + c, 0.5)$p.value else 1        # exact McNemar
        comp[[length(comp) + 1]] <- data.frame(feature_set = fset, model = model, points = sc,
                                               dataset_A = pr[1], dataset_B = pr[2], n_pixels = nrow(sub),
                                               OA_A = round(mean(ca), 4), OA_B = round(mean(cb), 4),
                                               A_right_B_wrong = b, B_right_A_wrong = c, mcnemar_p = signif(p, 3))
      }
    }
  }
  comp <- do.call(rbind, comp)
  write.csv(comp, file.path(rep_dir, "dataset_comparison_RF.csv"), row.names = FALSE)
  say("\n############ DATA SET COMPARISON (same held-out CV pixels; exact McNemar test) ############")
  say("  p-values are optimistic: neighbouring pixels are not independent.")
  for (l in capture.output(print(comp, row.names = FALSE))) say(l)
}

tmpFiles(current = TRUE, orphan = TRUE, remove = TRUE)       # delete this run's terra temp files
say("\nOutputs in ", OUT_DIR)
close(log_con)