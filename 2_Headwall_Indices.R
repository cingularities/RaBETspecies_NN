#Code originally written by Cynthia L. Norton, University of Arizona, 2020
#RaBET STEP 1 -- SPECTRAL INDICES + CHM METRICS (feature stacks) for the three data sets
#
#For each data set (UAV_hyperspec, UAV_multispec, NAIP_3DEP) and site (SRG, SRM):
#  spectra -> 1 m grid -> spectral indices (+ PCs or bands) + CHM mean/max/sd/cover
#  -> OUT_DIR/<dataset>/<site>/features_1m*.tif
#Also writes:
#  OUT_DIR/features_manifest.csv              which stack each data set/site uses (read by step 2)
#  OUT_DIR/reports/feature_summary.csv        min / mean / max / % valid of every index and CHM layer
#  OUT_DIR/reports/features_<dataset>_<site>.png   one panel per layer, to eyeball the indices
#
#Settings are at the top of this script (section 0) and are the same as in RaBET_02_RF_classification.R.
#Run this, then RaBET_02_RF_classification.R.

LIST_ONLY <- FALSE        # <-- TRUE = only print which files each data set would use, then stop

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
OUT_DIR  <- file.path(DATA_DIR, "SRER_UAV", "RF_3datasets")

USE_PYTHON_FEATURES <- TRUE                                                  # reuse the CNN script's features
PY_FEATURES_DIR     <- file.path(DATA_DIR, "SRER_UAV", "CNN_3datasets")

# terra spills big rasters to a temp folder -- put it on a drive with space (NULL = default)
TERRA_TEMP <- NULL        # <-- e.g. "D:/terra_temp"
if (!is.null(TERRA_TEMP)) { dir.create(TERRA_TEMP, FALSE, TRUE); terraOptions(tempdir = TERRA_TEMP) }
terraOptions(memfrac = 0.6, progress = 0)

# ---- Sites: boundary + training points (shared by all data sets) ----
SITES <- list(
  SRG = list(boundary = file.path(HS_DIR, "SRG_200m_square.shp"),
             points   = file.path(MS_DIR, "grass", "training_SRER_grass.shp"),
             default_class = NA,                # <-- class for points without one, e.g. "Grass"
             aliases  = c("srg", "grass")),     # file/folder names that belong to this site
  SRM = list(boundary = file.path(HS_DIR, "SRM_350m_square.shp"),
             points   = file.path(MS_DIR, "mes", "training_SRER_mes.shp"),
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
RUN_DATASETS   <- c("UAV_hyperspec", "UAV_multispec")   # <-- add "NAIP_3DEP" once its CHM covers SRM
COMMON_PIXELS  <- TRUE              # same pixels for every data set (valid in all of them)
CHM_CHECK_FROM <- "UAV_hyperspec"   # CHM used for the woody check for all data sets; NA = each its own

# ---- Training points ----
CLASS_FIELD      <- "Id"          # <-- attribute column with the class; NA = find the column whose values are all 1-3
CLASS_RENAME     <- c("1" = "Bareground", "2" = "Grass", "3" = "Mesquite", "4" = "Lotebush")   # <-- SRM has 4 = Lotebush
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
K_FOLDS      <- 5
FOLD_BLOCK_M <- 25
SEED         <- 42
REBUILD      <- FALSE    # TRUE = rebuild the feature stacks even if they exist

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
setup_sites <- function() {
  for (s in names(SITES)) {
    SITES[[s]]$boundary <<- find_file(SITES[[s]]$boundary)
    SITES[[s]]$points   <<- find_file(SITES[[s]]$points)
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

# the CNN script's stacks (multispec / NAIP, or hyperspectral with HS_FEATURES = "pca"), if usable
py_feature_paths <- function(ds) {
  if (!USE_PYTHON_FEATURES || (DATASETS[[ds]]$mode == "hyperspectral" && HS_FEATURES == "species")) return(NULL)
  py <- setNames(file.path(PY_FEATURES_DIR, ds, names(SITES), paste0("features_", RES, "m.tif")), names(SITES))
  if (!all(file.exists(py))) return(NULL)
  if (!all(sapply(names(SITES), function(s) compareGeom(rast(py[s]), tmpls[[s]], stopOnError = FALSE)))) {
    say("  [", ds, "] CNN feature stacks are on a different grid - not used"); return(NULL)
  }
  py
}

##############################################################################
# 2. FINDING MULTISPECTRAL / NAIP / CHM RASTERS IN A FOLDER
##############################################################################

ROLE_WORDS   <- c(rededge = "rededge", redge = "rededge", nearinfrared = "nir", nearir = "nir",
                  infrared = "nir", nir = "nir", red = "red", green = "green", blue = "blue")
ROLE_LETTERS <- c(r = "red", g = "green", b = "blue", n = "nir", re = "rededge")
CHM_WORDS    <- c("chm", "ndsm", "canopyheight", "vegheight", "vegetationheight")
OTHER_TOKENS <- c("lwir", "thermal", "tir", "alpha", "temp", "temperature", "panchro", "pan")
EXCLUDE_FILE <- "(class|prob|quicklook|cnn|uncert|confus|ndvi|savi|evi|index|indices|dsm|dtm|dem|intensity|density|slope|aspect|hillshade|count|return|mask)"

band_role <- function(text) {
  if (is.null(text) || is.na(text)) return(NA_character_)
  toks <- strsplit(tolower(text), "[^a-z0-9]+")[[1]]
  toks <- toks[toks != ""]
  j <- paste(toks, collapse = "")
  if (j == "") return(NA_character_)
  if (any(sapply(CHM_WORDS, grepl, x = j, fixed = TRUE)) || all(c("canopy", "height") %in% toks)) return("chm")
  if (any(toks %in% OTHER_TOKENS)) return("other")
  for (w in names(ROLE_WORDS)) if (grepl(w, j, fixed = TRUE)) return(unname(ROLE_WORDS[w]))
  hit <- toks[toks %in% names(ROLE_LETTERS)]
  if (length(hit)) return(unname(ROLE_LETTERS[hit[1]]))
  NA_character_
}

# band number -> role ('red', 'nir', ..., 'chm', 'other') for one raster file
file_roles <- function(f, cfg) {
  r <- rast(f); n <- nlyr(r); nm <- names(r)
  stem <- tools::file_path_sans_ext(basename(f))
  unnamed <- if (n == 1) nm == stem else all(nm == paste0(stem, "_", seq_len(n)))
  if (n == 1) {
    role <- if (!unnamed) band_role(nm) else NA_character_
    if (is.na(role)) role <- band_role(stem)
    return(if (is.na(role)) character(0) else c("1" = role))
  }
  if (!unnamed) {
    rs <- sapply(nm, band_role)
    if (any(!is.na(rs))) { names(rs) <- seq_len(n); return(rs[!is.na(rs)]) }
  }
  ord <- cfg$band_order
  if (length(ord) && n >= length(ord) && n <= length(ord) + 1) {   # +1: e.g. a thermal band at the end
    out <- ord; names(out) <- seq_along(ord); return(out)
  }
  character(0)
}

site_hit <- function(f, root, site) {
  rel <- tolower(substring(normalizePath(f, "/"), nchar(normalizePath(root, "/")) + 2))
  toks <- strsplit(rel, "[^a-z0-9]+")[[1]]
  any(sapply(SITES[[site]]$aliases, function(a) any(startsWith(toks, a))))
}

raster_candidates <- function(cfg, site, geom) {
  root <- cfg$dir
  files <- list.files(root, pattern = "\\.(tif|tiff|img|vrt|jp2)$", recursive = TRUE,
                      full.names = TRUE, ignore.case = TRUE)
  rel <- tolower(substring(files, nchar(root) + 2))
  files <- files[!grepl("(^|/)(cnn|rf_)", rel)]
  others <- setdiff(names(SITES), site)
  out <- list()
  for (f in files) {
    stem <- tolower(tools::file_path_sans_ext(basename(f)))
    if (grepl(EXCLUDE_FILE, stem) && !identical(band_role(stem), "chm")) next
    mine <- site_hit(f, root, site)
    if (!mine && any(sapply(others, function(o) site_hit(f, root, o)))) next
    r <- tryCatch(rast(f), error = function(e) NULL)
    if (is.null(r) || !overlaps_site(r, geom)) next
    roles <- file_roles(f, cfg)
    stem <- tools::file_path_sans_ext(basename(f))
    unnamed <- all(names(r) == (if (nlyr(r) == 1) stem else paste0(stem, "_", seq_len(nlyr(r)))))
    out[[length(out) + 1]] <- list(
      path = f, n = nlyr(r), names_key = if (unnamed) "unnamed" else paste(names(r), collapse = "|"), res = native_res(r, crs(geom)),
      roles = roles, spec = roles[roles %in% names(cfg$band_wl)], chmb = as.integer(names(roles)[roles == "chm"]),
      site = mine)
  }
  out
}

# -> list(spectral = list(list(path, roles)), chm = list(list(path, band)))
discover <- function(ds, cfg, site, geom, verbose = TRUE) {
  sc <- cfg$sites[[site]]
  cands <- NULL
  if (length(sc$spectral)) {
    spec <- lapply(sc$spectral, function(f) {
      ro <- file_roles(f, cfg); ro <- ro[ro %in% names(cfg$band_wl)]
      if (!length(ro)) stop("[", ds, " ", site, "] ", basename(f), ": band colours unknown - name the bands or set band_order")
      list(path = f, roles = ro)
    })
  } else {
    cands <- raster_candidates(cfg, site, geom)
    key <- sapply(cands, function(i) {
      if (length(i$spec) >= 3) paste(dirname(i$path), i$n, i$names_key, round(i$res, 2), "multi")
      else if (length(i$spec) == 1 && i$n == 1) paste(dirname(i$path), round(i$res, 2), "single")
      else NA
    })
    groups <- split(cands[!is.na(key)], key[!is.na(key)])
    best <- NULL; best_score <- NULL
    for (g in groups) {
      roles <- unique(unlist(lapply(g, `[[`, "spec")))
      if (length(roles) < 3 || !all(c("red", "nir") %in% roles)) next
      score <- c(any(sapply(g, `[[`, "site")), length(roles),
                 any(grepl("refl", tolower(basename(sapply(g, `[[`, "path"))))), -length(g))
      if (is.null(best) || compare_scores(score, best_score) > 0) { best <- g; best_score <- score }
    }
    if (is.null(best)) stop("[", ds, " ", site, "] no multispectral raster with red + NIR found under ", cfg$dir,
                            " (set LIST_ONLY <- TRUE to see what is there, or set DATASETS$", ds, "$sites$", site, ")")
    spec <- lapply(best, function(i) list(path = i$path, roles = i$spec))
  }
  if (length(sc$chm)) {
    chm <- lapply(sc$chm, function(f) {
      ro <- file_roles(f, cfg); b <- as.integer(names(ro)[ro == "chm"])
      list(path = f, band = if (length(b)) b[1] else 1L)
    })
  } else {
    if (is.null(cands)) cands <- raster_candidates(cfg, site, geom)
    cc <- Filter(function(i) length(i$chmb) > 0, cands)
    if (!length(cc)) stop("[", ds, " ", site, "] no CHM (file or band named chm / ndsm / canopy height) found under ", cfg$dir)
    key <- sapply(cc, function(i) paste(dirname(i$path), i$n, round(i$res, 2)))
    groups <- split(cc, key)
    best <- NULL; best_score <- NULL
    for (g in groups) {
      score <- c(any(sapply(g, `[[`, "site")), g[[1]]$n == 1,
                 any(grepl("clip", tolower(sapply(g, `[[`, "path")))), -g[[1]]$res)
      if (is.null(best) || compare_scores(score, best_score) > 0) { best <- g; best_score <- score }
    }
    chm <- lapply(best, function(i) list(path = i$path, band = i$chmb[1]))
  }
  if (verbose) {
    for (s in spec) say("  [", ds, " ", site, "] spectral  ", s$path, "   bands: ",
                        paste0(names(s$roles), "=", s$roles, collapse = ", "))
    for (s in chm) say("  [", ds, " ", site, "] CHM       ", s$path, "   band ", s$band)
  }
  list(spectral = spec, chm = chm)
}

compare_scores <- function(a, b) {        # lexicographic comparison of two score vectors
  for (i in seq_along(a)) if (a[i] != b[i]) return(sign(a[i] - b[i]))
  0
}

list_inputs <- function(geoms) {
  for (ds in RUN_DATASETS) {
    cfg <- DATASETS[[ds]]
    say("\n==== ", ds, "  (", cfg$dir, ") ====")
    if (cfg$mode == "hyperspectral") {
      for (s in names(SITES)) {
        sc <- cfg$sites[[s]]
        say("  [", ds, " ", s, "] hyperspectral ", find_file(sc$hyperspectral))
        say("  [", ds, " ", s, "] CHM           ", find_file(sc$chm))
      }
      next
    }
    for (s in names(SITES)) {
      say("  -- ", s, ": rasters overlapping the site")
      for (i in raster_candidates(cfg, s, geoms[[s]]))
        say("     ", i$path, "\n        ", i$n, " band(s) ", round(i$res, 3), " m  roles: ",
            if (length(i$roles)) paste0(names(i$roles), "=", i$roles, collapse = ", ") else "-",
            if (i$site) "   [site name]" else "")
      say("  -- ", s, ": picked")
      tryCatch(discover(ds, cfg, s, geoms[[s]]), error = function(e) say("  !! ", conditionMessage(e)))
    }
  }
}

##############################################################################
# 3. SPECTRAL INDICES
##############################################################################

nd <- function(a, b) (a - b) / (a + b)
lg <- function(a) log(1 / clamp(a, lower = 1e-4, values = TRUE))
INDICES <- list(
  NDVI  = list(wl = c(800, 670),  f = function(n, r) nd(n, r)),
  GNDVI = list(wl = c(800, 550),  f = function(n, g) nd(n, g)),
  SAVI  = list(wl = c(800, 670),  f = function(n, r) 1.5 * (n - r) / (n + r + 0.5)),
  EVI   = list(wl = c(800, 670, 470), f = function(n, r, b) 2.5 * (n - r) / (n + 6 * r - 7.5 * b + 1)),
  MSAVI = list(wl = c(800, 670),  f = function(n, r) (2 * n + 1 - sqrt(clamp((2 * n + 1)^2 - 8 * (n - r), lower = 0, values = TRUE))) / 2),
  NDRE  = list(wl = c(790, 720),  f = function(n, re) nd(n, re)),
  CIre  = list(wl = c(790, 720),  f = function(n, re) n / re - 1),
  CIg   = list(wl = c(800, 550),  f = function(n, g) n / g - 1),
  MCARI = list(wl = c(700, 670, 550), f = function(a, b, c) ((a - b) - 0.2 * (a - c)) * (a / b)),
  PRI   = list(wl = c(531, 570),  f = function(a, b) nd(a, b)),
  mARI  = list(wl = c(550, 700, 800), f = function(a, b, c) (1 / a - 1 / b) * c),
  CRI   = list(wl = c(510, 550),  f = function(a, b) 1 / a - 1 / b),
  PSRI  = list(wl = c(680, 500, 750), f = function(a, b, c) (a - b) / c),
  WBI   = list(wl = c(900, 970),  f = function(a, b) a / b),
  NDWI  = list(wl = c(860, 1240), f = function(a, b) nd(a, b)),
  NDII  = list(wl = c(850, 1650), f = function(a, b) nd(a, b)),
  MSI   = list(wl = c(1600, 820), f = function(a, b) a / b),
  NDNI  = list(wl = c(1510, 1680), f = function(a, b) (lg(a) - lg(b)) / (lg(a) + lg(b))),
  NDLI  = list(wl = c(1754, 1680), f = function(a, b) (lg(a) - lg(b)) / (lg(a) + lg(b))),
  CAI   = list(wl = c(2000, 2100, 2200), f = function(a, b, c) 100 * (0.5 * (a + c) - b)),
  NDTI  = list(wl = c(1650, 2215), f = function(a, b) nd(a, b))
)

# Species indices of Norton et al. (2022), Remote Sensing 14:2896, Table 1 (NEON NIS bands; the same
# wavelengths are taken here from the UAV 10 nm bins). Reflectance 0-1, so SAVI's L = 0.5
# (the paper's +5000 is for NEON reflectance x 10000). MTCI: denominator R711 - R671 (Dash & Curran).
SPECIES_INDICES <- list(
  NDVI   = list(wl = c(862, 661),  f = function(a, b) nd(a, b)),
  NDWI   = list(wl = c(1242, 862), f = function(a, b) nd(a, b)),
  PRI    = list(wl = c(551, 531),  f = function(a, b) nd(a, b)),
  PRI2   = list(wl = c(531, 564),  f = function(a, b) nd(a, b)),
  SWIRI  = list(wl = c(1648, 1548), f = function(a, b) nd(a, b)),
  SAVI   = list(wl = c(862, 661),  f = function(n, r) 1.5 * (n - r) / (n + r + 0.5)),
  CACTI  = list(wl = c(862, 970),  f = function(a, b) nd(a, b)),
  CACTI2 = list(wl = c(1070, 970), f = function(a, b) nd(a, b)),
  MTCI   = list(wl = c(751, 711, 671), f = function(a, b, c) (a - b) / (b - c)),
  CI     = list(wl = c(751, 711),  f = function(a, b) a / (b + a) - 1),
  CAI    = list(wl = c(2000, 2210, 2134), f = function(a, b, c) (0.5 * (a + b) - c) * 10),
  NDNI   = list(wl = c(1508, 1678), f = function(a, b) (lg(a) - lg(b)) / (lg(a) + lg(b)))
)
SPECIES_WL <- sort(unique(unlist(lapply(SPECIES_INDICES, `[[`, "wl"))))   # the 18 wavelengths

usable_indices <- function(tag, wl, allowed, tol, defs = INDICES) {
  out <- list(); skipped <- character(0)
  for (nm in intersect(names(defs), allowed)) {
    j <- sapply(defs[[nm]]$wl, function(w) which.min(abs(wl - w)))
    if (all(abs(wl[j] - defs[[nm]]$wl) <= tol) && !any(duplicated(j))) out[[nm]] <- j
    else skipped <- c(skipped, nm)
  }
  say("  [", tag, "] indices: ", paste(names(out), collapse = ", "),
      if (length(skipped)) paste0("   (skipped, no matching bands: ", paste(skipped, collapse = ", "), ")") else "")
  out
}

compute_indices <- function(spec, idx, defs = INDICES) {
  out <- lapply(names(idx), function(nm) {
    v <- do.call(defs[[nm]]$f, lapply(idx[[nm]], function(k) spec[[k]]))
    clamp(finite(v), -IDX_CLIP, IDX_CLIP, values = TRUE)
  })
  out <- rast(out)
  names(out) <- paste0("idx_", names(idx))
  out
}

##############################################################################
# 4. SPECTRA, CHM AND FEATURE STACKS ON THE SITE GRIDS
##############################################################################

parse_hdr_wl <- function(hdr) {
  if (is.na(hdr) || !file.exists(hdr)) return(NULL)
  txt <- paste(readLines(hdr, warn = FALSE), collapse = " ")
  m <- regmatches(txt, regexpr("wavelength\\s*=\\s*\\{[^}]*\\}", txt, ignore.case = TRUE))
  if (!length(m)) return(NULL)
  wl <- as.numeric(regmatches(m, gregexpr("[-+]?[0-9]*\\.?[0-9]+([eE][-+]?[0-9]+)?", m))[[1]])
  if (max(wl, na.rm = TRUE) < 5) wl <- wl * 1000
  wl
}

hs_wavelengths <- function(r, sc) {
  n <- nlyr(r)
  if (!is.null(sc$wavelengths)) return(sc$wavelengths)
  wl <- sapply(names(r), function(x) {
    v <- as.numeric(regmatches(x, gregexpr("[0-9]+(\\.[0-9]+)?", x))[[1]])
    v <- ifelse(v < 3, v * 1000, v); v <- v[v >= 350 & v <= 2600]
    if (length(v)) v[length(v)] else NA
  })
  if (all(is.finite(wl)) && !all(diff(wl) == 1)) return(unname(wl))
  hdrs <- sapply(sc$envi_hdr, find_file)
  wv <- parse_hdr_wl(hdrs[1]); ws <- parse_hdr_wl(hdrs[2])         # R bad-band rule of the VNIR+SWIR combine
  if (!is.null(wv) && !is.null(ws)) {
    nV <- length(wv); nS <- length(ws)
    badV <- c(1:3, (nV - 2):nV); badS <- c(1:3, 162:196, 280:330, (nS - 2):nS)
    wl <- c(wv[-badV], ws[-badS])
    if (length(wl) == n) { say("    wavelengths recovered from the ENVI .hdr files (R bad-band rule)"); return(wl) }
  }
  stop("no wavelengths found for the ", n, " bands of the hyperspectral file - set the site's 'wavelengths'")
}

auto_scale <- function(x, tag) {
  v <- values(x, mat = FALSE); v <- v[is.finite(v) & v > 0]
  if (!length(v)) return(1)
  med <- median(v)
  s <- if (med <= 1.5) 1 else if (med <= 150) 0.01 else if (med <= 300) 1 / 255 else 1e-4
  say("    ", tag, ": median NIR value ", signif(med, 3), " -> reflectance scale x", signif(s, 3))
  s
}

build_hs_spectra <- function(ds, site, sc, geom, tmpl) {
  f <- find_file(sc$hyperspectral)
  if (is.na(f)) stop("[", ds, " ", site, "] hyperspectral file not found: ", sc$hyperspectral)
  r <- rast(f)
  wl <- hs_wavelengths(r, sc)
  say("  [", ds, " ", site, "] ", basename(f), ": ", nlyr(r), " bands ", round(min(wl)), "-", round(max(wl)),
      " nm, ", round(native_res(r, crs(tmpl)), 3), " m")
  targets <- seq(HS_WL_RANGE[1] + HS_WL_STEP / 2, HS_WL_RANGE[2], by = HS_WL_STEP)
  for (b in HS_BAD_WL) targets <- targets[!(targets >= b[1] & targets <= b[2])]
  bin <- sapply(wl, function(w) { j <- which(abs(targets - w) <= HS_WL_STEP / 2); if (length(j)) j[1] else NA })
  use <- which(!is.na(bin))
  x <- to_grid(r[[use]], tmpl, geom)
  x <- finite(classify(x, cbind(0, NA)))                           # 0 = nodata in the R-made stacks
  x <- x * auto_scale(x[[which.min(abs(wl[use] - 850))]], basename(f))
  x <- tapp(x, index = bin[use], fun = mean, na.rm = TRUE)
  t_used <- sort(unique(bin[use]))
  names(x) <- paste0("wl_", targets[t_used])
  okfrac <- app(!is.na(x), mean)
  x <- mask(x, okfrac >= HS_MIN_VALID, maskvalues = c(0, NA))
  list(spec = x, wl = targets[t_used])
}

build_band_spectra <- function(ds, cfg, site, inp, roles, geom, tmpl) {
  per_role <- setNames(vector("list", length(roles)), roles)
  for (s in inp$spectral) {
    r <- rast(s$path)
    if (!overlaps_site(r, geom)) next
    ro <- s$roles[s$roles %in% roles]
    if (!length(ro)) next
    x <- to_grid(r[[as.integer(names(ro))]], tmpl, geom)
    nod <- NAflag(r)[1]
    x <- finite(classify(x, cbind(if (is.na(nod)) 0 else nod, NA)))
    nir <- if ("nir" %in% ro) which(ro == "nir")[1] else length(ro)
    sc <- if (all(datatype(r)[as.integer(names(ro))] == "INT1U")) {
      say("    ", basename(s$path), ": 8-bit -> reflectance scale x1/255"); 1 / 255
    } else auto_scale(x[[nir]], basename(s$path))
    x <- x * sc
    for (k in seq_along(ro)) per_role[[ro[k]]] <- c(per_role[[ro[k]]], list(x[[k]]))
  }
  out <- rast(lapply(roles, function(ro) {
    l <- per_role[[ro]]
    if (!length(l)) stop("[", ds, " ", site, "] no data for band ", ro)
    if (length(l) == 1) l[[1]] else app(rast(l), mean, na.rm = TRUE)    # tiles / overlaps averaged
  }))
  names(out) <- paste0("b_", roles)
  mask(out, app(is.na(out), any), maskvalues = 1)
}

build_chm <- function(tag, chm_list, geom, tmpl) {
  xs <- list(); nat <- Inf
  for (s in chm_list) {
    r <- rast(s$path)[[s$band]]
    if (!overlaps_site(r, geom)) next
    nat <- min(nat, native_res(r, crs(tmpl)))
    xs[[length(xs) + 1]] <- crop(r, project(buffer(geom, 3 * RES), crs(r)), snap = "out")
  }
  if (!length(xs)) stop("[", tag, "] no CHM covers the site")
  say("  [", tag, "] CHM ", paste(basename(sapply(chm_list, `[[`, "path")), collapse = ", "), ": ",
      round(nat, 3), " m -> ", RES, " m metrics")
  one <- function(x, m) project(x, tmpl, method = m)
  fine <- nat < 0.75 * RES
  parts <- lapply(xs, function(x) {
    x <- clamp(finite(x), lower = 0, values = TRUE)
    if (fine) {
      mn <- one(x, "average"); mx <- one(x, "max")
      sdv <- sqrt(clamp(one(x * x, "average") - mn * mn, lower = 0, values = TRUE))
      cv <- one(x > CHM_COVER_H, "average")
    } else {
      mn <- one(x, "bilinear"); mx <- mn; sdv <- mn * 0; cv <- mn > CHM_COVER_H
    }
    c(mn, mx, sdv, cv)
  })
  out <- if (length(parts) == 1) parts[[1]] else {          # tiles: first one with data wins
    o <- parts[[1]]; for (p in parts[-1]) o <- cover(o, p); o
  }
  names(out) <- c("chm_mean", "chm_max", "chm_sd", "chm_cover")
  p99 <- global(out[["chm_max"]], quantile, probs = 0.99, na.rm = TRUE)[1, 1]
  say("    99th percentile of chm_max = ", round(p99, 2),
      if (isTRUE(p99 > 25)) "   <-- WARNING: looks like feet or cm, not metres" else "")
  out
}

prepare_dataset <- function(ds, geoms, tmpls) {
  cfg <- DATASETS[[ds]]
  sites <- names(SITES)
  hs_species <- cfg$mode == "hyperspectral" && HS_FEATURES == "species"
  fpath <- own_feature_paths(ds)
  py <- py_feature_paths(ds)
  if (!is.null(py)) { say("  [", ds, "] using the CNN script's feature stacks (", PY_FEATURES_DIR, ")"); return(as.list(py)) }
  if (!REBUILD && all(file.exists(fpath))) { say("  [", ds, "] using cached ", basename(fpath[1]), " (REBUILD <- TRUE to remake)"); return(as.list(fpath)) }
  for (p in fpath) dir.create(dirname(p), FALSE, TRUE)
  say("\n#### ", ds, ": spectra + CHM on the site grids ####")
  spec <- list(); chm <- list()
  if (cfg$mode == "hyperspectral") {
    wl <- NULL
    for (s in sites) {
      h <- build_hs_spectra(ds, s, cfg$sites[[s]], geoms[[s]], tmpls[[s]])
      spec[[s]] <- h$spec; wl <- if (is.null(wl)) h$wl else intersect(wl, h$wl)
      cf <- find_file(cfg$sites[[s]]$chm)
      if (is.na(cf)) stop("[", ds, " ", s, "] CHM not found: ", cfg$sites[[s]]$chm[1])
      chm[[s]] <- build_chm(paste(ds, s), list(list(path = cf, band = 1L)), geoms[[s]], tmpls[[s]])
    }
    keep <- paste0("wl_", wl)
    spec <- lapply(spec, function(x) x[[keep]])
    if (hs_species) {
      # Norton et al. (2022) species indices from the 10 nm bins nearest to each wavelength; no PCA
      idx <- usable_indices(ds, wl, names(SPECIES_INDICES), cfg$index_tol, SPECIES_INDICES)
      if (length(idx) < length(SPECIES_INDICES))
        say("    WARNING: ", length(SPECIES_INDICES) - length(idx), " species index(es) could not be made (bins missing)")
      used <- sort(unique(unlist(idx)))
      say("    bins used: ", paste(wl[used], collapse = ", "), " nm (nearest to ", paste(SPECIES_WL, collapse = ", "), ")")
      for (s in sites) {
        ix <- compute_indices(spec[[s]], idx, SPECIES_INDICES)
        parts <- list(ix, chm[[s]])
        if (HS_KEEP_BANDS) parts <- c(list(spec[[s]][[used]]), parts)
        feat <- mask(rast(parts), geoms[[s]])
        writeRaster(feat, fpath[s], overwrite = TRUE, gdal = "COMPRESS=LZW", names = names(feat))
        say("  [", ds, " ", s, "] features: ", if (HS_KEEP_BANDS) paste0(length(used), " bands + ") else "",
            nlyr(ix), " species indices + 4 CHM (no PCA) -> ", fpath[s])
      }
      return(as.list(fpath))
    }
    say("  [", ds, "] fitting PCA on both sites (", length(keep), " bins)")
    set.seed(SEED)
    smp <- do.call(rbind, lapply(spec, function(x) spatSample(x, 100000, "random", na.rm = TRUE, as.df = TRUE)))
    smp <- smp[complete.cases(smp), ]
    good <- names(smp)[apply(smp, 2, sd) > 0]
    pca <- prcomp(smp[, good], center = TRUE, scale. = TRUE)
    npc <- min(N_PCA, ncol(pca$rotation))
    say("    ", npc, " PCs explain ", round(100 * sum(pca$sdev[1:npc]^2) / sum(pca$sdev^2), 1), "% of variance")
    saveRDS(pca, file.path(OUT_DIR, ds, "pca.rds"))
    idx <- usable_indices(ds, wl, cfg$indices, cfg$index_tol)
    for (s in sites) {
      pcs <- predict(spec[[s]][[good]], pca, index = 1:npc, na.rm = TRUE)
      names(pcs) <- paste0("pc_", 1:npc)
      ix <- compute_indices(spec[[s]], idx)
      feat <- mask(c(pcs, ix, chm[[s]]), geoms[[s]])
      writeRaster(feat, fpath[s], overwrite = TRUE, gdal = "COMPRESS=LZW", names = names(feat))
      say("  [", ds, " ", s, "] features: ", npc, " PCs + ", nlyr(ix), " indices + 4 CHM -> ", fpath[s])
    }
  } else {
    inp <- lapply(setNames(sites, sites), function(s) discover(ds, cfg, s, geoms[[s]]))
    roles <- Reduce(intersect, lapply(inp, function(i) unique(unlist(lapply(i$spectral, `[[`, "roles")))))
    roles <- roles[order(cfg$band_wl[roles])]
    wl <- unname(cfg$band_wl[roles])
    idx <- usable_indices(ds, wl, cfg$indices, cfg$index_tol)
    for (s in sites) {
      sp <- build_band_spectra(ds, cfg, s, inp[[s]], roles, geoms[[s]], tmpls[[s]])
      ch <- build_chm(paste(ds, s), inp[[s]]$chm, geoms[[s]], tmpls[[s]])
      ix <- compute_indices(sp, idx)
      feat <- mask(c(sp, ix, ch), geoms[[s]])
      writeRaster(feat, fpath[s], overwrite = TRUE, gdal = "COMPRESS=LZW", names = names(feat))
      say("  [", ds, " ", s, "] features: ", nlyr(sp), " bands + ", nlyr(ix), " indices + 4 CHM -> ", fpath[s])
    }
  }
  as.list(fpath)
}

##############################################################################
# 5. CHECK THE FEATURE STACKS
##############################################################################

feature_summary <- function(ds, s, f) {
  r <- rast(f)
  st <- global(r, function(v) c(min(v, na.rm = TRUE), mean(v, na.rm = TRUE), max(v, na.rm = TRUE),
                                100 * mean(!is.na(v))))
  st <- data.frame(dataset = ds, site = s, layer = names(r), min = st[, 1], mean = st[, 2], max = st[, 3],
                   pct_valid = st[, 4], file = f, row.names = NULL)
  png(file.path(OUT_DIR, "reports", paste0("features_", ds, "_", s, ".png")),
      width = 2400, height = 300 + 450 * ceiling(nlyr(r) / 6), res = 150)
  plot(r, nc = 6, maxnl = nlyr(r), axes = FALSE, legend = TRUE, mar = c(0.5, 0.5, 1.5, 3.5))
  dev.off()
  st
}

##############################################################################
# 6. RUN
##############################################################################

open_log("log_features.txt", "RaBET step 1: indices + CHM feature stacks")
setup_sites()
if (LIST_ONLY) { list_inputs(geoms); close(log_con); stop("LIST_ONLY = TRUE: inputs listed, nothing built", call. = FALSE) }

feats <- list()
for (ds in RUN_DATASETS) {
  r <- tryCatch(prepare_dataset(ds, geoms, tmpls), error = function(e) { say("\n  !! ", ds, " skipped: ", conditionMessage(e)); NULL })
  if (!is.null(r)) feats[[ds]] <- r
}
if (!length(feats)) stop("no data set could be built (set LIST_ONLY <- TRUE to see the inputs)")

# manifest: the stacks step 2 will use (entries for data sets not run now are kept)
man <- do.call(rbind, lapply(names(feats), function(ds) data.frame(dataset = ds, site = names(feats[[ds]]),
                                                                   file = unlist(feats[[ds]]), row.names = NULL)))
if (file.exists(MANIFEST)) {
  old <- read.csv(MANIFEST, stringsAsFactors = FALSE)
  man <- rbind(old[!old$dataset %in% man$dataset, c("dataset", "site", "file")], man)
}
write.csv(man, MANIFEST, row.names = FALSE)

say("\n#### Feature stacks ####")
summ <- do.call(rbind, lapply(names(feats), function(ds) do.call(rbind, lapply(names(feats[[ds]]), function(s)
  feature_summary(ds, s, feats[[ds]][[s]])))))
write.csv(summ, file.path(OUT_DIR, "reports", "feature_summary.csv"), row.names = FALSE)
for (l in capture.output(print(summ[, c("dataset", "site", "layer", "min", "mean", "max", "pct_valid")],
                               row.names = FALSE, digits = 3))) say(l)
low <- summ[summ$pct_valid < 50, ]
if (nrow(low)) say("\n  WARNING: layers with data in < 50% of the site: ",
                   paste(paste0(low$dataset, "/", low$site, "/", low$layer), collapse = ", "))
say("\nFeature stacks listed in ", MANIFEST, "\nNext: run RaBET_02_RF_classification.R")
close(log_con)