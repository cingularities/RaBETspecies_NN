###############################################
# Headwall VNIR + SWIR hyperspectral processing  --  RaBET UAV (SRG, SRM)
#
# Every spectrum that is plotted or tested comes from the SHAPEFILE POINTS
# (no image-mean, no random pixels). SRG and SRM are processed and exported
# separately -- nothing is combined across sites.
#
# REVISION:
#  - VNIR + SWIR are FUSED into one continuous spectrum: where the two sensors
#    overlap (from the first SWIR band to the last VNIR band), SWIR is linearly
#    interpolated to the VNIR wavelengths and the two are averaged (if one sensor
#    has no data at a pixel, the other is used). Below the overlap = VNIR, above
#    = SWIR. Fused layers are named FUSED_<wavelength>.
#  - Plotted lines connect across the removed absorption bands (CONNECT_LINES);
#    the removed bands are not in the data, the line just bridges them.
#  - Bad bands are now removed BY WAVELENGTH (ABSORPTION_NM), not by band index:
#    1338-1409 nm and 1781-1972 nm, plus EDGE_DROP bands at each end of each
#    sensor. Wavelengths are read from the .hdr file ("wavelength = {...}") and
#    written into the layer names (e.g. SWIR_1402.35), so they are never
#    guessed from band names.
#  - A saved cube that still contains bands inside ABSORPTION_NM is rebuilt
#    automatically.
#  - Points with no data in VNIR or in SWIR (all zero / NA in a block) are
#    dropped, so no flat zero lines.
#  - The cleaning (bad-band removal -> crop -> resample -> stack -> GeoTIFF) is
#    done ONCE. Later runs reuse the saved <site>_vnir_swir_combined.tif and
#    <site>_VNIR_SWIR_bands.csv. Set REBUILD_CUBE <- TRUE to force a rebuild.
#  - Ides come from the "Id" column of the point files (column name not
#    case sensitive); only Id_KEEP = 1, 2, 3 are kept, and every plot shows
#    all three with fixed colours (Id_COLS).
#
# PART A  (RUN_MAIN)    [optional] raw point spectra with ALL bands -> plot 00
#                       [only if no saved cube, stale cube, or REBUILD_CUBE]
#                         remove bad bands -> crop -> resample -> stack -> GeoTIFF
#                       -> extract spectra at the points -> Id means
#                       -> HAMPEL filter (final) -> plots + CSVs
#                       -> Hampel-filtered full cube (SMOOTH_CUBE)
# PART B  (RUN_COMPARE) Compare SG with 6 other smoothers (moving average,
#                       Gaussian, Whittaker, smoothing spline, LOESS, Hampel), on
#                       the point spectra. Reads Part A's saved .tif.
#
# Smoothing runs separately on each continuous block of bands (the fused
# spectrum is cut only at the removed water-absorption bands), so no filter runs
# across those gaps.
#
# Six smoothers are linear (a band x band matrix M: smoothed = spectra %*% M);
# the 7th, Hampel, is not: it only replaces outlying bands with the window median.
###############################################

# Fix "PROJ: proj_identify: Cannot find proj.db": point PROJ at terra's own copy
local({
  pd <- system.file("proj", package = "terra")
  if (nzchar(pd) && file.exists(file.path(pd, "proj.db")))
    Sys.setenv(PROJ_LIB = pd, PROJ_DATA = pd)
})

library(terra)
library(ggplot2)
library(signal)   # Savitzky-Golay. Masks terra::resample and stats::filter, and other
# packages (VoxR, raster) mask terra functions too, so terra calls
# below that are commonly masked carry the terra:: prefix.

###############################################
# 1. Settings
###############################################
RUN_MAIN    <- TRUE    # Part A: point spectra + plots (cleaning only if needed)
RUN_COMPARE <- TRUE    # Part B: smoother comparison + exports (needs the saved .tif)

REBUILD_CUBE  <- TRUE  # TRUE  = redo band removal / crop / resample / export
# FALSE = reuse the saved combined .tif (rebuilt anyway if it still
#         has bands inside ABSORPTION_NM). Set back to FALSE after
#         this run so the cleaning is not repeated every time.
ALLBANDS_PLOT <- TRUE  # plot 00 (raw point spectra, all bands). Only reads the pixels
# under the points from the original .bin files -- no cleaning.

TEMP_DIR <- "C:/temp/terra_tmp"            # local disk with space; much faster than Z:
dir.create(TEMP_DIR, recursive = TRUE, showWarnings = FALSE)
terraOptions(tempdir = TEMP_DIR, memfrac = 0.4, progress = 1)

GPRO  <- "//snre-gaea/Projects/RaBET/RaBET_NN/data/SRER_UAV/SRER_hyperspec_lidar"
TRAIN <- "//snre-gaea/Projects/RaBET/RaBET_NN/data/SRER_UAV/SRER_multispec_lidar"

# Point files. Id label = value of Id_COL (e.g. 1, 2, 3). Only Ides in
# Id_KEEP are used (codes as they appear in the column, before Id_RENAME).
# Each site keeps only the points that fall on its image.
TRAIN_FILES  <- c(grass    = file.path(TRAIN, "grass/training_SRER_grass.shp"),
                  mesquite = file.path(TRAIN, "mes/training_SRER_mes.shp"))
Id_COL    <- "Id"                 # not case sensitive ("Id", "ID", "id")
Id_KEEP   <- c("1", "2", "3")        # NULL = keep every Id
Id_RENAME <- NULL                    # e.g. c("1" = "bareground", "2" = "grass", "3" = "mesquite")
Id_COLS   <- c("1" = "#1b9e77", "2" = "#d95f02", "3" = "#7570b3")   # keys = final labels
POINT_BUFFER_M <- 0            # 0 = the pixel under each point; > 0 = mean of the
# pixels within this radius (m), for GPS error / noise

make_site <- function(name, boundary = NA, points = TRAIN_FILES) list(
  name     = name,
  prod_dir = file.path(GPRO, paste0(name, ".gpro"), "products"),
  out_dir  = file.path(GPRO, paste0(name, ".gpro"), "spectral_outputs"),
  vnir     = paste0(name, "_VNIR_Orthomosaic.bin"),
  swir     = paste0(name, "_SWIR_Orthomosaic.bin"),
  boundary = boundary,   # NA = crop to the VNIR/SWIR shared extent
  points   = points)     # point files for this site (default: all TRAIN_FILES)
SRG <- make_site("SRG")  # e.g. points = TRAIN_FILES["grass"]
SRM <- make_site("SRM")  # e.g. points = TRAIN_FILES["mesquite"]
SITES <- list(SRG, SRM)

## Part A settings
OUT_RES     <- NA      # NA = SWIR resolution, or metres (e.g. 0.5, 1) to match the CNN grid
SG_ORDER    <- 3
SG_WINDOW   <- 11      # odd, > SG_ORDER; shrunk automatically in short blocks
MAX_GAP_NM  <- 20      # a jump > this (nm) between bands also starts a new smoothing block
CONNECT_LINES <- TRUE  # TRUE = plotted spectra are one connected line (bridging the
# removed absorption bands); FALSE = line breaks at each gap
## FINAL smoother: Hampel. Used for the final point spectra, plots 02/03 and the
## smoothed cube. Only bands flagged as outliers are replaced; the rest stay raw.
FINAL_METHOD <- "Hampel"
HAMPEL_K     <- 3      # threshold in robust sd's (lower = more bands replaced).
# NA = use the best k from Part B (needs one Part B run first)
SMOOTH_CUBE  <- TRUE   # write the Hampel-filtered full cube
# (<site>_vnir_swir_combined_Hampel.tif) for classification
CUBE_METHOD  <- FINAL_METHOD

# Bad bands, BY WAVELENGTH (nm, inclusive). Applied to both sensors.
ABSORPTION_NM <- list(water_1400 = c(1338, 1421),
                      water_1900 = c(1781, 1972))
EDGE_DROP     <- 3     # noisy bands dropped at each end of each sensor (0 = none)

# VNIR/SWIR overlap (nm). Inside it each VNIR band is averaged with SWIR
# (interpolated to that wavelength). Below = VNIR only, above = SWIR only.
# NULL = detect automatically (first SWIR band to last VNIR band).
OVERLAP_NM    <- c(894, 999)

## Part B settings
N_SIM      <- 200      # noisy copies per Id in the simulation
EDGE_BANDS <- 5        # bands at each block end counted as "edge"
SEED       <- 42

# Parameter grid, one row per configuration:
#  SG: window (bands) | MA: window (bands) | Gauss: sigma (bands)
#  Whittaker: lambda  | Spline: df = block length / value | LOESS: span (fraction of block)
GRID <- rbind(
  data.frame(method = "SG",        par = c(7, 11, 15, 21)),
  data.frame(method = "MA",        par = c(3, 5, 7, 9)),
  data.frame(method = "Gauss",     par = c(1, 1.5, 2, 3)),
  data.frame(method = "Whittaker", par = c(1, 10, 100, 1000)),
  data.frame(method = "Spline",    par = c(3, 4, 6, 8)),
  data.frame(method = "LOESS",     par = c(0.05, 0.1, 0.15, 0.25)),
  data.frame(method = "Hampel",    par = c(2, 2.5, 3, 4)))   # Hampel: k (threshold, robust sd)
GRID$config <- paste0(GRID$method, "_", GRID$par)

# Hampel filter (7th method): running median + MAD over 2*HAMPEL_HALF+1 bands
# inside each block. A band is replaced by the window median ONLY where
# |value - median| > k * 1.4826 * MAD; every other band keeps its original value.
HAMPEL_HALF <- 3       # 3 = 7-band window

# Methods to plot and export for comparison, and their settings.
# PLOT_PARS: NULL = each method's best setting from the scores; or fix some, e.g.
#   list(SG = 11, Whittaker = 100)  (methods not listed use their best setting)
# (The f1/f2 Id-mean plots always show raw + ALL seven methods.)
PLOT_METHODS <- c("SG", "Whittaker", "Gauss", "Spline", "Hampel")
PLOT_PARS    <- if (is.na(HAMPEL_K)) NULL else list(Hampel = HAMPEL_K)   # e-plots show the final k
N_SHOW       <- 4      # individual points per Id in the method x Id panel
ZOOMS <- list(full = NULL, red_edge = c(640, 790), swir2 = c(2000, 2450))

METHOD_COLS <- c(Raw = "grey55", SG = "#1b7837", MA = "#e08214", Gauss = "#8073ac",
                 Whittaker = "#2166ac", Spline = "#b2182b", LOESS = "#35978f",
                 Hampel = "#c51b7d")

# Spectral features scored in the simulation (nm); skipped if outside the data
FEATURES  <- list(red_well = c(left = 550,  right = 760),    # chlorophyll ~670 nm
                  swir2200 = c(left = 2120, right = 2270))   # Al-OH clay / cellulose
REP_RANGE <- c(680, 760)                                     # red-edge search window

GDAL_OPTS <- c("COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=YES", "TILED=YES")

## On-screen display (every plot is still saved as PNG either way)
SHOW_PLOTS   <- TRUE
SHOW_IN      <- "windows"   # "windows" = each plot in its own windows() window
# "pane"    = RStudio Plots pane (use the arrows to page)
# Which plots to show, as a regex on the PNG file name. NULL = all (~30 per site;
# Windows allows at most 63 open graphics windows, so old ones are closed if needed).
SHOW_PATTERN <- "_0[0123]_|_f[12]_"  # Part A plots (incl. all-bands raw, final Hampel) + Id means raw vs. all smoothers

###############################################
# 2. Shared helpers
###############################################
valid_idx <- function(idx, n) sort(unique(idx[idx >= 1 & idx <= n]))

check_file <- function(f) {
  if (!file.exists(f)) stop("File not found: ", f)
  if (!file.exists(sub("\\.bin$", ".hdr", f)))
    warning("No matching .hdr next to ", f, " -- band names/wavelengths may be missing")
  invisible(TRUE)
}

save_plot <- function(p, file, w = 9, h = 5.5) {
  ggsave(file, p, width = w, height = h, dpi = 150)
  show_plot(p, file, w, h)
  invisible(file)
}

# Show a plot on screen: a new windows() window, or the RStudio Plots pane
show_plot <- function(p, file, w = 9, h = 5.5) {
  if (!SHOW_PLOTS) return(invisible(NULL))
  if (!is.null(SHOW_PATTERN) && !grepl(SHOW_PATTERN, basename(file))) return(invisible(NULL))
  if (SHOW_IN == "windows" && .Platform$OS.type == "windows") {
    if (length(dev.list()) >= 60) dev.off(dev.list()[1])   # stay under the 63-window limit
    windows(width = min(w, 14), height = min(h, 9), title = basename(file))
  } else if (SHOW_IN == "pane" && "RStudioGD" %in% names(dev.list())) {
    dev.set(dev.list()[["RStudioGD"]])
  }
  print(p)
  invisible(NULL)
}

# Fixed Id colours (Id_COLS); any other Id gets a default hue
Id_scale <- function(Ides, name = "Id") {
  lv   <- sort(unique(as.character(Ides)))
  cols <- setNames(scales::hue_pal()(length(lv)), lv)
  hit  <- intersect(names(Id_COLS), lv)
  cols[hit] <- Id_COLS[hit]
  scale_color_manual(values = cols, name = name)
}

## --- Wavelengths and bad bands -------------------------------------------
# Wavelengths from the ENVI header: "wavelength = { 398.1, 400.3, ... }"
hdr_wavelengths <- function(bin_path) {
  hdr <- sub("\\.bin$", ".hdr", bin_path)
  if (!file.exists(hdr)) return(NULL)
  txt <- paste(readLines(hdr, warn = FALSE), collapse = " ")
  m <- regmatches(txt, regexpr("(?i)\\bwavelength\\s*=\\s*\\{[^}]*\\}", txt, perl = TRUE))
  if (!length(m)) return(NULL)
  wl <- suppressWarnings(as.numeric(trimws(strsplit(sub("^[^{]*\\{", "", sub("\\}$", "", m)), ",")[[1]])))
  wl <- wl[!is.na(wl)]
  if (length(wl) && median(wl) < 100) wl <- wl * 1000      # micrometres -> nm
  wl
}

# Last number in each layer name (fallback when the .hdr has no wavelengths)
name_wavelengths <- function(nm) {
  wl <- vapply(regmatches(nm, gregexpr("[0-9]+\\.?[0-9]*", nm)),
               function(x) if (length(x)) as.numeric(tail(x, 1)) else NA_real_, numeric(1))
  if (!all(is.na(wl)) && median(wl, na.rm = TRUE) < 100) wl <- wl * 1000
  wl
}

# Open one sensor cube and name its layers "<SENSOR>_<wavelength>", e.g. SWIR_1402.35
load_sensor <- function(path, sensor) {
  r  <- rast(path)
  wl <- hdr_wavelengths(path)
  if (length(wl) != nlyr(r)) {
    wl <- name_wavelengths(names(r))
    warning(basename(path), ": no usable 'wavelength' list in the .hdr - wavelengths ",
            "taken from the band names (", names(r)[1], " -> ", wl[1], " nm). Check these!")
  }
  if (anyNA(wl)) stop(basename(path), ": could not read the wavelengths of every band")
  names(r) <- sprintf("%s_%.2f", sensor, wl)
  cat(sprintf("%s: %d bands, %.1f-%.1f nm, %.3g m\n", sensor, nlyr(r), min(wl), max(wl), res(r)[1]))
  r
}

band_wl <- function(r) as.numeric(sub("^[A-Za-z]+_", "", names(r)))

in_absorption <- function(wl)
  Reduce(`|`, lapply(ABSORPTION_NM, function(a) wl >= a[1] & wl <= a[2]), FALSE)

# Index of the bands to remove: EDGE_DROP at each end + everything in ABSORPTION_NM
bad_bands <- function(wl) {
  n    <- length(wl)
  edge <- if (EDGE_DROP > 0) c(seq_len(EDGE_DROP), n - seq_len(EDGE_DROP) + 1) else integer(0)
  valid_idx(c(edge, which(in_absorption(wl))), n)
}

report_removed <- function(sensor, wl, bad) {
  if (!length(bad)) { cat(sensor, ": no bands removed\n"); return(invisible()) }
  run <- cumsum(c(TRUE, diff(bad) != 1))
  txt <- vapply(split(bad, run), function(i)
    sprintf("%.1f-%.1f nm (%d)", min(wl[i]), max(wl[i]), length(i)), "")
  cat(sensor, ": removing ", length(bad), " of ", length(wl), " bands: ",
      paste(txt, collapse = ", "), "\n", sep = "")
}

crop_cube <- function(cube, boundary = NULL, e = NULL) {
  if (is.null(boundary)) return(terra::crop(cube, e))
  b <- terra::project(boundary, terra::crs(cube))
  terra::mask(terra::crop(cube, b), b)
}

# Continuous band blocks of the fused spectrum (wl sorted): a new block starts
# where a removed absorption window lies between two bands, or the jump > MAX_GAP_NM.
band_blocks <- function(wl) {
  n <- length(wl)
  if (n < 2) return(rep(1L, n))
  a <- wl[-n]; b <- wl[-1]
  across <- Reduce(`|`, lapply(ABSORPTION_NM, function(r) a < r[1] & b > r[2] |
                                 (a < r[2] & b > r[1])), FALSE)
  cumsum(c(TRUE, across | (b - a) > MAX_GAP_NM))
}

# Group used to draw lines: one connected line, or broken at each block
plot_block <- function(blocks) if (CONNECT_LINES) rep(1L, length(blocks)) else blocks

# Linear interpolation weights: value at xout = (1 - t) * y[j] + t * y[j + 1]
interp_weights <- function(x, xout) {
  j <- findInterval(xout, x, all.inside = TRUE)
  list(j = j, t = (xout - x[j]) / (x[j + 1] - x[j]))
}

# Fill NA bands within their block by linear interpolation (rows = spectra)
fill_na <- function(Y, blocks) {
  if (!anyNA(Y)) return(Y)
  t(apply(Y, 1, function(s) unsplit(lapply(split(s, blocks), function(b) {
    ok <- !is.na(b)
    if (sum(ok) < 2) return(b)
    approx(which(ok), b[ok], xout = seq_along(b), rule = 2)$y
  }), blocks)))
}

# Long data frame of spectra for ggplot (one row per band per spectrum)
long_spec <- function(Y, wl, blocks, id, method) {
  data.frame(id = rep(id, times = ncol(Y)), wavelength = rep(wl, each = nrow(Y)),
             block = rep(plot_block(blocks), each = nrow(Y)), reflectance = as.vector(Y),
             method = method)
}

# Wide table for export: info columns + one column per band (e.g. VNIR_670.2)
wide_spec <- function(Y, info, wl, sensor) {
  colnames(Y) <- make.unique(sprintf("%s_%.1f", sensor, wl))
  cbind(info, as.data.frame(Y), row.names = NULL)
}

Id_means <- function(Y, cls) {
  mu <- rowsum(Y, cls) / as.vector(table(cls)[sort(unique(cls))])
  mu[sort(unique(cls)), , drop = FALSE]
}

###############################################
# 2b. Saved (cleaned) cube
###############################################
combined_path <- function(cfg) file.path(cfg$out_dir, paste0(cfg$name, "_vnir_swir_combined.tif"))

# Band table: Part A's bands CSV, or the older mean-spectrum CSV (same columns)
read_bands <- function(cfg) {
  f <- file.path(cfg$out_dir, paste0(cfg$name, c("_VNIR_SWIR_bands.csv", "_VNIR_SWIR_mean_spectrum.csv")))
  f <- f[file.exists(f)]
  if (!length(f)) return(NULL)
  b <- read.csv(f[1])
  if (!"sensor" %in% names(b)) b$sensor <- ifelse(b$wavelength < 1000, "VNIR", "SWIR")
  if (!"block"  %in% names(b)) b$block  <- band_blocks(b$wavelength)
  b
}

# The saved cube + its band order, wavelengths, sensors and blocks
load_combined <- function(cfg) {
  tif  <- combined_path(cfg)
  meta <- read_bands(cfg)
  if (!file.exists(tif) || is.null(meta))
    stop(cfg$name, ": no saved cube - run Part A once (needs ", tif, " and the bands CSV)")
  if (any(in_absorption(meta$wavelength)))
    stop(cfg$name, ": saved cube still has absorption bands - run Part A with REBUILD_CUBE <- TRUE")
  r   <- rast(tif)
  ord <- match(meta$band, names(r))
  if (anyNA(ord)) {
    warning(cfg$name, ": band names in tif and CSV differ; assuming CSV order = layer order")
    ord <- seq_len(nlyr(r))
  }
  if (length(ord) != nrow(meta)) stop(cfg$name, ": bands CSV does not match the tif - set REBUILD_CUBE <- TRUE")
  list(r = r, ord = ord, meta = meta, band = meta$band, wl = meta$wavelength,
       sensor = meta$sensor, blocks = meta$block)
}

###############################################
# 3. Point spectra
###############################################
# All point files of a site in one SpatVector with "Id_label" and "pt_file".
# Only Ides in Id_KEEP are kept.
read_points <- function(cfg, crs_to) {
  files <- cfg$points[file.exists(cfg$points)]
  if (length(files) < length(cfg$points))
    warning(cfg$name, ": point files not found: ",
            paste(setdiff(cfg$points, files), collapse = ", "))
  if (!length(files)) return(NULL)
  pts <- lapply(names(files), function(nm) {
    v <- terra::project(terra::vect(files[[nm]]), crs_to)
    if (geomtype(v) != "points") v <- terra::centroids(v)
    col <- names(v)[tolower(names(v)) == tolower(Id_COL)][1]
    if (!is.na(col)) {
      lab <- trimws(as.character(v[[col]][, 1]))
      lab <- sub("\\.0+$", "", lab)                          # 1.0 -> 1
    } else {
      warning(cfg$name, ": ", nm, " has no '", Id_COL, "' column (fields: ",
              paste(names(v), collapse = ", "), ") - its points are labelled '", nm, "'")
      lab <- rep(nm, nrow(v))
    }
    lab[is.na(lab) | lab == ""] <- NA
    keep <- !is.na(lab) & (is.null(Id_KEEP) | lab %in% Id_KEEP)
    v <- v[keep, ]; lab <- lab[keep]
    if (!nrow(v)) return(NULL)
    if (!is.null(Id_RENAME)) lab <- ifelse(lab %in% names(Id_RENAME), Id_RENAME[lab], lab)
    values(v) <- data.frame(Id_label = lab, pt_file = nm)   # same columns -> rbind works
    v
  })
  pts <- Filter(Negate(is.null), pts)
  if (!length(pts)) {
    warning(cfg$name, ": no points with Id ", paste(Id_KEEP, collapse = "/"))
    return(NULL)
  }
  do.call(rbind, pts)
}

# Spectra at the points of one site, in sorted band order (rows = points)
point_spectra <- function(cfg, r, ord, blocks) {
  pts <- read_points(cfg, terra::crs(r))
  if (is.null(pts)) return(NULL)
  n_all <- nrow(pts)
  on_img <- !is.na(terra::cellFromXY(r, terra::crds(pts)))   # points on this image only
  pts <- pts[on_img, ]
  if (nrow(pts) == 0) { message(cfg$name, ": no points fall on the image"); return(NULL) }
  Y <- if (POINT_BUFFER_M > 0) {
    terra::extract(r, terra::buffer(pts, POINT_BUFFER_M), fun = mean, na.rm = TRUE, ID = FALSE)
  } else terra::extract(r, pts, ID = FALSE)
  Y <- as.matrix(Y)[, ord, drop = FALSE]
  
  # drop points with no data in ANY block (e.g. on the SWIR edge: all zeros there)
  has_data <- vapply(split(seq_along(blocks), blocks), function(i)
    rowSums(Y[, i, drop = FALSE] != 0 & !is.na(Y[, i, drop = FALSE])) > 0,
    logical(nrow(Y)))
  keep <- if (is.matrix(has_data)) apply(has_data, 1, all) else all(has_data)
  if (any(!keep)) cat(cfg$name, ": dropped ", sum(!keep),
                      " point(s) with no data in part of the spectrum\n", sep = "")
  xy   <- terra::crds(pts)
  out <- list(Y      = fill_na(Y[keep, , drop = FALSE], blocks),
              info   = data.frame(point_id = which(on_img)[keep],   # row in the point files (same ID as plot 00)
                                  Id = pts$Id_label[keep],
                                  file = pts$pt_file[keep], x = xy[keep, 1], y = xy[keep, 2]))
  tab <- table(out$info$Id)
  cat(cfg$name, ": ", nrow(out$Y), " of ", n_all, " points on the image (",
      paste(names(tab), tab, sep = " = ", collapse = ", "), ")\n", sep = "")
  want <- if (is.null(Id_RENAME)) Id_KEEP else
    ifelse(Id_KEEP %in% names(Id_RENAME), Id_RENAME[Id_KEEP], Id_KEEP)
  miss <- setdiff(want, names(tab))
  if (length(miss)) warning(cfg$name, ": no points on the image for Id(es) ",
                            paste(miss, collapse = ", "))
  if (any(tab < 5)) warning(cfg$name, ": Id(es) with < 5 points: ",
                            paste(names(tab)[tab < 5], collapse = ", "))
  out
}

# Raw point spectra from the ORIGINAL cubes: every band, before band removal,
# cropping or resampling. Each sensor is read on its own native grid (only the
# pixels under the points are read, so this is quick).
# Plot 00: shaded = bands removed later (edge bands + water absorption).
plot_points_allbands <- function(cfg, vnir, swir, plots_dir) {
  site  <- cfg$name
  cubes <- list(VNIR = vnir, SWIR = swir)
  
  d <- do.call(rbind, lapply(names(cubes), function(s) {
    r  <- cubes[[s]]; nb <- nlyr(r)
    wl <- band_wl(r)
    pts <- read_points(cfg, terra::crs(r))
    if (is.null(pts)) return(NULL)
    on <- which(!is.na(terra::cellFromXY(r, terra::crds(pts))))
    if (!length(on)) return(NULL)
    p <- pts[on, ]
    Y <- if (POINT_BUFFER_M > 0) {
      terra::extract(r, terra::buffer(p, POINT_BUFFER_M), fun = mean, na.rm = TRUE, ID = FALSE)
    } else terra::extract(r, p, ID = FALSE)
    Y <- as.matrix(Y)
    keep <- rowSums(Y != 0 & !is.na(Y)) > 0                  # drop no-data points
    if (!any(keep)) return(NULL)
    Y  <- Y[keep, , drop = FALSE]
    n <- nrow(Y)
    data.frame(id          = rep(on[keep], times = nb),      # same id in VNIR and SWIR
               Id          = rep(p$Id_label[keep], times = nb),
               sensor      = s,
               band        = rep(seq_len(nb), each = n),     # index in the original cube
               wavelength  = rep(wl, each = n),
               removed     = rep(seq_len(nb) %in% bad_bands(wl), each = n),
               reflectance = as.vector(Y))
  }))
  if (is.null(d) || !nrow(d)) {
    message(site, ": no points on the original cubes - all-bands plot skipped")
    return(invisible(NULL))
  }
  write.csv(d, file.path(cfg$out_dir, paste0(site, "_point_spectra_all_bands_raw.csv")),
            row.names = FALSE)
  
  cm0 <- aggregate(reflectance ~ Id + sensor + band + wavelength + removed, d, mean)
  
  # shaded ranges = runs of consecutive removed bands, padded by half a band
  step <- tapply(d$wavelength, d$sensor, function(w) median(diff(sort(unique(w)))))
  bt <- unique(d[d$removed, c("sensor", "band", "wavelength")])
  shade <- NULL
  if (nrow(bt)) {
    bt  <- bt[order(bt$sensor, bt$band), ]
    run <- cumsum(c(TRUE, diff(bt$band) != 1 | bt$sensor[-1] != bt$sensor[-nrow(bt)]))
    shade <- do.call(rbind, lapply(split(bt, run), function(b) {
      h <- step[[b$sensor[1]]] / 2
      data.frame(xmin = min(b$wavelength) - h, xmax = max(b$wavelength) + h)
    }))
  }
  
  ttl <- paste(site, "VNIR+SWIR - Point spectra, ALL bands (before band removal)")
  p0 <- ggplot(d, aes(wavelength, reflectance)) +
    (if (!is.null(shade))
      geom_rect(data = shade, aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
                inherit.aes = FALSE, fill = "firebrick", alpha = 0.15)) +
    geom_line(aes(group = interaction(id, sensor), color = Id), alpha = 0.2, linewidth = 0.3) +
    geom_line(data = cm0, aes(group = interaction(Id, sensor), color = Id), linewidth = 1.1) +
    Id_scale(d$Id) +
    labs(title = ttl,
         subtitle = sprintf("thin = individual points, thick = Id mean; red shading = bands removed later (%s nm + %d edge bands)",
                            paste(vapply(ABSORPTION_NM, paste, "", collapse = "-"), collapse = ", "), EDGE_DROP),
         x = "Wavelength (nm)", y = "Reflectance") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(p0, file.path(plots_dir, paste0(site, "_00_point_spectra_all_bands.png")), 10, 6)
  
  # same plot, y-axis limited to the kept bands so spikes in bad bands don't flatten it
  yk <- range(d$reflectance[!d$removed], na.rm = TRUE)
  yk <- yk + c(-0.05, 0.05) * diff(yk)
  save_plot(p0 + coord_cartesian(ylim = yk) +
              labs(subtitle = "y-axis limited to the kept bands; red shading = bands removed later"),
            file.path(plots_dir, paste0(site, "_00_point_spectra_all_bands_clipped.png")), 10, 6)
  
  # every sampling point on its own: one panel per Id, one colour per point ID
  ids <- sort(unique(d$id))
  d$point <- factor(paste("ID", d$id), levels = paste("ID", ids))
  p00 <- ggplot(d, aes(wavelength, reflectance, color = point,
                       group = interaction(point, sensor))) +
    (if (!is.null(shade))
      geom_rect(data = shade, aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
                inherit.aes = FALSE, fill = "firebrick", alpha = 0.15)) +
    geom_line(linewidth = 0.6) +
    facet_wrap(~Id, scales = "free_y", labeller = label_both) +
    labs(title = paste(site, "VNIR+SWIR - Every sampling point, ALL bands (before band removal)"),
         subtitle = "one line per point (colour = point ID); red shading = bands removed later",
         x = "Wavelength (nm)", y = "Reflectance", color = "Point") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  n_cls <- length(unique(d$Id))
  save_plot(p00, file.path(plots_dir, paste0(site, "_00_points_by_Id_all_bands.png")),
            max(9, 6 * n_cls), 6)
  
  cat(site, ": all-bands raw plot (", length(unique(d$id)), " points, ",
      sum(!duplicated(d[, c("sensor", "band")])), " bands, ",
      sum(!duplicated(d[d$removed, c("sensor", "band")])), " to be removed)\n", sep = "")
  invisible(d)
}

###############################################
# 4. Smoothing operators
#    H_block() returns H for one block (smoothed = H %*% y);
#    make_M() assembles the block-diagonal M (smoothed = Y %*% M).
###############################################
odd_le <- function(w, nb) { w <- min(w, nb); if (w %% 2 == 0) w - 1 else w }

# column j = response to a unit spike in band j (valid because the smoother is linear)
spike_H <- function(nb, f) vapply(seq_len(nb), function(j) f(replace(numeric(nb), j, 1)),
                                  numeric(nb))

# kernel smoother; rows renormalised, so block edges use a one-sided window
kernel_H <- function(nb, wfun) {
  K <- wfun(abs(outer(seq_len(nb), seq_len(nb), "-")))
  K / rowSums(K)
}

H_block <- function(method, par, x) {
  nb <- length(x)
  if (nb < 5) return(diag(nb))                      # block too short: leave as is
  switch(method,
         SG = {
           w <- odd_le(par, nb)
           if (w <= SG_ORDER) diag(nb) else
             spike_H(nb, function(y) sgolayfilt(y, p = SG_ORDER, n = w))
         },
         MA        = kernel_H(nb, function(d) (d <= (par - 1) / 2) * 1),
         Gauss     = kernel_H(nb, function(d) exp(-0.5 * (d / par)^2) * (d <= 4 * par)),
         Whittaker = solve(diag(nb) + par * crossprod(diff(diag(nb), differences = 2))),
         Spline = {
           lam <- smooth.spline(x, rnorm(nb), df = max(nb / par, 3))$lambda  # depends on x only
           spike_H(nb, function(y) smooth.spline(x, y, lambda = lam)$y)
         },
         LOESS = {
           span <- max(par, 6 / nb)                      # loess needs enough points
           spike_H(nb, function(y) fitted(loess(y ~ x, span = span, degree = 2, family = "gaussian",
                                                control = loess.control(surface = "direct"))))
         },
         stop("unknown smoothing method: ", method))
}

make_M <- function(method, par, wl, blocks) {
  idx_list <- split(seq_along(blocks), blocks)
  H <- matrix(0, length(blocks), length(blocks))
  for (idx in idx_list) H[idx, idx] <- H_block(method, par, wl[idx])
  t(H)
}

## --- Hampel filter (non-linear, so it is an object, not a matrix) ----------
# Fast row medians (matrixStats, installed if missing); base R fallback
if (!requireNamespace("matrixStats", quietly = TRUE))
  try(install.packages("matrixStats"), silent = TRUE)
# vectorised fallback: sort every row at once (one radix order), NA last
row_median_base <- function(A) {
  n <- nrow(A); m <- ncol(A)
  o <- order(rep(seq_len(n), m), as.vector(A), na.last = TRUE, method = "radix")
  S <- matrix(as.vector(A)[o], n, m, byrow = TRUE)
  k <- rowSums(!is.na(A))
  i <- seq_len(n)
  med <- (S[cbind(i, pmax((k + 1) %/% 2, 1))] + S[cbind(i, pmin(pmax(k %/% 2 + 1, 1), m))]) / 2
  med[k == 0] <- NA
  med
}
row_median <- if (requireNamespace("matrixStats", quietly = TRUE)) {
  function(A) matrixStats::rowMedians(A, na.rm = TRUE)
} else row_median_base

.hampel_cache <- new.env()
.hampel_cache$items <- list()

# Window median and robust sd (1.4826 x MAD) for every value; window stays in its block
hampel_stats <- function(Y, blocks, half) {
  use_cache <- nrow(Y) <= 5000
  if (use_cache) for (it in .hampel_cache$items)
    if (it$half == half && identical(it$blocks, blocks) && identical(it$Y, Y)) return(it$out)
  n <- nrow(Y); p <- ncol(Y)
  pos  <- ave(seq_len(p), blocks, FUN = seq_along)
  len  <- ave(seq_len(p), blocks, FUN = length)
  offs <- -half:half
  # (n*p) x window matrix: row = one value, columns = its neighbours in the block
  A <- matrix(NA_real_, n * p, length(offs))
  for (k in seq_along(offs)) {
    o  <- offs[k]
    ok <- pos + o >= 1 & pos + o <= len
    Ak <- matrix(NA_real_, n, p)
    Ak[, ok] <- Y[, which(ok) + o]
    A[, k] <- as.vector(Ak)
  }
  med <- row_median(A)
  rsd <- 1.4826 * row_median(abs(A - med))
  out <- list(med = matrix(med, n, p), rsd = matrix(rsd, n, p))
  if (use_cache) .hampel_cache$items <- c(list(list(Y = Y, blocks = blocks, half = half, out = out)),
                                          head(.hampel_cache$items, 3))
  out
}

hampel_flags <- function(Y, op, st) {
  f <- abs(Y - st$med) > op$k * st$rsd
  f[is.na(f)] <- FALSE
  f
}

# Build any smoother: a band x band matrix (linear methods) or a Hampel object
make_op <- function(method, par, wl, blocks) {
  if (method == "Hampel") return(list(type = "hampel", k = par, half = HAMPEL_HALF, blocks = blocks))
  make_M(method, par, wl, blocks)
}

# Apply any smoother to spectra (rows = spectra)
apply_op <- function(Y, op) {
  if (is.matrix(op)) return(Y %*% op)
  Y <- as.matrix(Y)
  if (nrow(Y) > 5000) {                                # big inputs (e.g. the cube): in pieces
    i <- split(seq_len(nrow(Y)), ceiling(seq_len(nrow(Y)) / 2000))
    return(do.call(rbind, lapply(i, function(r) apply_op(Y[r, , drop = FALSE], op))))
  }
  st <- hampel_stats(Y, op$blocks, op$half)
  f  <- hampel_flags(Y, op, st)
  Y[f] <- st$med[f]
  Y
}

# Effective degrees of freedom: trace for matrices; for Hampel, kept bands count 1,
# replaced bands count 1/window (approximate)
op_edf <- function(op, Y) {
  if (is.matrix(op)) return(sum(diag(op)))
  st <- hampel_stats(as.matrix(Y), op$blocks, op$half)
  p  <- colMeans(hampel_flags(as.matrix(Y), op, st))
  sum(1 - p + p / (2 * op$half + 1))
}

# The final smoother (Hampel). k = HAMPEL_K, or Part B's best k if HAMPEL_K is NA.
final_operator <- function(cfg, wl, blocks) {
  k <- HAMPEL_K
  if (is.na(k)) {
    rds <- file.path(cfg$out_dir, "smoother_comparison",
                     paste0(cfg$name, "_best_smoothing_operators.rds"))
    if (!file.exists(rds)) stop("HAMPEL_K = NA needs Part B's ", rds, " - run Part B once or set HAMPEL_K")
    ops <- readRDS(rds)
    if (!isTRUE(all.equal(ops$wavelength, wl))) stop("Saved operator does not match this cube's bands")
    k <- ops$settings$par[ops$settings$method == FINAL_METHOD]
  }
  op <- make_op(FINAL_METHOD, k, wl, blocks)
  op$label <- sprintf("Hampel (k = %g, %d-band window)", k, 2 * HAMPEL_HALF + 1)
  op
}

# Apply the final smoother to the whole cube, block of rows by block of rows
# (fast: each block is one matrix; no per-pixel R calls)
smooth_cube <- function(r, op, filename, layer_names) {
  out <- rast(r)
  names(out) <- layer_names
  readStart(r); on.exit(readStop(r), add = TRUE)
  b <- writeStart(out, filename, overwrite = TRUE,
                  wopt = list(names = layer_names, datatype = "FLT4S", gdal = GDAL_OPTS))
  n_rep <- 0; n_val <- 0
  for (i in seq_len(b$n)) {
    v  <- readValues(r, row = b$row[i], nrows = b$nrows[i], col = 1, ncols = ncol(r), mat = TRUE)
    ok <- rowSums(!is.na(v) & v != 0) > 0                 # skip empty / no-data pixels
    if (any(ok)) {
      s <- apply_op(v[ok, , drop = FALSE], op)
      n_rep <- n_rep + sum(s != v[ok, , drop = FALSE], na.rm = TRUE)
      n_val <- n_val + sum(!is.na(s))
      v[ok, ] <- s
      .hampel_cache$items <- list()                       # don't keep cube blocks in memory
    }
    out <- writeValues(out, v, b$row[i], b$nrows[i])
    if (i %% 10 == 0 || i == b$n) cat(sprintf("  cube block %d / %d\n", i, b$n))
  }
  out <- writeStop(out)
  cat(sprintf("  %.2f%% of pixel values replaced\n", 100 * n_rep / max(n_val, 1)))
  invisible(out)
}

###############################################
# PART A. Build the combined cube (once) + point spectra
###############################################

# Cleaning: bad bands -> crop -> resample -> stack -> GeoTIFF + bands CSV.
# Only runs when there is no saved cube, a stale one, or REBUILD_CUBE is TRUE.
build_cube <- function(cfg, vnir, swir) {
  site    <- cfg$name
  out_tif <- combined_path(cfg)
  
  ## A1. Remove bad bands (by wavelength)
  wl_v <- band_wl(vnir); wl_s <- band_wl(swir)
  bad_v <- bad_bands(wl_v); bad_s <- bad_bands(wl_s)
  report_removed("VNIR", wl_v, bad_v)
  report_removed("SWIR", wl_s, bad_s)
  vnir <- vnir[[setdiff(seq_len(nlyr(vnir)), bad_v)]]
  swir <- swir[[setdiff(seq_len(nlyr(swir)), bad_s)]]
  cat("After bad-band removal: VNIR", nlyr(vnir), "| SWIR", nlyr(swir), "\n")
  
  ## A2. Crop / mask
  if (!is.na(cfg$boundary) && file.exists(cfg$boundary)) {
    b    <- terra::vect(cfg$boundary)
    vnir <- crop_cube(vnir, boundary = b)
    swir <- crop_cube(swir, boundary = b)
  } else {
    cat("No boundary -- cropping both cubes to their shared extent\n")
    if (!same.crs(vnir, swir))
      stop("VNIR and SWIR CRS differ for ", site, "; supply a boundary or reproject first")
    common <- terra::intersect(terra::ext(vnir), terra::ext(swir))
    if (is.null(common)) stop("VNIR and SWIR extents do not overlap for ", site)
    vnir <- crop_cube(vnir, e = common)
    swir <- crop_cube(swir, e = common)
  }
  
  ## A3. Common grid (SWIR grid, or OUT_RES): finer -> coarser = average, else bilinear
  template <- if (is.na(OUT_RES)) rast(swir, nlyrs = 1) else
    rast(terra::ext(swir), resolution = OUT_RES, crs = terra::crs(swir))
  meth_for <- function(x) if (res(x)[1] < 0.75 * res(template)[1]) "average" else "bilinear"
  tmp <- file.path(TEMP_DIR, paste0(site, c("_vnir_rs.tif", "_swir_rs.tif")))
  nm_v <- names(vnir); nm_s <- names(swir)
  vnir <- terra::resample(vnir, template, method = meth_for(vnir),
                          filename = tmp[1], overwrite = TRUE, datatype = "FLT4S")
  if (!is.na(OUT_RES))
    swir <- terra::resample(swir, template, method = meth_for(swir),
                            filename = tmp[2], overwrite = TRUE, datatype = "FLT4S")
  names(vnir) <- nm_v; names(swir) <- nm_s          # keep "<SENSOR>_<wavelength>"
  
  ## A4. Fuse: VNIR below the overlap, mean of both in the overlap, SWIR above
  ov <- order(band_wl(vnir)); os <- order(band_wl(swir))
  vnir <- vnir[[ov]]; swir <- swir[[os]]
  wl_v <- band_wl(vnir); wl_s <- band_wl(swir)
  if (is.null(OVERLAP_NM)) { lo <- min(wl_s); hi <- max(wl_v) } else {
    lo <- OVERLAP_NM[1]; hi <- OVERLAP_NM[2]
  }
  cat(sprintf("VNIR %.1f-%.1f nm | SWIR %.1f-%.1f nm | overlap used: %.1f-%.1f nm\n",
              min(wl_v), max(wl_v), min(wl_s), max(wl_s), lo, hi))
  iv_low  <- which(wl_v <  lo)                           # VNIR only
  iv_ov   <- which(wl_v >= lo & wl_v <= hi)              # mean of VNIR + SWIR
  is_high <- which(wl_s >  hi)                           # SWIR only
  # SWIR bands inside the overlap are not kept on their own (they go into the mean);
  # if VNIR has no bands there, the SWIR bands are kept instead
  if (!length(iv_ov)) is_high <- which(wl_s >= lo)
  parts <- list(); sensor <- character(0)
  if (length(iv_low)) { parts <- c(parts, vnir[[iv_low]]); sensor <- c(sensor, rep("VNIR", length(iv_low))) }
  if (length(iv_ov)) {
    covered <- wl_v[iv_ov] >= min(wl_s) & wl_v[iv_ov] <= max(wl_s)
    cat(sprintf("Overlap: %d VNIR bands (%.1f-%.1f nm) averaged with %d SWIR bands interpolated to them\n",
                sum(covered), min(wl_v[iv_ov]), max(wl_v[iv_ov]),
                sum(wl_s >= lo & wl_s <= hi)))
    if (any(!covered)) cat(sprintf("  %d overlap band(s) outside the SWIR range kept as VNIR only\n", sum(!covered)))
    w <- interp_weights(wl_s, wl_v[iv_ov])
    fused <- rast(lapply(seq_along(iv_ov), function(k) {
      v <- vnir[[iv_ov[k]]]
      if (!covered[k]) return(v)
      s <- (1 - w$t[k]) * swir[[w$j[k]]] + w$t[k] * swir[[w$j[k] + 1]]
      v_ok <- !is.na(v) & v != 0
      s_ok <- !is.na(s) & s != 0
      terra::ifel(v_ok & s_ok, (v + s) / 2, terra::ifel(v_ok, v, s))   # one sensor missing -> the other
    }))
    names(fused) <- sprintf("FUSED_%.2f", wl_v[iv_ov])
    parts <- c(parts, fused); sensor <- c(sensor, rep("FUSED", length(iv_ov)))
  } else cat("VNIR and SWIR do not overlap - simply joined\n")
  if (length(is_high)) { parts <- c(parts, swir[[is_high]]); sensor <- c(sensor, rep("SWIR", length(is_high))) }
  
  combined <- writeRaster(do.call(c, parts), out_tif, overwrite = TRUE,
                          datatype = "FLT4S", gdal = GDAL_OPTS)
  cat("Fused:", nlyr(combined), "bands (VNIR", sum(sensor == "VNIR"), "+ fused",
      sum(sensor == "FUSED"), "+ SWIR", sum(sensor == "SWIR"), ") at",
      res(combined)[1], "m ->", out_tif, "\n")
  
  ## A5. Wavelengths and band blocks (one spectrum, sorted by wavelength)
  raw_names <- names(combined)
  wl        <- band_wl(combined)
  if (anyNA(wl)) stop(site, ": could not read wavelengths from the layer names")
  ord    <- order(wl)
  wl     <- wl[ord]
  sensor <- sensor[ord]
  blocks <- band_blocks(wl)
  cat("Continuous band blocks:", max(blocks), "\n")
  print(aggregate(wl, list(block = blocks, sensor = sensor),
                  function(x) sprintf("%.0f-%.0f nm (%d bands)", min(x), max(x), length(x))))
  bands <- data.frame(site = site, band = raw_names[ord], sensor = sensor,
                      block = blocks, wavelength = wl)
  write.csv(bands, file.path(cfg$out_dir, paste0(site, "_VNIR_SWIR_bands.csv")), row.names = FALSE)
  
  rm(combined, vnir, swir); unlink(tmp)
  invisible(out_tif)
}

process_site <- function(cfg) {
  site <- cfg$name
  cat("\n========== Processing site:", site, "==========\n")
  plots_dir <- file.path(cfg$out_dir, "plots")
  dir.create(plots_dir, recursive = TRUE, showWarnings = FALSE)
  
  old   <- read_bands(cfg)
  have_cube <- file.exists(combined_path(cfg)) && !is.null(old)
  stale <- have_cube && (any(in_absorption(old$wavelength)) || !"FUSED" %in% old$sensor)
  build <- REBUILD_CUBE || !have_cube || stale
  
  ## A0. Original cubes: only needed for plot 00 or for (re)building
  if (build || ALLBANDS_PLOT) {
    vnir_path <- file.path(cfg$prod_dir, cfg$vnir)
    swir_path <- file.path(cfg$prod_dir, cfg$swir)
    check_file(vnir_path); check_file(swir_path)
    vnir <- load_sensor(vnir_path, "VNIR")
    swir <- load_sensor(swir_path, "SWIR")
    if (ALLBANDS_PLOT)
      tryCatch(plot_points_allbands(cfg, vnir, swir, plots_dir),
               error = function(e) warning(site, ": all-bands raw plot failed: ", conditionMessage(e)))
  }
  
  ## A1-A5. Cleaning, only if needed
  if (build) {
    cat(if (REBUILD_CUBE) "REBUILD_CUBE = TRUE" else if (stale)
      "Saved cube is not fused or still has absorption bands" else "No saved cube found",
      "-> building the cleaned cube\n")
    build_cube(cfg, vnir, swir)
  } else {
    cat("Using saved cube (cleaning skipped):", combined_path(cfg), "\n")
  }
  
  cc     <- load_combined(cfg)
  wl     <- cc$wl; sensor <- cc$sensor; blocks <- cc$blocks
  cat("Bands:", length(wl), "in", max(blocks), "continuous blocks\n")
  op_fin <- final_operator(cfg, wl, blocks)
  cat("Final smoother:", op_fin$label, "\n")
  
  ## A6. Final (Hampel) cube
  if (SMOOTH_CUBE) {
    out_sm <- file.path(cfg$out_dir, paste0(site, "_vnir_swir_combined_", FINAL_METHOD, ".tif"))
    cat("Writing", FINAL_METHOD, "cube ->", out_sm, "\n")
    smooth_cube(cc$r[[cc$ord]], op_fin, out_sm, paste0(cc$band, "_", FINAL_METHOD))
  }
  
  ## A7. Spectra at the points: raw + final Hampel, per point and per Id
  ps <- point_spectra(cfg, cc$r, cc$ord, blocks)
  if (is.null(ps)) { warning(site, ": no point spectra - plots skipped"); return(invisible(cc$meta)) }
  
  Yfin  <- apply_op(ps$Y, op_fin)
  flags <- Yfin != ps$Y                                   # TRUE = band replaced by Hampel
  flags[is.na(flags)] <- FALSE
  cat(sprintf("Hampel replaced %d of %d point values (%.2f%%)\n",
              sum(flags), length(flags), 100 * mean(flags)))
  write.csv(wide_spec(ps$Y, ps$info, wl, sensor),
            file.path(cfg$out_dir, paste0(site, "_point_spectra_raw.csv")), row.names = FALSE)
  write.csv(wide_spec(Yfin, ps$info, wl, sensor),
            file.path(cfg$out_dir, paste0(site, "_point_spectra_", FINAL_METHOD, ".csv")), row.names = FALSE)
  write.csv(wide_spec(flags * 1, ps$info, wl, sensor),          # 1 = replaced
            file.path(cfg$out_dir, paste0(site, "_point_spectra_", FINAL_METHOD, "_replaced.csv")), row.names = FALSE)
  
  cls <- ps$info$Id
  mu_raw <- Id_means(ps$Y, cls); mu_fin <- Id_means(Yfin, cls)
  cm <- rbind(long_spec(mu_raw, wl, blocks, rownames(mu_raw), "Raw"),
              long_spec(mu_fin, wl, blocks, rownames(mu_fin), FINAL_METHOD))
  names(cm)[names(cm) == "id"] <- "Id"
  write.csv(cm, file.path(cfg$out_dir, paste0(site, "_Id_mean_spectra.csv")), row.names = FALSE)
  
  ## A8. Plots (lines drawn per block, so they break at removed bands)
  pts_long <- long_spec(ps$Y, wl, blocks, seq_len(nrow(ps$Y)), "Raw")
  pts_long$Id <- cls[pts_long$id]
  ttl <- paste(site, "VNIR+SWIR")
  
  # all Ides together, one colour per Id
  p1 <- ggplot(pts_long, aes(wavelength, reflectance, group = interaction(id, block), color = Id)) +
    geom_line(alpha = 0.25, linewidth = 0.3) +
    geom_line(data = cm[cm$method == "Raw", ],
              aes(group = interaction(Id, block)), linewidth = 1.1) +
    Id_scale(cls) +
    labs(title = paste(ttl, "- Point spectra (raw), Ides", paste(sort(unique(cls)), collapse = ", ")),
         subtitle = "thin = individual points, thick = Id mean; absorption bands removed",
         x = "Wavelength (nm)", y = "Reflectance") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(p1, file.path(plots_dir, paste0(site, "_01_point_spectra_raw.png")))
  
  # Id means only, all Ides on one plot (raw and Hampel side by side)
  p1c <- ggplot(cm, aes(wavelength, reflectance, color = Id,
                        group = interaction(Id, block))) +
    geom_line(linewidth = 1) + facet_wrap(~method) +
    Id_scale(cls) +
    labs(title = paste(ttl, "- Id mean spectra"),
         x = "Wavelength (nm)", y = "Mean reflectance") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(p1c, file.path(plots_dir, paste0(site, "_01_Id_means_all_Ides.png")), 11, 5.5)
  
  # every sampling point on its own, after band removal (same IDs as plot 00)
  pts_long$point <- factor(paste("ID", ps$info$point_id[pts_long$id]),
                           levels = paste("ID", sort(unique(ps$info$point_id))))
  p1b <- ggplot(pts_long, aes(wavelength, reflectance, color = point,
                              group = interaction(point, block))) +
    geom_line(linewidth = 0.6) +
    facet_wrap(~Id, scales = "free_y", labeller = label_both) +
    labs(title = paste(ttl, "- Every sampling point (raw, bad bands removed)"),
         subtitle = "one line per point (colour = point ID); absorption bands removed, fused VNIR+SWIR",
         x = "Wavelength (nm)", y = "Reflectance", color = "Point") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(p1b, file.path(plots_dir, paste0(site, "_01_points_by_Id_raw.png")),
            max(9, 6 * length(unique(cls))), 6)
  
  ## 02. Id means: raw vs. final Hampel
  fin_col <- setNames(c("grey50", METHOD_COLS[["Hampel"]]), c("Raw", FINAL_METHOD))
  fin_lw  <- setNames(c(1.2, 0.6), c("Raw", FINAL_METHOD))
  p2 <- ggplot(cm, aes(wavelength, reflectance, color = method, linewidth = method,
                       group = interaction(method, block))) +
    geom_line() + facet_wrap(~Id, labeller = label_both) +
    scale_color_manual(values = fin_col) +
    scale_linewidth_manual(values = fin_lw) +
    labs(title = paste(ttl, "- Id means: raw vs.", FINAL_METHOD, "(final)"),
         subtitle = paste(op_fin$label, "- only outlying bands replaced, all others keep the raw value"),
         x = "Wavelength (nm)", y = "Mean reflectance", color = NULL, linewidth = NULL) +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(p2, file.path(plots_dir, paste0(site, "_02_Id_means_raw_vs_", FINAL_METHOD, ".png")),
            max(9, 4 * length(unique(cls))), 5.5)
  
  ## 03. Every point: raw (grey) vs. Hampel (colour), replaced values marked
  fin_long <- long_spec(Yfin, wl, blocks, seq_len(nrow(Yfin)), FINAL_METHOD)
  fin_long$Id <- cls[fin_long$id]
  rep_pts <- fin_long[as.vector(flags), ]
  p3 <- ggplot(fin_long, aes(wavelength, reflectance, group = interaction(id, block))) +
    geom_line(data = pts_long, color = "grey70", linewidth = 0.3) +
    geom_line(aes(color = Id), linewidth = 0.45, alpha = 0.8) +
    geom_point(data = rep_pts, color = "black", size = 0.6) +
    Id_scale(cls) +
    facet_wrap(~Id, scales = "free_y", labeller = label_both) +
    labs(title = paste(ttl, "- Point spectra after", FINAL_METHOD, "(final)"),
         subtitle = sprintf("grey = raw, colour = %s, black dots = replaced values (%.2f%% of all)",
                            op_fin$label, 100 * mean(flags)),
         x = "Wavelength (nm)", y = "Reflectance") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(p3, file.path(plots_dir, paste0(site, "_03_points_", FINAL_METHOD, ".png")),
            max(9, 6 * length(unique(cls))), 6)
  
  ## 03b. How often each band was replaced (shows the noisy bands)
  rate <- data.frame(wavelength = wl, block = plot_block(blocks), pct = 100 * colMeans(flags))
  write.csv(rate, file.path(cfg$out_dir, paste0(site, "_", FINAL_METHOD, "_replaced_per_band.csv")),
            row.names = FALSE)
  p3b <- ggplot(rate, aes(wavelength, pct, group = block)) +
    geom_col(width = median(diff(wl)), fill = METHOD_COLS[["Hampel"]]) +
    labs(title = paste(ttl, "- Bands replaced by", FINAL_METHOD),
         subtitle = paste(op_fin$label, "- % of points where the band was an outlier"),
         x = "Wavelength (nm)", y = "% of points replaced") +
    theme_minimal(base_size = 12)
  save_plot(p3b, file.path(plots_dir, paste0(site, "_03_", FINAL_METHOD, "_replaced_per_band.png")), 10, 4.5)
  
  invisible(cc$meta)
}

###############################################
# PART B. Smoother comparison on the point spectra
#   A. Simulation (main ranking): truth = each Id-mean spectrum, plus per-band
#      noise estimated from the point spectra; N_SIM noisy copies per Id are
#      smoothed and scored against truth (RMSE, edge RMSE, red-edge position,
#      band depths at ~670 and ~2200 nm).
#   B. Real point spectra: GCV, residual RMSE, roughness left after smoothing.
#   C. Id separability of the points, raw vs. each method.
###############################################

# Per-band noise sd from 2nd differences inside blocks: var(d2) = 6 sigma^2 for white noise
noise_sd <- function(Y, blocks) {
  n  <- ncol(Y); i <- seq_len(n)
  ok <- i > 1 & i < n & c(NA, blocks[-n]) == blocks & c(blocks[-1], NA) == blocks
  ii <- which(ok %in% TRUE)
  d2 <- Y[, ii - 1, drop = FALSE] - 2 * Y[, ii, drop = FALSE] + Y[, ii + 1, drop = FALSE]
  s  <- rep(NA_real_, n)
  s[ii] <- apply(d2, 2, mad, na.rm = TRUE) / sqrt(6)
  fill_na(matrix(s, nrow = 1), blocks)[1, ]
}

edge_mask <- function(blocks, k) {
  pos <- ave(seq_along(blocks), blocks, FUN = seq_along)
  len <- ave(seq_along(blocks), blocks, FUN = length)
  pos <= k | pos > len - k
}

# Red-edge position: max 1st derivative in REP_RANGE, refined by a parabola
rep_nm <- function(y, wl) {
  sel <- which(wl >= REP_RANGE[1] & wl <= REP_RANGE[2])
  if (length(sel) < 5) return(NA_real_)
  d  <- diff(y[sel]) / diff(wl[sel])
  xm <- (wl[sel][-1] + wl[sel][-length(sel)]) / 2
  k  <- which.max(d)
  if (k == 1 || k == length(d)) return(xm[k])
  a <- d[k - 1]; b <- d[k]; c <- d[k + 1]
  xm[k] + 0.5 * (a - c) / (a - 2 * b + c) * (xm[k + 1] - xm[k])
}

# Continuum-removed band depth between two shoulders
band_depth <- function(y, wl, f) {
  if (min(wl) > f["left"] || max(wl) < f["right"]) return(NA_real_)
  il <- which.min(abs(wl - f["left"])); ir <- which.min(abs(wl - f["right"]))
  if (ir - il < 2) return(NA_real_)
  sel  <- il:ir
  cont <- approx(wl[c(il, ir)], y[c(il, ir)], xout = wl[sel])$y
  1 - min(y[sel] / cont)
}

spec_features <- function(Y, wl) {
  data.frame(REP            = apply(Y, 1, rep_nm, wl = wl),
             red_depth      = apply(Y, 1, band_depth, wl = wl, f = FEATURES$red_well),
             swir2200_depth = apply(Y, 1, band_depth, wl = wl, f = FEATURES$swir2200))
}

second_diff <- function(Z, blocks) {
  i <- which(!edge_mask(blocks, 1))
  Z[, i - 1, drop = FALSE] - 2 * Z[, i, drop = FALSE] + Z[, i + 1, drop = FALSE]
}

# Ttruth: one truth row per noisy row (Id mean of that row's Id)
score_config <- function(M, Ttruth, Ynoisy, Ypts, wl, blocks, f_truth, edge) {
  S    <- apply_op(Ynoisy, M)
  err  <- S - Ttruth
  f_sm <- spec_features(S, wl)
  Ppts <- apply_op(Ypts, M)
  res  <- Ypts - Ppts
  n    <- ncol(Ypts)
  edf  <- op_edf(M, Ypts)
  data.frame(
    edf            = edf,
    sim_RMSE       = sqrt(mean(err^2)),
    sim_RMSE_edges = sqrt(mean(err[, edge]^2)),
    sim_RMSE_inner = sqrt(mean(err[, !edge]^2)),
    REP_err_nm     = mean(abs(f_sm$REP - f_truth$REP), na.rm = TRUE),
    red_depth_err  = mean(abs(f_sm$red_depth - f_truth$red_depth), na.rm = TRUE),
    swir2200_err   = mean(abs(f_sm$swir2200_depth - f_truth$swir2200_depth), na.rm = TRUE),
    pts_GCV        = mean(n * rowSums(res^2) / (n - edf)^2),
    pts_resid_RMSE = sqrt(mean(res^2)),
    pts_roughness  = mean(second_diff(Ppts, blocks)^2) /   # 1 = untouched, 0 = flat
      mean(second_diff(Ypts, blocks)^2))
}

compare_site <- function(cfg) {
  site <- cfg$name
  cat("\n========== Smoother comparison:", site, "==========\n")
  set.seed(SEED)
  cmp_dir <- file.path(cfg$out_dir, "smoother_comparison")
  dir.create(cmp_dir, recursive = TRUE, showWarnings = FALSE)
  
  ## B1. Bands and point spectra (from the saved cube)
  cc   <- load_combined(cfg)
  meta <- cc$meta
  wl <- cc$wl; blocks <- cc$blocks; sensor <- cc$sensor
  edge <- edge_mask(blocks, EDGE_BANDS)
  ps <- point_spectra(cfg, cc$r, cc$ord, blocks)
  if (is.null(ps) || nrow(ps$Y) < 3) stop(site, ": not enough point spectra for the comparison")
  Ypts <- ps$Y; cls <- ps$info$Id; pid <- seq_len(nrow(Ypts))
  mu   <- Id_means(Ypts, cls)
  
  ## B2. Simulation: Id means + noise measured on the points
  sig <- noise_sd(Ypts, blocks)
  sim_cls <- rep(rownames(mu), each = N_SIM)
  Ttruth  <- mu[sim_cls, , drop = FALSE]
  Ynoisy  <- Ttruth + matrix(rnorm(length(Ttruth)), nrow(Ttruth)) * rep(sig, each = nrow(Ttruth))
  f_truth <- spec_features(Ttruth, wl)
  cat(sprintf("Noise from %d point spectra: median sd %.4g (%.2f%% of mean reflectance)\n",
              nrow(Ypts), median(sig), 100 * median(sig / abs(colMeans(mu)))))
  
  ## B3. Build and score every configuration
  cat("Building", nrow(GRID), "smoothing operators...\n")
  Ms <- setNames(mapply(make_op, GRID$method, GRID$par,
                        MoreArgs = list(wl = wl, blocks = blocks), SIMPLIFY = FALSE),
                 GRID$config)
  scores <- do.call(rbind, lapply(Ms, score_config, Ttruth = Ttruth, Ynoisy = Ynoisy,
                                  Ypts = Ypts, wl = wl, blocks = blocks,
                                  f_truth = f_truth, edge = edge))
  scores <- cbind(site = site, GRID, scores, row.names = NULL)
  scores <- scores[order(scores$sim_RMSE), ]
  scores$rank_sim <- seq_len(nrow(scores))
  write.csv(scores, file.path(cmp_dir, paste0(site, "_smoother_scores_all.csv")), row.names = FALSE)
  
  best <- do.call(rbind, lapply(split(scores, scores$method), function(s) s[1, ]))
  best <- best[order(best$sim_RMSE), ]
  write.csv(best, file.path(cmp_dir, paste0(site, "_smoother_scores_best.csv")), row.names = FALSE)
  cat("\nBest setting per method (sorted by simulated RMSE):\n")
  print(best[, c("method", "par", "edf", "sim_RMSE", "sim_RMSE_edges", "REP_err_nm",
                 "red_depth_err", "swir2200_err", "pts_GCV", "pts_roughness")],
        row.names = FALSE, digits = 3)
  
  best_M <- setNames(Ms[best$config], best$method)
  saveRDS(list(M = best_M, wavelength = wl, block = blocks, band = meta$band,
               settings = best[, c("method", "par")]),
          file.path(cmp_dir, paste0(site, "_best_smoothing_operators.rds")))
  lv <- best$method                                  # method order for the score plots
  
  ## B4. Plot a: error vs. smoothing strength, every configuration
  pa <- ggplot(scores, aes(edf, sim_RMSE, color = method)) +
    geom_line() + geom_point(size = 2) +
    geom_text(aes(label = par), vjust = -0.8, size = 3, show.legend = FALSE) +
    scale_color_manual(values = METHOD_COLS) +
    labs(title = paste(site, "- Simulated error vs. smoothing strength"),
         subtitle = "Truth = Id means of the points. Lower = better. Labels = parameter. Fewer df = stronger smoothing.",
         x = "Effective degrees of freedom (trace of operator)",
         y = "RMSE vs. truth (reflectance)", color = "Method") +
    theme_minimal(base_size = 12)
  save_plot(pa, file.path(cmp_dir, paste0(site, "_a_tradeoff.png")), 10, 6)
  
  ## B5. Plot b: metric panel, best setting of each method
  metric_lab <- c(sim_RMSE = "Sim RMSE (all)", sim_RMSE_edges = "Sim RMSE (block edges)",
                  REP_err_nm = "Red-edge position error (nm)", red_depth_err = "670 nm depth error",
                  swir2200_err = "2200 nm depth error", pts_roughness = "Roughness left (points)")
  mlong <- data.frame(method = factor(rep(best$method, length(metric_lab)), levels = lv),
                      metric = rep(metric_lab, each = nrow(best)),
                      value  = unlist(best[names(metric_lab)], use.names = FALSE))
  pb <- ggplot(mlong, aes(method, value, fill = method)) + geom_col() +
    facet_wrap(~metric, scales = "free_y") + scale_fill_manual(values = METHOD_COLS) +
    labs(title = paste(site, "- Best setting of each method"), x = NULL, y = NULL,
         subtitle = "All lower = better, except roughness: too low means real features were flattened") +
    theme_minimal(base_size = 11) +
    theme(legend.position = "none", axis.text.x = element_text(angle = 45, hjust = 1))
  save_plot(pb, file.path(cmp_dir, paste0(site, "_b_metrics.png")), 11, 7)
  
  ## B6. Plot c: error per band (edge effects show as spikes at block ends)
  per_band <- do.call(rbind, lapply(lv, function(m)
    data.frame(method = m, wavelength = wl, block = plot_block(blocks),
               rmse = sqrt(colMeans((apply_op(Ynoisy, best_M[[m]]) - Ttruth)^2)))))
  per_band$method <- factor(per_band$method, levels = lv)
  pc <- ggplot(per_band, aes(wavelength, rmse, color = method,
                             group = interaction(method, block))) +
    geom_line(linewidth = 0.5) +
    geom_line(data = data.frame(wavelength = wl, rmse = sig, block = plot_block(blocks)),
              aes(wavelength, rmse, group = block), inherit.aes = FALSE,
              color = "grey60", linetype = "dotted") +
    scale_color_manual(values = METHOD_COLS) +
    labs(title = paste(site, "- Error per band after smoothing"),
         subtitle = "dotted grey = noise before smoothing; spikes at block ends = edge effects",
         x = "Wavelength (nm)", y = "RMSE vs. truth", color = "Method") +
    theme_minimal(base_size = 12) + theme(legend.position = "bottom")
  save_plot(pc, file.path(cmp_dir, paste0(site, "_c_error_per_band.png")), 10, 6)
  
  ## B7. Id-mean reflectance: raw + ALL seven smoothers (f1, f2 plots + CSV)
  all_cm <- plot_all_Id_means(site, Ypts, cls, wl, blocks, best, best_M, cmp_dir)
  
  ## B8. Comparison exports for the chosen methods (PLOT_METHODS)
  exports <- export_methods(site, Ypts, ps$info, wl, sensor, blocks, best, best_M, cmp_dir)
  
  ## B9. Separability: mean between-Id distance / mean within-Id spread
  sep <- NULL
  if (length(unique(cls)) >= 2) {
    sep <- do.call(rbind, lapply(c("Raw", lv), function(m) {
      Z  <- if (m == "Raw") Ypts else apply_op(Ypts, best_M[[m]])
      mu_m <- Id_means(Z, cls)
      within  <- mean(sqrt(rowSums((Z - mu_m[cls, , drop = FALSE])^2)))
      between <- mean(dist(mu_m))
      data.frame(method = m, between = between, within = within, ratio = between / within)
    }))
    write.csv(sep, file.path(cmp_dir, paste0(site, "_Id_separability.csv")), row.names = FALSE)
    sep$method <- factor(sep$method, levels = c("Raw", lv))
    pd <- ggplot(sep, aes(method, ratio, fill = method)) + geom_col() +
      scale_fill_manual(values = METHOD_COLS) +
      labs(title = paste(site, "- Id separability of the points"),
           subtitle = "Between-Id distance / within-Id spread (Euclidean, all bands)",
           x = NULL, y = "Separability ratio") +
      theme_minimal(base_size = 12) + theme(legend.position = "none")
    save_plot(pd, file.path(cmp_dir, paste0(site, "_d_Id_separability.png")), 8, 5)
  } else cat("Only one Id in", site, "- separability skipped\n")
  
  cat("Outputs ->", cmp_dir, "\n")
  list(scores = scores, best = best, separability = sep,
       Id_means_all = all_cm, exports = exports)
}

# Id-mean spectral reflectance of every Id: raw + ALL seven smoothers
# (best setting of each). Two views, full range + every zoom in ZOOMS:
#   f1: one panel per Id, raw (thick grey) and every smoother overlaid
#   f2: one panel per method (Raw first), all Ides overlaid, colour = Id
plot_all_Id_means <- function(site, Ypts, cls, wl, blocks, best, best_M, cmp_dir) {
  lv  <- best$method
  lab <- setNames(paste0(lv, " (", best$par, ")"), lv)          # e.g. "SG (11)"
  Zs  <- c(list(Ypts), lapply(lv, function(m) apply_op(Ypts, best_M[[m]])))
  names(Zs) <- c("Raw", unname(lab))
  
  cm <- do.call(rbind, lapply(names(Zs), function(m) {
    mu <- Id_means(Zs[[m]], cls)
    d  <- long_spec(mu, wl, blocks, rownames(mu), m)
    names(d)[names(d) == "id"] <- "Id"
    d
  }))
  lvl <- names(Zs)
  cm$method <- factor(cm$method, levels = lvl)
  cols <- setNames(c(METHOD_COLS[["Raw"]], unname(METHOD_COLS[lv])), lvl)
  
  # CSV: long (Id, method, wavelength, block, reflectance) -- all methods
  write.csv(cm[order(cm$Id, cm$method, cm$block, cm$wavelength),
               c("Id", "method", "wavelength", "block", "reflectance")],
            file.path(cmp_dir, paste0(site, "_Id_means_all_methods.csv")), row.names = FALSE)
  
  n_cls <- length(unique(cls))
  for (z in names(ZOOMS)) {
    xl <- ZOOMS[[z]]
    d  <- if (is.null(xl)) cm else cm[cm$wavelength >= xl[1] & cm$wavelength <= xl[2], ]
    if (!nrow(d)) next
    tag <- if (is.null(xl)) "" else sprintf(" (%g-%g nm)", xl[1], xl[2])
    
    ## f1. per Id: raw + every smoother overlaid
    p1 <- ggplot(d, aes(wavelength, reflectance, color = method,
                        group = interaction(method, block))) +
      geom_line(data = d[d$method == "Raw", ], linewidth = 1.3) +
      geom_line(data = d[d$method != "Raw", ], linewidth = 0.6) +
      scale_color_manual(values = cols, drop = FALSE) +
      facet_wrap(~Id, scales = "free_y", labeller = label_both) +
      labs(title = paste0(site, " - Id mean reflectance: raw vs. all smoothers", tag),
           subtitle = "thick grey = raw Id mean; each smoother at its best setting",
           x = "Wavelength (nm)", y = "Mean reflectance", color = NULL) +
      theme_minimal(base_size = 11) + theme(legend.position = "bottom") +
      guides(color = guide_legend(nrow = 1))
    save_plot(p1, file.path(cmp_dir, paste0(site, "_f1_Id_means_all_methods_", z, ".png")),
              max(8, 5 * n_cls), 6)
    
    ## f2. per method: all Ides overlaid
    p2 <- ggplot(d, aes(wavelength, reflectance, color = Id,
                        group = interaction(Id, block))) +
      geom_line(linewidth = 0.7) +
      facet_wrap(~method, ncol = 4) +
      Id_scale(cls) +
      labs(title = paste0(site, " - Id mean reflectance by method", tag),
           subtitle = "one panel per method (raw + all seven smoothers); colour = Id",
           x = "Wavelength (nm)", y = "Mean reflectance") +
      theme_minimal(base_size = 11) + theme(legend.position = "bottom")
    save_plot(p2, file.path(cmp_dir, paste0(site, "_f2_Ides_by_method_", z, ".png")), 14, 7)
  }
  cat("Id-mean plots (raw + all", length(lv), "smoothers) written\n")
  invisible(cm)
}

# Plots + CSVs of the point spectra smoothed by each method in PLOT_METHODS
export_methods <- function(site, Ypts, info, wl, sensor, blocks, best, best_M, cmp_dir) {
  meths <- intersect(PLOT_METHODS, best$method)
  if (!length(meths)) { warning("PLOT_METHODS has no known method"); return(NULL) }
  par_of <- function(m) if (!is.null(PLOT_PARS[[m]])) PLOT_PARS[[m]] else best$par[best$method == m]
  pars <- setNames(vapply(meths, par_of, numeric(1)), meths)
  Ms <- setNames(lapply(meths, function(m)
    if (!is.null(PLOT_PARS[[m]])) make_op(m, pars[[m]], wl, blocks) else best_M[[m]]), meths)
  lab <- setNames(paste0(meths, " (", pars, ")"), meths)       # e.g. "SG (11)"
  cat("Exporting:", paste(lab, collapse = ", "), "\n")
  
  cls <- info$Id; pid <- seq_len(nrow(Ypts))
  sm  <- lapply(Ms, function(M) apply_op(Ypts, M))
  
  ## CSVs: every point x method (wide, one column per band) and Id means
  pts_out <- rbind(wide_spec(Ypts, cbind(info, method = "Raw", par = NA), wl, sensor),
                   do.call(rbind, lapply(meths, function(m)
                     wide_spec(sm[[m]], cbind(info, method = m, par = pars[[m]]), wl, sensor))))
  write.csv(pts_out, file.path(cmp_dir, paste0(site, "_point_spectra_by_method.csv")), row.names = FALSE)
  
  all_pts <- rbind(long_spec(Ypts, wl, blocks, pid, "Raw"),
                   do.call(rbind, lapply(meths, function(m) long_spec(sm[[m]], wl, blocks, pid, lab[[m]]))))
  all_pts$Id <- cls[all_pts$id]
  cm <- aggregate(reflectance ~ Id + method + wavelength + block, all_pts, mean)
  cmw <- cm; cmw$col <- paste(cmw$Id, cmw$method, sep = " | ")
  cmw <- reshape(cmw[, c("wavelength", "block", "col", "reflectance")],
                 idvar = c("wavelength", "block"), timevar = "col", direction = "wide")
  names(cmw) <- sub("^reflectance\\.", "", names(cmw))
  cmw <- cmw[order(cmw$block, cmw$wavelength), ]
  write.csv(cmw, file.path(cmp_dir, paste0(site, "_Id_means_by_method.csv")), row.names = FALSE)
  
  lvl  <- c("Raw", unname(lab))
  cols <- setNames(c(METHOD_COLS[["Raw"]], METHOD_COLS[meths]), lvl)
  cm$method <- factor(cm$method, levels = lvl)
  zoom <- function(d, xl) if (is.null(xl)) d else d[d$wavelength >= xl[1] & d$wavelength <= xl[2], ]
  ztag <- function(xl) if (is.null(xl)) "" else sprintf(" (%g-%g nm)", xl[1], xl[2])
  
  ## e1. Id means, every method overlaid -- full range + zooms
  for (z in names(ZOOMS)) {
    d <- zoom(cm, ZOOMS[[z]]); if (!nrow(d)) next
    p <- ggplot(d, aes(wavelength, reflectance, color = method, group = interaction(method, block))) +
      geom_line(data = d[d$method == "Raw", ], linewidth = 1.1) +
      geom_line(data = d[d$method != "Raw", ], linewidth = 0.6) +
      scale_color_manual(values = cols) + facet_wrap(~Id, scales = "free_y", labeller = label_both) +
      labs(title = paste0(site, " - Id means: raw vs. smoothers", ztag(ZOOMS[[z]])),
           x = "Wavelength (nm)", y = "Mean reflectance", color = NULL) +
      theme_minimal(base_size = 11) + theme(legend.position = "bottom")
    save_plot(p, file.path(cmp_dir, paste0(site, "_e1_Id_means_", z, ".png")), 12, 6)
  }
  
  ## e2. ONE PNG PER METHOD: all points, raw (grey) vs. smoothed, Id mean on top
  raw_pts <- all_pts[all_pts$method == "Raw", ]
  for (m in meths) {
    s  <- all_pts[all_pts$method == lab[[m]], ]
    mm <- cm[cm$method == lab[[m]], ]
    for (z in names(ZOOMS)) {
      d_raw <- zoom(raw_pts, ZOOMS[[z]]); d_s <- zoom(s, ZOOMS[[z]]); d_m <- zoom(mm, ZOOMS[[z]])
      if (!nrow(d_s)) next
      p <- ggplot(d_s, aes(wavelength, reflectance)) +
        geom_line(data = d_raw, aes(group = interaction(id, block)), color = "grey75", linewidth = 0.25) +
        geom_line(aes(group = interaction(id, block)), color = METHOD_COLS[[m]], alpha = 0.45, linewidth = 0.35) +
        geom_line(data = d_m, aes(group = block), color = "black", linewidth = 0.9) +
        facet_wrap(~Id, scales = "free_y", labeller = label_both) +
        labs(title = paste0(site, " - ", lab[[m]], ztag(ZOOMS[[z]])),
             subtitle = "grey = raw point spectra, colour = smoothed points, black = smoothed Id mean",
             x = "Wavelength (nm)", y = "Reflectance") +
        theme_minimal(base_size = 11)
      save_plot(p, file.path(cmp_dir, paste0(site, "_e2_", m, "_", z, ".png")), 12, 6)
    }
  }
  
  ## e3. a few individual points: method (rows) x Id (columns)
  pick <- unlist(lapply(split(pid, cls), head, N_SHOW))
  ip   <- all_pts[all_pts$id %in% pick, ]
  raw  <- ip[ip$method == "Raw", setdiff(names(ip), "method")]   # repeated in every row
  smd  <- ip[ip$method != "Raw", ]
  smd$method <- factor(smd$method, levels = unname(lab))
  p3 <- ggplot(smd, aes(wavelength, reflectance, group = interaction(id, block))) +
    geom_line(data = raw, color = "grey70", linewidth = 0.3) +
    geom_line(aes(color = method), linewidth = 0.55) +
    scale_color_manual(values = cols, guide = "none") +
    facet_grid(method ~ Id, labeller = labeller(Id = label_both)) +
    labs(title = paste(site, "- Individual points: raw (grey) vs. smoothed"),
         x = "Wavelength (nm)", y = "Reflectance") +
    theme_minimal(base_size = 10)
  save_plot(p3, file.path(cmp_dir, paste0(site, "_e3_points_method_x_Id.png")),
            3 + 2.8 * length(unique(cls)), 2 + 1.7 * length(meths))
  
  invisible(list(settings = pars, Id_means = cm))
}

###############################################
# 5. Run -- each site on its own (errors caught, temp files cleared after each)
###############################################
run_step <- function(fun, cfg) {
  res <- tryCatch(fun(cfg), error = function(e) {
    message("!! ", cfg$name, " failed: ", conditionMessage(e)); NULL })
  tmpFiles(remove = TRUE); gc()
  res
}

site_names <- vapply(SITES, `[[`, "", "name")
if (RUN_MAIN)    main_res <- setNames(lapply(SITES, function(s) run_step(process_site, s)), site_names)
if (RUN_COMPARE) cmp_res  <- setNames(lapply(SITES, function(s) run_step(compare_site, s)), site_names)

# The final smoother is Hampel (FINAL_METHOD / HAMPEL_K). The Hampel cube is
# <site>_vnir_swir_combined_Hampel.tif. To redo only the cube with another k:
# set HAMPEL_K, REBUILD_CUBE <- FALSE, RUN_COMPARE <- FALSE and rerun.