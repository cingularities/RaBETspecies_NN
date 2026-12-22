###############################################
# RaBET UAV LiDAR processing  --  SRG, SRM
# LAS -> Ground classify -> DTM -> Height norm -> CHM (1 m + hyperspec res)
# -> Tree tops -> Crown segmentation (area + height)
# -> Clip to study area -> Density rasters -> Export
#
# The same pipeline is applied to the SRG and SRM point clouds (see bottom).
# Run rabet_srg_srm_hyperspectral.R first if you want the CHM matched to
# the hyperspectral grid (it reads <site>_vnir_swir_combined.tif).
###############################################

library(terra)
library(lidR)
library(sf)

SHOW_PLOTS <- interactive()   # open windows() devices only when run interactively
PLOT_3D    <- FALSE           # set TRUE to open the rgl 3D view of each clipped LAS

###############################################
# 1. Site settings
#    boundary = path to a study-area .shp/.kml, or NA.
#    With NA, the hyperspectral combined-stack footprint is used as the
#    study area if it exists; otherwise nothing is clipped (full LAS extent).
###############################################
uav_root <- "//snre-gaea/Projects/RaBET/RaBET_NN/data/UAV"

srg_cfg <- list(
  prod_dir = file.path(uav_root, "SRG.gpro/products"),
  las      = "SRG_LiDAR_CombinedPointCloud.las",
  boundary = NA
)

srm_cfg <- list(
  prod_dir = file.path(uav_root, "SRM.gpro/products"),
  las      = "cleancloud_SRM.las",
  boundary = NA
)

###############################################
# Helpers
###############################################
new_plot <- function() if (SHOW_PLOTS) windows()

clip_rast <- function(r, area) if (is.null(area)) r else mask(crop(r, area), area)

###############################################
# Main per-site pipeline
###############################################
process_lidar_site <- function(site_name, cfg) {
  
  cat("\n=============================================\n")
  cat(" LiDAR processing:", site_name, "\n")
  cat("=============================================\n")
  
  gpro_dir   <- dirname(cfg$prod_dir)
  las_path   <- file.path(cfg$prod_dir, cfg$las)
  output_dir <- file.path(gpro_dir, "lidar_outputs")
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  out <- function(f) file.path(output_dir, paste0(site_name, "_", f))
  
  hyperspec_path <- file.path(gpro_dir, "spectral_outputs",
                              paste0(site_name, "_vnir_swir_combined.tif"))
  has_hyperspec  <- file.exists(hyperspec_path)
  
  if (!file.exists(las_path)) stop("LAS not found: ", las_path)
  
  ## 2. Read LAS --------------------------------------------------
  las <- lidR::readLAS(las_path)
  if (is.empty(las)) stop("LAS file is empty: ", las_path)
  
  ## 3. Classify ground ------------------------------------------
  las <- classify_ground(las, csf(cloth_resolution = 0.5,
                                  rigidness        = 2,
                                  class_threshold  = 0.5))
  print(table(las$Classification))
  
  ## 4. DTM -------------------------------------------------------
  dtm <- rasterize_terrain(las, res = 1, algorithm = tin())
  new_plot(); plot(dtm, main = paste(site_name, "- DTM"))
  
  ## 5. Height normalization -------------------------------------
  las_norm <- normalize_height(las, dtm)
  las_norm <- filter_poi(las_norm, Z >= 0)
  rm(las); gc()
  
  ## 6. CHM (1 m) ------------------------------------------------
  pf  <- pitfree(thresholds = c(0, 2, 5, 10, 15), max_edge = c(0, 1.5))
  chm <- rasterize_canopy(las_norm, res = 1, algorithm = pf)
  new_plot(); plot(chm, main = paste(site_name, "- Raw CHM"))
  
  ## 6b. CHM at hyperspectral resolution, snapped to its grid -----
  chm_hyperspec <- NULL
  if (has_hyperspec) {
    hyperspec_template <- rast(hyperspec_path)[[1]]
    hyperspec_res <- res(hyperspec_template)[1]
    cat("Hyperspectral resolution:", hyperspec_res, "m\n")
    
    chm_hyperspec <- rasterize_canopy(las_norm, res = hyperspec_res, algorithm = pf)
    # align pixel-for-pixel with the hyperspectral stack
    if (!same.crs(chm_hyperspec, hyperspec_template))
      hyperspec_template <- project(hyperspec_template, crs(chm_hyperspec))
    chm_hyperspec <- terra::resample(chm_hyperspec, hyperspec_template, method = "bilinear")
    
    new_plot(); plot(chm_hyperspec,
                     main = paste0(site_name, " - CHM at hyperspectral res (", round(hyperspec_res, 3), " m)"))
  } else {
    cat("No hyperspectral stack at", hyperspec_path, "-- skipping matched CHM\n")
  }
  
  ## 7. Tree tops ------------------------------------------------
  ttops <- locate_trees(las_norm, algorithm = lmf(ws = 5, hmin = 1),
                        uniqueness = "incremental")
  cat("Number of treetops found:", nrow(ttops), "\n")
  
  new_plot()
  plot(chm, main = paste(site_name, "- CHM with tree tops"))
  plot(sf::st_geometry(ttops), add = TRUE, pch = 3, col = "red", cex = 0.6)
  
  ## 8. Crown segmentation ---------------------------------------
  crown_algo    <- dalponte2016(chm, ttops, th_tree = 1)
  las_segmented <- segment_trees(las_norm, crown_algo)
  cat("Non-NA treeIDs after segmentation:", sum(!is.na(las_segmented@data$treeID)), "\n")
  
  crowns <- crown_metrics(las_segmented, func = .stdtreemetrics, geom = "convex")
  cat("Trees segmented:", nrow(crowns), "\n")
  cat("Crown area (m^2):\n"); print(summary(crowns$convhull_area))
  cat("Tree height (m):\n");  print(summary(crowns$Z))
  
  set.seed(1)
  crown_colors <- sample(rainbow(nrow(crowns)))
  new_plot()
  plot(chm, main = paste(site_name, "- CHM with crown polygons"))
  plot(sf::st_geometry(crowns), add = TRUE,
       col = adjustcolor(crown_colors, alpha.f = 0.5), border = "black", lwd = 0.5)
  rm(las_segmented); gc()
  
  ## 9. Study area -----------------------------------------------
  survey_area_sf <- NULL
  if (!is.na(cfg$boundary) && file.exists(cfg$boundary)) {
    cat("Using boundary file:", cfg$boundary, "\n")
    survey_area_sf <- sf::st_read(cfg$boundary, quiet = TRUE)
  } else if (has_hyperspec) {
    cat("No boundary given -- using hyperspectral stack footprint as study area\n")
    hs <- rast(hyperspec_path)[[1]]
    survey_area_sf <- sf::st_as_sf(as.polygons(ext(hs), crs = crs(hs)))
  } else {
    cat("No boundary and no hyperspectral stack -- outputs are NOT clipped\n")
  }
  
  survey_area <- NULL
  if (!is.null(survey_area_sf)) {
    survey_area_sf <- sf::st_union(sf::st_zm(survey_area_sf))   # one polygon, drop Z (KMLs)
    survey_area_sf <- sf::st_sf(geometry = survey_area_sf)
    survey_area_sf <- sf::st_transform(survey_area_sf, sf::st_crs(chm))
    survey_area    <- terra::vect(survey_area_sf)
    
    new_plot()
    plot(chm, main = paste(site_name, "- CHM with study area"))
    plot(survey_area, add = TRUE, border = "red", lwd = 2)
  }
  
  ## 10-12. Clip LAS, CHMs, crowns -------------------------------
  las_clip <- if (is.null(survey_area_sf)) las_norm else clip_roi(las_norm, survey_area_sf)
  if (PLOT_3D) plot(las_clip, size = 1, color = "Z")
  
  chm_clip <- clip_rast(chm, survey_area)
  dtm_clip <- clip_rast(dtm, survey_area)
  chm_hyperspec_clip <- if (!is.null(chm_hyperspec)) clip_rast(chm_hyperspec, survey_area) else NULL
  
  crowns_clip <- if (is.null(survey_area_sf)) crowns else
    suppressWarnings(st_intersection(crowns, survey_area_sf))
  
  new_plot()
  plot(chm_clip, main = paste(site_name, "- Crowns clipped to study area"))
  plot(sf::st_geometry(crowns_clip), add = TRUE, border = "red", lwd = 1)
  
  ## 13. Point density (pts/m^2, 10 m) ---------------------------
  dens_10m <- rasterize_density(las_norm, res = 10)
  
  ## 14. Tree density (10 m) -------------------------------------
  template_10m   <- rast(ext(chm), resolution = 10, crs = crs(chm))
  tree_count_10m <- rasterize(vect(ttops), template_10m, fun = "length", background = 0)
  names(tree_count_10m) <- "tree_count"
  trees_per_ha_10m <- tree_count_10m * (10000 / 100)
  names(trees_per_ha_10m) <- "trees_per_ha"
  new_plot(); plot(trees_per_ha_10m, main = paste(site_name, "- Tree density (trees/ha), 10 m"))
  
  dens_10m_clip         <- clip_rast(dens_10m, survey_area)
  tree_count_10m_clip   <- clip_rast(tree_count_10m, survey_area)
  trees_per_ha_10m_clip <- clip_rast(trees_per_ha_10m, survey_area)
  
  ## 15. Export --------------------------------------------------
  writeRaster(chm_clip, out("CHM_1m_Clipped.tif"), overwrite = TRUE)
  if (!is.null(chm_hyperspec_clip))
    writeRaster(chm_hyperspec_clip, out("CHM_HyperspecRes_Clipped.tif"), overwrite = TRUE)
  writeRaster(dtm_clip, out("DTM_1m_Clipped.tif"), overwrite = TRUE)
  
  sf::st_write(crowns_clip, out("CrownMetrics_Clipped.shp"), append = FALSE, quiet = TRUE)
  if (!is.null(survey_area_sf))
    sf::st_write(survey_area_sf, out("StudyAreaBoundary.shp"), append = FALSE, quiet = TRUE)
  
  writeRaster(dens_10m_clip,         out("PointDensity_10m_Clipped.tif"),       overwrite = TRUE)
  writeRaster(tree_count_10m_clip,   out("TreeCount_10m_Clipped.tif"),          overwrite = TRUE)
  writeRaster(trees_per_ha_10m_clip, out("TreeDensity_10m_per_ha_Clipped.tif"), overwrite = TRUE)
  
  writeLAS(las_clip, out("LAS_Clipped.las"))
  
  message(site_name, ": export complete -> ", output_dir)
  
  invisible(data.frame(site          = site_name,
                       n_trees       = nrow(crowns_clip),
                       mean_height   = mean(crowns_clip$Z, na.rm = TRUE),
                       mean_crown_m2 = mean(crowns_clip$convhull_area, na.rm = TRUE)))
}

###############################################
# Apply to each point cloud
###############################################
srg_result <- process_lidar_site("SRG", srg_cfg)
gc()

srm_result <- process_lidar_site("SRM", srm_cfg)
gc()

###############################################
# Combined summary
###############################################
site_summary <- rbind(srg_result, srm_result)
print(site_summary)
write.csv(site_summary, file.path(uav_root, "SRG_SRM_lidar_site_summary.csv"), row.names = FALSE)