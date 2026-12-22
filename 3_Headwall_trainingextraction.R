###############################################
# SCRIPT A: Snyder Hyperspectral Processing
# (CHM already created -- loads existing outputs directly)
# -> Spectral Indices -> Fusion -> Training Data Extraction
#
# Output: Snyder_trainingindices.csv (used by Script B)
###############################################

library(terra)
library(sf)

###############################################
# 0. Memory / tempdir setup
###############################################
local_tmp <- "D:/Rtmp"
dir.create(local_tmp, showWarnings = FALSE)
Sys.setenv(TMPDIR = local_tmp, TMP = local_tmp, TEMP = local_tmp, CPL_TMPDIR = local_tmp)
terra::terraOptions(tempdir = local_tmp)

total_ram_gb <- as.numeric(system("wmic ComputerSystem get TotalPhysicalMemory", intern = TRUE)[2]) / 1024^3
safe_memmax  <- max(2, round(total_ram_gb * 0.6))
terra::terraOptions(memfrac = 0.9, memmax = safe_memmax)
cat("RAM:", round(total_ram_gb, 1), "GB | memmax set to", safe_memmax, "GB\n")


###############################################
# 1. File paths -- load EXISTING products, nothing regenerated
###############################################
output_dir <- "//snre-gaea/Projects/superfund/outputs/snyder/"
data_root          <- "//snre-gaea/Projects/superfund/Data/Snyder"

hyperspec_path      <- file.path(output_dir, "snyder_vnir_swir_combined.tif")
chm_hyperspec_clip_path <- file.path(output_dir, "CHM_HyperspecRes_Clipped.tif")
flightplanning_dir <- file.path(data_root, "FlightPlanning")
boundary_path       <- file.path(flightplanning_dir, "snyder_081726.shp")

# TODO: UPDATE with real path + field name once available
snyder_train_path <- "PATH/TO/snyder_training_points.shp"
class_field        <- "Code"

cat("Loading existing products from:", normalizePath(output_dir), "\n")


###############################################
# 2. Load existing CHM, hyperspectral cube, and study area boundary
###############################################
hyperspec_template  <- rast(hyperspec_path)
chm_hyperspec_clip  <- rast(chm_hyperspec_clip_path)
survey_area_sf       <- sf::st_read(boundary_path)
survey_area          <- terra::vect(survey_area_sf)

cat("CHM loaded -- resolution:", res(chm_hyperspec_clip), "| extent:", as.character(ext(chm_hyperspec_clip)), "\n")
cat("Hyperspectral cube loaded -- bands:", nlyr(hyperspec_template), "\n")


###############################################
# 3. Spectral indices (wavelength-based, verified against Snyder's bands)
# CACTI, CACTI2, PRI2, SWIRI, CELL, CELL2, CI excluded -- no verified
# wavelength definition available yet.
###############################################
wavelengths <- as.numeric(gsub(".*\\(([0-9.]+) nm\\).*", "\\1", names(hyperspec_template)))

get_band <- function(target_wl, prefer_range = NULL) {
  candidates <- seq_along(wavelengths)
  if (!is.null(prefer_range)) candidates <- candidates[wavelengths >= prefer_range[1] & wavelengths <= prefer_range[2]]
  idx <- candidates[which.min(abs(wavelengths[candidates] - target_wl))]
  cat(sprintf("  target %d nm -> layer %d (%.1f nm)\n", target_wl, idx, wavelengths[idx]))
  hyperspec_template[[idx]]
}

VNIR <- c(380, 990); SWIR <- c(930, 2470)

cat("NDVI:\n"); red <- get_band(670, VNIR); nir <- get_band(800, VNIR)
ndvi <- (nir - red) / (nir + red); names(ndvi) <- "NDVI"

cat("SAVI:\n")  # confirm reflectance scale (0-1 vs 0-10000) before trusting this
savi <- 1.5 * (nir - red) / (nir + red + 0.5); names(savi) <- "SAVI"

cat("PRI:\n"); r531 <- get_band(531, VNIR); r570 <- get_band(570, VNIR)
pri <- (r531 - r570) / (r531 + r570); names(pri) <- "PRI"

cat("NDWI:\n"); nir860 <- get_band(860, VNIR); swir1240 <- get_band(1240, SWIR)
ndwi <- (nir860 - swir1240) / (nir860 + swir1240); names(ndwi) <- "NDWI"

cat("NDNI:\n"); r1510 <- get_band(1510, SWIR); r1680 <- get_band(1680, SWIR)
ndni <- (log(1/r1510) - log(1/r1680)) / (log(1/r1510) + log(1/r1680)); names(ndni) <- "NDNI"

cat("CAI:\n"); r2000 <- get_band(2000, SWIR); r2200 <- get_band(2200, SWIR); r2100 <- get_band(2100, SWIR)
cai <- (0.5*(r2000 + r2200) - r2100) * 100; names(cai) <- "CAI"

cat("MTCI:\n"); r754 <- get_band(753.75, VNIR); r709 <- get_band(708.75, VNIR); r681 <- get_band(681.25, VNIR)
mtci <- (r754 - r709) / (r709 - r681); names(mtci) <- "MTCI"

for (idx in list(ndvi, savi, pri, ndwi, ndni, cai, mtci)) {
  writeRaster(idx, file.path(output_dir, paste0("Snyder_", names(idx), ".tif")), overwrite = TRUE)
}
cat("Wrote NDVI, SAVI, PRI, NDWI, NDNI, CAI, MTCI\n")


###############################################
# 4. FUSE indices + existing CHM into one predictor stack
###############################################
chm_for_stack <- resample(chm_hyperspec_clip, ndvi, method = "bilinear")
names(chm_for_stack) <- "CHM"

snyder_stack <- c(ndvi, savi, pri, ndwi, ndni, cai, mtci, chm_for_stack)
snyder_stack_clip <- crop(snyder_stack, survey_area)
snyder_stack_clip <- mask(snyder_stack_clip, survey_area)

cat("Fused stack layers:", paste(names(snyder_stack_clip), collapse = ", "), "\n")
cat("Fused stack layer count:", nlyr(snyder_stack_clip), "(should be 8)\n")

if (!"CHM" %in% names(snyder_stack_clip)) {
  stop("CHM is missing from the fused stack -- check chm_for_stack alignment before continuing.")
}
cat("CHM value range in fused stack:",
    paste(round(range(values(snyder_stack_clip[["CHM"]]), na.rm = TRUE), 2), collapse = " to "), "\n")

writeRaster(snyder_stack_clip, file.path(output_dir, "Snyder_FusedPredictorStack.tif"), overwrite = TRUE)
cat("Fused predictor stack saved to Snyder_FusedPredictorStack.tif\n")


###############################################
# 5. Extract training data from the fused stack
###############################################
trainPoints_snyder <- vect(snyder_train_path)
trainPoints_snyder <- project(trainPoints_snyder, crs(snyder_stack_clip))

message("Fields in Snyder trainPoints: ", paste(names(trainPoints_snyder), collapse = ", "))
trainPoints_snyder[[class_field]] <- as.numeric(trainPoints_snyder[[class_field]])

classesPoints_snyder <- terra::rasterize(trainPoints_snyder, snyder_stack_clip, field = class_field)
names(classesPoints_snyder) <- "class"

snyder_stack_masked  <- terra::mask(snyder_stack_clip, classesPoints_snyder)
training_full_snyder <- c(snyder_stack_masked, classesPoints_snyder)

trainData_snyder <- as.data.frame(training_full_snyder, na.rm = TRUE)
trainData_snyder$class <- as.factor(trainData_snyder$class)

cat("Training data columns:", paste(names(trainData_snyder), collapse = ", "), "\n")
if (!"CHM" %in% names(trainData_snyder)) {
  stop("CHM did not make it into the final training data.frame -- check extraction steps above.")
}

cat("Snyder training rows extracted:", nrow(trainData_snyder), "\n")
print(table(trainData_snyder$class))

write.csv(trainData_snyder, file.path(output_dir, "Snyder_trainingindices.csv"), row.names = FALSE)
message("Script A complete. Training data written to: ",
        file.path(output_dir, "Snyder_trainingindices.csv"))