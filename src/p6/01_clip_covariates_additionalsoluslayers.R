# =============================================================================
# 01_clip_covariates.R  (v3)
# Clips every raw raster to MLRA 42B + buffer, so 02 can build the stack.
#
# - Finds every .tif under raw_dir (all subfolders). New files are picked up
#   automatically; already-clipped files are skipped unless the raw file changed.
# - Keeps each layer's own CRS and pixel size (02 does the aligning).
# - Output: out/clipped/<raw name>_42B.tif, plus clip_log.csv.
#
# How to run: set the paths below, then Source (Ctrl+Shift+S).
# =============================================================================
library(terra)

# ---- SETTINGS (edit these) ---------------------------------------------------
project_dir <- "C:/project"
raw_dir     <- "Raw"                         # raw rasters, any subfolder depth
out_dir     <- "out/clipped"
tmp_dir     <- "C:/terra_tmp"
mlra_file   <- "Raw/MLRA/mlra_v52.shp"       # national MLRA polygons (any format)
mlra_field  <- "MLRARSYM"                    # column holding the MLRA symbol
mlra_id     <- "42B"
buffer_m    <- 5000                          # AOI buffer
margin_m    <- 1000                          # extra edge so 02 can resample cleanly
skip        <- "_rpi|_l\\.tif$|_h\\.tif$"    # file names to ignore (interval layers)
overwrite   <- FALSE                         # TRUE = re-clip everything
# ------------------------------------------------------------------------------


dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create("aoi", showWarnings = FALSE)
dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
terraOptions(tempdir = tmp_dir, progress = 0)
gd <- c("COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER")

# ---- AOI: MLRA polygon and buffer (made once, reused by 02 and later scripts) -
aoi_f <- "aoi/mlra42B.gpkg"; buf_f <- "aoi/mlra42B_buffer5000m.gpkg"
if (!file.exists(aoi_f) || !file.exists(buf_f)) {
  m   <- vect(mlra_file)
  aoi <- aggregate(m[m[[mlra_field]][[1]] == mlra_id, ])
  if (nrow(aoi) == 0) stop("No polygon with ", mlra_field, " == ", mlra_id)
  aoi <- project(aoi, "EPSG:5070")                      # metres, for buffering
  writeVector(aoi, aoi_f, overwrite = TRUE)
  writeVector(buffer(aoi, buffer_m), buf_f, overwrite = TRUE)
}
clip_poly <- buffer(vect(buf_f), margin_m)              # buffer + small margin

# ---- Clip every raw raster ---------------------------------------------------
files <- list.files(raw_dir, "\\.tif$", recursive = TRUE, full.names = TRUE)
files <- files[!grepl(skip, basename(files))]
message(length(files), " raw rasters found")

log <- lapply(files, function(f) {
  name <- sub("\\.tif$", "", basename(f))
  out  <- file.path(out_dir, paste0(name, "_42B.tif"))
  # skip if already clipped and the raw file hasn't changed since
  if (!overwrite && file.exists(out) && file.mtime(out) > file.mtime(f)) {
    status <- "skipped (up to date)"
  } else {
    r  <- rast(f)
    dt <- datatype(r)[1]                                 # keep the original data type
    if (crs(r) == "") stop(name, " has no CRS; fix the raw file first.")
    p <- project(clip_poly, crs(r))
    r <- mask(crop(r, p, snap = "out"), p)
    writeRaster(r, out, datatype = if (nzchar(dt)) dt else "FLT4S",
                overwrite = TRUE, gdal = gd)
    status <- "clipped"
  }
  r <- rast(out)
  message(sprintf("%-45s %s", name, status))
  data.frame(layer = name, status = status, crs = crs(r, describe = TRUE)$code,
             res = round(res(r)[1], 6), nrow = nrow(r), ncol = ncol(r),
             datatype = datatype(r)[1], input = f, output = out)
})
log <- do.call(rbind, log)
write.csv(log, file.path(out_dir, "clip_log.csv"), row.names = FALSE)
message("Done: ", sum(log$status == "clipped"), " clipped, ",
        sum(log$status != "clipped"), " skipped. Now run 02_build_covariate_stack.R")

