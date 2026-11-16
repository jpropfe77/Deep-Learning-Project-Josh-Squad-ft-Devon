# =============================================================================
# 05_ecosite_map.R
#
# Map SSURGO-linked ecological sites for MLRA 42B on the SAME 30 m grid as the
# covariate stack, for comparison with the autoencoder groups.
#
# Steps
#   1. Read the MLRA polygon and the stack's AOI mask (the target grid).
#   2. Download gridded map-unit keys (mukey, 30 m gSSURGO via SoilWeb WCS) in
#      tiles, and resample them onto the stack grid (nearest neighbour).
#   3. Query Soil Data Access for every component and its ecological site
#      (component + coecoclass tables).
#   4. Aggregate components to one ecological site per map unit.
#   5. Write rasters, an attribute table, an area summary and a preview map.
#
# Outputs (out/ecosite/)
#   ecosite_42B.tif          integer code per cell (lookup in ecosite_legend.csv)
#   ecosite_pct_42B.tif      % of the map unit made up by that ecological site
#                            (the map unit's "purity"; low = expect disagreement)
#   ecosite_n_42B.tif        number of different ecological sites in the map unit
#   ecosite_legend.csv       code, ecoclassid, ecoclassname, area_km2, pct_aoi
#   mapunit_ecosite_table.csv one row per mukey with the chosen site and purity
#   component_ecosite_raw.csv every component row returned by SDA
#   ecosite_42B_preview.png
#
# Needs: terra, soilDB (install.packages("soilDB")), internet access to
# SoilWeb (casoilresource.lawr.ucdavis.edu) and SDA (sdmdataaccess.sc.egov.usda.gov).
# =============================================================================

library(terra)
# soilDB is only needed for the downloads (called as soilDB::...)

# #############################################################################
# >>> EDIT: FILES AND OPTIONS <<<
# #############################################################################
aoi_file   <- "aoi/mlra42B.gpkg"            # unbuffered MLRA 42B (from script 01)
grid_file  <- "out/stack/aoi_mask_42B.tif"  # stack grid to match exactly
out_dir    <- "out/ecosite"

wcs_db     <- "gSSURGO"   # "gSSURGO" (survey only) or "gNATSGO" (fills SSURGO gaps with STATSGO)
tile_cells <- 2500        # WCS tile size in 30 m cells (~75 km); lower if requests fail

# How to choose one ecological site per map unit:
#   "dominant_condition" (recommended): add up comppct_r per ecological site and
#        keep the site with the largest total
#   "dominant_component": ecological site of the single largest component
agg_method <- "dominant_condition"
# Components with no ecological site (rock outcrop, water, urban, unnamed
# minor components) are counted as "no ecological site". With TRUE, that
# category can win a map unit; with FALSE it can't, and only the rated share counts.
no_site_can_win <- TRUE
# Ecological site types to keep, matched against coecoclass.ecoclasstypename.
site_types <- c("NRCS Rangeland Site", "NRCS Forestland Site")

# Optional crosswalk from ecoclassid to ecological site GROUP. CSV with columns
# ecoclassid, group. NULL = none. Unmatched sites keep group = NA.
crosswalk_file <- NULL
# #############################################################################

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
gd <- c("COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER")
msg <- function(...) message(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ...)

## ---- 1. Target grid and AOI -------------------------------------------------
msg("Reading grid and AOI")
tmpl <- rast(grid_file)
aoi  <- project(vect(aoi_file), crs(tmpl))
aoi_r <- rasterize(aoi, tmpl, field = 1, background = NA)
n_aoi <- as.numeric(global(aoi_r, "sum", na.rm = TRUE)[1, 1])
cell_km2 <- prod(res(tmpl)) / 1e6
message(sprintf("Grid %d x %d at %g m; AOI %.0f km2", nrow(tmpl), ncol(tmpl), res(tmpl)[1],
                n_aoi * cell_km2))

## ---- 2. mukey grid (tiled WCS download) ----------------------------------------
mukey_file <- file.path(out_dir, "mukey_42B.tif")
if (!file.exists(mukey_file)) {
  msg("Downloading ", wcs_db, " mukey grid in tiles")
  # gSSURGO WCS is served in EPSG:5070; tile in that CRS
  aoi_5070 <- project(aoi, "EPSG:5070")
  e <- ext(aoi_5070)
  step_m <- tile_cells * 30
  xs <- seq(xmin(e), xmax(e), by = step_m); ys <- seq(ymin(e), ymax(e), by = step_m)
  tiles <- list(); k <- 0
  for (x0 in xs) for (y0 in ys) {
    te <- ext(x0, min(x0 + step_m, xmax(e)), y0, min(y0 + step_m, ymax(e)))
    tv <- vect(te, crs = "EPSG:5070")
    if (!relate(tv, aoi_5070, "intersects")[1, 1]) next      # skip empty tiles
    k <- k + 1
    f <- file.path(out_dir, sprintf("mukey_tile_%03d.tif", k))
    if (!file.exists(f)) {
      r <- NULL
      for (attempt in 1:3) {
        r <- tryCatch(soilDB::mukey.wcs(aoi = tv, db = wcs_db, res = 30, quiet = TRUE),
                      error = function(err) { message("  tile ", k, " attempt ", attempt,
                                                      " failed: ", conditionMessage(err)); NULL })
        if (!is.null(r)) break
        Sys.sleep(5 * attempt)
      }
      if (is.null(r)) stop("Tile ", k, " failed 3 times. Rerun to resume, or lower tile_cells.")
      # Values must be the mukey itself, not a category index
      if (is.factor(r)) {
        ct <- cats(r)[[1]]
        if ("mukey" %in% names(ct)) { activeCat(r) <- "mukey"; r <- as.numeric(r) }
        else levels(r) <- NULL
      }
      writeRaster(r, f, datatype = "INT4S", overwrite = TRUE, gdal = gd)
    }
    tiles[[k]] <- f
    message(sprintf("  tile %d ready", k))
  }
  msg("Merging ", k, " tiles and resampling to the stack grid (nearest)")
  mk <- merge(sprc(lapply(unlist(tiles), rast)))
  mk <- project(mk, tmpl, method = "near")
  mk <- mask(mk, aoi_r)
  writeRaster(mk, mukey_file, datatype = "INT4S", overwrite = TRUE, gdal = gd)
  file.remove(unlist(tiles))
}
mk <- rast(mukey_file)
mk_freq <- freq(mk)
mukeys <- as.integer(mk_freq$value)
message(length(mukeys), " map units in the AOI")
miss_mk <- n_aoi - sum(mk_freq$count)
message(sprintf("AOI cells without a mukey: %.2f%%", 100 * miss_mk / n_aoi))

## ---- 3. Components and ecological sites (SDA) ----------------------------------
raw_file <- file.path(out_dir, "component_ecosite_raw.csv")
if (!file.exists(raw_file)) {
  msg("Querying SDA for components and ecological sites")
  types_sql <- paste0("'", site_types, "'", collapse = ", ")
  chunks <- split(mukeys, ceiling(seq_along(mukeys) / 500))
  res_list <- lapply(seq_along(chunks), function(i) {
    q <- sprintf("
      SELECT c.mukey, c.cokey, c.compname, c.comppct_r, c.majcompflag, c.compkind,
             e.ecoclassid, e.ecoclassname, e.ecoclasstypename
      FROM component c
      LEFT JOIN coecoclass e
        ON e.cokey = c.cokey AND e.ecoclasstypename IN (%s)
      WHERE c.mukey IN (%s)", types_sql, paste(chunks[[i]], collapse = ","))
    out <- soilDB::SDA_query(q)
    if (inherits(out, "try-error") || is.null(out)) stop("SDA query failed on chunk ", i)
    message(sprintf("  chunk %d/%d: %d rows", i, length(chunks), nrow(out)))
    out
  })
  raw <- do.call(rbind, res_list)
  write.csv(raw, raw_file, row.names = FALSE)
}
raw <- read.csv(raw_file, stringsAsFactors = FALSE)
raw$comppct_r[is.na(raw$comppct_r)] <- 0

# A component can carry more than one site (e.g. rangeland AND forestland, or
# a legacy and a current ID). Keep one per component: rangeland first.
raw$type_rank <- match(raw$ecoclasstypename, site_types)
raw <- raw[order(raw$cokey, raw$type_rank, raw$ecoclassid, na.last = TRUE), ]
multi <- sum(duplicated(raw$cokey))
if (multi) message(multi, " extra site links on components dropped (kept one per component)")
comp <- raw[!duplicated(raw$cokey), ]
comp$ecoclassid[is.na(comp$ecoclassid) | comp$ecoclassid == ""] <- "NOSITE"
comp$ecoclassname[comp$ecoclassid == "NOSITE"] <- "No ecological site"

## ---- 4. One ecological site per map unit -----------------------------------------
msg("Aggregating components to map units (", agg_method, ")")
agg_mapunit <- function(d) {
  tot <- sum(d$comppct_r)
  s <- tapply(d$comppct_r, d$ecoclassid, sum)
  pool <- if (no_site_can_win) s else s[names(s) != "NOSITE"]
  if (!length(pool) || all(pool == 0)) pool <- s
  if (agg_method == "dominant_component") {
    d <- d[order(-d$comppct_r, d$cokey), ]
    d2 <- if (no_site_can_win) d else d[d$ecoclassid != "NOSITE", ]
    if (!nrow(d2)) d2 <- d
    pick <- d2$ecoclassid[1]
  } else {
    pick <- names(pool)[which.max(pool)]     # ties: first alphabetically
  }
  data.frame(mukey = d$mukey[1], ecoclassid = pick,
             ecoclassname = d$ecoclassname[match(pick, d$ecoclassid)],
             site_pct = round(100 * s[[pick]] / max(tot, 1)),
             n_sites = sum(names(s) != "NOSITE"),
             pct_no_site = round(100 * sum(s[names(s) == "NOSITE"]) / max(tot, 1)),
             comp_total_pct = tot)
}
mu <- do.call(rbind, lapply(split(comp, comp$mukey), agg_mapunit))
lost <- setdiff(mukeys, mu$mukey)
if (length(lost)) warning(length(lost), " mukeys in the grid had no components in SDA ",
                          "(version mismatch between the WCS grid and SDA?)", call. = FALSE)
if (any(mu$comp_total_pct < 90 | mu$comp_total_pct > 110))
  message("NOTE: ", sum(mu$comp_total_pct < 90 | mu$comp_total_pct > 110),
          " map units have component % totals outside 90-110; site_pct uses the actual total.")

if (!is.null(crosswalk_file)) {
  cw <- read.csv(crosswalk_file, stringsAsFactors = FALSE)
  mu$group <- cw$group[match(mu$ecoclassid, cw$ecoclassid)]
}

# Integer codes, ordered by area so code 1 = most extensive site
cnt <- setNames(mk_freq$count, mk_freq$value)
mu$cells <- as.numeric(cnt[as.character(mu$mukey)]); mu$cells[is.na(mu$cells)] <- 0
area <- sort(tapply(mu$cells, mu$ecoclassid, sum), decreasing = TRUE)
legend <- data.frame(code = seq_along(area), ecoclassid = names(area),
                     ecoclassname = mu$ecoclassname[match(names(area), mu$ecoclassid)],
                     area_km2 = round(as.numeric(area) * cell_km2, 1),
                     pct_aoi = round(100 * as.numeric(area) / n_aoi, 2))
if (!is.null(crosswalk_file)) legend$group <- mu$group[match(legend$ecoclassid, mu$ecoclassid)]
mu$code <- legend$code[match(mu$ecoclassid, legend$ecoclassid)]
write.csv(mu, file.path(out_dir, "mapunit_ecosite_table.csv"), row.names = FALSE)
write.csv(legend, file.path(out_dir, "ecosite_legend.csv"), row.names = FALSE)

## ---- 5. Rasters ------------------------------------------------------------------
msg("Writing rasters")
rcl <- function(col) cbind(mu$mukey, mu[[col]])
eco <- classify(mk, rcl("code"), others = NA)
levels(eco) <- data.frame(value = legend$code, ecoclassid = legend$ecoclassid)
writeRaster(eco, file.path(out_dir, "ecosite_42B.tif"), datatype = "INT2U",
            overwrite = TRUE, gdal = gd)
writeRaster(classify(mk, rcl("site_pct"), others = NA), file.path(out_dir, "ecosite_pct_42B.tif"),
            datatype = "INT1U", overwrite = TRUE, gdal = gd)
writeRaster(classify(mk, rcl("n_sites"), others = NA), file.path(out_dir, "ecosite_n_42B.tif"),
            datatype = "INT1U", overwrite = TRUE, gdal = gd)

## ---- 6. Summary and preview ---------------------------------------------------------
w_pct <- weighted.mean(mu$site_pct, mu$cells)
message(sprintf("\n%d ecological sites mapped (incl. 'NOSITE' if present).", nrow(legend)))
message(sprintf("Area-weighted share of each map unit covered by its mapped site: %.0f%%", w_pct))
message(sprintf("AOI with no ecological site: %.1f%%",
                sum(legend$pct_aoi[legend$ecoclassid == "NOSITE"])))
print(head(legend, 15), row.names = FALSE)

top <- min(12, nrow(legend))
png(file.path(out_dir, "ecosite_42B_preview.png"), width = 1400, height = 1800, res = 150)
pal <- c(hcl.colors(top, "Set 3"), rep("grey80", max(0, nrow(legend) - top)))
coltab(eco) <- data.frame(value = legend$code, col = pal)
plot(eco, maxcell = 3e6,
     main = sprintf("Ecological sites, MLRA 42B (%s; top %d coloured)", agg_method, top),
     plg = list(cex = 0.6))
lines(aoi, lwd = 0.8)
invisible(dev.off())
msg("Done. See ", out_dir)
