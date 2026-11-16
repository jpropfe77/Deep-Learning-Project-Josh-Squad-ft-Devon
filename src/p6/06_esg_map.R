# =============================================================================
# 06_esg_map.R
#
# Reassign every SSURGO component to one of the 11 provisional MLRA 42B
# ecological site groups (ESG1-ESG11) using the ecosite -> ESG crosswalk, then
# map one ESG per map unit on the stack grid.
#
# Run AFTER 05_ecosite_map.R. It reuses 05's downloads, so no internet needed.
#
# Inputs (paths relative to the project folder)
#   out/ecosite/component_ecosite_raw.csv   components + ecological sites (from 05)
#   out/ecosite/mukey_42B.tif               map-unit keys on the stack grid (from 05)
#   ecosite_to_esg_crosswalk_DRAFT.csv      columns ecoclassid, group, confidence
#
# Outputs (out/esg/)
#   component_esg.csv        one row per component: site, ESG, confidence
#   mapunit_esg_table.csv    one row per map unit: ESG, purity, n groups
#   esg_42B.tif              ESG code per cell (legend in esg_legend.csv)
#   esg_pct_42B.tif          % of the map unit in that ESG (purity)
#   esg_legend.csv           code, group, name, area, % of AOI
#   site_vs_esg_check.csv    map units where "ESG of the dominant site" differs
#                            from "dominant ESG" (see note in step 4)
#   esg_42B_preview.png
# =============================================================================

library(terra)

# #############################################################################
# >>> EDIT <<<
# #############################################################################
raw_file   <- "out/ecosite/component_ecosite_raw.csv"
mukey_file <- "out/ecosite/mukey_42B.tif"
xwalk_file <- "ecosite_to_esg_crosswalk_DRAFT.csv"
aoi_file   <- "aoi/mlra42B.gpkg"
out_dir    <- "out/esg"

# Which crosswalk rows to trust. Sites below this level count as "UNASSIGNED".
use_confidence <- c("high", "medium")          # add "low" to use everything
# TRUE: where the crosswalk gives an alt_group, use it INSTEAD of group (for a
# sensitivity run). Normally FALSE.
use_alt_group  <- FALSE
# Same site-type preference as script 05 (a component keeps one site).
site_types <- c("NRCS Rangeland Site", "NRCS Forestland Site")
# Can components with no group (no site, unassigned) win a map unit?
nogroup_can_win <- TRUE
# Optional: put sitless miscellaneous areas into a group by component name.
# Off by default so the map follows the crosswalk only. Example:
#   misc_rules <- c("rock outcrop" = "ESG6")
misc_rules <- c()
# #############################################################################

ESG_NAMES <- c(ESG1 = "Sandy", ESG2 = "Deep sand", ESG3 = "Loamy to clayey",
               ESG4 = "Saline", ESG5 = "Gravelly", ESG6 = "Bedrock and colluvium",
               ESG7 = "Gypsic", ESG8 = "Bottomlands", ESG9 = "Playas and lakebeds",
               ESG10 = "Riparian", ESG11 = "Malpais",
               NOSITE = "No ecological site", UNASSIGNED = "Site not in crosswalk / low confidence")

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
gd <- c("COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER")
for (f in c(raw_file, mukey_file, xwalk_file))
  if (!file.exists(f)) stop("Missing input: ", f, " (run 05_ecosite_map.R first?)")

## ---- 1. Components: one ecological site each (same rule as 05) --------------
raw <- read.csv(raw_file, stringsAsFactors = FALSE)
raw$comppct_r[is.na(raw$comppct_r)] <- 0
raw$type_rank <- match(raw$ecoclasstypename, site_types)
raw <- raw[order(raw$cokey, raw$type_rank, raw$ecoclassid, na.last = TRUE), ]
comp <- raw[!duplicated(raw$cokey), ]
comp$ecoclassid[is.na(comp$ecoclassid) | comp$ecoclassid == ""] <- "NOSITE"

## ---- 2. Crosswalk sites -> ESG ----------------------------------------------
xw <- read.csv(xwalk_file, stringsAsFactors = FALSE, na.strings = c("", "NA"))
need <- c("ecoclassid", "group", "confidence")
if (!all(need %in% names(xw))) stop("Crosswalk needs columns: ", paste(need, collapse = ", "))
if (anyDuplicated(xw$ecoclassid)) stop("Duplicate ecoclassid in crosswalk.")
xw$confidence <- tolower(trimws(xw$confidence))
grp <- if (use_alt_group && "alt_group" %in% names(xw))
  ifelse(is.na(xw$alt_group), xw$group, sub("/.*", "", xw$alt_group)) else xw$group
ok <- xw$confidence %in% use_confidence & !is.na(grp) & grp %in% names(ESG_NAMES)
xw$esg <- ifelse(ok, grp, "UNASSIGNED")

i <- match(comp$ecoclassid, xw$ecoclassid)
comp$esg <- ifelse(comp$ecoclassid == "NOSITE", "NOSITE",
                   ifelse(is.na(i), "UNASSIGNED", xw$esg[i]))
comp$confidence <- ifelse(is.na(i), NA, xw$confidence[i])
not_in_xw <- unique(comp$ecoclassid[is.na(i) & comp$ecoclassid != "NOSITE"])
if (length(not_in_xw))
  warning(length(not_in_xw), " sites in the component table are not in the crosswalk ",
          "(set to UNASSIGNED): ", paste(head(not_in_xw, 10), collapse = ", "), call. = FALSE)

for (pat in names(misc_rules)) {
  hit <- comp$esg == "NOSITE" & grepl(pat, comp$compname, ignore.case = TRUE)
  comp$esg[hit] <- misc_rules[[pat]]
  message(sprintf("misc rule '%s' -> %s: %d components", pat, misc_rules[[pat]], sum(hit)))
}
write.csv(comp[, c("mukey", "cokey", "compname", "comppct_r", "majcompflag",
                   "ecoclassid", "ecoclassname", "esg", "confidence")],
          file.path(out_dir, "component_esg.csv"), row.names = FALSE)
message("Components by ESG (count):"); print(table(comp$esg))

## ---- 3. One ESG per map unit (dominant condition) -------------------------------
# Sum component % per ESG within each map unit and keep the largest. This can
# differ from "the ESG of the dominant site": e.g. 40% Sandy site + 35% Deep
# sand site + 25% Gravelly -> dominant site is Sandy, but if two Gravelly sites
# total 50% the dominant ESG is Gravelly. Grouping first is the right order.
nogrp <- c("NOSITE", "UNASSIGNED")
agg <- function(d) {
  tot <- sum(d$comppct_r)
  s <- tapply(d$comppct_r, d$esg, sum)
  pool <- if (nogroup_can_win) s else s[!names(s) %in% nogrp]
  if (!length(pool) || all(pool == 0)) pool <- s
  pick <- names(pool)[which.max(pool)]
  # what the site-first route would have given (for the check table)
  ss <- tapply(d$comppct_r, d$ecoclassid, sum)
  dom_site <- names(ss)[which.max(ss)]
  data.frame(mukey = d$mukey[1], esg = pick, esg_pct = round(100 * s[[pick]] / max(tot, 1)),
             n_esg = sum(!names(s) %in% nogrp),
             pct_unassigned = round(100 * sum(s[names(s) == "UNASSIGNED"]) / max(tot, 1)),
             dominant_site = dom_site,
             esg_of_dominant_site = d$esg[match(dom_site, d$ecoclassid)])
}
mu <- do.call(rbind, lapply(split(comp, comp$mukey), agg))

mk <- rast(mukey_file)
fq <- freq(mk)
mu$cells <- as.numeric(fq$count[match(mu$mukey, fq$value)]); mu$cells[is.na(mu$cells)] <- 0
lost <- setdiff(fq$value, mu$mukey)
if (length(lost)) warning(length(lost), " mukeys on the grid have no components.", call. = FALSE)

## ---- 4. Legend, check table ----------------------------------------------------
aoi_r <- rasterize(project(vect(aoi_file), crs(mk)), mk, field = 1, background = NA)
n_aoi <- as.numeric(global(aoi_r, "sum", na.rm = TRUE)[1, 1])
cell_km2 <- prod(res(mk)) / 1e6
ord <- c(paste0("ESG", 1:11), "NOSITE", "UNASSIGNED")
area <- tapply(mu$cells, factor(mu$esg, levels = ord), sum); area[is.na(area)] <- 0
legend <- data.frame(code = seq_along(ord), group = ord, name = ESG_NAMES[ord],
                     area_km2 = round(as.numeric(area) * cell_km2, 1),
                     pct_aoi = round(100 * as.numeric(area) / n_aoi, 2))
mu$code <- legend$code[match(mu$esg, legend$group)]
write.csv(mu, file.path(out_dir, "mapunit_esg_table.csv"), row.names = FALSE)
write.csv(legend, file.path(out_dir, "esg_legend.csv"), row.names = FALSE)

diff <- mu[mu$esg != mu$esg_of_dominant_site, ]
write.csv(diff, file.path(out_dir, "site_vs_esg_check.csv"), row.names = FALSE)
message(sprintf("Map units where dominant ESG != ESG of dominant site: %d (%.1f%% of AOI)",
                nrow(diff), 100 * sum(diff$cells) / n_aoi))

## ---- 5. Rasters and preview --------------------------------------------------
rcl <- function(col) cbind(mu$mukey, mu[[col]])
esg_r <- classify(mk, rcl("code"), others = NA)
levels(esg_r) <- data.frame(value = legend$code,
                            group = paste(legend$group, legend$name, sep = " - "))
# One distinct colour per group (sandy = yellows, wet = blues, no site = grey)
pal <- c(ESG1 = "#E6AB02", ESG2 = "#FFE680", ESG3 = "#A6761D", ESG4 = "#CAB2D6",
         ESG5 = "#1B9E77", ESG6 = "#666666", ESG7 = "#E7298A", ESG8 = "#66A61E",
         ESG9 = "#A6CEE3", ESG10 = "#1F78B4", ESG11 = "#000000",
         NOSITE = "#D9D9D9", UNASSIGNED = "#FB9A99")[legend$group]
coltab(esg_r) <- data.frame(value = legend$code, col = pal)
writeRaster(esg_r, file.path(out_dir, "esg_42B.tif"), datatype = "INT1U",
            overwrite = TRUE, gdal = gd)
writeRaster(classify(mk, rcl("esg_pct"), others = NA), file.path(out_dir, "esg_pct_42B.tif"),
            datatype = "INT1U", overwrite = TRUE, gdal = gd)

w_pct <- weighted.mean(mu$esg_pct, mu$cells)
message(sprintf("Area-weighted ESG purity of map units: %.0f%% (site purity from 05 for comparison)", w_pct))
print(legend, row.names = FALSE)

png(file.path(out_dir, "esg_42B_preview.png"), width = 1400, height = 1800, res = 150)
plot(esg_r, maxcell = 3e6, main = "Ecological site groups, MLRA 42B (draft crosswalk)",
     plg = list(cex = 0.7), mar = c(2, 2, 2, 12))
lines(project(vect(aoi_file), crs(mk)), lwd = 0.8)
invisible(dev.off())
message("Done. See ", out_dir)
