# =============================================================================
# 08_compare_maps.R
# Compares the model's group map with the ESG map: how well do they agree,
# is it better than chance, and WHERE do they disagree?
#
# Inputs (copy the run folder from simurgh to the PC first):
#   <run_dir>/groups_allk.tif               model groups, one band per k
#   <run_dir>/patch_centers_clusters.gpkg   sample points (for the baseline check)
#   out/esg/esg_42B.tif, esg_pct_42B.tif, esg_legend.csv   from script 06
#   aoi/mlra42B.gpkg
#
# Outputs (out/compare/<run name>_k<k>/):
#   metrics.csv          agreement scores, all land and high-purity map units only,
#                        each with a "chance" level from shifted maps
#   baselines_at_points.csv   same scores for the simple methods (fair comparison)
#   crosstab_km2.csv, crosstab_pct.csv   area of each model group in each ESG
#   group_summary.csv    each model group's main ESG, and each ESG's main group
#   crosstab_heatmap.png
#   agreement_map.tif    1 = model group's main ESG matches the mapped ESG, 0 = not
#
# How to run: set SETTINGS, then Source (Ctrl+Shift+S). Needs terra.
# =============================================================================

library(terra)

# ---- SETTINGS (edit these) ---------------------------------------------------
project_dir <- "C:/project"
run_dir     <- "outputs/v3_E_p16111326"    # run E (16 x 16 patches), copied from simurgh
k           <- 8                           # number of groups to compare
esg_dir     <- "out/esg"                   # from 06 (or out/esg_edit from 07)
aoi_file    <- "aoi/mlra42B.gpkg"
purity_min  <- 80        # "high-purity" = map units with >= 80% of one ESG
n_null      <- 99        # shifted-map repeats for the chance level
min_shift_km <- 20       # shifts at least this far break up spatial patterns


out_dir <- file.path("out/compare", paste0(basename(run_dir), "_k", k))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(42)

# ---- 1. Put the ESG map on the model's grid ----------------------------------
g <- rast(file.path(run_dir, "groups_allk.tif"))[[paste0("k", k)]]
esg <- rast(file.path(esg_dir, "esg_42B.tif")); levels(esg) <- NULL
pur <- rast(file.path(esg_dir, "esg_pct_42B.tif"))
leg <- read.csv(file.path(esg_dir, "esg_legend.csv"))
esg_g <- project(esg, g, method = "mode")       # most common ESG in each model cell
pur_g <- project(pur, g, method = "average")
aoi_g <- rasterize(project(vect(aoi_file), crs(g)), g, field = 1, background = NA)

G <- values(g)[, 1]; E <- values(esg_g)[, 1]; P <- values(pur_g)[, 1]; A <- values(aoi_g)[, 1]
real_esg <- leg$code[grepl("^ESG[0-9]+$", leg$group)]   # leave out no-site / unassigned
ok <- !is.na(A) & !is.na(G) & G >= 0 & E %in% real_esg
cell_km2 <- prod(res(g)) / 1e6
dropped <- sum(!is.na(A) & !is.na(G) & G >= 0 & !(E %in% real_esg))
message(sprintf("Compared: %.0f km2. Left out (no ESG / unassigned): %.0f km2",
                sum(ok) * cell_km2, dropped * cell_km2))

# ---- 2. Agreement scores -----------------------------------------------------
# ARI: overall match (0 = chance, 1 = identical). V-measure splits it into
# homogeneity (each model group holds mostly one ESG) and completeness (each ESG
# falls mostly in one model group).
scores <- function(gv, ev) {
  ct <- table(gv, ev); n <- sum(ct)
  if (n < 2 || nrow(ct) < 2 || ncol(ct) < 2) return(c(ARI = NA, V = NA, homogeneity = NA, completeness = NA))
  ch <- function(x) sum(x * (x - 1) / 2)
  a <- ch(rowSums(ct)); b <- ch(colSums(ct)); ex <- a * b / (n * (n - 1) / 2)
  ari <- (ch(ct) - ex) / ((a + b) / 2 - ex)
  H  <- function(x) { p <- x[x > 0] / sum(x); -sum(p * log(p)) }
  Hc_k <- -sum(ct[ct > 0] / n * log((ct / rowSums(ct))[ct > 0]))      # H(ESG | group)
  Hk_c <- -sum(ct[ct > 0] / n * log(t(t(ct) / colSums(ct))[ct > 0]))  # H(group | ESG)
  h <- 1 - Hc_k / H(colSums(ct)); cpl <- 1 - Hk_c / H(rowSums(ct))
  c(ARI = ari, V = 2 * h * cpl / (h + cpl), homogeneity = h, completeness = cpl)
}

# Chance level: shift the model map against the ESG map by >= min_shift_km
Gm <- matrix(G, nrow(g), ncol(g), byrow = TRUE); Em <- matrix(E, nrow(g), ncol(g), byrow = TRUE)
OKm <- matrix(ok, nrow(g), ncol(g), byrow = TRUE)
minc <- ceiling(min_shift_km * 1000 / res(g)[1])
null_scores <- function(sub) {
  t(replicate(n_null, {
    hy <- nrow(g) %/% 2; hx <- ncol(g) %/% 2
    repeat { dy <- sample(-hy:hy, 1); dx <- sample(-hx:hx, 1)
             if (sqrt(dy^2 + dx^2) >= minc) break }
    r1 <- max(1, 1 + dy):min(nrow(g), nrow(g) + dy); c1 <- max(1, 1 + dx):min(ncol(g), ncol(g) + dx)
    gs <- Gm[r1, c1]; es <- Em[r1 - dy, c1 - dx]
    keep <- OKm[r1, c1] & OKm[r1 - dy, c1 - dx] & sub[r1 - dy, c1 - dx]
    scores(gs[keep], es[keep])
  }))
}
rows <- list()
for (s in c("all", "high_purity")) {
  sub <- if (s == "all") ok else ok & !is.na(P) & P >= purity_min
  obs <- scores(G[sub], E[sub])
  nul <- null_scores(matrix(sub, nrow(g), ncol(g), byrow = TRUE))
  rows[[s]] <- data.frame(subset = s, km2 = round(sum(sub) * cell_km2), score = names(obs),
                          observed = round(obs, 3), chance_mean = round(colMeans(nul, na.rm = TRUE), 3),
                          chance_95th = round(apply(nul, 2, quantile, 0.95, na.rm = TRUE), 3),
                          p_value = round((colSums(t(t(nul) >= obs), na.rm = TRUE) + 1) /
                                          (colSums(!is.na(nul)) + 1), 3))
}
met <- do.call(rbind, rows); rownames(met) <- NULL
write.csv(met, file.path(out_dir, "metrics.csv"), row.names = FALSE)
print(met, row.names = FALSE)

# ---- 3. Same scores for the simple methods, at the sample points -------------
# (only fair within one run; in run D the points oversample extremes)
pts <- vect(file.path(run_dir, "patch_centers_clusters.gpkg"))
pe <- extract(esg, project(pts, crs(esg)), ID = FALSE)[, 1]
cols <- grep(paste0("_k", k, "$"), names(pts), value = TRUE)
bl <- do.call(rbind, lapply(cols, function(cn) {
  v <- pts[[cn]][, 1]; keep <- pe %in% real_esg & !is.na(v)
  data.frame(method = sub(paste0("_k", k, "$"), "", cn), n_points = sum(keep),
             t(round(scores(v[keep], pe[keep]), 3)))
}))
bl$method <- sub("^ae$", "autoencoder (k-means)", bl$method)
write.csv(bl, file.path(out_dir, "baselines_at_points.csv"), row.names = FALSE)
print(bl, row.names = FALSE)

# ---- 4. Cross-table, summaries, heatmap --------------------------------------
esg_name <- function(code) paste(leg$group[match(code, leg$code)], leg$name[match(code, leg$code)])
ct <- table(group = G[ok], esg = esg_name(E[ok])) * cell_km2
pct <- round(100 * ct / rowSums(ct), 1)                              # % of each group in each ESG
write.csv(as.data.frame.matrix(round(ct, 1)), file.path(out_dir, "crosstab_km2.csv"))
write.csv(as.data.frame.matrix(pct), file.path(out_dir, "crosstab_pct.csv"))
gs <- data.frame(model_group = rownames(ct), km2 = round(rowSums(ct)),
                 main_esg = colnames(ct)[apply(ct, 1, which.max)],
                 pct_in_main_esg = round(100 * apply(ct, 1, max) / rowSums(ct), 1))
es <- data.frame(esg = colnames(ct), km2 = round(colSums(ct)),
                 main_model_group = rownames(ct)[apply(ct, 2, which.max)],
                 pct_in_main_group = round(100 * apply(ct, 2, max) / colSums(ct), 1))
write.csv(gs, file.path(out_dir, "group_summary.csv"), row.names = FALSE)
write.csv(es, file.path(out_dir, "esg_summary.csv"), row.names = FALSE)

png(file.path(out_dir, "crosstab_heatmap.png"), width = 1600, height = 900, res = 130)
par(mar = c(12, 8, 3, 2))
image(1:ncol(pct), 1:nrow(pct), t(pct), col = hcl.colors(20, "Blues 3", rev = TRUE),
      axes = FALSE, xlab = "", ylab = "", zlim = c(0, 100),
      main = sprintf("Share of each model group in each ESG (%% of group area), k = %d", k))
axis(1, 1:ncol(pct), colnames(pct), las = 2, cex.axis = 0.75)
axis(2, 1:nrow(pct), paste("group", rownames(pct)), las = 1, cex.axis = 0.8)
text(rep(1:ncol(pct), each = nrow(pct)), rep(1:nrow(pct), ncol(pct)), round(pct), cex = 0.65)
invisible(dev.off())

# ---- 5. Agreement map: where the two maps agree and disagree -----------------
main_code <- leg$code[match(sub(" .*", "", gs$main_esg), leg$group)]
pred <- main_code[match(G, as.integer(gs$model_group))]
agree <- ifelse(ok, as.integer(pred == E), NA)
ag <- setValues(g, agree); names(ag) <- "agree"
writeRaster(ag, file.path(out_dir, "agreement_map.tif"), datatype = "INT1U", overwrite = TRUE)
message(sprintf("Agreement map: %.0f%% of compared area matches the group's main ESG.",
                100 * mean(agree, na.rm = TRUE)))
message("Done: ", out_dir)
