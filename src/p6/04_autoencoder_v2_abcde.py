#!/usr/bin/env python3
"""
04_autoencoder_v2.py  (model + clustering + mapping, with the sampling experiments)

WHAT IT DOES
  For each experiment (run) it samples patches from the covariate stack, trains a
  convolutional autoencoder, clusters the 16-number fingerprints for k = 3..20
  (k-means and a Gaussian mixture model), compares them with three simple
  baselines, picks k with a rule fixed in advance, describes each group, and maps
  the groups wall to wall. Every run writes to its own folder:

    <base_dir>/outputs/v3_B_random50k   B  random patches, 32 x 32
    <base_dir>/outputs/v3_C_clhs50k     C  cLHS, quantile strata, 32 x 32
    <base_dir>/outputs/v3_D_clhsEW      D  cLHS, equal-width strata, 32 x 32
    <base_dir>/outputs/v3_E_p16         E  cLHS, quantile strata, 16 x 16  (final model)

  A failed run is logged and the next run still starts. A summary of all runs
  (status, minutes, chosen k) is written to <base_dir>/outputs/experiments_summary.csv.

SETUP (once): conda env create -f environment.yml
  then, every session:  conda activate <env name from environment.yml>

INPUTS: --base_dir (the project folder) must contain these four files from
  02_build_covariate_stack.R. Names are case-sensitive on Linux ("42b", not "42B"):
    covariate_stack_42b.tif, aoi_mask_42b.tif, channel_order.csv, zscore_stats.csv

HOW TO RUN (GPU server)
  1. nvidia-smi                                   (check the GPU is free)
  2. cd <project folder>
     nohup python 04_autoencoder_v2.py --base_dir . > runs.out 2>&1 &
  3. tail -f runs.out                             (Ctrl+C stops watching, not the run)
  4. cp -r outputs ~/ae42b_results_$(date +%F)    (back up results)

CHOOSING RUNS
  --runs B,C,D,E      all four experiments (default)
  --runs E            only the final model
  --runs custom       one run with exactly the settings you give, saved to
                      outputs/<custom_name> (e.g. --runs custom --custom_name test
                      --n_patches 2000 --make_map false for a quick test)

  Each experiment sets only sampling, clhs_strata and patch_size (see EXPERIMENTS).
  Every other setting comes from SETTINGS or the command line and applies to all runs,
  e.g. --k_final 8 or --map_stride 8.

Useful options
  --reuse_model true   skip training and load <run folder>/model_best.pt (to redo
                       clustering or the map with a different rule or stride)
  --k_final 8          force the mapped / profiled k instead of the rule
  --make_map false     skip the wall-to-wall map
  --map_stride 1       full 30 m map (16x the work of the default stride 4)
  --resume true        continue an interrupted training run
  --device cpu         run without a GPU (slow; use small --n_patches)

METHOD NOTES
  * k rule "cluster_jaccard" (default): every group must be reproducible on its own
    (mean bootstrap Jaccard >= 0.75; Hennig 2007) and hold >= 20 patches; the LARGEST
    such k is chosen. --k_rule v2_silhouette restores the earlier rule.
  * cLHS = conditioned Latin hypercube sampling (Minasny & McBratney 2006).
    quantile strata keep the landscape's own proportions; equal_width strata
    oversample extremes (cluster sizes then no longer reflect area).
  * Reflect padding in every convolution (zero padding caused frame artifacts).
  * Per-channel R2 split into TOTAL, BETWEEN-patch and WITHIN-patch parts.
  * Outputs per run: kmeans_selection.png, selected_k.json, cluster_stability.csv,
    groups_allk.tif (one band per k), confusion_k<K>.tif, gmm_allk.tif,
    group_profiles_k<K>.csv, group_means_z_k<K>.png, per_channel_val_r2.csv,
    patch_centers_clusters.gpkg, run_config.json, run_log.txt.
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")                     # draw figures without a screen
import matplotlib.pyplot as plt           # noqa: E402
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from affine import Affine
from matplotlib.ticker import MaxNLocator
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.transform import xy
from rasterio.windows import Window
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Input file names inside base_dir (fixed, lowercase "42b"; written by script 02)
STACK_FILE = "covariate_stack_42b.tif"
MASK_FILE = "aoi_mask_42b.tif"            # 1 = inside MLRA 42B
CHANNEL_FILE = "channel_order.csv"
ZSTATS_FILE = "zscore_stats.csv"

# =============================================================================
# SETTINGS  (edit here, or override any scalar from the command line)
# =============================================================================
SETTINGS = dict(
    # --- files ---
    base_dir=".",             # project folder holding the four input files
    out_root="outputs",       # run folders go here (inside base_dir)
    runs="B,C,D,E",           # experiments to run, in order (see EXPERIMENTS), or "custom"
    custom_name="custom",     # folder name for --runs custom
    # channels where missing = true zero (filled with the z-score of 0). Harmless
    # if the rebuilt stack has no missing cells in these channels.
    zero_fill_channels=["caco3_150"],
    # --- patches & split ---
    patch_size=32,            # 16 or 32 (must be divisible by 8)
    n_patches=50000,
    # "random" = simple random patch centers; "clhs" = conditioned Latin hypercube
    # sample (Minasny & McBratney 2006) that spreads patches across the full range
    # of every covariate, so rare conditions are better represented
    sampling="clhs",
    clhs_pool=200000,         # random candidate positions the cLHS chooses from
    clhs_iter=2000000,        # annealing iterations (more = closer to optimal)
    # "quantile" = classic cLHS: equal-probability strata, reproduces the landscape's
    #   own distribution but with even coverage (no clumps or gaps). Does NOT oversample.
    # "equal_width" = strata of equal width in covariate VALUE (0.5-99.5 percentile
    #   range): spreads patches across the whole range, so rare/extreme conditions get
    #   MORE patches than their area share. Cluster sizes then no longer reflect area.
    clhs_strata="quantile",
    block_size=128,
    val_frac=0.2,
    # --- model & training ---
    latent_dim=16,
    padding_mode="reflect",   # reflect | zeros (v1) | replicate
    batch_size=128,
    lr=1e-3,
    max_epochs=200,
    early_stop_patience=8,
    lr_patience=3,
    lr_factor=0.5,
    num_workers=0,
    resume=False,
    reuse_model=False,        # load out_dir/model_best.pt and skip training
    # --- clustering ---
    k_min=3,
    k_max=20,
    kmeans_n_init=10,
    kmeans_n_init_boot=3,     # n_init for each bootstrap refit
    n_bootstrap=20,
    n_bootstrap_baseline=10,  # bootstrap refits per baseline and k (0 = skip)
    silhouette_sample=5000,
    standardize_latent=True,
    pca_var=0.90,
    # --- Gaussian mixture model (run alongside k-means on the same fingerprints) ---
    run_gmm=True,
    gmm_covariance="full",    # full | diag
    gmm_n_init=3,
    gmm_fit_n=20000,          # fit on at most this many patches (speed); all are labelled
    n_bootstrap_gmm=10,
    gmm_n_init_boot=2,        # starts per bootstrap refit (k-means uses kmeans_n_init_boot)
    gmm_select="stability",   # "stability" (same rule as k-means) or "bic"
    gmm_k_final=0,            # >0 forces the GMM k
    # --- k selection rule (fixed before the run) ---
    # "cluster_jaccard": every group must be reproducible on its own (mean bootstrap
    #   Jaccard >= jaccard_min, Hennig 2007) and hold >= min_cluster_n patches; pick the
    #   LARGEST such k (the most detail that is still stable). Small groups are allowed.
    # "v2_silhouette": the earlier rule (ARI >= stab_min, smallest group >=
    #   min_group_frac, then highest silhouette). Kept for comparison.
    k_rule="cluster_jaccard",
    jaccard_min=0.75,
    min_cluster_n=20,
    stab_min=0.80,
    min_group_frac=0.02,
    k_final=0,                # 0 = use the rule; >0 forces this k
    # --- wall-to-wall map ---
    make_map=True,
    map_stride=4,             # output cell = map_stride x native pixel
    map_strip_rows=64,        # output rows processed per strip (memory control)
    map_batch=2048,           # patches per GPU batch while mapping
    # --- misc ---
    seed=42,
    device="cuda",            # cuda | cpu | auto
    cpu_threads=0,
    n_example_patches=4,
    example_channels=["sl_32", "caco3_30", "prism_ppt", "NDVI_90_IQR"],
)

BASELINES = ("center", "patchmean", "patchmeansd")

# Experiments: each changes only these settings; everything else comes from SETTINGS
# (or the command line). Name -> (output folder, settings it changes).
EXPERIMENTS = {
    "B": ("v3_B_random50k", dict(sampling="random", patch_size=32)),
    "C": ("v3_C_clhs50k", dict(sampling="clhs", clhs_strata="quantile", patch_size=32)),
    "D": ("v3_D_clhsEW", dict(sampling="clhs", clhs_strata="equal_width", patch_size=32)),
    "E": ("v3_E_p16", dict(sampling="clhs", clhs_strata="quantile", patch_size=16)),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in SETTINGS.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"),
                           default=v)
        elif isinstance(v, (int, float, str)):
            p.add_argument(f"--{k}", type=type(v), default=v)
    args = vars(p.parse_args())
    cfg = dict(SETTINGS)
    cfg.update(args)
    return cfg


def get_paths(cfg):
    """All input file locations, derived from base_dir at run time."""
    base = Path(cfg["base_dir"]).expanduser().resolve()
    if not base.is_dir():
        sys.exit(f"Project folder not found: {base} (set --base_dir)")
    paths = dict(base=base, out_root=base / cfg["out_root"], stack=base / STACK_FILE,
                 mask=base / MASK_FILE, channels=base / CHANNEL_FILE,
                 zstats=base / ZSTATS_FILE)
    for key in ("stack", "mask"):
        if not paths[key].exists():
            near = [f.name for f in base.glob("*.tif")
                    if f.name.lower() == paths[key].name.lower()]
            hint = f" Found '{near[0]}': names are case-sensitive, rename it." if near else ""
            sys.exit(f"Missing input: {paths[key]}.{hint}")
    return paths


# =============================================================================
# Utilities
# =============================================================================
def setup_logging(log_file: Path):
    """Log to the screen and to log_file. Called again for each run, so every run
    folder gets its own run_log.txt (earlier file handlers are closed)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ae42b")
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        h.close()
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_nan(a, nodata):
    if nodata is not None and not np.isnan(nodata):
        a[a == nodata] = np.nan
    return a


# =============================================================================
# Data loading (memory-light: never holds the whole stack)
# =============================================================================
def stack_info(path, log):
    with rasterio.open(path) as src:
        info = dict(C=src.count, H=src.height, W=src.width, nodata=src.nodata,
                    transform=src.transform, crs=src.crs,
                    descriptions=list(src.descriptions),
                    compression=str(src.compression), block=src.block_shapes[0])
    C, H, W = info["C"], info["H"], info["W"]
    log.info(f"Stack: {C} bands, {H:,} rows x {W:,} cols, nodata={info['nodata']}, "
             f"compression={info['compression']}, block={info['block']}")
    gb_band = H * W * 4 / 1e9
    log.info(f"One band in memory: {gb_band:.2f} GB (whole stack {C*gb_band:.1f} GB; "
             f"NOT loaded whole). Peak RAM for scanning ~{6*gb_band:.1f} GB")
    return info


def load_mask(path, info, log):
    with rasterio.open(path) as src:
        if (src.height, src.width) != (info["H"], info["W"]):
            raise ValueError(f"Mask shape {(src.height, src.width)} != stack shape "
                             f"{(info['H'], info['W'])}")
        if not np.allclose(tuple(src.transform)[:6], tuple(info["transform"])[:6]):
            raise ValueError("Mask transform does not match the stack transform.")
        m = _to_nan(src.read(1, out_dtype="float32"), src.nodata)
    aoi = np.isfinite(m) & (m == 1)
    t = info["transform"]
    km2 = aoi.sum() * abs(t.a * t.e) / 1e6
    log.info(f"AOI cells (mask == 1): {aoi.sum():,} of {aoi.size:,} "
             f"= {km2:,.0f} km2 (assumes CRS units are metres). Compare this with the "
             "MLRA 42B polygon area.")
    return aoi, km2


def load_channel_names(path, n_bands, descriptions, log):
    p = Path(path)
    if p.exists():
        names = pd.read_csv(p).sort_values("channel")["name"].tolist()
        if len(names) == n_bands:
            return names
        log.warning(f"channel_order has {len(names)} rows but stack has {n_bands} bands.")
    else:
        log.warning(f"{path} not found.")
    log.warning("Falling back to band descriptions for channel names.")
    return [d if d else f"band_{i+1}" for i, d in enumerate(descriptions)]


def load_zstats(path, log):
    p = Path(path)
    if not p.exists():
        log.warning(f"{path} not found; profiles stay in z-score units.")
        return None
    return pd.read_csv(p).set_index("name")


def zero_fill_values(names, cfg, zstats, log):
    """{band index: z-score of raw 0} for channels where missing means 0."""
    targets = [i for i, n in enumerate(names)
               if any(sub in n for sub in cfg["zero_fill_channels"])]
    if not targets or zstats is None:
        return {}
    out = {}
    for t in targets:
        n = names[t]
        if n not in zstats.index:
            log.warning(f"{n} not in zscore_stats; zero-fill skipped."); continue
        mean, sd, tf = zstats.loc[n, ["mean", "sd", "transform"]]
        if str(tf) != "none":
            log.warning(f"{n} has transform '{tf}'; 0 is undefined. Skipped."); continue
        out[t] = float((0.0 - mean) / sd)
        log.info(f"Zero-fill {n}: missing -> z = {out[t]:.3f} (raw value 0)")
    return out


def scan_stack(info, path, aoi, names, fills, out_dir, log):
    """Read one band at a time. Returns a 2-D 'valid' map (all channels usable
    after zero-fill). Reports missing data over the WHOLE extent, the AOI and the
    buffer, and writes a per-pixel count of missing channels (before fill)."""
    C, H, W = info["C"], info["H"], info["W"]
    valid = np.ones((H, W), dtype=bool)
    miss_count = np.zeros((H, W), dtype=np.uint8)
    buf = ~aoi
    target_nan, rows = {}, []
    with rasterio.Env(GDAL_CACHEMAX=256), rasterio.open(path) as src:
        for b in range(C):
            t0 = time.time()
            band = _to_nan(src.read(b + 1, out_dtype="float32"), info["nodata"])
            fin = np.isfinite(band)
            del band
            miss_count += (~fin).astype(np.uint8)
            rows.append(dict(
                name=names[b],
                pct_missing_whole_extent=round(100 * (1 - fin.mean()), 3),
                pct_missing_in_aoi=round(100 * (1 - fin[aoi].mean()), 3),
                pct_missing_outside_aoi=(round(100 * (1 - fin[buf].mean()), 3)
                                       if buf.any() else np.nan),
                zero_filled=b in fills))
            if b in fills:
                target_nan[b] = ~fin
            else:
                valid &= fin
            del fin
            log.info(f"  scanned band {b+1}/{C} ({names[b]}) in {time.time()-t0:.1f}s")
    rep = pd.DataFrame(rows)
    rep.to_csv(out_dir / "missing_by_channel.csv", index=False)
    log.info("Missing data by channel (%):\n" + rep.to_string(index=False))

    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8",
                crs=info["crs"], transform=info["transform"], nodata=255,
                compress="deflate", tiled=True)
    with rasterio.open(out_dir / "missing_channel_count.tif", "w", **prof) as dst:
        dst.write(miss_count, 1)
    del miss_count

    if (rep.pct_missing_in_aoi.max() == 0 and buf.any()
            and rep.pct_missing_outside_aoi.max() > 1):
        log.warning("The AOI has no missing cells in any channel but cells outside it do. "
                    "Check that the mask was built from the MLRA polygon and not from "
                    "data completeness (PS5 problem 1).")

    for t, nan_map in target_nan.items():
        n_nan = int((nan_map & aoi).sum())
        n_fill = int((nan_map & valid & aoi).sum())
        log.info(f"Zero-fill {names[t]}: {n_fill:,} of {n_nan:,} missing AOI cells filled.")
        if n_nan > 0 and n_fill == 0:
            log.warning(f"No {names[t]} cells could be filled: they are missing in ALL "
                        "bands. Fix this in 02_build_covariate_stack.R.")
    log.info(f"AOI cells usable in all {C} channels: {100*valid[aoi].mean():.2f}%")
    return valid


# =============================================================================
# Completeness report and patch sampling
# =============================================================================
def find_candidate_patches(valid, aoi, info, P, B, aoi_km2, out_dir, log):
    """Top-left (row, col) of every eligible, complete patch."""
    H, W = valid.shape
    S = np.zeros((H + 1, W + 1), dtype=np.int32)
    np.cumsum(~valid, axis=0, dtype=np.int32, out=S[1:, 1:])
    np.cumsum(S[1:, 1:], axis=1, dtype=np.int32, out=S[1:, 1:])
    n_bad = S[P:, P:] - S[:-P, P:] - S[P:, :-P] + S[:-P, :-P]
    del S

    h = P // 2
    center_in_aoi = aoi[h:H - P + 1 + h, h:W - P + 1 + h]
    rr, cc = np.arange(H - P + 1), np.arange(W - P + 1)
    block_ok = ((rr % B) <= B - P)[:, None] & ((cc % B) <= B - P)[None, :]
    eligible = center_in_aoi & block_ok
    complete = eligible & (n_bad == 0)
    del n_bad
    n_elig, n_comp = int(eligible.sum()), int(complete.sum())
    pct = 100 * n_comp / max(n_elig, 1)
    log.info(f"Eligible patch positions (center in AOI, inside one block): {n_elig:,}")
    log.info(f"  ...of which fully complete: {n_comp:,} ({pct:.2f}%)")
    if pct < 95:
        log.warning(f"{100-pct:.1f}% of eligible patch positions are incomplete. "
                    "Inspect complete_patch_centers.tif for spatial bias.")

    full = np.zeros((H, W), dtype=np.uint8)
    full[h:H - P + 1 + h, h:W - P + 1 + h] = complete
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8",
                crs=info["crs"], transform=info["transform"], nodata=255,
                compress="deflate", tiled=True)
    with rasterio.open(out_dir / "complete_patch_centers.tif", "w", **prof) as dst:
        dst.write(full, 1)
    del full

    with open(out_dir / "completeness_report.json", "w") as f:
        json.dump(dict(aoi_cells=int(aoi.sum()), aoi_km2=round(float(aoi_km2), 1),
                       pct_aoi_cells_usable=round(100 * float(valid[aoi].mean()), 3),
                       eligible_patch_positions=n_elig, complete_patch_positions=n_comp,
                       pct_eligible_patches_complete=round(pct, 3)), f, indent=2)

    idx = np.flatnonzero(complete)
    ncol = complete.shape[1]
    return idx // ncol, idx % ncol


def clhs_select(rows, cols, cfg, info, path, fills, rng, log, out_dir):
    """Conditioned Latin hypercube sample (continuous part of Minasny & McBratney
    2006) of patch positions. Each covariate's range is cut into N equal-
    probability strata (N = patches wanted), and simulated annealing swaps
    patches until every stratum of every covariate holds about one patch.
    Covariate values are taken at the patch center. The correlation term of the
    original cLHS is omitted for speed."""
    N = cfg["n_patches"]
    P = cfg["patch_size"]; h = P // 2
    pool_n = min(cfg["clhs_pool"], len(rows))
    if pool_n <= N:
        log.warning(f"cLHS pool ({pool_n:,}) is not larger than n_patches ({N:,}); "
                    "using random sampling instead.")
        return rng.choice(len(rows), size=min(N, len(rows)), replace=False)
    pool = rng.choice(len(rows), size=pool_n, replace=False)
    rc, cc = rows[pool] + h, cols[pool] + h
    t0 = time.time()
    V = info["C"]
    vals = np.empty((pool_n, V), dtype=np.float32)
    with rasterio.Env(GDAL_CACHEMAX=256), rasterio.open(path) as src:
        for b in range(V):
            band = _to_nan(src.read(b + 1, out_dtype="float32"), info["nodata"])
            v = band[rc, cc]
            if b in fills:
                v[~np.isfinite(v)] = fills[b]
            vals[:, b] = v
            del band
    log.info(f"cLHS: read covariates at {pool_n:,} candidate centers ({time.time()-t0:.0f}s)")
    # stratum index of every candidate for every covariate (N equal-probability strata)
    B = np.empty((V, pool_n), dtype=np.int32)
    for v in range(V):
        if cfg["clhs_strata"] == "equal_width":
            lo_v, hi_v = np.quantile(vals[:, v], [0.005, 0.995])
            edges = np.linspace(lo_v, hi_v, N + 1)[1:-1]
        else:
            edges = np.quantile(vals[:, v], np.linspace(0, 1, N + 1)[1:-1])
        B[v] = np.searchsorted(edges, vals[:, v], side="right")
    sel = rng.choice(pool_n, size=N, replace=False)
    insel = np.zeros(pool_n, dtype=bool); insel[sel] = True
    unsel = np.flatnonzero(~insel)
    cnt = np.zeros((V, N), dtype=np.int32)
    for v in range(V):
        cnt[v] = np.bincount(B[v, sel], minlength=N)
    obj = int(np.abs(cnt - 1).sum()); obj0 = obj
    vidx = np.arange(V)
    iters = cfg["clhs_iter"]
    T, cool = 1.0, (0.001) ** (1.0 / max(iters, 1))     # temperature 1 -> 0.001
    r_i = rng.integers(0, N, size=iters)
    r_j = rng.integers(0, len(unsel), size=iters)
    r_u = rng.random(iters)
    accepted = 0
    t0 = time.time()
    for it in range(iters):
        i, j = r_i[it], r_j[it]
        a, b = sel[i], unsel[j]
        ba, bb = B[:, a], B[:, b]
        same = ba == bb
        ca, cb = cnt[vidx, ba], cnt[vidx, bb]
        # change in |count - 1| when a leaves stratum ba and b enters stratum bb
        d = (np.abs(ca - 2) - np.abs(ca - 1)) + (np.abs(cb) - np.abs(cb - 1))
        delta = int(d[~same].sum())
        if delta <= 0 or r_u[it] < np.exp(-delta / T):
            cnt[vidx, ba] -= 1; cnt[vidx, bb] += 1
            sel[i], unsel[j] = b, a
            obj += delta; accepted += 1
        T *= cool
        if (it + 1) % 500000 == 0:
            log.info(f"  cLHS iter {it+1:,}/{iters:,}: objective {obj:,} "
                     f"(start {obj0:,}), {time.time()-t0:.0f}s")
    # coverage check: share of patches in the outer 5% tails of each covariate
    # (random sampling gives ~10%; equal_width strata should give clearly more)
    lo, hi = np.quantile(vals, 0.05, axis=0), np.quantile(vals, 0.95, axis=0)
    tails = ((vals[sel] < lo) | (vals[sel] > hi)).mean(axis=0)
    any_tail = ((vals[sel] < lo) | (vals[sel] > hi)).any(axis=1).mean()
    any_tail_pool = ((vals < lo) | (vals > hi)).any(axis=1).mean()
    log.info(f"cLHS ({cfg['clhs_strata']} strata) done: objective {obj0:,} -> {obj:,} "
             f"({accepted:,} swaps accepted). Patches in a covariate's outer 5% tails: "
             f"median {100*np.median(tails):.1f}% per covariate (random ~10%); in ANY "
             f"covariate's tails: {100*any_tail:.1f}% (all candidates: {100*any_tail_pool:.1f}%)")
    pd.DataFrame(dict(rows=rows[pool[sel]], cols=cols[pool[sel]])).to_csv(
        out_dir / "clhs_selected_positions.csv", index=False)
    return pool[sel]


def sample_and_split(rows, cols, cfg, W, rng, log, info=None, path=None, fills=None,
                     out_dir=None):
    N = cfg["n_patches"]
    if len(rows) < N:
        log.warning(f"Only {len(rows):,} complete patches available; using all.")
        N = len(rows)
    if cfg["sampling"] == "clhs" and N < len(rows):
        pick = clhs_select(rows, cols, dict(cfg, n_patches=N), info, path, fills, rng,
                           log, out_dir)
    else:
        pick = rng.choice(len(rows), size=N, replace=False)
    log.info(f"Sampling: {cfg['sampling']} ({len(pick):,} patches)")
    r, c = rows[pick], cols[pick]

    B = cfg["block_size"]
    nbc = int(np.ceil(W / B))
    block_id = (r // B) * nbc + (c // B)
    blocks = np.unique(block_id)
    n_val_blocks = max(1, int(round(cfg["val_frac"] * len(blocks))))
    val_blocks = rng.choice(blocks, size=n_val_blocks, replace=False)
    is_val = np.isin(block_id, val_blocks)
    log.info(f"Patches: {len(r):,} from {len(blocks):,} blocks; "
             f"{n_val_blocks} blocks held out -> {is_val.sum():,} val patches "
             f"({100*is_val.mean():.1f}%)")
    return r, c, block_id, is_val


def extract_patches(path, info, r, c, P, fills, log):
    """Read each patch window straight from disk (in row order for speed)."""
    X = np.empty((len(r), info["C"], P, P), dtype=np.float32)
    order = np.lexsort((c, r))
    t0 = time.time()
    with rasterio.Env(GDAL_CACHEMAX=1024), rasterio.open(path) as src:
        for j, i in enumerate(order):
            w = _to_nan(src.read(window=Window(int(c[i]), int(r[i]), P, P),
                                 out_dtype="float32"), info["nodata"])
            for t, z0 in fills.items():
                w[t][~np.isfinite(w[t])] = z0
            X[i] = w
            if (j + 1) % 2000 == 0:
                log.info(f"  read {j+1:,}/{len(r):,} patches ({time.time()-t0:.0f}s)")
    if not np.isfinite(X).all():
        raise RuntimeError("Non-finite values in extracted patches; check masking.")
    log.info(f"Patch array: {X.nbytes/1e9:.2f} GB")
    return X


# =============================================================================
# Model
# =============================================================================
def build_model(C, latent_dim, P, padding_mode="reflect"):

    def conv(i, o):
        return nn.Conv2d(i, o, 3, padding=1, padding_mode=padding_mode)

    def enc_block(i, o):
        return nn.Sequential(conv(i, o), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True), nn.MaxPool2d(2))

    def dec_block(i, o):
        return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                             conv(i, o), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class ConvAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.s = P // 8
            self.encoder = nn.Sequential(enc_block(C, 32), enc_block(32, 64),
                                         enc_block(64, 128))
            self.fc_enc = nn.Linear(128 * self.s * self.s, latent_dim)
            self.fc_dec = nn.Sequential(nn.Linear(latent_dim, 128 * self.s * self.s),
                                        nn.ReLU(inplace=True))
            self.decoder = nn.Sequential(dec_block(128, 64), dec_block(64, 32),
                                         dec_block(32, 32))
            self.out = conv(32, C)  # linear output (z-scores)

        def encode(self, x):
            return self.fc_enc(self.encoder(x).flatten(1))

        def decode(self, z):
            h = self.fc_dec(z).view(-1, 128, self.s, self.s)
            return self.out(self.decoder(h))

        def forward(self, x):
            return self.decode(self.encode(x))

    return ConvAE()


# =============================================================================
# Training
# =============================================================================
def train(model, X_tr, X_va, cfg, device, out_dir, log):

    pin = device.type == "cuda"
    g = torch.Generator().manual_seed(cfg["seed"])
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=cfg["batch_size"],
                       shuffle=True, generator=g, num_workers=cfg["num_workers"],
                       pin_memory=pin)
    dl_va = DataLoader(TensorDataset(torch.from_numpy(X_va)), batch_size=cfg["batch_size"],
                       shuffle=False, num_workers=cfg["num_workers"], pin_memory=pin)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg["lr_factor"], patience=cfg["lr_patience"])
    loss_fn = torch.nn.MSELoss()

    ckpt_last, ckpt_best = out_dir / "checkpoint_last.pt", out_dir / "model_best.pt"
    history, start_epoch, best, wait = [], 0, np.inf, 0
    if cfg["resume"] and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        history, start_epoch = ck["history"], ck["epoch"] + 1
        best, wait = ck["best"], ck["wait"]
        log.info(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["max_epochs"]):
        t0 = time.time()
        model.train()
        tr_sum, tr_n = 0.0, 0
        for (xb,) in dl_tr:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            tr_sum += loss.item() * len(xb); tr_n += len(xb)

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for (xb,) in dl_va:
                xb = xb.to(device, non_blocking=True)
                va_sum += loss_fn(model(xb), xb).item() * len(xb); va_n += len(xb)

        tr_loss, va_loss = tr_sum / tr_n, va_sum / va_n
        sched.step(va_loss)
        lr_now = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss, lr=lr_now))
        log.info(f"Epoch {epoch:3d} | train {tr_loss:.4f} | val {va_loss:.4f} | "
                 f"lr {lr_now:.2e} | {time.time()-t0:.1f}s")

        if va_loss < best - 1e-6:
            best, wait = va_loss, 0
            torch.save(model.state_dict(), ckpt_best)
        else:
            wait += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), history=history, epoch=epoch,
                        best=best, wait=wait), ckpt_last)
        if wait >= cfg["early_stop_patience"]:
            log.info(f"Early stopping: no val improvement for {wait} epochs.")
            break

    model.load_state_dict(torch.load(ckpt_best, map_location=device))
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    return model, pd.DataFrame(history)


# =============================================================================
# Diagnostics
# =============================================================================
def predict(model, X, device, bs=512, encode_only=False):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(device)
            out.append((model.encode(xb) if encode_only else model(xb)).cpu().numpy())
    return np.concatenate(out)


def per_channel_r2(model, X_va, names, device, out_dir, log):
    """Total, between-patch and within-patch R2 per channel on validation patches.

    total   : 1 - SSE / SST over all pixels (as in v1)
    between : patch means of the reconstruction vs patch means of the original
    within  : deviations from each patch's own mean, reconstruction vs original.
              This is the part a non-spatial (patch-mean) method cannot capture.
    within_var_share : share of the channel's total variance that lies within
              patches. Where this is small (e.g. climate), within R2 is unstable
              and unimportant.
    Note: SSE_total = P*P * SSE_between + SSE_within (exact decomposition)."""
    C = X_va.shape[1]
    A = {k: np.zeros(C) for k in ("sse", "s", "ss", "sse_b", "sm", "ssm",
                                  "sse_w", "sst_w")}
    n_pix, n_p = 0, 0
    for i in range(0, len(X_va), 512):
        xb = X_va[i:i + 512].astype(np.float64)
        rb = predict(model, X_va[i:i + 512], device).astype(np.float64)
        mx, mr = xb.mean(axis=(2, 3)), rb.mean(axis=(2, 3))
        dx, dr = xb - mx[:, :, None, None], rb - mr[:, :, None, None]
        A["sse"] += ((rb - xb) ** 2).sum(axis=(0, 2, 3))
        A["s"] += xb.sum(axis=(0, 2, 3)); A["ss"] += (xb ** 2).sum(axis=(0, 2, 3))
        A["sse_b"] += ((mr - mx) ** 2).sum(axis=0)
        A["sm"] += mx.sum(axis=0); A["ssm"] += (mx ** 2).sum(axis=0)
        A["sse_w"] += ((dr - dx) ** 2).sum(axis=(0, 2, 3))
        A["sst_w"] += (dx ** 2).sum(axis=(0, 2, 3))
        n_pix += xb.shape[0] * xb.shape[2] * xb.shape[3]; n_p += xb.shape[0]
    sst = A["ss"] - A["s"] ** 2 / n_pix
    sst_b = A["ssm"] - A["sm"] ** 2 / n_p

    def r2(sse, sst_):
        return 1 - sse / np.where(sst_ > 0, sst_, np.nan)

    df = pd.DataFrame(dict(
        channel=names,
        r2_total=r2(A["sse"], sst).round(4),
        r2_between=r2(A["sse_b"], sst_b).round(4),
        r2_within=r2(A["sse_w"], A["sst_w"]).round(4),
        within_var_share=(A["sst_w"] / np.where(sst > 0, sst, np.nan)).round(4),
    )).sort_values("r2_within")
    df.to_csv(out_dir / "per_channel_val_r2.csv", index=False)
    log.info("Per-channel validation R2 (lowest within-patch first):\n"
             + df.to_string(index=False))
    tot_w = A["sst_w"].sum()
    log.info(f"Pooled within-patch R2: {1 - A['sse_w'].sum() / tot_w:.3f}; "
             f"within-patch share of total variance: {tot_w / sst.sum():.3f}")
    return df


def plot_losses(hist, out_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist.epoch, hist.train_loss, label="train", color="#0072B2", lw=1.5)
    ax.plot(hist.epoch, hist.val_loss, label="validation", color="#E69F00", lw=1.5)
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (z-score units)"); ax.legend(frameon=False)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / "loss_curves.png", dpi=150); plt.close(fig)


def plot_r2(df, out_dir):
    d = df.reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(d) + 1.2))
    for off, col, lab, colr in ((-0.27, "r2_total", "total", "#0072B2"),
                                (0.0, "r2_between", "between-patch", "#E69F00"),
                                (0.27, "r2_within", "within-patch", "#009E73")):
        ax.barh(y + off, d[col], height=0.25, label=lab, color=colr)
    ax.set_yticks(y); ax.set_yticklabels([c[:28] for c in d.channel], fontsize=7)
    ax.axvline(0, color="k", lw=0.5); ax.axvline(0.5, color="0.6", lw=0.5, ls=":")
    ax.set_xlabel("validation R²"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / "per_channel_val_r2.png", dpi=150)
    plt.close(fig)


def plot_examples(model, X_va, names, cfg, device, rng, out_dir):
    ch = []
    for sub in cfg["example_channels"]:
        hits = [i for i, n in enumerate(names) if sub in n]
        if hits: ch.append(hits[0])
    if not ch: ch = list(range(min(4, len(names))))
    k = min(cfg["n_example_patches"], len(X_va))
    sel = rng.choice(len(X_va), size=k, replace=False)
    rec = predict(model, X_va[sel], device)
    fig, axes = plt.subplots(k, 2 * len(ch), figsize=(2.2 * 2 * len(ch), 2.2 * k),
                             squeeze=False)
    for i in range(k):
        for j, c in enumerate(ch):
            o, r = X_va[sel[i], c], rec[i, c]
            vmin, vmax = min(o.min(), r.min()), max(o.max(), r.max())
            for a, img, lab in ((axes[i, 2*j], o, "orig"), (axes[i, 2*j+1], r, "rebuilt")):
                a.imshow(img, vmin=vmin, vmax=vmax, cmap="viridis"); a.axis("off")
                if i == 0: a.set_title(f"{names[c][:18]}\n{lab}", fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / "reconstruction_examples.png", dpi=150)
    plt.close(fig)


# =============================================================================
# Clustering
# =============================================================================
def baseline_features(X):
    """Non-spatial and simple-texture feature sets for the baselines."""
    P = X.shape[2]
    Xm = X.mean(axis=(2, 3))
    Xsd = X.std(axis=(2, 3))
    return dict(center=X[:, :, P // 2, P // 2],
                patchmean=Xm,
                patchmeansd=np.concatenate([Xm, Xsd], axis=1))


def _jaccard_per_cluster(lab, lab_b, k):
    """For each original cluster: best Jaccard overlap with any bootstrap cluster."""
    kb = int(lab_b.max()) + 1
    ct = np.zeros((k, kb), dtype=np.int64)
    np.add.at(ct, (lab, lab_b), 1)
    n_i, n_j = ct.sum(1, keepdims=True), ct.sum(0, keepdims=True)
    J = ct / np.maximum(n_i + n_j - ct, 1)
    return J.max(axis=1)


def _stability(F, lab, k, nboot, seed, rng, fit_predict, n_fit=None):
    """Bootstrap stability. fit_predict(F_resample, seed) -> labels for ALL of F.
    Returns overall ARI (mean, sd) and each cluster's mean Jaccard (Hennig 2007)."""
    aris, jac = [], []
    n = len(F) if n_fit is None else min(n_fit, len(F))
    for b in range(nboot):
        bi = rng.choice(len(F), size=n, replace=True)
        lb = fit_predict(F[bi], seed + b + 1)
        aris.append(adjusted_rand_score(lab, lb))
        jac.append(_jaccard_per_cluster(lab, lb, k))
    if not aris:
        return np.nan, np.nan, np.full(k, np.nan)
    return np.mean(aris), np.std(aris), np.mean(jac, axis=0)


def cluster_sweep(Z, feats, cfg, out_dir, log):
    """k-means and a Gaussian mixture model on the AE fingerprints, and k-means on
    each baseline, for k = k_min..k_max. Silhouettes are each measured in their
    own space and are NOT comparable across methods; compare methods by ARI and
    stability instead."""

    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    N = len(Z)
    scaler = StandardScaler(with_mean=True, with_std=cfg["standardize_latent"]).fit(Z)
    Zs = scaler.transform(Z)

    spaces = {}
    for b in BASELINES:
        F = feats[b]
        if b != "center":  # patch means/SDs have unequal variances; rescale
            F = StandardScaler().fit_transform(F)
        pca = PCA(n_components=cfg["pca_var"], svd_solver="full", random_state=seed)
        spaces[b] = pca.fit_transform(F)
        log.info(f"Baseline '{b}': {F.shape[1]} features -> {pca.n_components_} PCs "
                 f"({100*pca.explained_variance_ratio_.sum():.1f}% of variance)")
    ss = min(cfg["silhouette_sample"], N)

    def gmm_fit(Fb, k, sd, n_init):
        return GaussianMixture(n_components=k, covariance_type=cfg["gmm_covariance"],
                               n_init=n_init, reg_covar=1e-4, random_state=sd).fit(Fb)

    rows, stab_rows = [], []
    ae_labels, base_labels, ae_models = {}, {b: {} for b in BASELINES}, {}
    gmm_labels, gmm_models, gmm_maxprob = {}, {}, {}
    fit_idx = (rng.choice(N, size=cfg["gmm_fit_n"], replace=False)
               if N > cfg["gmm_fit_n"] else np.arange(N))
    for k in range(cfg["k_min"], cfg["k_max"] + 1):
        t0 = time.time()
        # ---- k-means on fingerprints ----
        km = KMeans(n_clusters=k, n_init=cfg["kmeans_n_init"], random_state=seed).fit(Zs)
        lab = km.labels_
        sizes = np.bincount(lab, minlength=k)
        fp = lambda Fb, sd, k=k: KMeans(n_clusters=k, n_init=cfg["kmeans_n_init_boot"],
                                        random_state=sd).fit(Fb).predict(Zs)
        st_m, st_sd, jac = _stability(Zs, lab, k, cfg["n_bootstrap"], seed, rng, fp)
        for g in range(k):
            stab_rows.append(dict(method="kmeans", k=k, cluster=g, n_patches=int(sizes[g]),
                                  pct_patches=round(100 * sizes[g] / N, 2),
                                  jaccard=round(float(jac[g]), 3)))
        row = dict(k=k, ae_inertia=km.inertia_,
                   ae_silhouette=silhouette_score(Zs, lab, sample_size=ss,
                                                  random_state=seed),
                   ae_stability_ari_mean=st_m, ae_stability_ari_sd=st_sd,
                   ae_min_jaccard=float(np.min(jac)),
                   ae_n_unstable=int((jac < cfg["jaccard_min"]).sum()),
                   ae_min_cluster_size=int(sizes.min()),
                   ae_min_cluster_frac=sizes.min() / N,
                   ae_max_cluster_size=int(sizes.max()))
        # ---- Gaussian mixture on fingerprints ----
        if cfg["run_gmm"]:
            gm = gmm_fit(Zs[fit_idx], k, seed, cfg["gmm_n_init"])
            prob = gm.predict_proba(Zs)
            glab = prob.argmax(1)
            gs = np.bincount(glab, minlength=k)
            gfp = lambda Fb, sd, k=k: gmm_fit(Fb, k, sd, cfg["gmm_n_init_boot"]).predict(Zs)
            g_m, g_sd, gjac = _stability(Zs, glab, k, cfg["n_bootstrap_gmm"], seed, rng,
                                         gfp, n_fit=cfg["gmm_fit_n"])
            for g in range(k):
                stab_rows.append(dict(method="gmm", k=k, cluster=g, n_patches=int(gs[g]),
                                      pct_patches=round(100 * gs[g] / N, 2),
                                      jaccard=round(float(gjac[g]), 3)))
            n_used = int((gs > 0).sum())
            row.update(gmm_bic=gm.bic(Zs[fit_idx]), gmm_aic=gm.aic(Zs[fit_idx]),
                       gmm_silhouette=(silhouette_score(Zs, glab, sample_size=ss,
                                                        random_state=seed)
                                       if n_used > 1 else np.nan),
                       gmm_stability_ari_mean=g_m, gmm_stability_ari_sd=g_sd,
                       gmm_min_jaccard=float(np.min(gjac)),
                       gmm_n_unstable=int((gjac < cfg["jaccard_min"]).sum()),
                       gmm_min_cluster_size=int(gs.min()),
                       gmm_min_cluster_frac=gs.min() / N,
                       gmm_n_empty=int((gs == 0).sum()),
                       gmm_mean_max_prob=float(prob.max(1).mean()),
                       ari_gmm_vs_kmeans=adjusted_rand_score(lab, glab))
            gmm_labels[k], gmm_models[k], gmm_maxprob[k] = glab, gm, prob.max(1)
        # ---- baselines (k-means) ----
        for b in BASELINES:
            F = spaces[b]
            kmb = KMeans(n_clusters=k, n_init=cfg["kmeans_n_init"],
                         random_state=seed).fit(F)
            bl = kmb.labels_
            bfp = lambda Fb, sd, k=k, F=F: KMeans(n_clusters=k, n_init=cfg["kmeans_n_init_boot"],
                                                  random_state=sd).fit(Fb).predict(F)
            bm, bsd, bjac = _stability(F, bl, k, cfg["n_bootstrap_baseline"], seed, rng, bfp)
            row.update({f"{b}_silhouette": silhouette_score(F, bl, sample_size=ss,
                                                            random_state=seed),
                        f"{b}_stability_ari_mean": bm, f"{b}_stability_ari_sd": bsd,
                        f"{b}_min_jaccard": float(np.nanmin(bjac)) if len(bjac) else np.nan,
                        f"{b}_min_cluster_frac": np.bincount(bl).min() / N,
                        f"ari_ae_vs_{b}": adjusted_rand_score(lab, bl)})
            base_labels[b][k] = bl
        rows.append(row)
        ae_labels[k], ae_models[k] = lab, km
        msg = (f"k={k:2d} | k-means: sil {row['ae_silhouette']:.3f}, ARI-stab {st_m:.2f}, "
               f"min Jaccard {row['ae_min_jaccard']:.2f}, smallest {sizes.min()} patches")
        if cfg["run_gmm"]:
            msg += (f" | GMM: min Jaccard {row['gmm_min_jaccard']:.2f}, smallest "
                    f"{row['gmm_min_cluster_size']}, BIC {row['gmm_bic']:.0f}, "
                    f"ARI vs k-means {row['ari_gmm_vs_kmeans']:.2f}")
        log.info(msg + f" | {time.time()-t0:.0f}s")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "kmeans_metrics.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(out_dir / "cluster_stability.csv", index=False)
    gmm = dict(labels=gmm_labels, models=gmm_models, maxprob=gmm_maxprob)
    return df, ae_labels, base_labels, ae_models, scaler, gmm


def _rule_pick(df, cfg, prefix):
    """Apply the k rule to one method (prefix 'ae' = k-means, 'gmm' = GMM)."""
    note = ""
    if cfg["k_rule"] == "v2_silhouette":
        ok = ((df[f"{prefix}_stability_ari_mean"] >= cfg["stab_min"]) &
              (df[f"{prefix}_min_cluster_frac"] >= cfg["min_group_frac"]))
        elig = df[ok]
        if len(elig):
            k = int(elig.loc[elig[f"{prefix}_silhouette"].idxmax(), "k"])
        else:
            k = int(df.loc[df[f"{prefix}_stability_ari_mean"].idxmax(), "k"]); note = "no k eligible"
        rule = (f"mean bootstrap ARI >= {cfg['stab_min']} and smallest group >= "
                f"{cfg['min_group_frac']:.0%}; then highest silhouette")
    else:
        ok = ((df[f"{prefix}_min_jaccard"] >= cfg["jaccard_min"]) &
              (df[f"{prefix}_min_cluster_size"] >= cfg["min_cluster_n"]))
        elig = df[ok]
        if prefix == "gmm" and cfg["gmm_select"] == "bic" and len(elig):
            k = int(elig.loc[elig["gmm_bic"].idxmin(), "k"])
            rule = (f"every group Jaccard >= {cfg['jaccard_min']} and >= "
                    f"{cfg['min_cluster_n']} patches; then lowest BIC")
        else:
            rule = (f"every group reproducible (bootstrap Jaccard >= {cfg['jaccard_min']}) "
                    f"and >= {cfg['min_cluster_n']} patches; then the LARGEST such k")
            if len(elig):
                k = int(elig.k.max())
            else:
                k = int(df.loc[df[f"{prefix}_min_jaccard"].idxmax(), "k"])
                note = "no k had all groups stable; picked the k with the best weakest group"
    return k, [int(x) for x in elig.k], rule, note


def select_k(df, cfg, out_dir, log):
    """Pre-registered rule (see k_rule in SETTINGS), applied to k-means and GMM."""
    for kf in (cfg["k_final"], cfg["gmm_k_final"]):
        if kf > 0 and kf not in df.k.values:
            raise ValueError(f"forced k={kf} is outside k_min..k_max.")
    out = {}
    methods = [("kmeans", "ae", "k_final")] + ([("gmm", "gmm", "gmm_k_final")]
                                                if cfg["run_gmm"] else [])
    for name, prefix, fkey in methods:
        k_rule, elig, rule, note = _rule_pick(df, cfg, prefix)
        k_sel = int(cfg[fkey]) if cfg[fkey] > 0 else k_rule
        out[name] = dict(rule=rule, rule_name=cfg["k_rule"], eligible_k=elig, k_rule=k_rule,
                         k_override=int(cfg[fkey]) or None, k_selected=k_sel, note=note)
        log.info(f"k selection ({name}): eligible {elig} -> rule picks k={k_rule}"
                 + (f"; OVERRIDDEN to k={k_sel}" if cfg[fkey] > 0 else "")
                 + (f". NOTE: {note}" if note else ""))
    with open(out_dir / "selected_k.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def plot_kmeans(df, cfg, sel, out_dir):
    cols = {"center": "#E69F00", "patchmean": "#009E73", "patchmeansd": "#CC79A7"}
    labs = {"center": "center pixel", "patchmean": "patch mean",
            "patchmeansd": "patch mean + SD"}
    KM, GM = "#0072B2", "#D55E00"
    gmm = cfg["run_gmm"] and "gmm_min_jaccard" in df
    fig, ax = plt.subplots(2, 4, figsize=(18, 7.5))
    ax = ax.ravel()
    sk = sel["kmeans"]

    def mark(a):
        for k in sk["eligible_k"]:
            a.axvspan(k - 0.4, k + 0.4, color="0.92", zorder=0)
        a.axvline(sk["k_selected"], color=KM, lw=1, ls="--", zorder=0)
        if gmm:
            a.axvline(sel["gmm"]["k_selected"], color=GM, lw=1, ls=":", zorder=0)

    ax[0].plot(df.k, df.ae_inertia, "o-", color=KM); ax[0].set_title("Elbow (k-means inertia)")
    ax[1].plot(df.k, df.ae_silhouette, "o-", color=KM, label="k-means")
    if gmm: ax[1].plot(df.k, df.gmm_silhouette, "s-", ms=4, color=GM, label="GMM")
    ax[1].set_title("Silhouette (fingerprint space)"); ax[1].legend(frameon=False, fontsize=7)
    ax[2].plot(df.k, df.ae_min_jaccard, "o-", color=KM, label="k-means")
    if gmm: ax[2].plot(df.k, df.gmm_min_jaccard, "s-", ms=4, color=GM, label="GMM")
    ax[2].axhline(cfg["jaccard_min"], color="0.5", lw=0.8, ls=":")
    ax[2].set_ylim(0, 1.02)
    ax[2].set_title("Least stable group (bootstrap Jaccard)"); ax[2].legend(frameon=False, fontsize=7)
    ax[3].plot(df.k, df.ae_min_cluster_size, "o-", color=KM, label="k-means")
    if gmm: ax[3].plot(df.k, df.gmm_min_cluster_size.clip(lower=0.5), "s-", ms=4, color=GM, label="GMM")
    ax[3].axhline(cfg["min_cluster_n"], color="0.5", lw=0.8, ls=":")
    ax[3].set_yscale("log"); ax[3].set_title("Smallest group (patches, log scale)")
    ax[3].legend(frameon=False, fontsize=7)
    ax[4].errorbar(df.k, df.ae_stability_ari_mean, yerr=df.ae_stability_ari_sd, fmt="o-",
                   color=KM, label="k-means (AE)")
    for b in BASELINES:
        ax[4].plot(df.k, df[f"{b}_stability_ari_mean"], "s--", ms=4, lw=1,
                   color=cols[b], label=labs[b])
    ax[4].set_title("Overall stability (mean ARI)"); ax[4].legend(frameon=False, fontsize=7)
    for b in BASELINES:
        ax[5].plot(df.k, df[f"ari_ae_vs_{b}"], "s-", ms=4, color=cols[b], label=labs[b])
    if gmm: ax[5].plot(df.k, df.ari_gmm_vs_kmeans, "o-", color=GM, label="GMM vs k-means")
    ax[5].set_ylim(0, 1); ax[5].legend(frameon=False, fontsize=7)
    ax[5].set_title("Agreement with AE k-means (ARI)")
    if gmm:
        ax[6].plot(df.k, df.gmm_bic, "s-", ms=4, color=GM)
        ax[6].set_title("GMM BIC (lower = better fit)")
    else:
        ax[6].axis("off")
    ax[7].axis("off")
    txt = "k selection rule (fixed before run)\n\n" + sk["rule"].replace("; ", ";\n") + "\n\n"
    txt += f"k-means: eligible {sk['eligible_k'] or 'none'}\n  -> k = {sk['k_selected']}"
    txt += (" (forced)" if sk["k_override"] else "") + "\n"
    if gmm:
        sg = sel["gmm"]
        txt += f"GMM: eligible {sg['eligible_k'] or 'none'}\n  -> k = {sg['k_selected']}"
        txt += (" (forced)" if sg["k_override"] else "") + "\n"
    txt += "\nShaded = k-means eligible k\nblue dashed = k-means k\norange dotted = GMM k"
    ax[7].text(0, 0.98, txt, va="top", fontsize=8)
    for a in ax[:7]:
        a.set_xlabel("k"); mark(a); a.xaxis.set_major_locator(MaxNLocator(integer=True))
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / "kmeans_selection.png", dpi=150)
    plt.close(fig)


# =============================================================================
# Group profiles (step 7)
# =============================================================================
def backtransform(z, name, zstats):
    """z-score -> raw units. Undoes log10 (with an 'offset' column if present:
    raw = 10**v - offset). Returns (values, unit_flag)."""
    if zstats is None or name not in zstats.index:
        return z, "z"
    row = zstats.loc[name]
    v = z * row["sd"] + row["mean"]
    tf = str(row.get("transform", "none")).lower()
    if tf.startswith("log10"):
        off = float(row["offset"]) if "offset" in row.index and pd.notna(row["offset"]) else 0.0
        v = 10 ** v - off
        return v, "raw (log10 undone)"
    if tf == "none":
        return v, "raw"
    return v, f"transformed ({tf})"


def group_profiles(labels, k, feats, names, zstats, out_dir, log, tag=""):
    """Quantiles (not means) are back-transformed, because quantiles survive a
    monotonic transform and means of log10 values do not."""
    Xc, Xm = feats["center"], feats["patchmean"]
    rows = []
    qs = (5, 25, 50, 75, 95)
    for g in range(k):
        sel = labels == g
        for j, n in enumerate(names):
            q = np.percentile(Xc[sel, j], qs)
            qr, unit = backtransform(q, n, zstats)
            rows.append(dict(group=g, n_patches=int(sel.sum()), channel=n, units=unit,
                             **{f"p{p:02d}": float(v) for p, v in zip(qs, qr)},
                             center_mean_z=float(Xc[sel, j].mean()),
                             patchmean_mean_z=float(Xm[sel, j].mean())))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"group_profiles{tag}_k{k}.csv", index=False)
    wide = df.pivot(index="channel", columns="group", values="p50").loc[names]
    wide.to_csv(out_dir / f"group_medians{tag}_k{k}.csv")
    if any(u.startswith("z") or u.startswith("transformed") for u in df.units.unique()):
        log.warning("Some channels could not be back-transformed (no zscore_stats row or "
                    "unknown transform); they are left in z or transformed units.")
    log.warning("Back-transform assumes log10 layers were log10(x) (or log10(x + offset) "
                "if zscore_stats has an 'offset' column). Check this matches "
                "02_build_covariate_stack.R.")

    M = df.pivot(index="group", columns="channel", values="patchmean_mean_z")[names]
    sizes = df.groupby("group").n_patches.first()
    fig, ax = plt.subplots(figsize=(0.45 * len(names) + 2.5, 0.4 * k + 2))
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n[:20] for n in names], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"group {g} (n={sizes[g]})" for g in range(k)], fontsize=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("mean patch-mean z-score")
    ax.set_title(f"Group profiles{(' (' + tag.strip('_') + ')') if tag else ''}, k = {k}")
    fig.tight_layout(); fig.savefig(out_dir / f"group_means_z{tag}_k{k}.png", dpi=150)
    plt.close(fig)
    log.info(f"Wrote group profiles{tag} for k={k}")
    return df


# =============================================================================
# Wall-to-wall map (step 6)
# =============================================================================
def make_map(model, scaler, ae_models, k_sel, cfg, paths, info, fills, device,
             out_dir, log, gmm_models=None, gmm_k=None):
    """Encode a patch centred on every map cell inside the AOI (cell = map_stride
    native pixels) and assign it to the nearest centroid for every k."""

    P, s = cfg["patch_size"], cfg["map_stride"]
    h = P // 2
    C, H, W = info["C"], info["H"], info["W"]
    nr, nc = (H - P) // s + 1, (W - P) // s + 1
    off = h - s // 2
    tr = info["transform"] * Affine.translation(off, off) * Affine.scale(s)
    Ks = sorted(ae_models)
    mu = scaler.mean_.astype(np.float32)
    sd = (scaler.scale_ if scaler.scale_ is not None else np.ones_like(mu)).astype(np.float32)
    log.info(f"Map grid {nr:,} x {nc:,} cells at stride {s} "
             f"(~{abs(tr.a):.0f} m cells); k = {Ks[0]}..{Ks[-1]}; selected k = {k_sel}")

    base = dict(driver="GTiff", height=nr, width=nc, crs=info["crs"], transform=tr,
                compress="deflate", tiled=True, blockxsize=256, blockysize=256,
                BIGTIFF="IF_SAFER")
    p_lab = dict(base, count=len(Ks), dtype="int16", nodata=-1)
    p_ci = dict(base, count=1, dtype="float32", nodata=np.nan)
    f_lab, f_ci = out_dir / "groups_allk.tif", out_dir / f"confusion_k{k_sel}.tif"
    cent = {k: torch.from_numpy(ae_models[k].cluster_centers_.astype(np.float32)).to(device)
            for k in Ks}
    use_gmm = bool(gmm_models)
    model.eval()
    t0, n_done = time.time(), 0
    with ExitStack() as es:
        es.enter_context(rasterio.Env(GDAL_CACHEMAX=512))
        src = es.enter_context(rasterio.open(paths["stack"]))
        msrc = es.enter_context(rasterio.open(paths["mask"]))
        dlab = es.enter_context(rasterio.open(f_lab, "w", **p_lab))
        dci = es.enter_context(rasterio.open(f_ci, "w", **p_ci))
        if use_gmm:
            Kg = sorted(gmm_models)
            f_glab = out_dir / "gmm_allk.tif"
            f_gp = out_dir / f"gmm_maxprob_k{gmm_k}.tif"
            dglab = es.enter_context(rasterio.open(f_glab, "w", **dict(p_lab, count=len(Kg))))
            dgp = es.enter_context(rasterio.open(f_gp, "w", **p_ci))
            for i, k in enumerate(Kg):
                dglab.set_band_description(i + 1, f"k{k}")
            dgp.set_band_description(1, f"gmm_max_membership_k{gmm_k}")
        for i, k in enumerate(Ks):
            dlab.set_band_description(i + 1, f"k{k}")
        dci.set_band_description(1, f"confusion_index_k{k_sel}")
        for i0 in range(0, nr, cfg["map_strip_rows"]):
            i1 = min(nr, i0 + cfg["map_strip_rows"])
            r0, R = i0 * s, (i1 - 1 - i0) * s + P
            win = Window(0, r0, W, R)
            a = _to_nan(src.read(window=win, out_dtype="float32"), info["nodata"])
            for t, z0 in fills.items():
                a[t][~np.isfinite(a[t])] = z0
            m = _to_nan(msrc.read(1, window=win, out_dtype="float32"), msrc.nodata)
            bad = ~np.isfinite(a).all(axis=0)
            S = np.zeros((R + 1, W + 1), dtype=np.int32)
            S[1:, 1:] = np.cumsum(np.cumsum(bad, axis=0, dtype=np.int32), axis=1)
            nb = (S[P:, P:] - S[:-P, P:] - S[P:, :-P] + S[:-P, :-P])[::s, ::s][:i1 - i0, :nc]
            cin = (m[h::s, h::s] == 1)[:i1 - i0, :nc]
            ii, jj = np.nonzero((nb == 0) & cin)

            lab_out = np.full((len(Ks), i1 - i0, nc), -1, dtype=np.int16)
            ci_out = np.full((i1 - i0, nc), np.nan, dtype=np.float32)
            if use_gmm:
                glab_out = np.full((len(Kg), i1 - i0, nc), -1, dtype=np.int16)
                gp_out = np.full((i1 - i0, nc), np.nan, dtype=np.float32)
            if len(ii):
                sw = sliding_window_view(a, (P, P), axis=(1, 2))  # view, no copy
                for b0 in range(0, len(ii), cfg["map_batch"]):
                    bi, bj = ii[b0:b0 + cfg["map_batch"]], jj[b0:b0 + cfg["map_batch"]]
                    xb = np.ascontiguousarray(sw[:, bi * s, bj * s].transpose(1, 0, 2, 3))
                    with torch.no_grad():
                        z = model.encode(torch.from_numpy(xb).to(device))
                        z = (z - torch.from_numpy(mu).to(device)) / torch.from_numpy(sd).to(device)
                        for kk, k in enumerate(Ks):
                            d = torch.cdist(z, cent[k])
                            lab_out[kk, bi, bj] = d.argmin(1).cpu().numpy().astype(np.int16)
                            if k == k_sel:
                                two = torch.topk(d, 2, dim=1, largest=False).values
                                ci_out[bi, bj] = (two[:, 0] / two[:, 1].clamp_min(1e-12)
                                                  ).cpu().numpy()
                        if use_gmm:
                            zn = z.cpu().numpy().astype(np.float64)
                            for kk, k in enumerate(Kg):
                                pr = gmm_models[k].predict_proba(zn)
                                glab_out[kk, bi, bj] = pr.argmax(1).astype(np.int16)
                                if k == gmm_k:
                                    gp_out[bi, bj] = pr.max(1)
                n_done += len(ii)
            ow = Window(0, i0, nc, i1 - i0)
            dlab.write(lab_out, window=ow)
            dci.write(ci_out, 1, window=ow)
            if use_gmm:
                dglab.write(glab_out, window=ow)
                dgp.write(gp_out, 1, window=ow)
            el = time.time() - t0
            log.info(f"  map rows {i1:,}/{nr:,} | {n_done:,} cells | {el/60:.1f} min | "
                     f"ETA {el/i1*(nr-i1)/60:.1f} min")
    log.info(f"Wrote {f_lab.name} ({len(Ks)} bands) and {f_ci.name}"
             + (f"; {f_glab.name} and {f_gp.name}" if use_gmm else "")
             + f"; {n_done:,} mapped cells in {(time.time()-t0)/60:.1f} min")
    return f_lab


def check_map(f_lab, r, c, ae_labels, k_sel, cfg, log, name="k-means"):
    """Map labels vs sample labels at patches whose top-left falls on the map grid."""
    s = cfg["map_stride"]
    on = (r % s == 0) & (c % s == 0)
    if not on.any():
        log.info("Map check: no sampled patch falls on the map grid; skipped."); return
    with rasterio.open(f_lab) as src:
        band = [d for d in src.descriptions].index(f"k{k_sel}") + 1
        m = src.read(band)
    got = m[r[on] // s, c[on] // s]
    agree = np.mean(got == ae_labels[k_sel][on])
    log.info(f"Map check ({name}): {on.sum()} sampled patches on the map grid; "
             f"{100*agree:.2f}% have the same group in the map (expect ~100%).")
    if agree < 0.98:
        log.warning("Map labels disagree with sample labels; check the mapping code.")


def export_points(r, c, P, block_id, is_val, ae_labels, base_labels,
                  transform, crs, out_dir, log, gmm_labels=None):
    h = P // 2
    xs, ys = xy(transform, r + h, c + h, offset="center")
    data = dict(row=r + h, col=c + h, block_id=block_id,
                split=np.where(is_val, "val", "train"))
    for k in ae_labels:
        data[f"ae_k{k}"] = ae_labels[k]
        for b in BASELINES:
            data[f"{b}_k{k}"] = base_labels[b][k]
        if gmm_labels:
            data[f"gmm_k{k}"] = gmm_labels[k]
    gdf = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(xs, ys),
                           crs=crs.to_wkt() if crs else None)
    gdf.to_file(out_dir / "patch_centers_clusters.gpkg", driver="GPKG")
    log.info(f"Wrote {len(gdf):,} points to patch_centers_clusters.gpkg")


# =============================================================================
# One run
# =============================================================================
def get_device(cfg, log):
    want = cfg["device"].lower()
    if want == "cuda" and not torch.cuda.is_available():
        log.warning("--device cuda requested but no GPU is available; using CPU.")
    use_cuda = want in ("cuda", "auto") and torch.cuda.is_available()
    if use_cuda:
        log.info(f"Device: GPU ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")
    n = cfg["cpu_threads"] or os.cpu_count() or 1
    torch.set_num_threads(n)
    log.info(f"Device: CPU, {n} threads")
    return torch.device("cpu")


def run_one(cfg, paths, out_dir, log):
    """Everything for one experiment, written to out_dir. Returns the selected k's."""
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = get_device(cfg, log)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(dict(cfg, out_dir=str(out_dir),
                       resolved_paths={k: str(v) for k, v in paths.items()}), f, indent=2)

    P, B = cfg["patch_size"], cfg["block_size"]
    if P % 8 or P > B:
        raise ValueError("patch_size must be divisible by 8 and <= block_size.")

    # --- data (memory-light) ---
    t_all = time.time()
    path = paths["stack"]
    info = stack_info(path, log)
    C, W = info["C"], info["W"]
    names = load_channel_names(paths["channels"], C, info["descriptions"], log)
    zstats = load_zstats(paths["zstats"], log)
    aoi, aoi_km2 = load_mask(paths["mask"], info, log)
    fills = zero_fill_values(names, cfg, zstats, log)
    valid = scan_stack(info, path, aoi, names, fills, out_dir, log)
    rows, cols = find_candidate_patches(valid, aoi, info, P, B, aoi_km2, out_dir, log)
    del valid, aoi
    if len(rows) == 0:
        raise RuntimeError("No complete patches found. See completeness_report.json.")
    r, c, block_id, is_val = sample_and_split(rows, cols, cfg, W, rng, log, info,
                                               path, fills, out_dir)
    del rows, cols
    X = extract_patches(path, info, r, c, P, fills, log)
    X_tr, X_va = X[~is_val], X[is_val]
    log.info(f"Data preparation took {(time.time()-t_all)/60:.1f} min")

    # --- model ---
    model = build_model(C, cfg["latent_dim"], P, cfg["padding_mode"]).to(device)
    log.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,} "
             f"(padding_mode={cfg['padding_mode']})")
    best = out_dir / "model_best.pt"
    if cfg["reuse_model"] and best.exists():
        try:
            model.load_state_dict(torch.load(best, map_location=device))
        except RuntimeError as e:
            raise RuntimeError(
                f"--reuse_model: {best} does not fit the current settings. It was trained "
                "with a different patch_size, latent_dim or number of channels (e.g. the "
                "stack was rebuilt). Retrain instead (drop --reuse_model).\n" + str(e)[:300])
        log.info(f"Reusing {best}; training skipped.")
    else:
        if cfg["reuse_model"]:
            log.warning(f"--reuse_model set but {best} not found; training.")
        model, hist = train(model, X_tr, X_va, cfg, device, out_dir, log)
        plot_losses(hist, out_dir)

    # --- diagnostics ---
    r2 = per_channel_r2(model, X_va, names, device, out_dir, log)
    plot_r2(r2, out_dir)
    plot_examples(model, X_va, names, cfg, device, rng, out_dir)

    # --- fingerprints, clustering, k selection ---
    Z = predict(model, X, device, encode_only=True)
    feats = baseline_features(X)
    np.savez_compressed(out_dir / "fingerprints.npz", Z=Z, center_values=feats["center"],
                        patch_means=feats["patchmean"], row=r + P // 2, col=c + P // 2,
                        is_val=is_val, block_id=block_id, channel_names=np.array(names))
    t0 = time.time()
    df, ae_labels, base_labels, ae_models, scaler, gmm = cluster_sweep(Z, feats, cfg,
                                                                       out_dir, log)
    log.info(f"Clustering sweep took {(time.time()-t0)/60:.1f} min")
    sel = select_k(df, cfg, out_dir, log)
    k_sel = sel["kmeans"]["k_selected"]
    gmm_k = sel["gmm"]["k_selected"] if cfg["run_gmm"] else None
    plot_kmeans(df, cfg, sel, out_dir)
    export_points(r, c, P, block_id, is_val, ae_labels, base_labels,
                  info["transform"], info["crs"], out_dir, log,
                  gmm_labels=gmm["labels"] if cfg["run_gmm"] else None)

    # --- group profiles ---
    group_profiles(ae_labels[k_sel], k_sel, feats, names, zstats, out_dir, log)
    if cfg["run_gmm"]:
        group_profiles(gmm["labels"][gmm_k], gmm_k, feats, names, zstats, out_dir, log,
                       tag="_gmm")

    # --- wall-to-wall map ---
    del X, X_tr, X_va
    if cfg["make_map"]:
        f_lab = make_map(model, scaler, ae_models, k_sel, cfg, paths, info, fills,
                         device, out_dir, log,
                         gmm_models=gmm["models"] if cfg["run_gmm"] else None, gmm_k=gmm_k)
        check_map(f_lab, r, c, ae_labels, k_sel, cfg, log)
        if cfg["run_gmm"]:
            check_map(out_dir / "gmm_allk.tif", r, c, gmm["labels"], gmm_k, cfg, log,
                      name="GMM")
    log.info(f"Done. Run time {(time.time()-t_all)/60:.1f} min")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return sel


def plan_runs(cfg):
    """List of (label, output folder name, settings for that run)."""
    labels = [x.strip() for x in cfg["runs"].replace(" ", ",").split(",") if x.strip()]
    plan = []
    for lab in labels:
        if lab.lower() == "custom":
            plan.append(("custom", cfg["custom_name"], dict(cfg)))
        elif lab.upper() in EXPERIMENTS:
            folder, changes = EXPERIMENTS[lab.upper()]
            plan.append((lab.upper(), folder, dict(cfg, **changes)))
        else:
            sys.exit(f"Unknown run '{lab}'. Use any of {', '.join(EXPERIMENTS)} or custom.")
    if not plan:
        sys.exit("No runs selected (--runs).")
    return plan


# =============================================================================
# Main
# =============================================================================
def main():
    cfg = parse_args()
    paths = get_paths(cfg)
    out_root = paths["out_root"]
    log = setup_logging(out_root / "experiments_log.txt")
    plan = plan_runs(cfg)
    log.info("Runs: " + ", ".join(f"{lab} -> {out_root / folder}" for lab, folder, _ in plan))

    summary = []
    for lab, folder, run_cfg in plan:
        out_dir = out_root / folder
        log = setup_logging(out_dir / "run_log.txt")
        log.info(f"===== START run {lab}: patch_size={run_cfg['patch_size']}, "
                 f"sampling={run_cfg['sampling']}"
                 + (f" ({run_cfg['clhs_strata']})" if run_cfg["sampling"] == "clhs" else "")
                 + f" -> {out_dir}")
        t0 = time.time()
        row = dict(run=lab, folder=str(out_dir), patch_size=run_cfg["patch_size"],
                   sampling=run_cfg["sampling"],
                   clhs_strata=run_cfg["clhs_strata"] if run_cfg["sampling"] == "clhs" else "")
        try:
            sel = run_one(run_cfg, paths, out_dir, log)
            row.update(status="ok", k_kmeans=sel["kmeans"]["k_selected"],
                       eligible_kmeans=str(sel["kmeans"]["eligible_k"]),
                       k_gmm=sel["gmm"]["k_selected"] if run_cfg["run_gmm"] else "")
        except Exception as e:                       # keep going with the next run
            log.exception(f"Run {lab} FAILED: {e}")
            row.update(status="FAILED (see run_log.txt)")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        row["minutes"] = round((time.time() - t0) / 60, 1)
        summary.append(row)
        log.info(f"===== END run {lab}: {row['status']} ({row['minutes']} min)")

    log = setup_logging(out_root / "experiments_log.txt")
    df = pd.DataFrame(summary)
    df.to_csv(out_root / "experiments_summary.csv", index=False)
    log.info("SUMMARY\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
