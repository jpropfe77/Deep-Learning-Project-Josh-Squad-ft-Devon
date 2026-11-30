# Unsupervised Deep Learning for Ecological Site Groups in MLRA 42B

CSCI 4425/5425 project · Joshua Propfe, Devon Sookhu, Joshua Wilson

A convolutional autoencoder learns a 16-number "fingerprint" for every small neighborhood in MLRA 42B (Southern Rio Grande Rift), using terrain, satellite, climate and soil maps. k-means then sorts the fingerprints into groups, and the groups are compared with ecological site groups (ESGs) mapped from the soil survey. The places where the two maps disagree are the main interest.

**Final result:** run E — 16 × 16-pixel patches (about 500 m), 50,000 patches picked by conditioned Latin hypercube sampling (quantile strata), **k = 8 groups**. Agreement with the ESG map: V-measure 0.24 and ARI 0.17, about twice the chance level.

---

## What you need

| | |
|---|---|
| **R** (PC) | packages `terra`; also `sf` (step 1b), `soilDB` (step 4), `readxl` (optional step 4b) |
| **Python** (GPU server) | conda, plus `environment.yml` from this repository; or, without conda, pip and `requirements.txt` |
| **GPU** | recommended. A CPU works for small tests (`--device cpu`) |
| **Disk** | about 5 GB for the clipped layers and the stack |

The rasters are not in the repository because they are too large. See [Data sources](#data-sources).

### Folder layout (create it on your PC)

```
project/
  Raw/                 raw rasters you download (subfolders are fine)
  aoi/                 MLRA boundary and buffer (step 1 makes these)
  out/clipped/         step 1 output
  out/stack/           step 2 output (the 4 files the model needs)
  out/ecosite/         step 4 output
  out/esg/             step 5 output
  out/compare/         step 6 output
  outputs/             model runs copied back from the GPU server
  01_clip_covariates.R … 08_compare_maps.R, 04_autoencoder_v2.py
  ecosite_to_esg_crosswalk_DRAFT.csv
  environment.yml
```

**How to run any R script:** open it in RStudio, set `project_dir` (and any other settings) in the **SETTINGS** block at the top, then Source it (Ctrl+Shift+S).

> **Names are case-sensitive on Linux.** `aoi_mask_42b.tif` and `aoi_mask_42B.tif` are different files on the GPU server. Script 02 writes lowercase names; don't rename them.

---

## Step-by-step

### Step 1 · Clip the layers to the study area — `01_clip_covariates.R` (PC)

1. Put the raw rasters under `Raw/`. You need terrain, Landsat, PRISM and SOLUS layers (see [Data sources](#data-sources)). Only SOLUS *prediction* layers are used; files ending `_l`, `_h` or `_rpi` are skipped automatically.
2. Set `mlra_file` to the NRCS MLRA boundary file. The script makes `aoi/mlra42B.gpkg` and a 5 km buffer (EPSG:5070) if they don't exist.
3. Source the script.

**Output:** `out/clipped/<layer>_42B.tif` and `clip_log.csv`. If you add a raster later, rerun the script; it only processes new or changed files.

### Step 1b (optional, not used in the final run) · Basalt layer — `01b_geology_basalt.R` (PC)

This turns a USGS GeMS geologic map (`.gdb`) into a basalt yes/no layer. Check `out/clipped/geology_units_in_aoi.csv` to see which units it picked. **Output:** `out/clipped/basalt_42B.tif`.

### Step 2 · Build the covariate stack — `02_build_covariate_stack.R` (PC)

The script finds every layer in `out/clipped/` and does the following:

| What it does | Why |
|---|---|
| Removes CaCO₃ at 150 cm (`exclude`) | It was missing over about 28% of the area |
| Log-transforms skewed layers (slope, rainfall, CaCO₃, gypsum, EC, NDVI variability) | Stops a few extreme values from dominating |
| Splits aspect into north–south and east–west parts | So 359° and 1° count as close |
| Drops layers that mostly repeat another (VIF ≤ 10 within a group, ≤ 5 overall) | Removes duplicated information |
| Fills SOLUS gaps with the layer mean and adds a `soil_missing` yes/no layer | Keeps mountain areas in the analysis and flags them |
| Puts every layer on the same scale (z-scores) | So every layer counts equally |

The final run used `aspect_slope_weight <- FALSE`. Setting it to `TRUE` scales aspect by slope so flat ground has no meaningful aspect. That is recommended for future runs.

**Output (copy all four to the GPU server):**
`covariate_stack_42b.tif`, `aoi_mask_42b.tif`, `channel_order.csv`, `zscore_stats.csv`.
Also written: `layers_used.csv` (layers kept and dropped), `na_report.csv`, and a preview PNG.

### Step 3 · Train the model and find the groups — `04_autoencoder_v2.py` (GPU server)

1. **One-time setup:**
   ```bash
   conda env create -f environment.yml
   conda activate <env name in environment.yml>
   ```
   **No conda?** Use a virtual environment and `requirements.txt` instead (Python 3.9 or newer):
   ```bash
   python3 -m venv ~/venvs/ae42b
   source ~/venvs/ae42b/bin/activate          # run this every time you log in
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   Either way, check the setup (should print `ok True`):
   ```bash
   python -c "import torch, rasterio, geopandas, sklearn; print('ok', torch.cuda.is_available())"
   ```
   Always start the script with `python` while the environment is active, not `/usr/bin/python3` (and not VS Code's Run button unless its interpreter is set to the environment).
2. **Copy the four stack files** into the project folder on the server, next to `04_autoencoder_v2.py`. Large files take a while to upload; wait until the size stops changing:
   ```bash
   watch -n 10 ls -l covariate_stack_42b.tif
   ```
3. **Run all four experiments** in the background (they keep running after you log out). Each run gets its own folder under `outputs/`:
   ```bash
   nohup python 04_autoencoder_v2.py --base_dir . > runs.out 2>&1 &
   tail -f runs.out                              # progress (Ctrl+C stops watching, not the run)
   ```
   - Only the final model: add `--runs E`
   - A quick test first: `--runs custom --custom_name test --n_patches 2000 --make_map false`
   - A failed run is logged and the next one still starts. `outputs/experiments_summary.csv` lists each run's status, time and chosen k.

| Run | Patch size | How patches are picked | Question it tests |
|---|---|---|---|
| B | 32 × 32 | at random | baseline |
| C | 32 × 32 | cLHS, quantile strata | does spreading patches across conditions help? |
| D | 32 × 32 | cLHS, equal-width strata | does over-sampling rare extremes help? |
| **E** | **16 × 16** | **cLHS, quantile strata** | **does a smaller neighborhood help? (final)** |

**What the script does:** it samples patches (holding out 20% of the area in 128-pixel blocks for validation), then trains the autoencoder (reflect padding, MSE loss, early stopping). It clusters the fingerprints for k = 3–20 with k-means and a Gaussian mixture model, and runs the same clustering on three simple methods (center pixel, patch mean, patch mean + spread). k is chosen by a rule fixed in advance: **the largest k where every group has bootstrap Jaccard ≥ 0.75 and at least 20 patches**. Finally it maps the groups across the whole area.

**Key outputs** in `outputs/<run>/`:

| File | What it is |
|---|---|
| `kmeans_selection.png`, `selected_k.json` | how k was chosen |
| `cluster_stability.csv` | how reproducible each group is, at every k |
| `groups_allk.tif` | group map, one band per k (`k3` … `k20`) |
| `group_profiles_k8.csv`, `group_means_z_k8.png` | what each group looks like (original units) |
| `per_channel_val_r2.csv` | how well each layer is rebuilt |
| `patch_centers_clusters.gpkg` | sample points with model and simple-method labels |
| `run_config.json`, `run_log.txt` | settings used and the log |

To force a different number of groups: add `--k_final N`. Any setting in the script's `SETTINGS` block can be changed from the command line.

4. **Copy the run folder back to the PC** into `outputs/` (at least `groups_allk.tif` and `patch_centers_clusters.gpkg`).

### Step 4 · Ecological site map — `05_ecosite_map.R` (PC, needs internet)

Downloads soil survey map units (gSSURGO) and components with their ecological sites (Soil Data Access), then maps the main ecological site in each map unit. **Output:** `out/ecosite/` (map, purity map, legend).

### Step 5 · ESG map — `06_esg_map.R` (PC)

Assigns each ecological site to one of 11 ESGs using `ecosite_to_esg_crosswalk_DRAFT.csv`. By default only high- and medium-confidence links are used (`use_confidence`). **Output:** `out/esg/esg_42B.tif`, `esg_pct_42B.tif` (purity), `esg_legend.csv`.

*Step 4b, optional and not used:* `07_esg_map_edit.R` maps ESGs from EDIT's correlated components (`esg_correlated_components_42B.xlsx`). It currently finds **no matches**, because EDIT's component keys don't match current SSURGO records.

### Step 6 · Compare the two maps — `08_compare_maps.R` (PC)

Set:
```r
run_dir <- "outputs/v3_E_p16"   # the run folder copied from the server
k       <- 8
```
and Source it.

**What it does:** puts both maps on the same ~120 m grid, so each cell has a model group and an ESG. It counts how much area each group shares with each ESG, then scores agreement with the adjusted Rand index (ARI) and V-measure (homogeneity and completeness). For a chance level, it shifts one map against the other by at least 20 km, 99 times, and rescores. All scores are repeated for map units that are at least 80% one ESG.

**Output** in `out/compare/<run>_k8/`:

| File | What it is |
|---|---|
| `metrics.csv` | agreement scores vs. chance |
| `baselines_at_points.csv` | the same scores for the simple methods (is the deep learning adding anything?) |
| `crosstab_km2.csv`, `crosstab_pct.csv`, `crosstab_heatmap.png` | area of each group in each ESG |
| `group_summary.csv`, `esg_summary.csv` | best-matching ESG for each group, and vice versa |
| `agreement_map.tif` | **1 = agrees**, 0 = disagrees, blank = not compared |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No such file … covariate_stack_42b.tif` | Wrong folder, or a capital-letter mismatch (`42B` vs `42b`) |
| `TIFFReadDirectory failed` | The upload hadn't finished; wait and recopy |
| `cannot open the connection` (R) | The CSV it writes is open in Excel; close it |
| `Permission denied` when typing a file path | You typed a path as a command; use `ls -l <path>` |
| `--reuse_model` error | The saved model was trained on a different stack; retrain instead |

## Known limitations

- **Aspect splits flat ground.** The final run used unweighted aspect. Rerun with `aspect_slope_weight <- TRUE`.
- **No rock-type layer.** Basalt flows are missed; add the step 1b layer.
- **The ESG map is not fully independent.** SOLUS was partly trained on the same soil survey data.
- **The ESG map is uncertain.** It uses the main site per map unit and a draft crosswalk.

## Reproducibility

- A fixed seed (42) makes patch sampling and the validation split repeatable. GPU training is not bit-for-bit identical between runs.
- Every run saves its settings (`run_config.json`) and log.
- The code contains no personal file paths: Python paths come from `--base_dir`, R paths from `project_dir`.

## Quick test/smoke test (no data needed)

Checks that the whole pipeline runs, using a small synthetic dataset. Takes about 1-2 minutes on a laptop CPU.

    python -m pip install -r requirements.txt
    python src/smoke_test.py

It builds fake data in out/smoke_test/, runs src/p6/04_autoencoder_v2_abcde.py on it,
and prints PASS/FAIL for each output check. The synthetic results are meaningless
(they only prove the code runs); real results need the full covariate stack.

## Data sources

| Data | Source |
|---|---|
| Terrain and Landsat derivatives | STEDIS (from USGS 3DEP and Landsat; not yet published) |
| Climate | PRISM 1991–2020 normals — https://prism.oregonstate.edu |
| Soil properties | SOLUS100 (Nauman et al., 2024) — https://doi.org/10.1002/saj2.20769 |
| MLRA boundary | USDA NRCS, Agriculture Handbook 296 (2022) |
| Soil survey and ecological sites | SSURGO / Soil Data Access — https://websoilsurvey.nrcs.usda.gov |
| Ecological site descriptions | EDIT — https://edit.jornada.nmsu.edu |
| Geology (optional) | USGS GeMS / SGMC |
