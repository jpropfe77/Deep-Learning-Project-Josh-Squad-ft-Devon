#!/usr/bin/env python3
"""
smoke_test.py - end-to-end check of the pipeline on SYNTHETIC data (no private data needed).

What it does
  1. Builds a small fake MLRA-like dataset (768 x 768 px, 20 channels) in
     out/smoke_test/ in the exact format 03_autoencoder_first_test.py expects:
        covariate_stack_42b.tif, aoi_mask_42b.tif, channel_order.csv, zscore_stats.csv
     The fake stack has smooth spatial structure, a buffer ring outside the AOI, and a
     "data gap" in the caco3_150 channel (to exercise the zero-fill path).
  2. Runs the real pipeline script on it (CPU, tiny settings: a few minutes at most).
       p6 mode: src/p6/04_autoencoder_v2_abcde.py  (--runs custom, small settings, tiny map)
       p5 mode: src/p5/03_autoencoder_first_test.py (older first-test pipeline)
     The mode is chosen from the script file name (04_* -> p6, otherwise p5).
  3. Checks that every expected output exists and looks sane. Prints PASS/FAIL and exits 0/1.

Usage (from the repository root)
  pip install -r requirements.txt
  python src/smoke_test.py
Options
  --script PATH     pipeline script (default: first found of p6, then p5, then src/)
  --workdir PATH    where synthetic data/results go (default: out/smoke_test)
  --generate-only   only write the synthetic data, do not run the pipeline
  --size N          raster width/height in pixels (default 768; must be >= 384)

Note: the p5 script needs the --base_dir edit described in the README; the p6 script already
accepts --base_dir. p6 imports geopandas etc. at the top, so run
`python -m pip install -r requirements.txt` first.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Channel names follow Table 2 of the report (20 channels).
CHANNELS = [
    "sl_32", "aspct_32_northness", "aspct_32_eastness", "perctelev_32", "relmeanelev_32",
    "tpi_32", "swi_10", "vdcn_5", "US_6Band_ChangeFree_mosaic_B5", "NDVI_90_IQR",
    "NDVI_Trend_post2000_linearFit", "prism_ppt", "prism_tmax", "prism_solclear",
    "anylithicdpt_cm_p", "caco3_30_cm_p", "caco3_150_cm_p", "claytotal_30_cm_p",
    "fragvol_0_cm_p", "fragvol_30_cm_h",
]
LOG10_CHANNELS = {"sl_32", "NDVI_90_IQR", "prism_ppt", "caco3_30_cm_p"}
ZERO_FILL = "caco3_150_cm_p"
ZERO_FILL_MEAN, ZERO_FILL_SD = 12.4, 8.2  # raw-scale stats -> missing cells become z = -1.51

# Small, fast settings for the pipeline run (all are existing CLI options of the script).
PIPELINE_ARGS = {
    "--device": "cpu", "--n_patches": "400", "--max_epochs": "3", "--batch_size": "64",
    "--early_stop_patience": "2", "--k_min": "3", "--k_max": "4", "--n_bootstrap": "3",
    "--kmeans_n_init": "2", "--silhouette_sample": "300", "--n_example_patches": "2",
}


# ----------------------------------------------------------------- synthetic data
def _smooth(a, sigma):
    """Gaussian smoothing via FFT (avoids a scipy dependency)."""
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.ifft2(np.fft.fft2(a) * g).real


def _standardize(a):
    return ((a - a.mean()) / a.std()).astype("float32")


def make_synthetic_data(base: Path, size: int = 768, seed: int = 0):
    import rasterio
    from rasterio.transform import Affine

    if size < 384:
        raise SystemExit("--size must be >= 384 so enough 128-px blocks exist.")
    rng = np.random.default_rng(seed)
    base.mkdir(parents=True, exist_ok=True)
    H = W = size
    n_ch = len(CHANNELS)

    # a few smooth "landscape factors" at different scales; channels are noisy mixtures of them
    factors = [_standardize(_smooth(rng.normal(size=(H, W)), s)) for s in (60, 40, 25, 15)]
    stack = np.empty((n_ch, H, W), dtype="float32")
    for i in range(n_ch):
        load = rng.normal(size=len(factors))
        field = sum(w * f for w, f in zip(load, factors))
        field = field + 0.4 * _standardize(_smooth(rng.normal(size=(H, W)), 3)) \
                      + 0.2 * rng.normal(size=(H, W))
        stack[i] = _standardize(field)

    # AOI (mask == 1) inside a larger buffer (mask == 0); outside the buffer everything is NaN
    yy, xx = np.mgrid[0:H, 0:W]
    ell = lambda f: ((xx - W / 2) / (f * W)) ** 2 + ((yy - H / 2) / (f * H)) ** 2 <= 1
    aoi, buf = ell(0.42), ell(0.48)
    stack[:, ~buf] = np.nan

    # data gap in ONE channel only (the zero-fill path); other channels stay valid there
    gap = (factors[1] > np.quantile(factors[1], 0.75)) & buf
    j = CHANNELS.index(ZERO_FILL)
    stack[j][gap] = np.nan

    profile = dict(driver="GTiff", height=H, width=W, crs="EPSG:5070",
                   transform=Affine(30.0, 0, 500000.0, 0, -30.0, 3600000.0))
    with rasterio.open(base / "covariate_stack_42b.tif", "w", count=n_ch, dtype="float32",
                       nodata=np.nan, tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate", **profile) as dst:
        dst.write(stack)
        for b, name in enumerate(CHANNELS, 1):
            dst.set_band_description(b, name)
    with rasterio.open(base / "aoi_mask_42b.tif", "w", count=1, dtype="uint8",
                       nodata=255, **profile) as dst:
        dst.write(aoi.astype("uint8"), 1)

    with open(base / "channel_order.csv", "w") as f:
        f.write("channel,name\n")
        for i, n in enumerate(CHANNELS, 1):
            f.write(f"{i},{n}\n")
    with open(base / "zscore_stats.csv", "w") as f:
        f.write("name,mean,sd,transform\n")
        for n in CHANNELS:
            mean, sd = (ZERO_FILL_MEAN, ZERO_FILL_SD) if n == ZERO_FILL else (0.0, 1.0)
            f.write(f"{n},{mean},{sd},{'log10' if n in LOG10_CHANNELS else 'none'}\n")

    print(f"[smoke] Synthetic data written to {base} "
          f"({H}x{W} px, {n_ch} channels, AOI {aoi.mean():.0%}, "
          f"{ZERO_FILL} gap {gap[buf].mean():.0%} of buffered area)")


# ------------------------------------------------------------------ run + checks
# p6: small-run options, passed ONLY if the script defines them in its SETTINGS
P6_REQUIRED = {"--runs": "custom", "--custom_name": "smoke", "--n_patches": "400",
               "--device": "cpu", "--make_map": "true"}
P6_OPTIONAL = {"--max_epochs": "3", "--batch_size": "64", "--early_stop_patience": "2",
               "--k_min": "3", "--k_max": "5", "--n_bootstrap": "3", "--kmeans_n_init": "2",
               "--silhouette_sample": "300", "--n_example_patches": "2", "--map_stride": "16"}


def detect_mode(script: Path) -> str:
    return "p6" if script.name.startswith("04_") else "p5"


def defines(source: str, option: str) -> bool:
    """True if the script source defines this option as a SETTINGS key (e.g. max_epochs=200)."""
    return re.search(rf"\b{option.lstrip('-')}\s*=", source) is not None


def run_dir(base: Path, mode: str) -> Path:
    return base / "outputs" / ("smoke" if mode == "p6" else "ae_first_test")


def run_pipeline(script: Path, base: Path, mode: str):
    cmd = [sys.executable, str(script), "--base_dir", str(base)]
    if mode == "p6":
        src = script.read_text(encoding="utf-8", errors="ignore")
        args = dict(P6_REQUIRED)
        skipped = []
        for k, v in P6_OPTIONAL.items():
            (args.__setitem__(k, v) if defines(src, k) else skipped.append(k))
        if skipped:
            print("[smoke] Options not found in the script (skipped):", ", ".join(skipped))
    else:
        args = PIPELINE_ARGS
    for k, v in args.items():
        cmd += [k, v]
    env = dict(os.environ, AE42B_DIR=str(base))
    print("[smoke] Mode:", mode)
    print("[smoke] Running:", " ".join(cmd))
    print("[smoke] (first run may take a few minutes if packages must be installed)")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    log = base / "smoke_run.log"
    log.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    print(f"[smoke] Pipeline exited with code {proc.returncode} after {time.time()-t0:.0f}s "
          f"(full log: {log})")
    if proc.returncode != 0:
        print("\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:]))
    return proc.returncode, args


class Checker:
    def __init__(self):
        self.results, self.ok = [], True

    def record(self, name, passed, detail=""):
        self.ok &= bool(passed)
        self.results.append((name, bool(passed), detail))

    def files(self, out, names):
        for f in names:
            p = out / f
            self.record(f"file exists: {f}", p.exists() and p.stat().st_size > 0)

    def show(self):
        print("\n[smoke] ---- Checks ----")
        for name, passed, detail in self.results:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _check_gpkg(c, out, label):
    try:
        pylibs = str(out.parents[1] / "pylibs")  # packages the pipeline may have installed
        if pylibs not in sys.path:
            sys.path.insert(0, pylibs)
        import geopandas as gpd
        g = gpd.read_file(out / "patch_centers_clusters.gpkg")
        c.record("GeoPackage has cluster labels",
                 len(g) > 0 and any(col.startswith(label) for col in g.columns),
                 f"{len(g)} points")
    except Exception as e:
        c.record("read patch_centers_clusters.gpkg", False, str(e))


def check_p5(base: Path, args):
    import pandas as pd
    out, c = run_dir(base, "p5"), Checker()
    c.files(out, ["run_config.json", "run_log.txt", "model_best.pt", "training_history.csv",
                  "loss_curves.png", "per_channel_val_r2.csv", "per_channel_val_r2.png",
                  "reconstruction_examples.png", "kmeans_metrics.csv", "kmeans_selection.png",
                  "fingerprints.npz", "patch_centers_clusters.gpkg",
                  "completeness_report.json", "complete_patch_centers.tif"])
    try:
        h = pd.read_csv(out / "training_history.csv")
        c.record("training ran and loss is finite",
                 len(h) >= 1 and np.isfinite(h[["train_loss", "val_loss"]].to_numpy()).all(),
                 f"{len(h)} epochs, val_loss {h.val_loss.iloc[0]:.3f} -> {h.val_loss.iloc[-1]:.3f}")
        c.record("validation loss did not get worse", h.val_loss.iloc[-1] <= h.val_loss.iloc[0] * 1.05)
    except Exception as e:
        c.record("read training_history.csv", False, str(e))
    try:
        r2 = pd.read_csv(out / "per_channel_val_r2.csv")
        c.record("per-channel R2 covers all channels", len(r2) == len(CHANNELS), f"{len(r2)} rows")
    except Exception as e:
        c.record("read per_channel_val_r2.csv", False, str(e))
    try:
        km = pd.read_csv(out / "kmeans_metrics.csv")
        want = int(args["--k_max"]) - int(args["--k_min"]) + 1
        c.record("k-means sweep has one row per k", len(km) == want, f"{len(km)} rows")
    except Exception as e:
        c.record("read kmeans_metrics.csv", False, str(e))
    try:
        Z = np.load(out / "fingerprints.npz", allow_pickle=True)["Z"]
        c.record("fingerprints are finite 16-d vectors",
                 Z.ndim == 2 and Z.shape[1] == 16 and np.isfinite(Z).all(), f"shape {Z.shape}")
    except Exception as e:
        c.record("read fingerprints.npz", False, str(e))
    try:
        pct = json.loads((out / "completeness_report.json").read_text()).get("pct_eligible_patches_complete")
        if pct is not None:
            c.record("zero-fill closed the data gap", pct > 50, f"{pct}% of eligible patches complete")
    except Exception as e:
        c.record("read completeness_report.json", False, str(e))
    _check_gpkg(c, out, f"ae_k{args['--k_min']}")
    return c


def check_p6(base: Path, args):
    import pandas as pd
    out, c = run_dir(base, "p6"), Checker()
    # main() swallows per-run exceptions, so the exit code is 0 even if the run failed:
    # the summary table is the real success signal.
    try:
        s = pd.read_csv(base / "outputs" / "experiments_summary.csv")
        c.record("experiments_summary.csv: every run status == ok",
                 len(s) >= 1 and (s["status"].astype(str) == "ok").all(),
                 "; ".join(f"{r.run}: {r.status}" for r in s.itertuples()))
    except Exception as e:
        c.record("read experiments_summary.csv", False, str(e))
    c.files(out, ["run_config.json", "run_log.txt", "model_best.pt", "per_channel_val_r2.csv",
                  "kmeans_selection.png", "selected_k.json", "cluster_stability.csv",
                  "patch_centers_clusters.gpkg"])
    if args.get("--make_map") == "true":
        c.files(out, ["groups_allk.tif"])
    c.record("group profiles written (group_profiles_k*.csv)", bool(list(out.glob("group_profiles_k*.csv"))))
    try:
        r2 = pd.read_csv(out / "per_channel_val_r2.csv")
        c.record("per-channel R2 covers all channels", len(r2) == len(CHANNELS), f"{len(r2)} rows")
    except Exception as e:
        c.record("read per_channel_val_r2.csv", False, str(e))
    try:
        sel = json.loads((out / "selected_k.json").read_text())
        km = sel.get("kmeans", {})
        c.record("selected_k.json has a k-means k", km.get("k_selected") is not None,
                 f"k={km.get('k_selected')}, eligible={km.get('eligible_k')}")
    except Exception as e:
        c.record("read selected_k.json", False, str(e))
    _check_gpkg(c, out, "ae_k")
    for f in ("gmm_allk.tif", "loss_curves.png", "reconstruction_examples.png"):
        print(f"[smoke] (info) optional output {f}: {'present' if (out / f).exists() else 'absent'}")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--script", default=None,
                    help="pipeline script (default: first found of src/p6/, src/p5/, src/)")
    ap.add_argument("--workdir", default=str(here.parent / "out" / "smoke_test"))
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--generate-only", action="store_true")
    a = ap.parse_args()

    base = Path(a.workdir).resolve()
    make_synthetic_data(base, a.size)
    if a.generate_only:
        return 0
    if a.script:
        script = Path(a.script)
    else:
        candidates = sorted((here / "p6").glob("04_autoencoder_v2*.py")) + [
            here / "p5" / "03_autoencoder_first_test.py", here / "03_autoencoder_first_test.py"]
        script = next((p for p in candidates if p.exists()), here / "p6" / "04_autoencoder_v2_abcde.py")
    if not script.exists():
        print(f"[smoke] FAIL: pipeline script not found: {script}")
        return 1
    mode = detect_mode(script)
    code, args = run_pipeline(script, base, mode)
    if code != 0:
        print("\n[smoke] RESULT: FAIL (pipeline crashed)")
        return 1
    c = (check_p6 if mode == "p6" else check_p5)(base, args)
    c.show()
    print("\n[smoke] RESULT:", "PASS" if c.ok else "FAIL")
    return 0 if c.ok else 1


if __name__ == "__main__":
    sys.exit(main())