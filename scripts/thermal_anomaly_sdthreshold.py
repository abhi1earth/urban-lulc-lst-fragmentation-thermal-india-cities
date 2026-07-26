# =============================================================================
# thermal_anomaly_sdthreshold.py
#
# Purpose : Classify LST rasters into five thermal anomaly zones using a
#           Global Standard Deviation threshold approach (μ ± nσ).
#           Replaces G* Getis-Ord hotspot analysis
#
#           Classification thresholds (z-score of local deviation):
#               z > 3.29  → Very High Hotspot  (class 4)
#               z > 2.58  → High Hotspot        (class 3)
#               z > 1.96  → Moderate Hotspot    (class 2)
#               z < -1.96 → Cold Spot           (class 1)
#               otherwise → Not Significant     (class 0)
#
# Input   : LST_<City>_<Year>_UTM.tif  (30 m, UTM-projected, float32)
# Output  : Three GeoTIFFs per city-year —
#             90m_<City>_<Year>_Continuous_Zscore_NoSmooth.tif
#             90m_<City>_<Year>_Continuous_Zscore_GaussSmooth.tif
#             90m_<City>_<Year>_Classified_Hotspot.tif
#           Area summary printed to console.
#
# Platform: Google Colab (Python 3.12.13)
# =============================================================================

import numpy as np
import rasterio
from rasterio.transform import Affine
from scipy.ndimage import uniform_filter, gaussian_filter

# ── Parameters ───────────────────────────────────────────────────────────────
DOWNSAMPLE_FACTOR = 3          # 30 m → 90 m
FOCAL_WINDOW_SIZE = 21         # pixels at 90 m resolution (~1.89 km window)
GAUSSIAN_SIGMA    = 1          # smoothing sigma for visualisation output

# Z-score classification thresholds (based on standard normal probabilities)
THRESHOLDS = {
    "Very High Hotspot": 3.29,
    "High Hotspot":      2.58,
    "Moderate Hotspot":  1.96,
    "Cold Spot":        -1.96,   # lower tail
    "Not Significant":   None,
}

CLASS_LABELS = {
    4: "Very High Hotspot",
    3: "High Hotspot",
    2: "Moderate Hotspot",
    1: "Cold Spot",
    0: "Not Significant",
}

# ── City-year input file map ──────────────────────────────────────────────────
INPUT_FILES = [
    ("LST_Hyderabad_2015_UTM.tif",  "Hyderabad",  2015),
    ("LST_Hyderabad_2020_UTM.tif",  "Hyderabad",  2020),
    ("LST_Hyderabad_2025_UTM.tif",  "Hyderabad",  2025),
    ("LST_Ahmedabad_2015_UTM.tif",  "Ahmedabad",  2015),
    ("LST_Ahmedabad_2020_UTM.tif",  "Ahmedabad",  2020),
    ("LST_Ahmedabad_2025_UTM.tif",  "Ahmedabad",  2025),
    ("LST_Pune_2015_UTM.tif",       "Pune",       2015),
    ("LST_Pune_2020_UTM.tif",       "Pune",       2020),
    ("LST_Pune_2025_UTM.tif",       "Pune",       2025),
    ("LST_Surat_2015_UTM.tif",      "Surat",      2015),
    ("LST_Surat_2020_UTM.tif",      "Surat",      2020),
    ("LST_Surat_2025_UTM.tif",      "Surat",      2025),
]

NODATA_OUT = -9999

# ── Core function ─────────────────────────────────────────────────────────────
def classify_thermal_anomaly(lst_path, city, year,
                              factor=DOWNSAMPLE_FACTOR,
                              window=FOCAL_WINDOW_SIZE,
                              sigma=GAUSSIAN_SIGMA):
    """
    Full pipeline: read → downsample → local z-score → classify → export.

    Parameters
    ----------
    lst_path : str   Path to 30 m UTM LST GeoTIFF
    city     : str   City label (used in output filenames)
    year     : int   Analysis year
    factor   : int   Downsample factor (30 m × factor = output resolution)
    window   : int   Focal window size in pixels for local mean/SD
    sigma    : float Gaussian sigma for smoothed z-score output

    Returns
    -------
    dict : zone areas in km² (keys = CLASS_LABELS values)
    """

    print(f"\n{'═'*60}")
    print(f"  {city} {year}  |  Input: {lst_path}")
    print(f"  Downsample ×{factor} | Window: {window}px | Sigma: {sigma}")
    print(f"{'═'*60}")

    # ── 1. Read ──
    with rasterio.open(lst_path) as src:
        lst               = src.read(1).astype("float32")
        nodata_in         = src.nodata
        profile           = src.profile.copy()
        pixel_size_orig   = src.res[0]
        original_transform = src.transform

    # ── 2. Downsample ──
    lst = lst[::factor, ::factor]
    transform_out = original_transform * original_transform.scale(factor, factor)
    effective_res = pixel_size_orig * factor
    pixel_km2     = (effective_res ** 2) / 1e6

    print(f"  Original res : {pixel_size_orig:.0f} m  "
          f"→  Output res: {effective_res:.0f} m")
    print(f"  Pixel area   : {pixel_km2:.5f} km²")

    # ── 3. Nodata mask ──
    if nodata_in is not None:
        lst[lst == nodata_in] = np.nan
    else:
        lst[lst <= 0] = np.nan

    # ── 4. Local mean (focal) ──
    mean = uniform_filter(np.nan_to_num(lst), size=window)

    # ── 5. Local SD (focal) ──
    sq_mean = uniform_filter(np.nan_to_num(lst ** 2), size=window)
    std = np.sqrt(np.clip(sq_mean - mean ** 2, 0, None))
    std[std < 0.0001] = 0.0001      # avoid divide-by-zero

    # ── 6. Z-score (continuous, unsmoothed) ──
    z_score = (lst - mean) / std
    z_score[np.isnan(lst)] = np.nan

    # ── 7. Z-score (Gaussian smoothed — for visualisation only) ──
    z_smooth = gaussian_filter(np.nan_to_num(z_score), sigma=sigma)
    z_smooth[np.isnan(z_score)] = np.nan

    # ── 8. Classify (using unsmoothed z-score) ──
    hotspot = np.where(z_score >  3.29, 4,
              np.where(z_score >  2.58, 3,
              np.where(z_score >  1.96, 2,
              np.where(z_score < -1.96, 1,
              0))))
    hotspot[np.isnan(z_score)] = NODATA_OUT

    # ── 9. Area summary ──
    print(f"\n  {'Zone':<25} {'Area (km²)':>12}")
    print(f"  {'─'*38}")
    areas = {}
    for cls_val, cls_name in CLASS_LABELS.items():
        area = float(np.sum(hotspot == cls_val) * pixel_km2)
        areas[cls_name] = area
        print(f"  {cls_name:<25} {area:>12.3f}")

    # ── 10. Build export profile base ──
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.pop("tiled",      None)

    base_profile = dict(
        driver    = "GTiff",
        compress  = "lzw",
        height    = z_score.shape[0],
        width     = z_score.shape[1],
        transform = transform_out,
        count     = 1,
        crs       = profile.get("crs"),
    )

    prefix = f"90m_{city}_{year}"

    # ── 11a. Export: continuous z-score (unsmoothed) ──
    fp_raw = f"{prefix}_Continuous_Zscore_NoSmooth.tif"
    export_arr = np.where(np.isnan(z_score), NODATA_OUT, z_score)
    with rasterio.open(fp_raw, "w",
                       **{**base_profile, "dtype": rasterio.float32,
                          "nodata": NODATA_OUT}) as dst:
        dst.write(export_arr.astype(rasterio.float32), 1)
    print(f"\n  ✓ Exported: {fp_raw}")

    # ── 11b. Export: continuous z-score (Gaussian smoothed) ──
    fp_smooth = f"{prefix}_Continuous_Zscore_GaussSmooth.tif"
    export_smooth = np.where(np.isnan(z_smooth), NODATA_OUT, z_smooth)
    with rasterio.open(fp_smooth, "w",
                       **{**base_profile, "dtype": rasterio.float32,
                          "nodata": NODATA_OUT}) as dst:
        dst.write(export_smooth.astype(rasterio.float32), 1)
    print(f"  ✓ Exported: {fp_smooth}")

    # ── 11c. Export: classified hotspot ──
    fp_cls = f"{prefix}_Classified_Hotspot.tif"
    with rasterio.open(fp_cls, "w",
                       **{**base_profile, "dtype": rasterio.int16,
                          "nodata": NODATA_OUT}) as dst:
        dst.write(hotspot.astype(rasterio.int16), 1)
    print(f"  ✓ Exported: {fp_cls}")

    return areas


# ── Run all city-years ────────────────────────────────────────────────────────
if __name__ == "__main__":
    all_results = {}

    for lst_path, city, year in INPUT_FILES:
        try:
            areas = classify_thermal_anomaly(lst_path, city, year)
            all_results[(city, year)] = areas
        except FileNotFoundError:
            print(f"\n  [SKIP] File not found: {lst_path}")

    # ── Master summary (Table 6 source) ──
    print(f"\n\n{'─'*75}")
    print("  MASTER SUMMARY — Very High Hotspot area km² (Table 6 source)")
    print(f"{'─'*75}")
    print(f"  {'City':<12} {'Year':<6} {'VeryHigh':>10} "
          f"{'High':>10} {'Moderate':>10} {'ColdSpot':>10}")
    print(f"  {'─'*58}")
    for (city, year), areas in all_results.items():
        print(f"  {city:<12} {year:<6} "
              f"{areas.get('Very High Hotspot', 0):>10.3f} "
              f"{areas.get('High Hotspot',      0):>10.3f} "
              f"{areas.get('Moderate Hotspot',  0):>10.3f} "
              f"{areas.get('Cold Spot',         0):>10.3f}")
