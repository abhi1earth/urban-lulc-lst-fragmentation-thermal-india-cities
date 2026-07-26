# =============================================================================
# moran_spatial_autocorrelation.py
#
# Purpose : Compute Moran's I to validate spatial autocorrelation of LST
#           across all 12 city-year combinations.
#
# Input   : LST_<City>_<Year>_UTM.tif  (single-band float32, Kelvin or °C)
# Output  : Moran's I, Expected I, Z-score, P-value — printed to console
#
# Platform: Google Colab (Python 3.12.13)
# =============================================================================

from esda.moran import Moran
from libpysal.weights import lat2W
import rasterio
import numpy as np

# ── City-year input file map ──────────────────────────────────────────────────
# Update paths to match your local/Colab file locations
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

# ── Core function ─────────────────────────────────────────────────────────────
def compute_morans_i(lst_path, city, year):
    """
    Compute Global Moran's I on a LST raster.

    Spatial weights : Queen contiguity (lat2W, rook=False)
    NaN handling    : NaN pixels replaced with scene mean before weight
                      computation; result is unaffected for valid pixels.
    Permutations    : 999 (default esda setting) for pseudo p-value.

    Parameters
    ----------
    lst_path : str   Path to UTM-projected LST GeoTIFF
    city     : str   City label for console output
    year     : int   Analysis year

    Returns
    -------
    mi : esda.moran.Moran object
    """

    # ── Read raster ──
    with rasterio.open(lst_path) as src:
        lst    = src.read(1).astype("float32")
        nodata = src.nodata
        res    = src.res[0]

    # ── Mask nodata ──
    if nodata is not None:
        lst[lst == nodata] = np.nan
    else:
        lst[lst <= 0] = np.nan

    valid_px = np.sum(~np.isnan(lst))

    # ── Spatial weights (Queen contiguity on full raster grid) ──
    rows, cols = lst.shape
    w = lat2W(rows, cols, rook=False)   # rook=False → 8-neighbour Queen

    # ── Fill NaN with scene mean for Moran computation ──
    scene_mean = float(np.nanmean(lst))
    lst_filled = np.where(np.isnan(lst), scene_mean, lst)

    # ── Moran's I ──
    mi = Moran(lst_filled.flatten(), w, permutations=999)

    # ── Report ──
    print(f"\n{'═'*55}")
    print(f"  {city} {year}")
    print(f"  File         : {lst_path}")
    print(f"  Resolution   : {res:.1f} m  |  Valid pixels: {valid_px:,}")
    print(f"{'─'*55}")
    print(f"  Moran's I    : {mi.I:.6f}")
    print(f"  Expected I   : {mi.EI:.6f}")
    print(f"  Z-score      : {mi.z_sim:.4f}")
    print(f"  P-value      : {mi.p_sim:.4f}  "
          f"{'*** significant (p<0.05)' if mi.p_sim < 0.05 else 'NOT significant'}")
    print(f"{'═'*55}")

    return mi


# ── Run all city-years ────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = {}
    for lst_path, city, year in INPUT_FILES:
        try:
            mi = compute_morans_i(lst_path, city, year)
            results[(city, year)] = {
                "I":     round(mi.I,     6),
                "EI":    round(mi.EI,    6),
                "z_sim": round(mi.z_sim, 4),
                "p_sim": round(mi.p_sim, 4),
            }
        except FileNotFoundError:
            print(f"\n  [SKIP] File not found: {lst_path}")

    # ── Summary table ──
    print(f"\n\n{'City':<12} {'Year':<6} {'Moran_I':>10} "
          f"{'Z_score':>10} {'P_value':>10}")
    print("─" * 52)
    for (city, year), r in results.items():
        print(f"{city:<12} {year:<6} {r['I']:>10.6f} "
              f"{r['z_sim']:>10.4f} {r['p_sim']:>10.4f}")
