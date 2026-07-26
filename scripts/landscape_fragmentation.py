# =============================================================================
# landscape_fragmentation.py
#
# Purpose : Compute landscape fragmentation metrics for all 12 city-year
#           LULC classified rasters using PyLandStats.
#
# Class encoding (matches RF classifier output):
#           0 = Vegetation
#           1 = Built-up
#           2 = Water
#           3 = Others
#
# Metrics computed:
#   Class-level  : proportion_of_landscape (PLAND)
#                  largest_patch_index     (LPI)
#                  patch_density           (PD)
#                  euclidean_nearest_neighbor_mn (ENN_MN)  [slow — separate call]
#   Landscape    : contagion (CONTAG)
#
# Input   : <City>_LULC_<Year>_UTM.tif  (30 m UTM, int, 0–3)
# Output  : Console table + merged CSV
#
# Platform: Google Colab (Python 3.12.13)
# =============================================================================

import numpy as np
import pandas as pd
import rasterio
import pylandstats as pls

# ── Class map ─────────────────────────────────────────────────────────────────
CLASS_MAP = {
    0: "Vegetation",
    1: "Built-up",
    2: "Water",
    3: "Others",
}

# ── City-year input file map ──────────────────────────────────────────────────
INPUT_FILES = [
    ("Hyderabad_LULC_2015_UTM.tif",  "Hyderabad",  2015),
    ("Hyderabad_LULC_2020_UTM.tif",  "Hyderabad",  2020),
    ("Hyderabad_LULC_2025_UTM.tif",  "Hyderabad",  2025),
    ("Ahmedabad_LULC_2015_UTM.tif",  "Ahmedabad",  2015),
    ("Ahmedabad_LULC_2020_UTM.tif",  "Ahmedabad",  2020),
    ("Ahmedabad_LULC_2025_UTM.tif",  "Ahmedabad",  2025),
    ("Pune_LULC_2015_UTM.tif",       "Pune",       2015),
    ("Pune_LULC_2020_UTM.tif",       "Pune",       2020),
    ("Pune_LULC_2025_UTM.tif",       "Pune",       2025),
    ("Surat_LULC_2015_UTM.tif",      "Surat",      2015),
    ("Surat_LULC_2020_UTM.tif",      "Surat",      2020),
    ("Surat_LULC_2025_UTM.tif",      "Surat",      2025),
]

# ── Core function ─────────────────────────────────────────────────────────────
def compute_fragmentation(lulc_path, city, year):
    """
    Compute class-level (PLAND, LPI, PD, ENN_MN) and landscape-level
    (CONTAG) fragmentation metrics for one city-year LULC raster.

    Parameters
    ----------
    lulc_path : str   Path to UTM-projected classified LULC GeoTIFF
    city      : str   City label
    year      : int   Analysis year

    Returns
    -------
    df_class : pd.DataFrame  — class-level metrics (all classes)
    contag   : float         — landscape CONTAG value
    """

    print(f"\n{'═'*65}")
    print(f"  {city} {year}  |  {lulc_path}")

    with rasterio.open(lulc_path) as src:
        arr = src.read(1)
        res = src.res[0]
        crs = src.crs

    print(f"  CRS         : {crs}")
    print(f"  Resolution  : {res:.1f} m")
    unique_cls = np.unique(arr[arr >= 0])
    print(f"  Classes present: {[f'{v}={CLASS_MAP.get(v,v)}' for v in unique_cls]}")
    print(f"{'═'*65}")

    # ── PyLandStats Landscape object ──
    ls = pls.Landscape(arr, res=(res, res))

    # ── 1. Fast class-level metrics ──
    df_fast = ls.compute_class_metrics_df(
        metrics=[
            "proportion_of_landscape",   # PLAND
            "largest_patch_index",       # LPI
            "patch_density",             # PD
        ]
    )

    # ── 2. ENN_MN (slow — compute separately to avoid timeout) ──
    print("  Computing ENN_MN (may take ~1–2 min per city-year)...")
    df_enn = ls.compute_class_metrics_df(
        metrics=["euclidean_nearest_neighbor_mn"]
    )

    # ── 3. Merge class metrics ──
    df_class = df_fast.join(df_enn)
    df_class.index.name = "Class_Value"
    df_class["Class_Name"] = df_class.index.map(CLASS_MAP)
    df_class["City"]  = city
    df_class["Year"]  = year

    # Reorder
    df_class = df_class.reset_index()
    df_class = df_class[["City", "Year", "Class_Value", "Class_Name",
                          "proportion_of_landscape",
                          "largest_patch_index",
                          "patch_density",
                          "euclidean_nearest_neighbor_mn"]]
    df_class.columns = ["City", "Year", "Class_Value", "Class_Name",
                        "PLAND", "LPI", "PD", "ENN_MN"]

    # ── 4. Landscape-level CONTAG ──
    df_land = ls.compute_landscape_metrics_df(metrics=["contagion"])
    contag  = float(df_land["contagion"].values[0])

    # ── Print ──
    print(f"\n  Class-level metrics:")
    print(df_class[["Class_Name", "PLAND", "LPI", "PD", "ENN_MN"]]
          .to_string(index=False))
    print(f"\n  CONTAG (landscape): {contag:.4f}")

    return df_class, contag


# ── Run all city-years ────────────────────────────────────────────────────────
if __name__ == "__main__":

    all_class_dfs = []
    contag_records = []

    for lulc_path, city, year in INPUT_FILES:
        try:
            df_class, contag = compute_fragmentation(lulc_path, city, year)
            all_class_dfs.append(df_class)
            contag_records.append({"City": city, "Year": year, "CONTAG": contag})
        except FileNotFoundError:
            print(f"\n  [SKIP] File not found: {lulc_path}")

    # ── Merge all class-level results ──
    if all_class_dfs:
        df_all_class = pd.concat(all_class_dfs, ignore_index=True)

        # ── Focused Table 5 view: Urban + Vegetation only ──
        df_table5 = df_all_class[
            df_all_class["Class_Name"].isin(["Built-up", "Vegetation"])
        ].copy()

        print(f"\n\n{'─'*75}")
        print("  TABLE 5 EXTRACT — Built-up and Vegetation fragmentation")
        print(f"{'─'*75}")
        print(df_table5[["City", "Year", "Class_Name",
                          "PLAND", "LPI", "PD", "ENN_MN"]]
              .to_string(index=False))

        # ── CONTAG summary ──
        df_contag = pd.DataFrame(contag_records)
        print(f"\n\n  CONTAG (landscape-level):")
        print(df_contag.to_string(index=False))

        # ── Export full merged CSV ──
        df_all_class.to_csv(
            "Fragmentation_AllMetrics_AllCityYears.csv", index=False
        )
        df_contag.to_csv("CONTAG_AllCityYears.csv", index=False)

        print(f"\n  ✓ Exported: Fragmentation_AllMetrics_AllCityYears.csv")
        print(f"  ✓ Exported: CONTAG_AllCityYears.csv")

    # ── Master summary for quick cross-city check ──
    print(f"\n\n{'─'*75}")
    print("  URBAN (Built-up) FRAGMENTATION SUMMARY (Table 5 source)")
    print(f"{'─'*75}")
    print(f"  {'City':<12} {'Year':<6} {'PLAND':>8} "
          f"{'LPI':>8} {'PD':>8} {'ENN_MN':>10} {'CONTAG':>8}")
    print(f"  {'─'*62}")

    if all_class_dfs:
        df_urban = df_all_class[df_all_class["Class_Name"] == "Built-up"]
        df_c     = pd.DataFrame(contag_records)

        for _, row in df_urban.iterrows():
            contag_val = df_c[
                (df_c["City"] == row["City"]) & (df_c["Year"] == row["Year"])
            ]["CONTAG"].values
            contag_str = f"{contag_val[0]:>8.3f}" if len(contag_val) else "    N/A"
            print(f"  {row['City']:<12} {row['Year']:<6} "
                  f"{row['PLAND']:>8.3f} {row['LPI']:>8.3f} "
                  f"{row['PD']:>8.4f} {row['ENN_MN']:>10.2f} {contag_str}")
