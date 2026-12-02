# =============================================================================
# lulc_classification_hyderabad.py
#
# Purpose : Random Forest LULC classification for Hyderabad (2015, 2020, 2025)
#           using Landsat 8 C2L2 imagery on Google Earth Engine.
#           Implements 18-feature stack, spatial block cross-validation,
#           Olofsson (2014) area-adjusted accuracy assessment, and
#           training/validation coordinate export.
#
# Features: SR_B2–B7 | NDVI | NDBI | NDWI | SAVI | UI |
#           TC1 | TC2 | TC3 | BCI | GLCM_contrast | GLCM_entropy | EBBI
#
# Classes : 0=Vegetation | 1=Built-up | 2=Water | 3=Others
#
# Scenes  :
#   2015 → LANDSAT/LC08/C02/T1_L2/LC08_144048_20150413
#   2020 → LANDSAT/LC08/C02/T1_L2/LC08_144048_20200414
#   2025 → LANDSAT/LC08/C02/T1_L2/LC08_144048_20250414
#
# Platform: Google Earth Engine (Python API) + Google Colab
#
# Citation: Chakraborty, A., Shekhar, S., 2026.Urban morphology governs divergent
#           thermal trajectories: A multi-city diagnostic framework for
#           Indian million-plus cities (2015-2025).
#           Remote Sensing Applications: Society and Environment.
#           https://doi.org/10.1016/j.rsase.2026.102271
#
# Author  : Abhishek Chakraborty
#           MSc Geography (Advances in Remote Sensing & Urban GIS)
#           Central University of Tamil Nadu
#           ORCID: https://orcid.org/0009-0004-4794-4196
#
# Supervisor: Prof. Sulochana Shekhar
#             Department of Geography, Central University of Tamil Nadu
#
# License : MIT License — see LICENSE in repository root
# =============================================================================

import ee
import geemap
import numpy as np
import pandas as pd

# ── Authenticate and initialise GEE ──────────────────────────────────────────
# ee.Authenticate()   # Run once if not already authenticated
ee.Initialize()

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_LABELS = ["Vegetation", "Built-up", "Water", "Others"]

BANDS = [
    "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7",
    "NDVI", "NDBI", "NDWI", "SAVI", "UI",
    "TC1", "TC2", "TC3", "BCI",
    "GLCM_contrast", "GLCM_entropy", "EBBI"
]

SEED    = 42
N_TREES = 500
SPLIT   = 0.7   # 70% train / 30% validation (spatial block)

# ── Study area — Hyderabad (25 km buffer) ────────────────────────────────────
aoi = ee.Geometry.Point([78.47, 17.38]).buffer(25000).bounds()

# ── GEE Asset base path ───────────────────────────────────────────────────────
# Replace with your own GEE Cloud Project asset path.
# Format: "projects/YOUR_GEE_PROJECT_ID/assets/"
# To use with a different city, change the asset names in the
# classify_and_assess() function (veg_Hy_*, dev_Hy_*, etc.)
# to match your own asset naming convention.
# Training/validation coordinates for all 12 city-year combinations
# used in this study are provided in /sample_points/Sample_Points_All_12CityYear.csv
GEE_ASSET_BASE = "projects/YOUR_GEE_PROJECT_ID/assets/"


# =============================================================================
# CLOUD MASKING
# =============================================================================

def mask_clouds_strict(img):
    """
    Strict QA_PIXEL mask: removes cloud, shadow, snow, dilated cloud,
    cirrus. Requires clear (bit 6) flag. Best for low-cloud scenes.
    """
    QA = img.select("QA_PIXEL")
    return img.updateMask(
        QA.bitwiseAnd(1 << 0).eq(0)
        .And(QA.bitwiseAnd(1 << 1).eq(0))
        .And(QA.bitwiseAnd(1 << 2).eq(0))
        .And(QA.bitwiseAnd(1 << 3).eq(0))
        .And(QA.bitwiseAnd(1 << 4).eq(0))
        .And(QA.bitwiseAnd(1 << 5).eq(0))
        .And(QA.bitwiseAnd(1 << 6).neq(0))
    )


def mask_clouds_relaxed(img):
    """
    Relaxed QA_PIXEL mask: removes only cloud and cloud shadow (bits 3–4).
    Used as fallback when strict masking leaves < 1000 valid pixels.
    """
    QA = img.select("QA_PIXEL")
    return img.updateMask(
        QA.bitwiseAnd(1 << 3).eq(0)
        .And(QA.bitwiseAnd(1 << 4).eq(0))
    )


def apply_scale_factors(image):
    """Apply Landsat C2L2 scale and offset corrections."""
    optical = image.select('SR_B.*').multiply(0.0000275).add(-0.2)
    thermal = image.select('ST_B10').multiply(0.00341802).add(149.0)
    return image.addBands(optical, overwrite=True).addBands(thermal, overwrite=True)


# =============================================================================
# SPECTRAL INDICES AND FEATURE ENGINEERING
# =============================================================================

def add_tasseled_cap(image):
    """
    Tasseled Cap Transformation (Brightness TC1, Greenness TC2, Wetness TC3)
    Coefficients: Baig et al. (2014) for Landsat 8 OLI.
    """
    b2 = image.select("SR_B2"); b3 = image.select("SR_B3")
    b4 = image.select("SR_B4"); b5 = image.select("SR_B5")
    b6 = image.select("SR_B6"); b7 = image.select("SR_B7")

    TC1 = (b2.multiply(0.3029).add(b3.multiply(0.2786))
             .add(b4.multiply(0.4733)).add(b5.multiply(0.5599))
             .add(b6.multiply(0.5080)).add(b7.multiply(0.1872))
             .rename("TC1"))
    TC2 = (b2.multiply(-0.2941).add(b3.multiply(-0.2430))
             .add(b4.multiply(-0.5424)).add(b5.multiply(0.7276))
             .add(b6.multiply(0.0713)).add(b7.multiply(-0.1608))
             .rename("TC2"))
    TC3 = (b2.multiply(0.1511).add(b3.multiply(0.1973))
             .add(b4.multiply(0.3283)).add(b5.multiply(0.3407))
             .add(b6.multiply(-0.7117)).add(b7.multiply(-0.4559))
             .rename("TC3"))

    return image.addBands([TC1, TC2, TC3])


def add_normalized_bci(image, region):
    """
    Biophysical Composition Index (BCI) — Deng & Wu (2012).
    Normalises TC1 (H), TC2 (V), TC3 (L) to [0,1] before computing:
        BCI = ((H + L) / 2 - V) / ((H + L) / 2 + V)
    """
    stats = image.select(["TC1", "TC2", "TC3"]).reduceRegion(
        reducer=ee.Reducer.minMax(),
        geometry=region, scale=30,
        maxPixels=1e13, bestEffort=True
    )

    def scale_norm(band, mnk, mxk):
        mn = ee.Number(ee.Algorithms.If(stats.contains(mnk), stats.get(mnk), 0))
        mx = ee.Number(ee.Algorithms.If(stats.contains(mxk), stats.get(mxk), 1))
        d  = ee.Number(ee.Algorithms.If(mx.subtract(mn).eq(0), 1, mx.subtract(mn)))
        return image.select(band).subtract(mn).divide(d)

    H = scale_norm("TC1", "TC1_min", "TC1_max").rename("H")
    V = scale_norm("TC2", "TC2_min", "TC2_max").rename("V")
    L = scale_norm("TC3", "TC3_min", "TC3_max").rename("L")

    img2 = image.addBands([H, V, L])
    H2 = img2.select("H"); V2 = img2.select("V"); L2 = img2.select("L")
    d   = H2.add(L2).divide(2).add(V2)
    BCI = (H2.add(L2).divide(2).subtract(V2)
             .divide(d.where(d.abs().lt(0.0001), 0.0001))
             .rename("BCI"))

    return img2.addBands(BCI)


def add_glcm_texture(image):
    """
    GLCM texture features (contrast, entropy) from NIR band (SR_B5).
    Window size: 5×5 pixels.
    """
    nir  = image.select("SR_B5").multiply(65535).toByte().rename("NIR")
    glcm = nir.glcmTexture(size=5)
    return image.addBands([
        glcm.select("NIR_contrast").rename("GLCM_contrast"),
        glcm.select("NIR_ent").rename("GLCM_entropy")
    ])


def add_ebbi(image):
    """
    Enhanced Built-up and Bareness Index (EBBI) — As-syakur et al. (2012).
    EBBI = (SWIR1 - NIR) / (10 × sqrt(SWIR1 + TIR))
    """
    s = image.select('SR_B6')   # SWIR1
    n = image.select('SR_B5')   # NIR
    t = image.select('ST_B10')  # TIR
    d = s.add(t).sqrt().multiply(10)
    return image.addBands(
        s.subtract(n).divide(d.where(d.eq(0), 0.0001)).rename("EBBI")
    )


def add_indices(image, region):
    """Add all spectral indices and texture features to the image stack."""
    # Standard normalised indices
    image = image.addBands([
        image.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI"),
        image.normalizedDifference(["SR_B6", "SR_B5"]).rename("NDBI"),
        image.normalizedDifference(["SR_B3", "SR_B5"]).rename("NDWI"),
    ])
    # SAVI
    image = image.addBands(image.expression(
        '((NIR - RED) / (NIR + RED + 0.5)) * 1.5',
        {'NIR': image.select("SR_B5"), 'RED': image.select("SR_B4")}
    ).rename("SAVI"))
    # UI
    image = image.addBands(
        image.normalizedDifference(["SR_B7", "SR_B5"]).rename("UI")
    )
    # Tasseled Cap + BCI + GLCM + EBBI
    image = add_tasseled_cap(image)
    image = add_normalized_bci(image, region)
    image = add_glcm_texture(image)
    image = add_ebbi(image)
    return image


# =============================================================================
# IMAGE LOADER
# =============================================================================

def get_image(scene_id):
    """
    Load a single Landsat scene, apply adaptive cloud masking,
    scale factors, clip to AOI, and compute all feature bands.

    Masking strategy:
        - Strict mask applied first; pixel count checked at 300 m.
        - If < 1000 valid pixels remain, relaxed mask used instead.
    """
    raw = ee.Image(scene_id)
    px  = (apply_scale_factors(mask_clouds_strict(raw))
           .clip(aoi).select("SR_B5")
           .reduceRegion(ee.Reducer.count(), aoi, 300, maxPixels=1e9)
           .getInfo().get("SR_B5", 0))

    img = mask_clouds_relaxed(raw) if px < 1000 else mask_clouds_strict(raw)
    print(f"  {'⚠ Relaxed' if px < 1000 else '✓ Strict'} mask ({px} px)")

    img = apply_scale_factors(img).clip(aoi)
    img = add_indices(img, aoi)
    return img


# =============================================================================
# AREA COMPUTATION
# =============================================================================

def compute_areas(classified):
    """Compute mapped area (km²) per class from classified image."""
    grps = (ee.Image.pixelArea().addBands(classified)
            .reduceRegion(
                reducer=ee.Reducer.sum().group(groupField=1, groupName="g"),
                geometry=aoi, scale=30, maxPixels=1e13)
            .get("groups").getInfo())
    d = {e["g"]: e["sum"] / 1e6 for e in grps}
    return [d.get(i, 0) for i in range(4)]


# =============================================================================
# OLOFSSON (2014) AREA-ADJUSTED ACCURACY ASSESSMENT
# =============================================================================

def olofsson_accuracy(cm_raw, areas_km2, label=""):
    """
    Area-adjusted accuracy assessment following Olofsson et al. (2014).
    
    Parameters
    ----------
    cm_raw    : list of lists — confusion matrix (rows=reference, cols=mapped)
    areas_km2 : list — mapped area per class in km²
    label     : str  — label for console output

    Returns
    -------
    dict : OA, CI (95%), UA, PA, area-adjusted estimates
    """
    cm  = np.array(cm_raw, dtype=float)
    n   = len(CLASS_LABELS)
    tot = sum(areas_km2)
    W   = np.array([a / tot for a in areas_km2])
    ni  = cm.sum(axis=1)
    ns  = np.where(ni == 0, 1, ni)

    p = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            p[i, j] = W[i] * (cm[i, j] / ns[i])

    OA  = float(np.sum(np.diag(p)))
    UA  = np.array([p[i, i] / p[i, :].sum() if p[i, :].sum() > 0
                    else 0. for i in range(n)])
    PA  = np.array([p[i, i] / p[:, i].sum() if p[:, i].sum() > 0
                    else 0. for i in range(n)])
    V   = float(np.sum([(W[i] ** 2) * (UA[i] * (1 - UA[i]))
                        / max(ns[i] - 1, 1) for i in range(n)]))
    CI  = 1.96 * np.sqrt(V)
    adj = np.array([p[:, j].sum() * tot for j in range(n)])

    tag = f" — {label}" if label else ""
    print(f"\n  ══ Olofsson 2014{tag} ══")
    print(f"  OA (adjusted): {OA * 100:.2f}%  ±{CI * 100:.2f}% (95% CI)")
    print(f"\n  {'Class':<14}{'UA':>8}{'PA':>8}"
          f"{'Mapped(km²)':>13}{'Adjusted(km²)':>14}")
    for i in range(n):
        print(f"  {CLASS_LABELS[i]:<14}{UA[i]*100:>7.1f}%{PA[i]*100:>7.1f}%"
              f"{areas_km2[i]:>13.1f}{adj[i]:>14.1f}")

    return {'OA': OA, 'CI': CI, 'UA': UA, 'PA': PA, 'adj': adj}


# =============================================================================
# COORDINATE EXPORT (training + validation points → Google Drive)
# =============================================================================

def export_coords(train_pts, test_pts, city, year_suffix):
    """
    Export training and validation point coordinates to Google Drive as CSV.
    Output folder : RSASE_SamplePoints/
    Columns       : City | Year | Longitude | Latitude | Class_Label | Split
    """
    def tag(fc, split_label):
        return fc.map(lambda f: f.set({
            'City':        city,
            'Year':        year_suffix,
            'Split':       split_label,
            'Longitude':   f.geometry().coordinates().get(0),
            'Latitude':    f.geometry().coordinates().get(1),
            'Class_Label': f.get('class')
        }))

    combined = tag(train_pts, 'Train').merge(tag(test_pts, 'Validation'))

    task = ee.batch.Export.table.toDrive(
        collection     = combined,
        description    = f"Coords_{city}_{year_suffix}",
        folder         = "RSASE_SamplePoints",
        fileNamePrefix = f"Coords_{city}_{year_suffix}",
        fileFormat     = "CSV",
        selectors      = ['City', 'Year', 'Longitude',
                          'Latitude', 'Class_Label', 'Split']
    )
    task.start()
    print(f"  ✓ Coordinate export started → "
          f"Drive/RSASE_SamplePoints/Coords_{city}_{year_suffix}.csv")
    print(f"    → Go to GEE Tasks panel and click RUN to execute.")


# =============================================================================
# MAIN CLASSIFICATION FUNCTION
# =============================================================================

def classify_and_assess(scene_id, year_suffix, year_label,
                         city="Hyderabad", bands=BANDS):
    """
    Full LULC classification pipeline for one city-year:
        1. Load and preprocess Landsat scene
        2. Spatial block train/validation split (3.5 km blocks, SEED=42)
        3. Sample spectral features at training points
        4. Train Random Forest classifier (500 trees)
        5. Classify full image
        6. Compute confusion matrix, OA, Kappa
        7. Compute mapped areas and Olofsson-adjusted estimates
        8. Export training/validation coordinates to Drive

    Parameters
    ----------
    scene_id    : str  — GEE Landsat scene asset ID
    year_suffix : str  — short year code for asset names (e.g. '25')
    year_label  : str  — display label (e.g. '2025')
    city        : str  — city name (default 'Hyderabad')
    bands       : list — feature band names

    Returns
    -------
    dict : classified image, accuracy metrics, areas, Olofsson results
    """

    print(f"\n{'═' * 60}")
    print(f"  {city} {year_label}  |  {scene_id.split('/')[-1]}")
    print(f"  Features : {len(bands)} bands")
    print(f"  Split    : SPATIAL BLOCK (3.5 km, SEED={SEED})")
    print(f"{'═' * 60}")

    # ── 1. Load image ──
    image = get_image(scene_id)

    # ── 2. Spatial block split ──
    bounds    = aoi.bounds()
    coords    = ee.List(bounds.coordinates().get(0))
    lon_min   = ee.Number(ee.List(coords.get(0)).get(0))
    lat_min   = ee.Number(ee.List(coords.get(0)).get(1))
    block_deg = ee.Number(3500).divide(111000.0)   # 3.5 km in degrees

    def assign_block(f):
        lon = ee.Number(f.geometry().coordinates().get(0))
        lat = ee.Number(f.geometry().coordinates().get(1))
        bx  = lon.subtract(lon_min).divide(block_deg).floor()
        by  = lat.subtract(lat_min).divide(block_deg).floor()
        bid = bx.multiply(1000).add(by)
        return f.set('br', bid.add(SEED).mod(97).divide(97))

    # ── 3. Load GEE sample point assets ──
    assets = {
        0: f"veg_Hy_{year_suffix}",
        1: f"dev_Hy_{year_suffix}",
        2: f"wat_Hy_{year_suffix}",
        3: f"oth_Hy_{year_suffix}"
    }

    all_pts = None
    for cls, asset in assets.items():
        fc = ee.FeatureCollection(GEE_ASSET_BASE + asset).map(
            lambda f: f.set("class", cls))
        all_pts = fc if all_pts is None else all_pts.merge(fc)

    blocked   = all_pts.map(assign_block)
    train_pts = blocked.filter(ee.Filter.lt('br', SPLIT))
    test_pts  = blocked.filter(ee.Filter.gte('br', SPLIT))

    tr = train_pts.size().getInfo()
    te = test_pts.size().getInfo()
    print(f"  Train: {tr}  |  Test: {te}")

    if tr < 50:  raise ValueError(f"Too few training points ({tr})")
    if te < 20:  raise ValueError(f"Too few test points ({te})")

    # ── 4. Export coordinates ──
    export_coords(train_pts, test_pts, city=city, year_suffix=year_label)

    # ── 5. Class distribution ──
    print("  Class distribution:")
    for cls, name in enumerate(CLASS_LABELS):
        n_tr = train_pts.filter(ee.Filter.eq("class", cls)).size().getInfo()
        n_te = test_pts.filter(ee.Filter.eq("class", cls)).size().getInfo()
        print(f"    {name:<12}: train={n_tr}  test={n_te}")

    # ── 6. Sample spectral features ──
    train_set = image.select(bands).sampleRegions(
        collection=train_pts, properties=["class"], scale=30, tileScale=4)
    test_set  = image.select(bands).sampleRegions(
        collection=test_pts,  properties=["class"], scale=30, tileScale=4)

    # ── 7. Train Random Forest ──
    clf = ee.Classifier.smileRandomForest(
        numberOfTrees    = N_TREES,
        variablesPerSplit= 4,
        minLeafPopulation= 2,
        bagFraction      = 0.7,
        seed             = SEED
    ).train(
        features      = train_set,
        classProperty = "class",
        inputProperties= bands
    )

    # ── 8. Classify ──
    classified = image.select(bands).classify(clf)

    # ── 9. Accuracy assessment ──
    tested      = test_set.classify(clf)
    conf_matrix = tested.errorMatrix("class", "classification")

    oa     = conf_matrix.accuracy().getInfo()
    kappa  = conf_matrix.kappa().getInfo()
    ua     = conf_matrix.consumersAccuracy().getInfo()
    pa     = conf_matrix.producersAccuracy().getInfo()
    cm_raw = conf_matrix.getInfo()
    n_test = sum(sum(row) for row in cm_raw)
    ci_k   = 1.96 * np.sqrt((oa * (1 - oa)) / max(n_test, 1))

    print(f"\n  ══ Accuracy — {city} {year_label} (SPATIAL BLOCK) ══")
    print(f"  OA    : {oa * 100:.2f}%")
    print(f"  Kappa : {kappa:.4f}  ±{ci_k:.4f}")
    print(f"\n  Confusion Matrix:")
    for i, row in enumerate(cm_raw):
        print(f"    {CLASS_LABELS[i]:<12}: {row}")

    ua_vals = [ua[0][i] for i in range(4)]
    pa_vals = [pa[i][0] for i in range(4)]

    print(pd.DataFrame({
        "Class": CLASS_LABELS,
        "UA(%)": [f"{v * 100:.1f}" for v in ua_vals],
        "PA(%)": [f"{v * 100:.1f}" for v in pa_vals]
    }).to_string(index=False))

    # ── 10. Area + Olofsson ──
    areas_km2 = compute_areas(classified)
    print(pd.DataFrame({
        "Class":      CLASS_LABELS,
        "Mapped km²": [f"{a:.1f}" for a in areas_km2]
    }).to_string(index=False))

    olf = olofsson_accuracy(cm_raw, areas_km2, label=f"{city} {year_label}")

    return {
        'classified': classified,
        'oa':         oa,
        'kappa':      kappa,
        'ci_kappa':   ci_k,
        'ua':         ua_vals,
        'pa':         pa_vals,
        'cm_raw':     cm_raw,
        'areas_km2':  areas_km2,
        'olofsson':   olf
    }


# =============================================================================
# RUN — Change scene_id and year parameters for 2015 / 2020 / 2025
# =============================================================================

# ── 2015 ──
# result = classify_and_assess(
#     scene_id    = "LANDSAT/LC08/C02/T1_L2/LC08_144048_20150413",
#     year_suffix = "15",
#     year_label  = "2015")

# ── 2020 ──
# result = classify_and_assess(
#     scene_id    = "LANDSAT/LC08/C02/T1_L2/LC08_144048_20200414",
#     year_suffix = "20",
#     year_label  = "2020")

# ── 2025 ──
result = classify_and_assess(
    scene_id    = "LANDSAT/LC08/C02/T1_L2/LC08_144048_20250414",
    year_suffix = "25",
    year_label  = "2025")

# =============================================================================
# VISUALISE
# =============================================================================

vis = {
    'min': 0, 'max': 3,
    'palette': ['#2d6a4f', '#e63946', '#0077b6', '#f4a261']
}
# Vegetation=green | Built-up=red | Water=blue | Others=orange

Map = geemap.Map()
Map.centerObject(aoi, 10)
Map.addLayer(result['classified'], vis, f"LULC Hyderabad")
Map
