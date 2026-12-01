# Urban LULC, LST and Landscape Fragmentation Analysis
# Indian Million-Plus Cities (2015–2025)

---

## Study

Urban morphology and divergent thermal trajectories: An integrated 
multi-city diagnostic framework for Indian million-plus cities (2015–2025)

**Published in:** Remote Sensing Applications: Society and Environment (Elsevier)
Volume 44, December 2026, Article 102271
DOI: https://doi.org/10.1016/j.rsase.2026.102271
Version of Record: 28 September 2026

---

## Platform

Google Earth Engine (GEE) | Python 3.12.13 (Google Colab)

---

## Data Source

Landsat 8 Collection 2 Level-2 (OLI/TIRS) imagery — USGS EarthExplorer  
https://earthexplorer.usgs.gov

---

## Cities

Hyderabad | Ahmedabad | Pune | Surat

---

## Analysis Period

2015 | 2020 | 2025

---

## Key Methods

- LULC Classification (Random Forest, 18-feature stack, spatial block cross-validation,      SEED=42)
- SHAP-based class-specific feature importance analysis
- LST retrieval (Landsat 8 C2L2 single-channel algorithm)
- LST–Spectral Index Pearson correlation analysis (Shapiro-Wilk normality + Q-Q plots)
- Global Moran's I — spatial autocorrelation validation of LST fields
  LST-based thermal anomaly classification (Global SD-threshold: μ ± nσ, five tiers)
- Surface Urban Heat Island (SUHI) quantification
- Thermal Intensity Ratio (TIR) — novel normalised metric
- Landscape fragmentation analysis (PyLandStats: PLAND, LPI, PD, ENN_MN, CONTAG)
- Water Body Cool Island (WBCI) Exponential Decay Modelling
  (scipy.optimize.curve_fit)

---

## Repository Structure

```
/scripts/
    LULC.py                             — LULC classification - based on 18 features stack
                                          
    shap_beeswarm_final.py              — SHAP beeswarm plot generation
                                          (4 cities × 3 years + averaged)

    wbci_decay_analysis.py              — WBCI exponential decay modelling
                                          (PCI curve fitting, R², RMSE)

    correlation_with_normality.py       — LST vs spectral indices
                                          Pearson correlation with
                                          Shapiro-Wilk normality assessment
                                          and Q-Q plot generation

    moran_spatial_autocorrelation.py    — Global Moran's I for LST spatial
                                          autocorrelation validation
                                          (all 12 city-year combinations)

    thermal_anomaly_sdthreshold.py      — LST thermal anomaly zone classification
                                          via Global SD-threshold (μ ± nσ)
                                          Produces Table 6 zone area data

    landscape_fragmentation.py          — Landscape fragmentation metrics
                                          via PyLandStats
                                          Produces Table 5 (PLAND, LPI, PD,
                                          ENN_MN, CONTAG)

/sample_points/
    Sample_Points_All_12CityYear.csv    — Training and validation point
                                          coordinates for all 12 city-year
                                          combinations (CSV format)
    Columns: City | Year | Longitude | Latitude |
             Class_Label | Class_Name | Split

    README_SamplePoints.md              — Column descriptions and spatial
                                          block cross-validation notes

/supplementary/
    Landsat_Scene_Metadata.csv          — Scene IDs, acquisition dates,
                                          Path/Row, cloud cover (%)
                                          for all 12 city-year scenes
```

---

## Dependencies
Python 3.12.13 (Google Colab)
| Library | Version Tested | Purpose |
|----------|----------------|---------|
| `earthengine-api` + `geemap` | Latest | Google Earth Engine interface, image processing, and LULC classification |
| `numpy` | ≥ 1.23 | Numerical computing and array operations |
| `pandas` | ≥ 1.5 | Tabular data handling and preprocessing |
| `rasterio` | ≥ 1.3 | Reading, writing, and exporting raster datasets |
| `scipy` | ≥ 1.9 | Scientific computing and exponential decay curve fitting (WBCI) |
| `shap` | ≥ 0.41 | SHAP explainability and feature importance visualization |
| `pylandstats` | ≥ 3.0 | Landscape fragmentation metrics |
| `esda` | ≥ 2.4 | Spatial autocorrelation analysis (Global Moran's I) |
| `libpysal` | ≥ 4.6 | Spatial weights for Moran's I |
| `matplotlib` | ≥ 3.6 | Visualization |
| `seaborn` | ≥ 0.12 | Visualization |

---

## Sample Points
raining and validation point coordinates for all 12 city-year combinations
are provided in `/sample_points/`.
Spatial block cross-validation used 3.5 km blocks (SEED=42), ensuring
geographic separation between training and test sets to minimise spatial
autocorrelation between splits.
Sample counts vary across city-years reflecting land cover availability
and heterogeneity; all city-years meet minimum per-class representation
thresholds (OA ≥ 95%, Kappa ≥ 0.93 across all 12 combinations).

---

## Supplementary Data
Scene-specific metadata (Scene IDs, acquisition dates, Path/Row, cloud cover)
are provided in `/supplementary/Landsat_Scene_Metadata.csv` and in
Supplementary Table S2 of the manuscript.

---

## Code Availability
Python analysis scripts are available in `/scripts/`.
GEE JavaScript scripts and full Colab notebooks will be uploaded upon
manuscript acceptance.


## Data Availability
Landsat 8 OLI/TIRS C2L2 imagery is freely accessible
via USGS EarthExplorer: https://earthexplorer.usgs.gov
For data or code requests during peer review, contact:
abhishekchakraborty392@gmail.com

---

## Licence

**Code** (`/scripts/`): [MIT License](LICENSE)
Copyright © 2026 Abhishek Chakraborty

**Data** (`/sample_points/`): [CC BY-NC 4.0](LICENSE_DATA)
If you use the sample point data, please cite this manuscript.

---

## Author

**Abhishek Chakraborty**  
MSc Geography (Advances in Remote Sensing and Urban GIS)  
Department of Geography, School of Earth Sciences  
Central University of Tamil Nadu

---

## Supervisor

**Prof. Sulochana Shekhar**  
Professor, Department of Geography, School of Earth Sciences  
Central University of Tamil Nadu

---

## Citation
Chakraborty, A., Shekhar, S., 2026. Urban morphology and divergent thermal trajectories: An integrated multi-city diagnostic framework for Indian million-plus cities (2015–2025). Remote Sens. Appl.: Soc. Environ. 44, 102271. https://doi.org/10.1016/j.rsase.2026.102271

**Author ORCID:** https://orcid.org/0009-0004-4794-4196
