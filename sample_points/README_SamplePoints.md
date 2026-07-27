# Sample Training and Validation Points

Coordinates for all training and validation points used in the
Random Forest LULC classification across all 12 city-year combinations.

## Column descriptions

| Column | Description |
|--------|-------------|
| City | Study city (Hyderabad / Ahmedabad / Pune / Surat) |
| Year | Analysis year (2015 / 2020 / 2025) |
| Longitude | WGS84 decimal degrees |
| Latitude | WGS84 decimal degrees |
| Class_Label | 0=Vegetation, 1=Built-up, 2=Water, 3=Others |
| Class_Name | Human-readable class label |
| Split | Train or Validation |

## Spatial block cross-validation

Points were split using ~3.5 km spatial blocks (SEED=42) to ensure
geographic separation between training and test sets, minimising
spatial autocorrelation between splits.

## Sample counts

Sample counts vary by city-year reflecting land cover availability
and spatial heterogeneity. All 12 city-years achieve OA >= 95%,
Kappa >= 0.93.

## Licence

These sample coordinates are released under CC BY-NC 4.0.
See LICENSE_DATA file in the repository root.

## Note

Sample_Points_All_12CityYear.csv will be uploaded upon manuscript acceptance.
