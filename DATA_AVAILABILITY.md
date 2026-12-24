# Data Availability

This repository contains **code, metrics, figures and reports** — not the raster data.
The input stack is 13 GB and the model outputs 16 GB, so neither is version-controlled.
Everything excluded is either a public download or regenerable from the scripts here.

## Source datasets (public, not redistributed here)

| Dataset | Provider | Notes |
|---|---|---|
| DMV0125 — 12.5 m DEM | GURS (Surveying and Mapping Authority of Slovenia) | ASCII XYZ tiles; converted by `00a_DMV0125_to_geotiff.py` |
| RABA — actual land use | MKGP (Ministry of Agriculture, Forestry and Food) | Release used: **2026-06-30**, 1,698,891 polygons. Monthly releases from 2015 onward |
| DTM_SLO hydrography / roads | GURS | Watercourses (537,172 lines), roads (162,435 lines) |
| Flood warning map (Opozorilna karta poplav, OPKP, version 2) | DRSV (Slovenian Water Agency) | **The target variable**: union of the frequent (edition 2017-12), rare and extremely rare (2014-12) classes. Files `DRSV_OPKP_POGOSTE_POPL`, `DRSV_OPKP_REDKE_POPL`, `DRSV_OPKP_ZR_POPL` |
| IKPN Q500 flood hazard | DRSV (Slovenian Water Agency) | 500-year return period; not the training target; used to compare two targets and as a baseline in the report test (09s, edition of August 2026) |
| Pedological (soil) map | — *provider unverified in the scripts* | 7,976 polygons |
| Lithology 1:250,000 | — *provider unverified in the scripts* | 4,551 polygons, ESRI:102109 |
| Hydrogeological units | — *provider unverified in the scripts* | 2,418 polygons, LAWA sub-codes, EPSG:4326 |
| E-OBS gridded rainfall | ECMWF / Copernicus | `rr_ens_mean_0.1deg` |

Provider names marked *unverified* are not stated in the generating scripts; confirm
before citing.

## Regenerating what is excluded

Run stages in the order given in `README.md`. The final maps, models, samples and inputs are also on Zenodo
(https://doi.org/10.5281/zenodo.23726819).

| Excluded | Regenerate with |
|---|---|
| `01_Input_Features/*.tif` (13 GB) | stages 00–03 on the source downloads, then `00y` (corrected HAND, flow accumulation, hydrogeology) |
| `LULC.tif`, `raba_frac_202606.tif` | `02a_raba_fractions.py` + `02b_make_lulc.py` |
| `02_Collinearity/samples_balanced_masked.csv` | `04_iterative_collinearity.py` |
| `03_Samples/<run>/`, `04_Models/<run>/` | `05v2_train.py` (`MAP_SIZE`, `TAG`) |
| `06_Probability_Maps/`, `07_Classified_Maps/` | `06v2_predict.py`, `07w_prevalence_threshold.py` |
| `**/fold_assignments.csv` | `08e_spatial_cv_v2.py` |

## What *is* in the repository

- **`00_Scripts/`**: all scripts, numbered in execution order
- **`02_Collinearity/`**: VIF screening, correlation matrix, `selected_features.txt`
- **`05_Results/`**: hold-out metrics and predictions per run; `exploratory_studies/` (tables of the first-predictor-set
  studies reported in the supplement)
- **`08_Validation/`**, **`09_Analysis/`**: validation and analysis tables
- **`10_Documentation/`**: codebooks, `RABA_LULC_Conversion.docx`, `dataset_inventory.md`/`.csv`
- **`99_Logs/`**: stage logs

Local copies of the third-party inputs used by stages 08f and 09d–09o are kept in `00_External_Data/` (not in git).
