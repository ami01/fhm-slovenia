# FSM Slovenia — Pipeline

Flood susceptibility mapping for Slovenia using Random Forest, XGBoost, CatBoost and a
PyTorch MLP, at 12.5 m across the whole country (258.8 M cells, EPSG:3794).

Code and results for: Arora, A., Petan, S. *Validating national flood susceptibility maps beyond their training inventory with civil-protection reports: a test in Slovenia* (manuscript).
The manuscript itself is not part of this repository. The maps, conditioning factors, trained models and samples are
on Zenodo: https://doi.org/10.5281/zenodo.23726819 (CC BY 4.0). Code licence: MIT.

### Changes in v1.2.1: intervals of the report test, and the source of the flood inventory

- The reports cluster in space, so the 95 % intervals now come from resampling 10 km blocks (`09j`). They are wider; the point values are those of
  v1.2.0. Ensemble AUC 0.767 (0.746-0.786, was 0.761-0.774), gain over HAND 0.057 (0.040-0.075, was 0.053-0.061), ratio of flagged shares at the
  screening threshold 3.3 (2.9-3.8, was 3.2-3.5).
- New `within_block.csv`: flood and comparison sites of the same block only. The gain over HAND is then 0.029 (0.018-0.039).
- New stage `09s` and `checks.csv`: single values quoted in the article, such as the official 500-year flood zone as a baseline.
- The training inventory is the national flood warning map (Opozorilna karta poplav, version 2), not the IKPN Q500 layer named in earlier data notes.
  `DATA_AVAILABILITY.md` and `10_Documentation/dataset_inventory.md` are corrected. `01c_merge_flood_zones.py` builds the Q500 variant, not the
  published inventory. No model, map or raster changed.

### Correction in v1.2.0: the report test

Up to v1.1.0 the test against civil-protection reports left out flood sites inside the flood inventory but kept the 1,590
comparison sites (of 28,924 wind, snow and ice sites) inside it. Both classes are now restricted to sites outside the
inventory: 5,019 river-flood and 27,334 comparison sites. Use the v1.2.0 tables; the older values should not be quoted.

| Ensemble map | up to v1.1.0 | v1.2.0 |
|---|---|---|
| Ratio of flagged shares, flood to comparison sites, screening threshold (0.57) | 2.5 | 3.3 |
| The same at the prevalence threshold (0.885) | 1.6 | 3.9 |
| AUC, all dates / August 2023 | 0.732 / 0.765 | 0.767 / 0.801 |
| AUC of HAND alone | 0.688 | 0.710 |

Changed: stages `09i`, `09j`, `09m`, `09n`, `09o`, the table builders `10x` and `10xb`, and their outputs in
`09_Analysis/incident_reports`, `incident_baselines*`, `operating_curve`, `resolution` and `aoa/incidents_by_aoa.csv`. New tables in
`09_Analysis/incident_baselines/`: `thresholds.csv`, `distance.csv`, `regimes.csv`. The shares of flood sites flagged, the hold-out, the spatial
and base-rate tests, and the exposure results did not change. The incident log itself is restricted and not included.

The figures of the report test can be redrawn from the tables here (`10zf`). The supplement table builder `10x` also needs the rasters
from Zenodo and the sample-level hold-out predictions, which stage `05v2` regenerates.

### Start here

| Document | What it covers |
|---|---|
| **[PROGRESS.md](PROGRESS.md)** | What was done, all results, defects found, compute cost, open decisions |
| **[10_Documentation/dataset_inventory.md](10_Documentation/dataset_inventory.md)** | Every dataset: type, resolution, rows × cols, source, derivation |
| **[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)** | Where the source data comes from and how to regenerate what isn't shipped |
| **[99_Logs/stage_timings.csv](99_Logs/stage_timings.csv)** | Measured duration of every stage, failures included |
| This file | Execution order, folder layout, dependency graph, caveats |

Reproduce the environment with `requirements.txt` or `environment.yml` (`statsmodels`, `shap` and `openpyxl>=3.1` are needed).

Scripts in `00_Scripts/` are numbered in execution order. The repository holds **one run only**: the published one
(corrected predictors, leak-free protocol). The first exploratory run was removed on 2026-11-20; its code is in git
history and in releases v1.0.2 and v1.1.0, and the small tables behind the supplement's "exploratory studies" section are kept in
`05_Results/exploratory_studies/`. Stage names such as `05v2`, `06v2`, `08v2` are kept because the supplement cites them.

---

## Folder layout

| Folder | Contents |
|---|---|
| `00_External_Data/` | Third-party inputs (not in git): ARSO warning units `geo_static.json`, civil-protection incident log, 227-catchment CN `CN_zonal_stats_227catchments.gpkg`, DRSV `DRSV_IKPN_Q500/`, `Adm_boundaries/` |
| `00_Scripts/` | All scripts, numbered in execution order |
| `01_Input_Features/` | The 20 conditioning factors + flood inventory `Flooded_NoFlood.tif` (12.5 m, EPSG:3794); HAND, flow accumulation and hydrogeology are the corrected layers (00y) |
| `02_Collinearity/` | VIF screening, correlation matrix, `selected_features.txt` |
| `03_Samples/` | Sample points (`samples_{train,test}_<size>.csv`) and, per run, the extracted features (`<run>/samples_{train,test}.parquet`) |
| `04_Models/` | Trained models and `thresholds.json`, one folder per run |
| `05_Results/` | Hold-out metrics per run (sample-level predictions are regenerated by stage 05); `exploratory_studies/` |
| `06_Probability_Maps/` | National probability rasters per run |
| `07_Classified_Maps/` | Binary maps per run (`10x` screening threshold, `10x_prev` prevalence threshold) |
| `08_Validation/` | Hold-out validation summary and thresholds of the `10x` run |
| `09_Analysis/` | Spatial CV, transfer tests, SHAP, AOA, incident reports, warning units, catchments, over-flagging, resolution, input audit |
| `10_Documentation/` | Codebooks, RABA→LULC conversion, scripts summary, dataset inventory |
| `99_Logs/` | Stage logs |
| `supp_tables/` | Complete machine-readable tables summarised in the supplement |

**Runs** (the same folder name in 03–07): `10x` is the published model set (500 000 samples per class); `1x`–`4x` are the
sampling-intensity runs; `10x_hardneg` the hard-negative sensitivity test; `1x_ablation_base` / `1x_ablation_noLULC` the
paired land-use ablation; `10x_prev` / `10x_hardneg_prev` the maps at the prevalence threshold.

---

## Execution order

| Stage | Scripts | What |
|---|---|---|
| 00–03 | `00a`–`00d`, `01a`–`01j`, `02a`–`02c`, `03a`–`03c` | DEM assembly, conditioning factors, LULC from RABA, grid alignment (done once; reference the original data locations) |
| 00z, 00y | `00z_input_audit`, `00y_rebuild_features_v2` | Input audit; rebuild of the faulty layers (flow-path HAND, routed flow accumulation, hydrogeology) |
| 04 | `04_iterative_collinearity` | VIF screening → `02_Collinearity/selected_features.txt` |
| 03h | `03h_hard_negative_samples` | Hard-negative sample for the sensitivity test |
| 05 | `05v2_train` | Train RF, XGBoost, CatBoost, DNN + ensemble; thresholds on a validation split (`MAP_SIZE`, `TAG`, `DROP_FEATURES`) |
| 06 | `06v2_predict` | National prediction (`MODEL_TAG`) |
| 07 | `07w_prevalence_threshold` | Prevalence-correct threshold and maps |
| 08 | `08e_spatial_cv_v2`, `08f_transfer_tests`, `08g_fold_composition`, `08v2_shap` | Spatial block CV, buffer and regime transfer, fold composition, SHAP |
| 09 | `09d`–`09s` | Warning units, report rates and exposure, CN check, catchment skill, incident reports and baselines, over-flagging and agreement, operating curve, AOA, resolution, regime failures |
| 10 | `10e`, `10p`, `10s` (shared builders), `10t`, `10u`, `10w`, `10y`, `10z_*`, `10x`, `10xb` | Figures and supplement tables (`PACKAGE=<folder>` sets where the supplement tables are written); `10ze`, `10zf`: current figures |
| 11 | `11a`–`11c` | Codebook, RABA→LULC and scripts documents |
| 12 | `12a_zenodo_package` | Zenodo deposit |

`07v2_verify` and `09l_fr_hand_v2` compared the first and the corrected predictor set; their outputs are in
`09_Analysis/input_audit/`, and they cannot be rerun now that the first set is gone.

---

## Notes and caveats

**Nominal factors are encoded as integer codes** (soil, lithology, hydrogeology, land use): a modelling compromise,
tested in the exploratory encoding study (supplement).

**Paths.** Run `python3 00_Scripts/_repath.py --new-root <path>` on a new machine; stages 00–03 reference the original
data locations and are not rerun.
