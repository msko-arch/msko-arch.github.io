# Songpa heat table: analysis code as run

Scripts behind [Songpa heat table](https://msko-arch.github.io/songpa-heat-table/), copied as they were run. The only change from the originals is that local paths are replaced with `INPUT/` (raw inputs) or paths relative to the folder.

## What is here

The scripts are listed in the order they were run.

| Script | What it does | Writes |
|---|---|---|
| `exp/seoul_comp.py` | Summer Landsat composites for Seoul: land-surface-temperature anomaly, NDVI and a water mask | `seoul_lstanom.npy`, `seoul_ndvi.npy`, `seoul_water.npy` |
| `exp/cells.py` | Builds 250 m cells across Seoul with surface temperature, vegetation, albedo, built-up index, distance to water, night population and older residents' share | `cells_seoul.csv` |
| `exp/ml.py` | Gradient-boosted model of cell surface temperature with 10-fold cross-validation over 3 km blocks, plus SHAP. The page's "R² 0.83" is the physical-features-only model (`gbm_physical_only_r2`). | `ml_results.json`, `cells_seoul_cv.csv` |
| `exp/mgwr_run.py` | Multiscale geographically weighted regression on a 1,200-cell sample | `mgwr_results.json` |
| `exp/ts_build.py`, `exp/sc.py` | Annual summer series 1999–2025 for Songpa blocks | `ts_blocks.npz` |
| `exp/sc2.py` | Synthetic control for Helio City. Construction is dated from NDVI; the comparison is against donor blocks, with placebo tests. This is the source of the −3.0 °C. | `sc_results.json` |
| `exp/sensors.py`, `exp/airmodel.py` | Afternoon air temperature from the S-DoT street sensors (Jul–Aug), with a block-cross-validated ridge model | `airmodel_cv.json`, `sensors_cv.csv` |
| `exp/exposure.py`, `exp/exposure2.py` | Air-temperature anomaly map, weighted by afternoon living population | `air_model_final.json`, `exposure_results.json` |
| `exp/nested_air_models_cell604.py` | Notebook cell: nested air-temperature models with residuals by street type | `nested_results.json` |
| `sat/reg.py`, `sat/zones.py`, `sat/deep.py` | Aligns the site model with OSM buildings, defines zones and reads per-scene surface temperature for Bangi-dong | `reg.json`, `zones_tm.json` |

## Not here

The step that turns these results into the three scenario tables the page reads (`states.json`, `tool_cells.json`) was run as an inline command and was not saved as a script, so it is not published. The page only reads those precomputed numbers; nothing is modelled in the browser. The scenario effects are model estimates, not measured effects.

## Inputs (not included)

- Landsat Collection 2 Level-2 summer scenes (USGS)
- Seoul S-DoT sensor readings and locations
- Seoul living-population data (Seoul Open Data Plaza)
- OSM buildings
- the site outlines (`site_hulls.json`)

## Can it be re-run?

Yes, in the order above, given the inputs. Nobody has re-run it outside the original environment.

Libraries used: NumPy, pandas, SciPy, scikit-learn, shap, mgwr, pyproj, shapely and scikit-image.
