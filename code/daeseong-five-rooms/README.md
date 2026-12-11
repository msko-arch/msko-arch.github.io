# Daeseong five rooms: analysis code as run

Code behind [Daeseong five rooms](https://msko-arch.github.io/daeseong-five-rooms/), copied from the analysis notebook in which it was run. Nothing here was rewritten for publication. The only changes:
- local paths are replaced with `INPUT/` (raw inputs) or paths relative to the work folder;
- one line, the age-band counts used to calibrate the synthetic population, is replaced with a load from `INPUT/age_pyramid.npy`, because those counts come from the studio team's material.

## What is here

| File | What it is |
|---|---|
| `pipeline_cells.py` | The 132 notebook cells of the final replay, in the order they were re-run. Each is headed with its cell number and purpose. |
| `replay_driver_cells.py` | The cells that ran that replay, including the patches applied to some cells along the way (for example the corrected plan georeference). |
| `replay.py` | The helper those cells use to re-execute notebook cells in order. It reads the notebook, which is not published. |
| `fresh_futures_cells.py` | Later cells: the fixed plans in 1,000 fresh futures, the check against the stored 40-future meeting index, and the representative student and older-resident routes. |
| `modules/` | Helper scripts the cells load with `exec`: walking speed on slopes and the energy cost of walking (`common.py`), model context, plan georeference, winter rest-limited reach, summer sun, shade and UTCI. |

## Main steps

1. **Site and buildings.** Clip the building register to the site boundary traced from the team's master plan, then classify use and age and flag vacant-house candidates.
2. **Walking network.** Build it from road centrelines inside the site, OSM outside it, and alleys derived from the gaps between building footprints. Slope per segment comes from the DEM.
3. **School walks.** Assign flows from homes to schools with a Huff model, then count exposure to traffic lanes and vacant frontage.
4. **Synthetic population and futures.** Build a synthetic population, then run a 2035 vacancy simulation with a Gompertz-fitted life table and migration calibrated to the population trend. Sample 1,000 futures by Latin hypercube.
5. **Room placement.**
   - Model sightlines from homes and evening walks.
   - Measure winter sun and ice, and rest-limited reach for older residents.
   - Model summer shade and UTCI, using OpenFOAM pedestrian wind for four directions.
   - Run NSGA-III (pymoo) over 40 futures, then evaluate the revision against the compromise plan in all 1,000 futures.
6. **Checks.**
   - Compare modelled heat with Landsat surface temperature.
   - Compare the coarse and the 1 m CFD mesh.
   - Test sensitivity to walking speed and heat weight.
   - Measure Sentinel-2 greening at empty and lived-in houses.
7. **Page data.** Cell 177 ("인터랙티브 도구용 데이터 묶기") bundles the numbers the page reads. The page itself only reads these precomputed results; nothing is simulated in the browser.

## Inputs (not included)

- Building register for Mokpo (`F_FAC_BUILDING_46110`, national spatial data portal)
- vworld road centrelines, OSM ways and a DEM crop
- Landsat and Sentinel-2 crops (via Microsoft Planetary Computer)
- the Mokpo TMYx weather file (climate.onebuilding.org)
- public streetlight data (data.go.kr)

Team material is not published:
- the team's master-plan PDF (site boundary, corridor, hub positions)
- the age-band counts

## Can it be re-run?

Not as it stands. The cells were written in a live notebook and rely on variables from earlier cells and on intermediate files (`.pkl`, `.gpkg`) that are not published. They show what was computed and how. With the inputs above and the cells run in the listed order, the pipeline can be rebuilt, but nobody has re-run it outside the original environment.

Libraries used: geopandas, networkx, scipy, scikit-learn, pymoo and rasterio. The four OpenFOAM wind runs were set up from these cells and run in separate shell cells, which are not included.
