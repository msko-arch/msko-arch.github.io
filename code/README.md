# Code behind the interactive pages

Research code as it was run for the pages on [msko-arch.github.io](https://msko-arch.github.io/). Each folder turns simulation output or public data into the data a page reads. The scripts were written for one project at a time, so paths are placeholders (`DATA/`, `MODEL/`, `WEATHER/`, `SITE/`, `INPUT/`) to point at your own copies of the inputs.

| Folder | Page | What it does |
|---|---|---|
| [`air-in-motion/`](air-in-motion/) | [Air in motion](https://msko-arch.github.io/air-in-motion/) | Reads OpenFOAM meshes and fields (ASCII polyMesh, `U`, `T`), cuts plans and sections, resamples them to regular grids and writes the binary files the particle page animates. |
| [`solaris-desk-glare/`](solaris-desk-glare/) | [Solaris desk glare](https://msko-arch.github.io/solaris-desk-glare/) | Builds two Radiance scenes from the Solaris model (the final façade and a plain curtain wall), runs annual daylight coefficients for 123 desks, checks direct sun in view and writes hourly glare and desk illuminance. |
| [`songpa-heat-table/`](songpa-heat-table/) | [Songpa heat table](https://msko-arch.github.io/songpa-heat-table/) | Builds 250 m cells across Seoul from Landsat, sensors and population data; models surface and air temperature with block cross-validation; estimates the Helio City effect with a synthetic control. The step that writes the page's scenario tables was not saved and is not included. |
| [`daeseong-five-rooms/`](daeseong-five-rooms/) | [Five rooms, Daeseong-dong](https://msko-arch.github.io/daeseong-five-rooms/) | Notebook cells as run: slope-aware walking network, school flows, synthetic population and 1,000 futures, sightlines, winter and summer reach, NSGA-III room placement. A record of the computation, not a standalone pipeline. |
| [`facade-and-openings/`](facade-and-openings/) | [Solaris façade control](https://msko-arch.github.io/solaris-facade-control/), [New Era openings](https://msko-arch.github.io/new-era-openings/) | Applies control rules for fins, blinds and openings to hourly weather and glare data. |

## Requirements

Python 3.10+, NumPy, SciPy, pandas, Matplotlib. The glare study also needs Radiance (`rcontrib`, `oconv`, `rtrace`, `gendaymtx`, `obj2mesh`); `pip install pyradiance` provides the binaries.

## Order of work

**Air in motion.** `openfoam_extract.py CASE TIME OUT.npz` for each 3D case, then `ne.py` for plans and sections. For the 2D atrium runs, `openfoam_cellcentres_2d.py` then `sol.py`. `export2.py` writes the page data.

**Solaris desk glare.** `desks.py` (desk positions and view directions), `scene2.py` (both façades), `mkrad.py` (Radiance meshes), `sun.py` (sun positions from the weather file), `run_dc.sh` (daylight coefficients), `vis.py` (sun in view), `final.py` (DGP, glare share, sDA), `plan.py` and `export.py` (page data).

**Songpa heat table** and **Daeseong five rooms**: see the README in each folder.

Results and their limits are described on each page. The scripts were written by an AI coding assistant (Claude, Anthropic) at the author's request; who did what is set out in the [root README](../README.md).
