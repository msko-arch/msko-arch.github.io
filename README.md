# Interactive pages: Minseong Ko

These are the companion pages to my 2027 graduate application portfolio, served at <https://msko-arch.github.io/>. Each page lets a reader work with a result from one of my projects. All pages run on precomputed results: the browser only filters, applies rules and draws, and no simulation runs in the page.

## The seven pages

| Page | Input | Model or method | What the page shows |
|---|---|---|---|
| [Songpa heat table](https://msko-arch.github.io/songpa-heat-table/) | Landsat summer surface temperature, S-DoT street sensors, living population, 250 m cells | Gradient-boosted model with 3 km block cross-validation; synthetic control for Helio City | Three cooling measures (plant, cool roofs, rebuild) counted against heat and people present in the afternoon |
| [New Era openings](https://msko-arch.github.io/new-era-openings/) | Ten summers of hourly Incheon weather; thesis CFD ratios for three hall versions | Opening rules (fixed, thermostat, sensors) applied hour by hour | When the openings give a felt breeze and when they cannot |
| [Air in motion](https://msko-arch.github.io/air-in-motion/) | OpenFOAM cases from the Solaris atrium and the New Era thesis | Plans and sections resampled from the CFD fields | Particles carried by the computed airflow |
| [Solaris desk glare](https://msko-arch.github.io/solaris-desk-glare/) | Solaris model, Seoul weather | Annual Radiance daylight coefficients for 123 desks | Glare and desk light, curtain wall against the final façade |
| [Solaris façade control](https://msko-arch.github.io/solaris-facade-control/) | Hourly DGP from annual Radiance runs of a test office | Fin and blind control rules | Working hours with glare left, by façade and rule |
| [Five rooms, Daeseong-dong](https://msko-arch.github.io/daeseong-five-rooms/) | Building register, road network, DEM, weather, satellite data | Slope-aware walking network, synthetic population over 1,000 futures, NSGA-III placement | Older residents in reach, students passing and heat for any choice of empty houses |
| [Decide, simulate or measure](https://msko-arch.github.io/decide-simulate-measure/) | Layout results of the published Helio City study (Kim, Gil and Ko, *Sustainability* 2026, 18, 11645) | A proposed rule, run in the page, that turns criteria, margins and open checks into decide, simulate, measure or revise | Which layouts pass, which passes are close calls, and what would settle them |

There is also a 60-second [demo video](https://msko-arch.github.io/air-in-motion/demo.mp4).

## Research code and page code

- **`code/`** holds the research code as it was run: CFD and Radiance post-processing, control rules, and the Daeseong and Songpa analyses. Each folder has its own README listing its inputs, its order of work and how far it can be re-run. See [`code/README.md`](code/README.md).
- **The page folders** hold only page code (HTML, JavaScript) and the precomputed data each page reads.
- **Decide, simulate or measure** has no research code here. Its numbers come from the published Helio City study, and the rule itself is the page's own script.

## Data sources

Data come from:
- public sources: USGS Landsat, Copernicus Sentinel-2 via Microsoft Planetary Computer, Seoul S-DoT and living-population data, the national building register, vworld, OpenStreetMap, data.go.kr and TMYx weather files;
- my own simulation models.

Raw inputs are not in this repository. Material from studio teammates and co-authors is not published here, including team drawings and survey-based counts.

## Reproducibility

| Folder | Can it be re-run? |
|---|---|
| `code/songpa-heat-table/` | Yes, in order, given the inputs. |
| `code/air-in-motion/`, `code/solaris-desk-glare/`, `code/facade-and-openings/` | Yes, given the CFD cases, Radiance models and weather files. |
| `code/daeseong-five-rooms/` | No, not as published. It is a copy of notebook cells that depend on earlier state; it shows what was computed but is not a standalone pipeline. |

Each folder's README states what is missing. Nobody has re-run any of the code outside my own environment.

Environment: Python 3.10+, with NumPy, SciPy, pandas, scikit-learn and geopandas, plus the libraries each README names. The simulations used OpenFOAM and Radiance.

## My part and the AI assistant's part

**My part:**
- the research questions;
- the design projects and their models;
- the thesis CFD cases;
- the choice of data and methods;
- checking every result against my portfolio and thesis.

**The AI assistant's part (Claude, Anthropic):** I wrote the page code and the scripts in `code/` with this assistant, and each page says so in its footer.

## Use

No licence is attached. The code and data are shared so that readers and reviewers can see how the results were made. Please ask me (Minseong Ko) before reusing them.
