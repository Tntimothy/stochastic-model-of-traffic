# Stochastic Traffic Travel-Time and ETA Simulation

This is a route-level stochastic traffic model. It calculates road-segment travel time from distance and average speed, then adds random waiting time at signalized intersections. Repeated Monte Carlo runs produce travel-time and estimated-arrival-time distributions. No machine-learning model is trained.

## 1. Data source

The preferred signal input is the open-access ETH Zurich traffic-signal dataset described by Genser et al. (2023). The data is based on signal-controller logs supplied by the City of Zurich and contains one-second signal states and loop-detector occupancy from a fully actuated four-leg intersection during January and February 2019.

Download the four CSV files from the official [ETH Zurich Research Collection record](https://doi.org/10.3929/ethz-b-000556642) and place them in `data/raw/`:

```text
data/raw/
├── intersection_data_set_jan_01_15.csv
├── intersection_data_set_jan_16_31.csv
├── intersection_data_set_feb_01_15.csv
└── intersection_data_set_feb_16_28.csv
```

The January second-half file may also be named `intersection_data_set_jan_16_30.csv`. Both names are accepted. Keep the original CSV files outside GitHub or the project ZIP if their combined size is large. The raw files are not redistributed with this project.

**You don't need the raw files to run `main.py`.** They total about 515 MB, too big for GitHub. Each time `main.py` runs on the raw files it saves the extracted `sg1` red-green pairs to `data/sg1_phase_pairs.csv` and the per-file coverage to `data/sg1_coverage.csv`, and both are committed. Without the raw files, `main.py` loads those instead and produces identical tables and figures; the console and `results_summary.md` say which input was used. The raw files are only needed to re-extract the pairs and for the Stoplight Lab (`intersection.py`, and once to export its 3D version).

## 2. Run the project

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the simulation:

```powershell
python main.py
```

### Presentation demo: one menu for every view

Step by step:

1. Install once: `python -m pip install -r requirements.txt`. For 3D, also install [Blender 5.x](https://www.blender.org/download/).
2. Open PowerShell in this folder and run:

   ```powershell
   python demo.py
   ```

3. Press **F11** for full screen.
4. Press **D** (or click the chips) to switch between **2D** and **3D**.
5. Press **1**, **2** or **3** (or click a card) to open Stoplight lab, Route race or What-if. 3D opens Blender in its own window, which takes about 10 to 20 seconds.
6. **Esc** goes back to the menu. Esc on the menu quits.

Stoplight lab needs the four raw Zurich CSVs in `data/raw/` (see section 1); Route race and What-if work without them. Open each mode once before presenting: the first 3D launch builds the scene.

2D runs in the same pygame window; in 3D, Esc closes Blender and brings you back to the menu.

| Mode | What it shows | Keys |
|---|---|---|
| **1 Stoplight lab** | The real Zurich intersection. West (1), signal `sg1`, is in focus: click any car to see the cycle it lands in (a prediction until it gets there), otherwise the last car's (`Red 36s \| Green 14s \| Cycle 50s`), the second it arrived, and its wait `W = max(R - U, 0)`; the average wait seen vs the model's expected wait; the Zurich data (12,636 cycles, average red and green, expected wait about 13 s); and why long cycles get picked more (pick chance = cycle length / total length). | Click a car, Space, Up/Down |
| **2 Route race** | Local streets vs Highway, one car each, both leaving at 08:00. Each light shows the cycle the car drew and its wait. Per route: free-flow time, stoplight delay so far, trip time, ETA, the running average and P90 of every trip so far, and `main.py`'s 10,000-run result read from `outputs/tables/route_summary.csv`. | Space, Up/Down, R new run, F add 100 trips |
| **3 What-if** | Change the number of stoplights (0, 2, 4, 6, 8), the red-light length (0.75x to 1.5x), the route and the runs shown, then press R: `main.py`'s `simulate_route` reruns 10,000 trips with the same seed, and a chart shows how the average and P90 moved. | 1-4 change a setting, R rerun, Space, Up/Down |

Every mode also runs on its own:

```powershell
python intersection.py --date 2019-01-08 --start 07:00   # 2D stoplight lab (needs the raw CSVs)
python visualize.py                                       # 2D route race
python whatif.py                                          # 2D what-if
python live_3d.py lab | race | whatif                     # 3D (add --rebuild after changing the simulation)
python intersection_report.py                             # intersection results + 7 verification checks (needs the raw CSVs)
```

How each view uses the model: the cars in Route Race and What-If are planned by `trips.py` with `main.py`'s own `road_time_seconds`, `sample_phase_pairs` and `calculate_signal_wait`; lights are spread evenly along each segment, since the model only uses their count. What-If's numbers come straight from `simulate_route` and `summarize_route`. In the Stoplight Lab the lights replay the log second by second; simulated cars arrive at the rate each approach's loop detector counted (the west approach has no detector, so it reuses the east rate), stop on red, queue, and leave together on green with no clearance delay, as in the model. Its model prediction is `expected_mean_signal_wait` for that morning's `sg1` cycles. Bicycle, pedestrian and tram signals are not drawn.

The 3D views: `export_3d.py` records the Stoplight Lab simulation per frame (`outputs/blender/animation.json`) and `blender_scene.py` builds `intersection_3d.blend`; `blender_routes.py` builds the road scene `routes_3d.blend`, and `blender_routes_live.py` drives Route Race and What-If live inside Blender with the same model code. Roads are drawn 20 m per km so both fit; times are not scaled. To render the intersection to a video instead (needs ffmpeg on PATH):

```powershell
python export_3d.py
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python blender_scene.py -- --render
```

Recordings: `outputs/videos/intersection_2d.mp4`, `intersection_3d_live.mp4` and `routes_3d_live.mp4`.

To change the number of runs or random seed:

```powershell
python main.py --runs 20000 --seed 17
```

When the raw files are present, the program combines all four. It extracts complete red-green phase pairs for signal `sg1` during 07:00-10:00 using the timestamps inside each file. It reports the date range and extracted pair count for each file. If only some raw periods are present, the program stops and identifies the missing period rather than silently using an incomplete dataset.

## 3. Model

**1. Road Travel Time**

```text
T_road = (D / V) * 3600
```

Where:
- `T_road` = travel time in seconds.
- `D` = distance of the road segment in kilometers.
- `V` = average vehicle speed in kilometers per hour.
- `3600` = conversion from hours to seconds.

**2. Traffic-Light Cycle Length**

```text
Cycle Length = R_i + G_i
```

Where:
- `R_i` = duration of the red signal in the selected cycle.
- `G_i` = duration of the green signal in the selected cycle.

**3. Cycle Selection Probability**

```text
P(i) = (R_i + G_i) / SUM(R_j + G_j)
```

Where:
- `P(i)` = probability of selecting a particular signal cycle.
- `R_i + G_i` = total duration of the selected cycle.
- `SUM(R_j + G_j)` = total duration of all recorded cycles.
- Longer cycles have a higher probability of being selected.

**4. Random Arrival Position**

```text
U = Random value between 0 and (R_i + G_i)
```

Where:
- `U` = simulated vehicle's arrival position within the selected cycle.
- `R_i + G_i` = total duration of the selected cycle.

**5. Traffic-Light Waiting Time**

```text
W = MAX(R_i - U, 0)
```

Where:
- `W` = waiting time at the traffic light.
- `R_i` = red duration of the selected cycle.
- `U` = vehicle's arrival position within the cycle.
- `MAX` = returns the greater value between the remaining red time and zero.
- If the vehicle arrives during green, its waiting time is zero.

**6. Total Route Time**

```text
T_total = SUM(T_road) + SUM(W)
```

Where:
- `T_total` = total travel time for the route in seconds.
- `SUM(T_road)` = total travel time across all road segments.
- `SUM(W)` = total waiting time across all traffic-light intersections.

**7. Estimated Time of Arrival (ETA)**

```text
ETA = Departure Time + T_total
```

Where:
- `ETA` = estimated arrival time at the destination.
- `Departure Time` = starting time of the journey.
- `T_total` = calculated total travel time, converted into hours, minutes, and seconds.

The default departure time is 08:00.

The model uses duration-weighted cycle selection because a vehicle arriving at a random time is more likely to encounter a longer signal cycle. It then randomly selects an arrival position within that cycle to determine the remaining red-light waiting time. This process is repeated across the traffic lights along each route and across multiple simulation runs to estimate possible travel times and arrival times.

## 4. Scope and limitations

- The model represents traffic-light phase waiting, route travel time, and ETA.
- It uses `sg1` as one representative signal profile from the ETH Zurich intersection.
- It does not model queue length or queue-clearance time because the selected signal input does not include matched queue and clearance observations.
- It does not simulate lane changing, car following, vehicle interactions, signal coordination, or queue spillback.
- The route distances, speeds, and signal counts in `data/route_segments.csv` are illustrative scenario inputs. Replace them with measured local data before making claims about an actual Philippine route.
- The ETH data is from one Zurich intersection. It provides empirical signal-phase observations but does not establish signal timing or complete trip times for Philippine routes.

## 5. Outputs

The program creates tables in `outputs/tables/` and figures in `outputs/figures/`. Key outputs include route travel-time summaries, per-file raw-data coverage, phase statistics, verification results, red-phase sensitivity, signal-count sensitivity, travel-time distributions, route comparison, ETA reliability, and the conceptual model.

Run the tests with:

```powershell
python -m unittest discover -s tests -v
```

## 6. Project structure

```text
stochastic-model-of-traffic/
├── data/
│   ├── raw/                         # optional: manually downloaded ETH CSVs (not in git)
│   ├── route_segments.csv           # editable route assumptions
│   ├── sg1_phase_pairs.csv          # sg1 red-green pairs extracted from the raw files
│   └── sg1_coverage.csv             # per-file coverage of that extraction
├── outputs/
│   ├── figures/
│   ├── tables/
│   ├── videos/                      # 2D and 3D stoplight lab, 3D route race recordings
│   └── results_summary.md
├── assets/fonts/                    # fonts for the 2D and 3D views
├── main.py                          # the model: simulation, verification, tables, figures
├── demo.py                          # presentation menu: Stoplight lab, Route race, What-if, in 2D or 3D
├── trips.py                         # trip planning, running stats and what-if reruns on main.py's functions
├── intersection.py, visualize.py, whatif.py, ui2d.py  # the 2D modes (pygame)
├── live_3d.py                       # opens a 3D mode in Blender
├── export_3d.py, blender_scene.py, blender_live.py    # 3D stoplight lab
├── blender_routes.py, blender_routes_live.py          # 3D route race and what-if
├── blender_ui.py                    # overlay drawing shared by the 3D modes
├── tests/
└── requirements.txt
```

## 7. References

Genser, A., Makridis, M. A., Yang, K., Ambühl, L., Menendez, M., & Kouvelas, A. (2023). A traffic signal and loop detector dataset of an urban intersection regulated by a fully actuated signal control system. *Data in Brief, 48*, 109117. https://doi.org/10.1016/j.dib.2023.109117

Genser, A., Ambühl, L., Yang, K., Menendez, M., & Kouvelas, A. (2020). *Time-to-Green predictions: A framework to enhance SPaT messages using machine learning*. IEEE Intelligent Transportation Systems Conference. https://doi.org/10.3929/ethz-b-000443746

Gordon, S. I., & Guilfoos, B. (2017). *Introduction to Modeling and Simulation with MATLAB® and Python*. Chapman and Hall/CRC.

Andaca, M. A. R., & Cruda, J. L. (2016). *Traffic simulation in traffic intersection using improved Krauss and improved MOBIL algorithm implemented in Python*. UP Scientific Computing Laboratory. https://scl.dcs.upd.edu.ph/restricted/repository/ug1516/trafficsim =
