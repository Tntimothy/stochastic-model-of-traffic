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

**You don't need the raw files to run `main.py`.** They total about 515 MB, too big for GitHub. Each time `main.py` runs on the raw files it saves the extracted `sg1` red-green pairs to `data/sg1_phase_pairs.csv` and the per-file coverage to `data/sg1_coverage.csv`, and both are committed. Without the raw files, `main.py` loads those instead and produces identical tables and figures; the console and `results_summary.md` say which input was used. The raw files are only needed to re-extract the pairs, for the intersection replay (`intersection.py`) and for the 3D views.

## 2. Run the project

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the simulation:

```powershell
python main.py
```

Watch the model run live (pygame window):

```powershell
python visualize.py
```

Each lane is one Monte Carlo run: the car drives each segment at its average speed and stops at red lights for exactly the model's waiting time `W = MAX(R_i - U, 0)`. Lights are spread evenly within each segment for display; the model itself only uses their count. Controls: Space pause, Up/Down speed, R new runs, Esc quit. Options: `--runs-per-route 1-5`, `--speed 30`, `--seed 42`.

Replay the real Zurich intersection (needs the four raw CSVs in `data/raw/`):

```powershell
python intersection.py --date 2019-01-08 --start 07:00
```

A top-down view of the four-leg intersection from Genser et al. (2023), Fig. 3. The vehicle lights (sg1, sg2, sg4, sg5, sg6) replay the dataset second by second. Cars are simulated: they arrive at random at the rate each approach's loop detector counted in the same 3-hour window (the west approach has no detector, so it reuses the east rate), stop on red, queue, and leave together on green, with no queue-clearance delay, as in the model. The side panel compares each approach's average wait with the model's expected sg1 wait for the same morning. Bicycle, pedestrian and tram signals are not drawn.

Explore the intersection live in 3D (Blender 5.x):

```powershell
python live_3d.py            # add --rebuild after changing the simulation
```

Opens Blender full-screen on a looping 3D replay: real signal states drive the lamps, simulated cars queue and go. A data panel shows the clock, each light's state and countdown to its next change (from the log), queue lengths, running average waits per approach, and the model's expected sg1 wait; labels float above each signal head. Space play/pause, scroll zoom, middle-drag orbit, Shift+` to fly with WASD.

Or render it as a video (plus ffmpeg on PATH for the MP4):

```powershell
python export_3d.py                     # simulate and save frames to outputs/blender/animation.json
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python blender_scene.py -- --render
```

`export_3d.py` runs the same simulation as `intersection.py` (real signal states, detector-rate arrivals) and records every car and signal change per video frame (`--seconds 150 --speed 2 --fps 30` by default). `blender_scene.py` builds the junction (roads, crosswalks, sidewalks, illustrative buildings and trees, signal heads whose lamps follow the data, cars with brake lights while stopped). It saves `outputs/blender/intersection_3d.blend`; `--render` also writes `outputs/blender/intersection_3d.mp4` with a clock overlay. Use `--still 600` to render one test frame. Lane widths and road lengths are scaled for the camera; the buildings are decoration, not the real site.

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
│   ├── videos/                      # 2D and 3D intersection recordings
│   └── results_summary.md
├── assets/fonts/                    # fonts for the 2D and 3D views
├── main.py                          # the model: simulation, verification, tables, figures
├── visualize.py                     # live route view (pygame)
├── intersection.py                  # 2D intersection replay (pygame, needs raw files)
├── export_3d.py, blender_scene.py   # 3D render (Blender)
├── live_3d.py, blender_live.py      # live 3D view (Blender)
├── tests/
└── requirements.txt
```

## 7. References

Genser, A., Makridis, M. A., Yang, K., Ambühl, L., Menendez, M., & Kouvelas, A. (2023). A traffic signal and loop detector dataset of an urban intersection regulated by a fully actuated signal control system. *Data in Brief, 48*, 109117. https://doi.org/10.1016/j.dib.2023.109117

Genser, A., Ambühl, L., Yang, K., Menendez, M., & Kouvelas, A. (2020). *Time-to-Green predictions: A framework to enhance SPaT messages using machine learning*. IEEE Intelligent Transportation Systems Conference. https://doi.org/10.3929/ethz-b-000443746

Gordon, S. I., & Guilfoos, B. (2017). *Introduction to Modeling and Simulation with MATLAB® and Python*. Chapman and Hall/CRC.

Andaca, M. A. R., & Cruda, J. L. (2016). *Traffic simulation in traffic intersection using improved Krauss and improved MOBIL algorithm implemented in Python*. UP Scientific Computing Laboratory. https://scl.dcs.upd.edu.ph/restricted/repository/ug1516/trafficsim =
