# Simulation run summary

Data mode: `raw_ETH_dataset_all_four_files`
Monte Carlo runs per route: `10,000`
Departure time used for displayed ETAs: `08:00:00`
Cycle sampling: cycles are selected in proportion to their duration, then the arrival position is sampled uniformly within the selected cycle.

## Route results

| Route | Free-flow (min) | Lights | Mean (min) | Median (min) | SD (min) | P90 (min) | Mean ETA | P90 ETA |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Local streets | 12.00 | 4 | 12.86 | 12.83 | 0.42 | 13.42 | 08:12:51 | 08:13:25 |
| Highway | 12.00 | 1 | 12.22 | 12.17 | 0.21 | 12.51 | 08:12:12 | 08:12:30 |

## Verification

| Test | Result | Detail |
|---|---|---|
| Road-time equation | PASS | The model function must return 200 seconds for 2 km at 36 km/h. |
| Signal wait during red | PASS | The model function must return the 25 seconds remaining in a 35-second red phase. |
| Signal wait during green | PASS | The model function must return zero wait when arrival is after the red phase. |
| Seed reproducibility | PASS | Identical seeds produce identical signal-wait samples. |
| Waiting-time bounds | PASS | Every sampled wait is nonnegative and no longer than its sampled red phase. |
| Cycle duration weighting | PASS | A 60-second cycle should be selected about 2/3 of the time; observed=0.668. |
| Expected mean signal wait | PASS | Simulated mean=12.979s; time-weighted theoretical mean=12.978s. |
| Valid phase input | PASS | 12,636 complete, finite, positive red-green pairs are available. |

## Raw dataset coverage

All four ETH Zurich CSV files were included. The model extracted complete red-green phase pairs from signal `sg1` during the 07:00-10:00 window using timestamps inside each file.

| File | First date | Last date | Days with observations | Peak-window rows | Valid signal rows | Complete red-green pairs |
|---|---|---|---:|---:|---:|---:|
| intersection_data_set_jan_01_15.csv | 2019-01-01 | 2019-01-15 | 15 | 162000 | 162000 | 3234 |
| intersection_data_set_jan_16_31.csv | 2019-01-16 | 2019-01-31 | 16 | 172800 | 172800 | 3421 |
| intersection_data_set_feb_01_15.csv | 2019-02-01 | 2019-02-15 | 15 | 162000 | 162000 | 3203 |
| intersection_data_set_feb_16_28.csv | 2019-02-16 | 2019-02-28 | 13 | 140400 | 140400 | 2778 |

## Interpretation limits

The signal-phase input is sourced from ETH Zurich research data or published empirical summary statistics. The sample route distances, average speeds, and intersection counts are illustrative assumptions. The resulting route ETAs are scenario simulations, not measured travel times for a Philippine road. The data describes a single actuated Zurich intersection, so it does not establish the signal timing at other intersections.

Cycles are selected in proportion to their duration before the vehicle arrival offset is sampled uniformly within the selected cycle. This accounts for the greater chance that a random-time arrival occurs during a longer cycle.
In summary mode, the Gamma distributions are moment-matched to the published red and green means and variances, with an exact length-biased sampling step for independent Gamma phases. In raw-data mode, actual observed red-green phase pairs from all four CSV files are sampled with replacement and weighted by cycle duration. The model uses one representative signal column (`sg1`) and the 07:00-10:00 period for every file.
Queue length and queue-clearance time are not modeled because the selected signal data does not provide matched queue counts or clearance observations for `sg1`. The results represent signal-phase waiting only, not total queueing delay.