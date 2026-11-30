# Simulation run summary

Data mode: `raw_ETH_dataset_all_four_files`
Monte Carlo runs per route: `10,000`
Departure time used for displayed ETAs: `08:00:00`

## Route results

| Route | Free-flow (min) | Lights | Mean (min) | Median (min) | SD (min) | P90 (min) | Mean ETA | P90 ETA |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Local streets | 12.00 | 4 | 12.84 | 12.81 | 0.41 | 13.39 | 08:12:50 | 08:13:23 |
| Highway | 12.00 | 1 | 12.21 | 12.16 | 0.20 | 12.49 | 08:12:12 | 08:12:29 |

## Verification

| Test | Result | Detail |
|---|---|---|
| Road-time equation | PASS | 2 km at 36 km/h must take 200 seconds. |
| Arrival during green | PASS | An arrival after the red interval has zero red-light wait. |
| Arrival during red | PASS | At 10 seconds into a 35-second red phase, 25 seconds remain. |
| Seed reproducibility | PASS | Identical seeds produce identical simulation samples. |
| Nonnegative waiting times | PASS | No simulated traffic-light waiting time can be negative. |
| Waiting time bounded by red phase | PASS | A vehicle cannot wait longer than the sampled red phase. |
| Uniform-arrival waiting-time check | PASS | Simulated mean=12.254s; theoretical mean=12.250s. |
| Valid phase input | PASS | 12636 complete, positive red-green pairs extracted from the raw source data. |
| Raw phase-pair structure | PASS | Raw input contains positive observed red-green phase pairs. |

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

In summary mode, the Gamma distributions are moment-matched to the published red and green means and variances. Their shape is an explicit modeling assumption. In raw-data mode, actual observed red-green phase pairs from all four CSV files are sampled with replacement. The model uses one representative signal column (`sg1`) and the 07:00-10:00 period for every file.