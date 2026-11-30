# Simulation Results Summary

Signal source: four raw ETH Zurich CSV files
Signal column: `sg1`
Observation window: `07:00-10:00`
Complete red-green pairs: `12,636`
Simulation runs per route: `10,000`
Departure time: `08:00:00`

## Route results

| Route | Free-flow (min) | Lights | Mean (min) | Median (min) | SD (min) | P90 (min) | Mean ETA | P90 ETA |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Local streets | 12.00 | 4 | 12.86 | 12.83 | 0.42 | 13.42 | 08:12:51 | 08:13:25 |
| Highway | 12.00 | 1 | 12.22 | 12.17 | 0.21 | 12.51 | 08:12:12 | 08:12:30 |

## Dataset coverage

| File | First date | Last date | Days | Complete red-green pairs |
|---|---|---|---:|---:|
| intersection_data_set_jan_01_15.csv | 2019-01-01 | 2019-01-15 | 15 | 3,234 |
| intersection_data_set_jan_16_31.csv | 2019-01-16 | 2019-01-31 | 16 | 3,421 |
| intersection_data_set_feb_01_15.csv | 2019-02-01 | 2019-02-15 | 15 | 3,203 |
| intersection_data_set_feb_16_28.csv | 2019-02-16 | 2019-02-28 | 13 | 2,778 |

## Verification

| Test | Result | Detail |
|---|---|---|
| Road travel-time equation | PASS | 2 km at 36 km/h must take 200 seconds. |
| Wait during red | PASS | 25 seconds remain when arrival is 10 seconds into a 35-second red phase. |
| No wait during green | PASS | Arrival after the red phase produces zero signal wait. |
| Random-seed repeatability | PASS | The same seed produces the same simulated waits. |
| Duration-weighted cycle sampling | PASS | Expected long-cycle share 0.667; observed 0.666. |
| Expected average waiting time | PASS | Analytical 12.978s; simulated 12.952s. |
| Waiting-time bounds | PASS | Every wait is between zero and its sampled red duration. |
| Valid empirical phase data | PASS | 12,636 valid red-green pairs were loaded. |

## Interpretation

The signal phases are observed data from one ETH Zurich intersection. Route distances, speeds, and traffic-light counts are illustrative inputs and must be replaced with local measurements before making claims about a real Philippine route. The model treats signal arrivals independently and does not model queues, queue clearance, lane changes, or coordinated signals. Results are simulated estimates, not observed trip times.