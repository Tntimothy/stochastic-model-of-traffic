from __future__ import annotations

import argparse
import csv
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # Blender's Python has no matplotlib; the 3D views only need the model functions
    plt = None

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
ROUTES_FILE = DATA / "route_segments.csv"
PAIRS_FILE = DATA / "sg1_phase_pairs.csv"
COVERAGE_FILE = DATA / "sg1_coverage.csv"
SIGNAL = "sg1"
PEAK_START, PEAK_END = 7, 10
DEPARTURE = datetime(2000, 1, 1, 8, 0)
RUNS = 10_000
SEED = 42

PERIODS = {
    "jan_01_15": (date(2019, 1, 1), date(2019, 1, 15)),
    "jan_16": (date(2019, 1, 16), date(2019, 1, 31)),
    "feb_01_15": (date(2019, 2, 1), date(2019, 2, 15)),
    "feb_16_28": (date(2019, 2, 16), date(2019, 2, 28)),
}


def read_routes(path: Path) -> dict[str, list[dict[str, float]]]:
    routes: dict[str, list[dict[str, float]]] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            segment = {
                "segment_id": int(row["segment_id"]),
                "distance_km": float(row["distance_km"]),
                "average_speed_kmh": float(row["average_speed_kmh"]),
                "signals_after_segment": int(row["signals_after_segment"]),
            }
            if segment["distance_km"] <= 0 or segment["average_speed_kmh"] <= 0 or segment["signals_after_segment"] < 0:
                raise ValueError(f"Invalid route segment: {row}")
            routes.setdefault(row["route_id"].strip(), []).append(segment)
    if not routes:
        raise ValueError(f"No route segments found in {path}.")
    for segments in routes.values():
        segments.sort(key=lambda item: item["segment_id"])
    return routes


def discover_raw_files(folder: Path) -> list[Path]:
    files = [p for p in folder.glob("intersection_data_set_*.csv") if p.is_file()]
    groups = {
        "jan_01_15": [p for p in files if "jan_01_15" in p.name.lower()],
        "jan_16": [p for p in files if "jan_16_30" in p.name.lower() or "jan_16_31" in p.name.lower()],
        "feb_01_15": [p for p in files if "feb_01_15" in p.name.lower()],
        "feb_16_28": [p for p in files if "feb_16_28" in p.name.lower()],
    }
    missing = [key for key, matches in groups.items() if len(matches) == 0]
    duplicated = [key for key, matches in groups.items() if len(matches) > 1]
    if missing or duplicated or len(files) != 4:
        details = []
        if missing:
            details.append("missing periods: " + ", ".join(missing))
        if duplicated:
            details.append("multiple files for: " + ", ".join(duplicated))
        if not details:
            details.append(f"expected four CSV files, found {len(files)}")
        raise FileNotFoundError(
            "The four ETH Zurich CSV files are required in data/raw/. "
            + "; ".join(details)
            + ". See README.md for the required filenames."
        )
    return [groups[key][0] for key in PERIODS]


def period_from_name(path: Path) -> tuple[date, date]:
    name = path.name.lower()
    for key, bounds in PERIODS.items():
        if key in name or (key == "jan_16" and "jan_16_30" in name):
            return bounds
    raise ValueError(f"Unrecognized dataset filename: {path.name}")


def extract_pairs(records: list[tuple[datetime, int]]) -> list[tuple[float, float]]:
    if len(records) < 4:
        return []
    blocks: list[list[tuple[datetime, int]]] = []
    block: list[tuple[datetime, int]] = []
    for record in records:
        if block and (record[0] - block[-1][0]).total_seconds() != 1:
            blocks.append(block)
            block = []
        block.append(record)
    if block:
        blocks.append(block)

    pairs: list[tuple[float, float]] = []
    for block in blocks:
        runs: list[tuple[int, int]] = []
        state, duration = block[0][1], 1
        for _, next_state in block[1:]:
            if next_state == state:
                duration += 1
            else:
                runs.append((state, duration))
                state, duration = next_state, 1
        runs.append((state, duration))
        for (red_state, red_seconds), (green_state, green_seconds) in zip(runs[1:-1], runs[2:-1]):
            if red_state == 0 and green_state == 1 and red_seconds > 0 and green_seconds > 0:
                pairs.append((float(red_seconds), float(green_seconds)))
    return pairs


def load_one_file(path: Path) -> tuple[np.ndarray, dict[str, str | int]]:
    start_date, end_date = period_from_name(path)
    by_day: dict[date, list[tuple[datetime, int]]] = {}
    rows_read = peak_rows = invalid = 0
    time_column = state_column = None

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"{path.name} has no CSV header.")
        columns = {name.strip().lower(): name for name in reader.fieldnames}
        time_column, state_column = columns.get("time"), columns.get(SIGNAL)
        if time_column is None or state_column is None:
            raise ValueError(f"{path.name} must contain Time and {SIGNAL} columns.")
        for row in reader:
            rows_read += 1
            raw_time = (row.get(time_column) or "").strip()
            if not raw_time:
                continue
            timestamp = datetime.fromisoformat(raw_time)
            if not start_date <= timestamp.date() <= end_date:
                raise ValueError(f"{path.name} contains out-of-period timestamp {timestamp}.")
            if not PEAK_START <= timestamp.hour < PEAK_END:
                continue
            peak_rows += 1
            try:
                value = float(row.get(state_column, ""))
                if not value.is_integer() or int(value) not in (0, 1):
                    raise ValueError
            except (TypeError, ValueError):
                invalid += 1
                continue
            by_day.setdefault(timestamp.date(), []).append((timestamp, int(value)))

    pairs: list[tuple[float, float]] = []
    for day_records in by_day.values():
        day_records.sort(key=lambda item: item[0])
        pairs.extend(extract_pairs(day_records))
    if not pairs:
        raise ValueError(f"No complete red-green pairs extracted from {path.name} for {SIGNAL}.")
    dates = sorted(by_day)
    metadata: dict[str, str | int] = {
        "file": path.name,
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "days": len(dates),
        "rows_read": rows_read,
        "peak_window_rows": peak_rows,
        "valid_signal_rows": sum(len(rows) for rows in by_day.values()),
        "invalid_signal_rows": invalid,
        "complete_red_green_pairs": len(pairs),
    }
    return np.asarray(pairs, dtype=float), metadata


def load_raw_phase_pairs(folder: Path = RAW) -> tuple[np.ndarray, list[dict[str, str | int]]]:
    files = discover_raw_files(folder)
    all_pairs, coverage = [], []
    ranges = []
    for path in files:
        pairs, stats = load_one_file(path)
        all_pairs.append(pairs)
        coverage.append(stats)
        ranges.append((date.fromisoformat(str(stats["first_date"])), date.fromisoformat(str(stats["last_date"])), path.name))
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] <= previous[1]:
            raise ValueError(f"Dataset date ranges overlap: {previous[2]} and {current[2]}.")
    combined = np.concatenate(all_pairs)
    if len(combined) < 20 or not np.all(np.isfinite(combined)) or np.any(combined <= 0):
        raise ValueError("The combined signal data is empty or invalid.")
    return combined, coverage


def load_phase_data() -> tuple[np.ndarray, list[dict[str, str | int]], str]:
    if any(RAW.glob("intersection_data_set_*.csv")):
        pairs, coverage = load_raw_phase_pairs(RAW)
        write_csv(PAIRS_FILE, [{"red_seconds": red, "green_seconds": green} for red, green in pairs])
        write_csv(COVERAGE_FILE, coverage)
        return pairs, coverage, "four raw ETH Zurich CSV files"
    # The raw logs are ~515 MB, too big for GitHub, so the sg1 pairs extracted from them are committed.
    if not PAIRS_FILE.exists():
        raise FileNotFoundError(f"Neither the raw ETH CSV files in {RAW} nor {PAIRS_FILE} were found. See README.md.")
    pairs = np.loadtxt(PAIRS_FILE, delimiter=",", skiprows=1, ndmin=2)
    with COVERAGE_FILE.open(newline="", encoding="utf-8") as file:
        coverage = [{k: int(v) if v.isdigit() else v for k, v in row.items()} for row in csv.DictReader(file)]
    return pairs, coverage, f"{PAIRS_FILE.relative_to(ROOT).as_posix()} (sg1 pairs extracted from the four raw ETH Zurich CSV files)"


def road_time_seconds(distance_km: float, speed_kmh: float) -> float:
    if distance_km < 0 or speed_kmh <= 0:
        raise ValueError("Distance must be nonnegative and speed must be positive.")
    return distance_km / speed_kmh * 3600.0


def calculate_signal_wait(red: float | np.ndarray, arrival_offset: float | np.ndarray) -> float | np.ndarray:
    red_values = np.asarray(red, dtype=float)
    offsets = np.asarray(arrival_offset, dtype=float)
    if not np.all(np.isfinite(red_values)) or not np.all(np.isfinite(offsets)):
        raise ValueError("Signal times must be finite.")
    if np.any(red_values < 0) or np.any(offsets < 0):
        raise ValueError("Signal times cannot be negative.")
    result = np.maximum(red_values - offsets, 0.0)
    return float(result) if result.ndim == 0 else result


def sample_phase_pairs(count: int, rng: np.random.Generator, pairs: np.ndarray, red_factor: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    if count < 0 or red_factor <= 0:
        raise ValueError("Count must be nonnegative and red factor must be positive.")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0 or not np.all(np.isfinite(pairs)) or np.any(pairs <= 0):
        raise ValueError("Signal data must contain positive red-green pairs.")
    adjusted = pairs.copy()
    adjusted[:, 0] *= red_factor
    cycle_lengths = adjusted.sum(axis=1)
    indices = rng.choice(len(adjusted), size=count, p=cycle_lengths / cycle_lengths.sum())
    selected = adjusted[indices]
    return selected[:, 0], selected[:, 1]


def expected_mean_signal_wait(pairs: np.ndarray, red_factor: float = 1.0) -> float:
    red = pairs[:, 0] * red_factor
    green = pairs[:, 1]
    if len(pairs) == 0 or not np.all(np.isfinite(pairs)) or np.any(red <= 0) or np.any(green <= 0):
        raise ValueError("Signal data must contain positive red-green pairs.")
    return float(np.sum(red ** 2) / (2.0 * np.sum(red + green)))


def intersection_waits(count: int, rng: np.random.Generator, pairs: np.ndarray, red_factor: float = 1.0) -> np.ndarray:
    red, green = sample_phase_pairs(count, rng, pairs, red_factor)
    arrival_offset = rng.random(count) * (red + green)
    return np.asarray(calculate_signal_wait(red, arrival_offset), dtype=float)


def simulate_route(segments: list[dict[str, float]], runs: int, rng: np.random.Generator, pairs: np.ndarray, red_factor: float = 1.0, signal_count: int | None = None) -> dict[str, np.ndarray | float | int]:
    free_flow = sum(road_time_seconds(s["distance_km"], s["average_speed_kmh"]) for s in segments)
    lights = sum(int(s["signals_after_segment"]) for s in segments) if signal_count is None else signal_count
    if lights < 0:
        raise ValueError("Signal count cannot be negative.")
    delay = np.zeros(runs, dtype=float)
    for _ in range(lights):
        delay += intersection_waits(runs, rng, pairs, red_factor)
    return {"free_flow": free_flow, "signals": lights, "delay": delay, "total": free_flow + delay}


def summarize_route(name: str, result: dict) -> dict[str, str | float | int]:
    total = np.asarray(result["total"])
    return {
        "route": name,
        "free_flow_minutes": result["free_flow"] / 60,
        "signals": result["signals"],
        "mean_minutes": float(total.mean() / 60),
        "median_minutes": float(np.median(total) / 60),
        "sd_minutes": float(total.std(ddof=1) / 60),
        "p90_minutes": float(np.percentile(total, 90) / 60),
        "p95_minutes": float(np.percentile(total, 95) / 60),
        "mean_eta": (DEPARTURE + timedelta(seconds=float(total.mean()))).strftime("%H:%M:%S"),
        "p90_eta": (DEPARTURE + timedelta(seconds=float(np.percentile(total, 90)))).strftime("%H:%M:%S"),
    }


def run_sensitivity(routes: dict[str, list[dict[str, float]]], pairs: np.ndarray, runs: int, seed: int) -> tuple[list[dict], list[dict]]:
    red_rows = []
    for factor in (0.75, 1.0, 1.25, 1.5):
        for index, (name, segments) in enumerate(routes.items()):
            result = simulate_route(segments, runs, np.random.default_rng(seed + 1000 + index + int(factor * 100)), pairs, red_factor=factor)
            total = np.asarray(result["total"])
            red_rows.append({"route": name, "red_multiplier": factor, "mean_minutes": total.mean() / 60, "p90_minutes": np.percentile(total, 90) / 60})
    base = next(iter(routes.values()))
    free_flow = sum(road_time_seconds(s["distance_km"], s["average_speed_kmh"]) for s in base)
    count_rows = []
    for count in range(9):
        result = simulate_route(base, runs, np.random.default_rng(seed + 2000 + count), pairs, signal_count=count)
        total = np.asarray(result["total"])
        count_rows.append({"signals": count, "free_flow_minutes": free_flow / 60, "mean_minutes": total.mean() / 60, "p90_minutes": np.percentile(total, 90) / 60})
    return red_rows, count_rows


def verify(pairs: np.ndarray) -> list[dict[str, str]]:
    checks = []
    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"test": name, "result": "PASS" if passed else "FAIL", "detail": detail})
    add("Road travel-time equation", math.isclose(road_time_seconds(2, 36), 200), "2 km at 36 km/h must take 200 seconds.")
    add("Wait during red", math.isclose(calculate_signal_wait(35, 10), 25), "25 seconds remain when arrival is 10 seconds into a 35-second red phase.")
    add("No wait during green", math.isclose(calculate_signal_wait(35, 40), 0), "Arrival after the red phase produces zero signal wait.")
    a = intersection_waits(5000, np.random.default_rng(7), pairs)
    b = intersection_waits(5000, np.random.default_rng(7), pairs)
    add("Random-seed repeatability", np.array_equal(a, b), "The same seed produces the same simulated waits.")
    test_pairs = np.array([[10.0, 20.0], [20.0, 40.0]])
    red, _ = sample_phase_pairs(50_000, np.random.default_rng(9), test_pairs)
    share = float(np.mean(red == 20.0))
    add("Duration-weighted cycle sampling", abs(share - 2 / 3) < 0.012, f"Expected long-cycle share 0.667; observed {share:.3f}.")
    expected = expected_mean_signal_wait(pairs)
    observed = float(intersection_waits(150_000, np.random.default_rng(11), pairs).mean())
    add("Expected average waiting time", abs(observed - expected) < 0.12, f"Analytical {expected:.3f}s; simulated {observed:.3f}s.")
    red, green = sample_phase_pairs(20_000, np.random.default_rng(13), pairs)
    waits = calculate_signal_wait(red, np.random.default_rng(14).random(20_000) * (red + green))
    add("Waiting-time bounds", bool(np.all(waits >= 0) and np.all(waits <= red)), "Every wait is between zero and its sampled red duration.")
    add("Valid empirical phase data", bool(pairs.ndim == 2 and pairs.shape[1] == 2 and len(pairs) >= 20 and np.all(np.isfinite(pairs)) and np.all(pairs > 0)), f"{len(pairs):,} valid red-green pairs were loaded.")
    return checks


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        fig.savefig(output, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_conceptual(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    nodes = [
        (0.3, 3.0, 2.2, 1.0, "Route inputs\nDistance and speed"),
        (3.2, 3.0, 2.2, 1.0, "Road travel time\nDistance / speed"),
        (0.3, 0.8, 2.2, 1.0, "Four ETH CSV files\nObserved red-green cycles"),
        (3.2, 0.8, 2.2, 1.0, "Random cycle and\narrival position"),
        (6.2, 2.0, 2.0, 1.0, "Total travel time\nRoad time + signal waits"),
        (8.9, 2.0, 1.3, 1.0, "Repeat\n10,000 times"),
        (10.7, 2.0, 1.0, 1.0, "ETA and\nresults"),
    ]
    for x, y, w, h, label in nodes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor="#eef3f7", edgecolor="#263746", lw=1.3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8)
    for start, end in [((2.5, 3.5), (3.2, 3.5)), ((2.5, 1.3), (3.2, 1.3)), ((5.4, 3.5), (6.2, 2.7)), ((5.4, 1.3), (6.2, 2.3)), ((8.2, 2.5), (8.9, 2.5)), ((10.2, 2.5), (10.7, 2.5))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.3})
    ax.set_title("Stochastic Traffic Travel-Time and ETA Model", fontsize=13, weight="bold")
    fig.tight_layout()
    save_figure(fig, path)


def make_figures(results: dict[str, dict], summaries: list[dict], pairs: np.ndarray, red_rows: list[dict], count_rows: list[dict]) -> None:
    plot_conceptual(FIGURES / "conceptual_model.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, result in results.items():
        ax.hist(np.asarray(result["total"]) / 60, bins=40, alpha=0.5, density=True, label=name)
    ax.set(xlabel="Travel time (minutes)", ylabel="Probability density", title="Simulated Travel-Time Distribution")
    ax.legend(); ax.grid(alpha=0.2); fig.tight_layout()
    save_figure(fig, FIGURES / "travel_time_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, result in results.items():
        values = np.sort(np.asarray(result["total"]) / 60)
        ax.plot(values, np.arange(1, len(values) + 1) / len(values), label=name)
    ax.set(xlabel="Travel time (minutes)", ylabel="Cumulative probability", title="ETA Reliability")
    ax.legend(); ax.grid(alpha=0.2); fig.tight_layout()
    save_figure(fig, FIGURES / "eta_reliability.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(summaries)); width = 0.36
    ax.bar(x - width / 2, [r["mean_minutes"] for r in summaries], width, label="Mean")
    ax.bar(x + width / 2, [r["p90_minutes"] for r in summaries], width, label="P90")
    ax.set_xticks(x, [r["route"] for r in summaries]); ax.set(ylabel="Minutes", title="Route Travel-Time Comparison")
    ax.legend(); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
    save_figure(fig, FIGURES / "route_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in sorted({r["route"] for r in red_rows}):
        rows = [r for r in red_rows if r["route"] == name]
        ax.plot([r["red_multiplier"] for r in rows], [r["mean_minutes"] for r in rows], marker="o", label=name)
    ax.set(xlabel="Red-phase multiplier", ylabel="Mean travel time (minutes)", title="Sensitivity to Red-Phase Duration")
    ax.legend(); ax.grid(alpha=0.2); fig.tight_layout()
    save_figure(fig, FIGURES / "red_phase_sensitivity.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r["signals"] for r in count_rows], [r["mean_minutes"] for r in count_rows], marker="o", label="Mean")
    ax.plot([r["signals"] for r in count_rows], [r["p90_minutes"] for r in count_rows], marker="s", label="P90")
    ax.set(xlabel="Number of traffic lights", ylabel="Travel time (minutes)", title="Sensitivity to Number of Traffic Lights")
    ax.legend(); ax.grid(alpha=0.2); fig.tight_layout()
    save_figure(fig, FIGURES / "signal_count_sensitivity.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pairs[:, 0], bins=35, alpha=0.6, label="Red")
    ax.hist(pairs[:, 1], bins=35, alpha=0.6, label="Green")
    ax.set(xlabel="Phase duration (seconds)", ylabel="Frequency", title="Observed ETH Zurich Signal-Phase Durations")
    ax.legend(); ax.grid(alpha=0.2); fig.tight_layout()
    save_figure(fig, FIGURES / "phase_durations.png")


def write_summary(path: Path, summaries: list[dict], checks: list[dict], coverage: list[dict], pairs: np.ndarray, runs: int, source: str) -> None:
    lines = [
        "# Simulation Results Summary", "",
        f"Signal source: {source}", f"Signal column: `{SIGNAL}`",
        f"Observation window: `{PEAK_START:02d}:00-{PEAK_END:02d}:00`", f"Complete red-green pairs: `{len(pairs):,}`",
        f"Simulation runs per route: `{runs:,}`", f"Departure time: `{DEPARTURE:%H:%M:%S}`", "",
        "## Route results", "",
        "| Route | Free-flow (min) | Lights | Mean (min) | Median (min) | SD (min) | P90 (min) | Mean ETA | P90 ETA |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in summaries:
        lines.append(f"| {r['route']} | {r['free_flow_minutes']:.2f} | {r['signals']} | {r['mean_minutes']:.2f} | {r['median_minutes']:.2f} | {r['sd_minutes']:.2f} | {r['p90_minutes']:.2f} | {r['mean_eta']} | {r['p90_eta']} |")
    lines += ["", "## Dataset coverage", "", "| File | First date | Last date | Days | Complete red-green pairs |", "|---|---|---|---:|---:|"]
    for r in coverage:
        lines.append(f"| {r['file']} | {r['first_date']} | {r['last_date']} | {r['days']} | {r['complete_red_green_pairs']:,} |")
    lines += ["", "## Verification", "", "| Test | Result | Detail |", "|---|---|---|"]
    for r in checks:
        lines.append(f"| {r['test']} | {r['result']} | {r['detail']} |")
    lines += ["", "## Interpretation", "", "The signal phases are observed data from one ETH Zurich intersection. Route distances, speeds, and traffic-light counts are illustrative inputs and must be replaced with local measurements before making claims about a real Philippine route. The model treats signal arrivals independently and does not model queues, queue clearance, lane changes, or coordinated signals. Results are simulated estimates, not observed trip times."]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stochastic traffic-light travel-time and ETA simulation")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.runs < 100:
        parser.error("--runs must be at least 100.")

    routes = read_routes(ROUTES_FILE)
    pairs, coverage, source = load_phase_data()
    print(f"Signal timing input: {source}")
    print(f"Signal column: {SIGNAL}; peak window: {PEAK_START:02d}:00-{PEAK_END:02d}:00")
    for row in coverage:
        print(f"{row['file']}: {row['first_date']} to {row['last_date']}, {row['days']} days, {row['complete_red_green_pairs']:,} complete red-green pairs")
    print(f"Combined phase pairs: {len(pairs):,}")

    results, summaries = {}, []
    for index, (name, segments) in enumerate(routes.items()):
        result = simulate_route(segments, args.runs, np.random.default_rng(args.seed + index), pairs)
        results[name] = result
        summaries.append(summarize_route(name, result))

    red_rows, count_rows = run_sensitivity(routes, pairs, args.runs, args.seed)
    checks = verify(pairs)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write_csv(TABLES / "route_summary.csv", summaries)
    write_csv(TABLES / "raw_data_coverage.csv", coverage)
    write_csv(TABLES / "phase_input_statistics.csv", [
        {"phase": "red", "count": len(pairs), "mean_seconds": pairs[:, 0].mean(), "variance_seconds_squared": pairs[:, 0].var(ddof=1)},
        {"phase": "green", "count": len(pairs), "mean_seconds": pairs[:, 1].mean(), "variance_seconds_squared": pairs[:, 1].var(ddof=1)},
    ])
    write_csv(TABLES / "red_phase_sensitivity.csv", red_rows)
    write_csv(TABLES / "signal_count_sensitivity.csv", count_rows)
    write_csv(TABLES / "verification_results.csv", checks)
    sample_rows = []
    for name, result in results.items():
        for i, value in enumerate(np.asarray(result["total"])[:min(args.runs, 250)], start=1):
            sample_rows.append({"route": name, "run": i, "travel_seconds": round(float(value), 3), "travel_minutes": round(float(value) / 60, 3), "arrival_time": (DEPARTURE + timedelta(seconds=float(value))).strftime("%H:%M:%S")})
    write_csv(TABLES / "sample_simulation_runs.csv", sample_rows)
    make_figures(results, summaries, pairs, red_rows, count_rows)
    write_summary(OUTPUTS / "results_summary.md", summaries, checks, coverage, pairs, args.runs, source)

    print(f"Simulation runs per route: {args.runs:,}")
    print("\nRoute summary:")
    for row in summaries:
        print(f"{row['route']}: mean={row['mean_minutes']:.2f} min, P90={row['p90_minutes']:.2f} min, mean ETA={row['mean_eta']}")
    passed = sum(row["result"] == "PASS" for row in checks)
    print(f"\nVerification: {passed}/{len(checks)} passed")
    if passed != len(checks):
        raise RuntimeError("One or more verification checks failed. See outputs/tables/verification_results.csv.")
    print(f"Results saved under: {OUTPUTS}")


if __name__ == "__main__":
    main()
