from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

#paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
ROUTE_FILE = DATA_DIR / "route_segments.csv"
SUMMARY_FILE = DATA_DIR / "eth_zurich_published_phase_summary.csv"
SIGNAL_COLUMN = "sg1"
PEAK_START_HOUR = 7
PEAK_END_HOUR = 10
RUNS_DEFAULT = 10_000
SEED_DEFAULT = 42
DEPARTURE = datetime(2000, 1, 1, 8, 0, 0)


#data loading
def read_routes(path: Path) -> dict[str, list[dict[str, float]]]:
    routes: dict[str, list[dict[str, float]]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            distance = float(row["distance_km"])
            speed = float(row["average_speed_kmh"])
            signals = int(row["signals_after_segment"])
            if distance <= 0 or speed <= 0 or signals < 0:
                raise ValueError(f"Invalid route segment: {row}")
            routes.setdefault(row["route_id"], []).append(
                {
                    "segment_id": int(row["segment_id"]),
                    "distance_km": distance,
                    "average_speed_kmh": speed,
                    "signals_after_segment": signals,
                }
            )
    if not routes:
        raise ValueError("No route segments were found.")
    return routes


def read_published_summary(path: Path) -> dict[str, tuple[float, float]]:
    values: dict[str, tuple[float, float]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            phase = row["phase"].strip().lower()
            if phase in {"red", "green"}:
                mean = float(row["mean_seconds"])
                variance = float(row["variance_seconds_squared"])
                if mean <= 0 or variance <= 0:
                    raise ValueError(f"Invalid published phase parameters: {row}")
                values[phase] = (mean, variance)
    if set(values) != {"red", "green"}:
        raise ValueError("The published summary must contain red and green phase statistics.")
    return values


def _extract_complete_pairs(records: list[tuple[datetime, int]]) -> list[tuple[float, float]]:
    if len(records) < 4:
        return []
    blocks: list[list[tuple[datetime, int]]] = []
    current: list[tuple[datetime, int]] = []
    for record in records:
        if current and (record[0] - current[-1][0]).total_seconds() != 1:
            if current:
                blocks.append(current)
            current = []
        current.append(record)
    if current:
        blocks.append(current)

    pairs: list[tuple[float, float]] = []
    for block in blocks:
        if len(block) < 4:
            continue
        runs: list[tuple[int, int]] = []
        state = block[0][1]
        duration = 1
        for _, next_state in block[1:]:
            if next_state == state:
                duration += 1
            else:
                runs.append((state, duration))
                state = next_state
                duration = 1
        runs.append((state, duration))
        interior = runs[1:-1]
        for index in range(len(interior) - 1):
            red_state, red_seconds = interior[index]
            green_state, green_seconds = interior[index + 1]
            if red_state == 0 and green_state == 1:
                if red_seconds > 0 and green_seconds > 0:
                    pairs.append((float(red_seconds), float(green_seconds)))
    return pairs


def _matches_dataset_period(path: Path, timestamp: datetime) -> bool:
    name = path.name.lower()
    if "jan_01_15" in name:
        return timestamp.year == 2019 and timestamp.month == 1 and 1 <= timestamp.day <= 15
    if "jan_16_30" in name or "jan_16_31" in name:
        return timestamp.year == 2019 and timestamp.month == 1 and 16 <= timestamp.day <= 31
    if "feb_01_15" in name:
        return timestamp.year == 2019 and timestamp.month == 2 and 1 <= timestamp.day <= 15
    if "feb_16_28" in name:
        return timestamp.year == 2019 and timestamp.month == 2 and 16 <= timestamp.day <= 28
    return False


def discover_raw_files(raw_dir: Path) -> list[Path]:
    files = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".csv"
        and path.name.lower().startswith("intersection_data_set_")
    ) if raw_dir.exists() else []
    if not files:
        return []

    names = [path.name.lower() for path in files]
    groups = {
        "January 1-15": any("jan_01_15" in name for name in names),
        "January 16-end": any("jan_16_30" in name or "jan_16_31" in name for name in names),
        "February 1-15": any("feb_01_15" in name for name in names),
        "February 16-28": any("feb_16_28" in name for name in names),
    }
    missing = [label for label, found in groups.items() if not found]
    if missing:
        found_text = ", ".join(path.name for path in files)
        raise ValueError(
            "The raw dataset folder contains CSV files, but not all four expected periods. "
            f"Missing: {', '.join(missing)}. Found: {found_text}. "
            f"Place all four official CSV files in: {raw_dir}"
        )
    if len(files) != 4:
        raise ValueError(
            f"Expected exactly four ETH dataset CSV files, but found {len(files)}: "
            + ", ".join(path.name for path in files)
        )
    def period_order(path: Path) -> int:
        name = path.name.lower()
        if "jan_01_15" in name:
            return 0
        if "jan_16_30" in name or "jan_16_31" in name:
            return 1
        if "feb_01_15" in name:
            return 2
        return 3

    return sorted(files, key=period_order)


def load_raw_phase_file(path: Path) -> tuple[np.ndarray, dict[str, str | int]]:
    if not path.exists():
        raise FileNotFoundError(path)
    pairs: list[tuple[float, float]] = []
    records_by_day: dict[object, list[tuple[datetime, int]]] = {}
    rows_read = 0
    peak_rows = 0
    invalid_states = 0
    timestamps = []

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("The raw dataset CSV has no header.")
        columns = {name.strip().lower(): name for name in reader.fieldnames}
        time_column = columns.get("time")
        signal_column = columns.get(SIGNAL_COLUMN.lower())
        if time_column is None or signal_column is None:
            raise ValueError(
                f"{path.name}: expected Time and {SIGNAL_COLUMN} columns; found {reader.fieldnames}"
            )

        for row in reader:
            rows_read += 1
            raw_time = row.get(time_column, "").strip()
            if not raw_time:
                continue
            try:
                timestamp = datetime.fromisoformat(raw_time)
            except ValueError as error:
                raise ValueError(
                    f"{path.name}: could not parse timestamp {raw_time!r}."
                ) from error
            if not PEAK_START_HOUR <= timestamp.hour < PEAK_END_HOUR:
                continue
            if not _matches_dataset_period(path, timestamp):
                raise ValueError(
                    f"{path.name}: timestamp {timestamp.isoformat()} does not belong to "
                    "the date period indicated by this dataset filename. The program checks "
                    "timestamps rather than assuming the filename is correct."
                )
            peak_rows += 1
            try:
                state_value = float(row.get(signal_column, ""))
            except (TypeError, ValueError):
                invalid_states += 1
                continue
            if not state_value.is_integer():
                invalid_states += 1
                continue
            state = int(state_value)
            if state not in (0, 1):
                invalid_states += 1
                continue
            records_by_day.setdefault(timestamp.date(), []).append((timestamp, state))
            timestamps.append(timestamp)

    for day_records in records_by_day.values():
        day_records.sort(key=lambda item: item[0])
        pairs.extend(_extract_complete_pairs(day_records))

    if len(pairs) == 0:
        raise ValueError(
            f"No complete red-green pairs were extracted from {path.name} ({SIGNAL_COLUMN}). "
            f"Check the timestamp range, {PEAK_START_HOUR:02d}:00-{PEAK_END_HOUR:02d}:00 window, "
            "and signal column."
        )
    dates = sorted(records_by_day)
    metadata: dict[str, str | int] = {
        "file": path.name,
        "rows_read": rows_read,
        "peak_window_rows": peak_rows,
        "valid_signal_rows": sum(len(day_rows) for day_rows in records_by_day.values()),
        "invalid_signal_rows": invalid_states,
        "days_with_observations": len(dates),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "complete_red_green_pairs": len(pairs),
    }
    return np.asarray(pairs, dtype=float), metadata


def load_raw_phase_pairs(paths: list[Path]) -> tuple[np.ndarray, list[dict[str, str | int]]]:
    if len(paths) != 4:
        raise ValueError(f"All four ETH CSV files are required; received {len(paths)}.")
    all_pairs = []
    file_statistics = []
    observed_dates: dict[str, str] = {}
    for path in paths:
        file_pairs, metadata = load_raw_phase_file(path)
        all_pairs.append(file_pairs)
        file_statistics.append(metadata)

    date_ranges = sorted(
        (
            datetime.fromisoformat(str(row["first_date"])).date(),
            datetime.fromisoformat(str(row["last_date"])).date(),
            str(row["file"]),
        )
        for row in file_statistics
    )
    for previous, current in zip(date_ranges, date_ranges[1:]):
        if current[0] <= previous[1]:
            raise ValueError(
                f"The date ranges in {previous[2]} and {current[2]} overlap. "
                "Check that the four downloaded files are not duplicated."
            )

    combined = np.concatenate(all_pairs, axis=0)
    if len(combined) < 20:
        raise ValueError(
            f"Only {len(combined)} complete red-green pairs were extracted across all four files."
        )
    return combined, file_statistics


def load_phase_source(
    force_summary: bool = False,
) -> tuple[str, np.ndarray | dict[str, tuple[float, float]], list[dict[str, str | int]]]:
    if force_summary:
        return (
            "published_summary_gamma_approximation",
            read_published_summary(SUMMARY_FILE),
            [],
        )
    raw_files = discover_raw_files(RAW_DIR)
    if raw_files:
        phase_pairs, file_statistics = load_raw_phase_pairs(raw_files)
        return "raw_ETH_dataset_all_four_files", phase_pairs, file_statistics
    return (
        "published_summary_gamma_approximation",
        read_published_summary(SUMMARY_FILE),
        [],
    )


#model
def road_time_seconds(distance_km: float, speed_kmh: float) -> float:
    if distance_km < 0 or speed_kmh <= 0:
        raise ValueError("Distance must be nonnegative and speed must be positive.")
    return distance_km / speed_kmh * 3600.0


def gamma_parameters(mean: float, variance: float) -> tuple[float, float]:
    if mean <= 0 or variance <= 0:
        raise ValueError("Mean and variance must be greater than zero.")
    shape = mean * mean / variance
    scale = variance / mean
    return shape, scale


def sample_phase_pairs(
    count: int,
    rng: np.random.Generator,
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    red_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    if count < 0:
        raise ValueError("Sample count cannot be negative.")
    if red_factor <= 0:
        raise ValueError("Red phase multiplier must be greater than zero.")
    if count == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    if isinstance(phase_source, np.ndarray):
        pairs = np.asarray(phase_source, dtype=float)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
            raise ValueError("Raw phase data must contain red-green pairs.")
        if not np.all(np.isfinite(pairs)) or not np.all(pairs > 0):
            raise ValueError("Raw red-green phase durations must be finite and positive.")
        cycle_lengths = pairs[:, 0] * red_factor + pairs[:, 1]
        probabilities = cycle_lengths / np.sum(cycle_lengths)
        indices = rng.choice(len(pairs), size=count, p=probabilities)
        selected = pairs[indices]
        return selected[:, 0] * red_factor, selected[:, 1]

    red_mean, red_variance = phase_source["red"]
    green_mean, green_variance = phase_source["green"]
    red_shape, red_scale = gamma_parameters(red_mean, red_variance)
    green_shape, green_scale = gamma_parameters(green_mean, green_variance)
    red_mean *= red_factor
    red_scale *= red_factor

    red_size_bias_probability = red_mean / (red_mean + green_mean)
    red_is_size_biased = rng.random(count) < red_size_bias_probability
    red_shapes = np.where(red_is_size_biased, red_shape + 1.0, red_shape)
    green_shapes = np.where(red_is_size_biased, green_shape, green_shape + 1.0)
    red = rng.gamma(red_shapes, red_scale)
    green = rng.gamma(green_shapes, green_scale)
    return red, green


def calculate_signal_wait(
    red_seconds: float | np.ndarray,
    arrival_offset_seconds: float | np.ndarray,
) -> float | np.ndarray:
    red = np.asarray(red_seconds, dtype=float)
    arrival_offset = np.asarray(arrival_offset_seconds, dtype=float)
    if not np.all(np.isfinite(red)) or not np.all(np.isfinite(arrival_offset)):
        raise ValueError("Signal times must be finite.")
    if np.any(red < 0) or np.any(arrival_offset < 0):
        raise ValueError("Signal times cannot be negative.")
    wait = np.maximum(red - arrival_offset, 0.0)
    return float(wait) if wait.ndim == 0 else wait


def expected_mean_signal_wait(
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    red_factor: float = 1.0,
) -> float:
    if red_factor <= 0:
        raise ValueError("Red phase multiplier must be greater than zero.")
    if isinstance(phase_source, np.ndarray):
        pairs = np.asarray(phase_source, dtype=float)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
            raise ValueError("Raw phase data must contain red-green pairs.")
        red = pairs[:, 0] * red_factor
        green = pairs[:, 1]
        if not np.all(np.isfinite(pairs)) or not np.all(pairs > 0):
            raise ValueError("Raw red-green phase durations must be finite and positive.")
        return float(np.sum(red ** 2) / (2.0 * np.sum(red + green)))

    red_mean, red_variance = phase_source["red"]
    green_mean, _ = phase_source["green"]
    adjusted_mean = red_mean * red_factor
    adjusted_variance = red_variance * red_factor ** 2
    return float((adjusted_variance + adjusted_mean ** 2) / (2.0 * (adjusted_mean + green_mean)))


def intersection_waits(
    count: int,
    rng: np.random.Generator,
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    red_factor: float = 1.0,
) -> np.ndarray:
    red, green = sample_phase_pairs(count, rng, phase_source, red_factor)
    arrival_offset = rng.random(count) * (red + green)
    return np.asarray(calculate_signal_wait(red, arrival_offset), dtype=float)

def route_free_flow_time(segments: list[dict[str, float]]) -> float:
    return sum(
        road_time_seconds(segment["distance_km"], segment["average_speed_kmh"])
        for segment in segments
    )


def route_signal_count(segments: list[dict[str, float]]) -> int:
    return sum(int(segment["signals_after_segment"]) for segment in segments)


def simulate_route(
    segments: list[dict[str, float]],
    runs: int,
    rng: np.random.Generator,
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    red_factor: float = 1.0,
    override_signal_count: int | None = None,
) -> dict[str, np.ndarray | float | int]:
    free_flow = route_free_flow_time(segments)
    signal_count = route_signal_count(segments) if override_signal_count is None else override_signal_count
    if signal_count < 0:
        raise ValueError("Signal count cannot be negative.")
    total_delay = np.zeros(runs, dtype=float)
    for _ in range(signal_count):
        total_delay += intersection_waits(runs, rng, phase_source, red_factor)
    total_time = free_flow + total_delay
    return {
        "free_flow_seconds": free_flow,
        "signal_count": signal_count,
        "signal_delay_seconds": total_delay,
        "total_seconds": total_time,
    }


#simulation
def summarize_route(
    route_name: str,
    result: dict[str, np.ndarray | float | int],
) -> dict[str, float | int | str]:
    total = np.asarray(result["total_seconds"], dtype=float)
    delay = np.asarray(result["signal_delay_seconds"], dtype=float)
    return {
        "route": route_name,
        "free_flow_minutes": float(result["free_flow_seconds"]) / 60.0,
        "signal_count": int(result["signal_count"]),
        "mean_signal_delay_seconds": float(np.mean(delay)),
        "mean_travel_minutes": float(np.mean(total)) / 60.0,
        "median_travel_minutes": float(np.median(total)) / 60.0,
        "std_travel_minutes": float(np.std(total, ddof=1)) / 60.0,
        "p90_travel_minutes": float(np.percentile(total, 90)) / 60.0,
        "p95_travel_minutes": float(np.percentile(total, 95)) / 60.0,
        "min_travel_minutes": float(np.min(total)) / 60.0,
        "max_travel_minutes": float(np.max(total)) / 60.0,
        "mean_eta": (DEPARTURE + timedelta(seconds=float(np.mean(total)))).strftime("%H:%M:%S"),
        "p90_eta": (DEPARTURE + timedelta(seconds=float(np.percentile(total, 90)))).strftime("%H:%M:%S"),
    }


def run_sensitivity(
    routes: dict[str, list[dict[str, float]]],
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    runs: int,
    seed: int,
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str]]]:
    red_rows = []
    for factor in (0.75, 1.0, 1.25, 1.5):
        for index, (name, segments) in enumerate(routes.items()):
            rng = np.random.default_rng(seed + index + int(factor * 1000))
            result = simulate_route(segments, runs, rng, phase_source, red_factor=factor)
            total = np.asarray(result["total_seconds"], dtype=float)
            red_rows.append({
                "route": name,
                "red_phase_multiplier": factor,
                "mean_travel_minutes": float(np.mean(total)) / 60.0,
                "p90_travel_minutes": float(np.percentile(total, 90)) / 60.0,
            })

    signal_rows = []
    base_route = next(iter(routes.values()))
    base_free_flow = route_free_flow_time(base_route)
    for count in range(0, 9):
        rng = np.random.default_rng(seed + 50_000 + count)
        result = simulate_route(
            base_route, runs, rng, phase_source, override_signal_count=count
        )
        total = np.asarray(result["total_seconds"], dtype=float)
        signal_rows.append({
            "signal_count": count,
            "mean_travel_minutes": float(np.mean(total)) / 60.0,
            "p90_travel_minutes": float(np.percentile(total, 90)) / 60.0,
            "free_flow_minutes": base_free_flow / 60.0,
        })
    return red_rows, signal_rows


#verification
def run_verification(phase_source: np.ndarray | dict[str, tuple[float, float]]) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"test": name, "result": "PASS" if passed else "FAIL", "detail": detail})

    add(
        "Road-time equation",
        math.isclose(road_time_seconds(2.0, 36.0), 200.0, abs_tol=1e-9),
        "The model function must return 200 seconds for 2 km at 36 km/h.",
    )
    add(
        "Signal wait during red",
        math.isclose(calculate_signal_wait(35.0, 10.0), 25.0, abs_tol=1e-9),
        "The model function must return the 25 seconds remaining in a 35-second red phase.",
    )
    add(
        "Signal wait during green",
        math.isclose(calculate_signal_wait(35.0, 40.0), 0.0, abs_tol=1e-9),
        "The model function must return zero wait when arrival is after the red phase.",
    )

    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    wait_a = intersection_waits(5000, rng_a, phase_source)
    wait_b = intersection_waits(5000, rng_b, phase_source)
    add(
        "Seed reproducibility",
        bool(np.array_equal(wait_a, wait_b)),
        "Identical seeds produce identical signal-wait samples.",
    )

    sample_rng = np.random.default_rng(321)
    sample_red, sample_green = sample_phase_pairs(20_000, sample_rng, phase_source)
    sample_offset = sample_rng.random(20_000) * (sample_red + sample_green)
    sample_wait = np.asarray(calculate_signal_wait(sample_red, sample_offset), dtype=float)
    bounded = bool(np.all(sample_wait >= 0) and np.all(sample_wait <= sample_red))
    add(
        "Waiting-time bounds",
        bounded,
        "Every sampled wait is nonnegative and no longer than its sampled red phase.",
    )

    known_pairs = np.asarray([[10.0, 20.0], [20.0, 40.0]])
    bias_rng = np.random.default_rng(456)
    sampled_red, _ = sample_phase_pairs(60_000, bias_rng, known_pairs)
    observed_long_cycle_share = float(np.mean(sampled_red == 20.0))
    add(
        "Cycle duration weighting",
        abs(observed_long_cycle_share - (2.0 / 3.0)) < 0.01,
        f"A 60-second cycle should be selected about 2/3 of the time; observed={observed_long_cycle_share:.3f}.",
    )

    expected_wait = expected_mean_signal_wait(phase_source)
    simulated_wait = float(np.mean(intersection_waits(200_000, np.random.default_rng(777), phase_source)))
    add(
        "Expected mean signal wait",
        abs(simulated_wait - expected_wait) < 0.12,
        f"Simulated mean={simulated_wait:.3f}s; time-weighted theoretical mean={expected_wait:.3f}s.",
    )

    if isinstance(phase_source, np.ndarray):
        valid = (
            phase_source.ndim == 2
            and phase_source.shape[1] == 2
            and len(phase_source) > 0
            and bool(np.all(np.isfinite(phase_source)))
            and bool(np.all(phase_source > 0))
        )
        detail = f"{len(phase_source):,} complete, finite, positive red-green pairs are available."
    else:
        valid = (
            set(phase_source) == {"red", "green"}
            and all(mean > 0 and variance > 0 for mean, variance in phase_source.values())
        )
        detail = "Published red and green means and variances are positive."
    add("Valid phase input", valid, detail)
    return checks


#plots
def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_conceptual_model(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    nodes = [
        (0.35, 4.2, 2.1, 1.0, "Route inputs\nDistance and speed"),
        (3.25, 4.2, 2.1, 1.0, "Road travel time\nDistance / speed"),
        (0.35, 2.0, 2.1, 1.0, "ETH Zurich signal data\nObserved red / green"),
        (3.25, 2.0, 2.1, 1.0, "Random signal wait\nWeighted cycle sample\nRandom arrival offset"),
        (6.35, 3.1, 2.1, 1.0, "Total trip time\nRoad time + waits"),
        (6.35, 0.65, 2.1, 1.0, "Repeat simulation\nMonte Carlo runs"),
        (9.25, 0.65, 1.8, 1.0, "ETA distribution\nMean, P90, P95"),
        (11.55, 0.65, 1.2, 1.0, "Graphs and\nroute analysis"),
    ]
    for x, y, width, height, label in nodes:
        patch = plt.Rectangle((x, y), width, height, facecolor="#f4f6f8", edgecolor="#243447", linewidth=1.4)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=8.5)
    arrows = [
        ((2.45, 4.7), (3.25, 4.7)),
        ((2.45, 2.5), (3.25, 2.5)),
        ((5.35, 4.7), (6.35, 3.8)),
        ((5.35, 2.5), (6.35, 3.4)),
        ((7.4, 3.1), (7.4, 1.65)),
        ((8.45, 1.15), (9.25, 1.15)),
        ((11.05, 1.15), (11.55, 1.15)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#243447"})
    ax.text(6.5, 5.5, "Stochastic Traffic Travel-Time and ETA Model", ha="center", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_results(
    figures: Path,
    summary: list[dict[str, float | int | str]],
    raw_results: dict[str, dict[str, np.ndarray | float | int]],
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    red_sensitivity: list[dict[str, float | int | str]],
    signal_sensitivity: list[dict[str, float | int | str]],
) -> None:
    plot_conceptual_model(figures / "conceptual_model.png")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, result in raw_results.items():
        values = np.asarray(result["total_seconds"], dtype=float) / 60.0
        ax.hist(values, bins=45, alpha=0.55, density=True, label=name)
    ax.set_xlabel("Travel time (minutes)")
    ax.set_ylabel("Probability density")
    ax.set_title("Simulated Travel-Time Distributions")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "travel_time_distribution.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, result in raw_results.items():
        values = np.sort(np.asarray(result["total_seconds"], dtype=float) / 60.0)
        probability = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, probability, label=name)
    ax.set_xlabel("Travel time (minutes)")
    ax.set_ylabel("Cumulative probability")
    ax.set_title("Probability of Completing the Trip Within a Given Time")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "eta_reliability_curve.png", dpi=220)
    plt.close(fig)

    labels = [str(row["route"]) for row in summary]
    x = np.arange(len(labels))
    means = [float(row["mean_travel_minutes"]) for row in summary]
    p90s = [float(row["p90_travel_minutes"]) for row in summary]
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, means, width, label="Mean")
    ax.bar(x + width / 2, p90s, width, label="90th percentile")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Travel time (minutes)")
    ax.set_title("Route Travel-Time Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "route_comparison.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in sorted({str(row["route"]) for row in red_sensitivity}):
        rows = [row for row in red_sensitivity if row["route"] == name]
        ax.plot(
            [float(row["red_phase_multiplier"]) for row in rows],
            [float(row["mean_travel_minutes"]) for row in rows],
            marker="o",
            label=name,
        )
    ax.set_xlabel("Red-phase duration multiplier")
    ax.set_ylabel("Mean travel time (minutes)")
    ax.set_title("Sensitivity to Red-Phase Duration")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "red_phase_sensitivity.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        [int(row["signal_count"]) for row in signal_sensitivity],
        [float(row["mean_travel_minutes"]) for row in signal_sensitivity],
        marker="o",
        label="Mean",
    )
    ax.plot(
        [int(row["signal_count"]) for row in signal_sensitivity],
        [float(row["p90_travel_minutes"]) for row in signal_sensitivity],
        marker="s",
        label="90th percentile",
    )
    ax.set_xlabel("Number of signalized intersections")
    ax.set_ylabel("Travel time (minutes)")
    ax.set_title("Sensitivity to Number of Traffic Lights")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "signal_count_sensitivity.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    if isinstance(phase_source, np.ndarray):
        ax.hist(phase_source[:, 0], bins=30, alpha=0.6, label="Observed red phases")
        ax.hist(phase_source[:, 1], bins=30, alpha=0.6, label="Observed green phases")
        source_title = "Observed Phase Durations from ETH Zurich Raw Data"
    else:
        rng = np.random.default_rng(991)
        red, green = sample_phase_pairs(20_000, rng, phase_source)
        ax.hist(red, bins=40, alpha=0.6, density=True, label="Red phase approximation")
        ax.hist(green, bins=40, alpha=0.6, density=True, label="Green phase approximation")
        source_title = "Moment-Matched Phase Distributions from Published Statistics"
    ax.set_xlabel("Phase duration (seconds)")
    ax.set_ylabel("Frequency" if isinstance(phase_source, np.ndarray) else "Probability density")
    ax.set_title(source_title)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "phase_duration_distribution.png", dpi=220)
    plt.close(fig)


#report
def make_source_statistics(
    phase_source: np.ndarray | dict[str, tuple[float, float]],
    file_statistics: list[dict[str, str | int]],
) -> list[dict[str, float | int | str]]:
    expected_wait = expected_mean_signal_wait(phase_source)
    if isinstance(phase_source, np.ndarray):
        file_names = "; ".join(str(row["file"]) for row in file_statistics)
        date_ranges = "; ".join(
            f"{row['first_date']} to {row['last_date']}" for row in file_statistics
        )
        data_basis = (
            f"observed red-green phase pairs from all four ETH Zurich raw CSV files; "
            f"signal {SIGNAL_COLUMN}; {PEAK_START_HOUR:02d}:00-{PEAK_END_HOUR:02d}:00; "
            f"files: {file_names}; date ranges: {date_ranges}"
        )
        return [
            {
                "phase": "red",
                "sample_count": len(phase_source),
                "mean_seconds": float(np.mean(phase_source[:, 0])),
                "variance_seconds_squared": float(np.var(phase_source[:, 0], ddof=1)),
                "expected_wait_per_signal_seconds": expected_wait,
                "cycle_sampling": "weighted by red plus green duration",
                "data_basis": data_basis,
            },
            {
                "phase": "green",
                "sample_count": len(phase_source),
                "mean_seconds": float(np.mean(phase_source[:, 1])),
                "variance_seconds_squared": float(np.var(phase_source[:, 1], ddof=1)),
                "expected_wait_per_signal_seconds": expected_wait,
                "cycle_sampling": "weighted by red plus green duration",
                "data_basis": data_basis,
            },
        ]
    return [
        {
            "phase": phase,
            "sample_count": "not reported in summary source",
            "mean_seconds": mean,
            "variance_seconds_squared": variance,
            "expected_wait_per_signal_seconds": expected_wait,
            "cycle_sampling": "length-biased Gamma approximation",
            "data_basis": "published empirical summary; moments are used for Gamma approximation, not raw records",
        }
        for phase, (mean, variance) in phase_source.items()
    ]


def write_results_note(
    path: Path,
    data_mode: str,
    runs: int,
    summary: list[dict[str, float | int | str]],
    checks: list[dict[str, str]],
    file_statistics: list[dict[str, str | int]],
) -> None:
    lines = [
        "# Simulation run summary",
        "",
        f"Data mode: `{data_mode}`",
        f"Monte Carlo runs per route: `{runs:,}`",
        f"Departure time used for displayed ETAs: `{DEPARTURE.strftime('%H:%M:%S')}`",
        "Cycle sampling: cycles are selected in proportion to their duration, then the arrival position is sampled uniformly within the selected cycle.",
        "",
        "## Route results",
        "",
        "| Route | Free-flow (min) | Lights | Mean (min) | Median (min) | SD (min) | P90 (min) | Mean ETA | P90 ETA |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summary:
        lines.append(
            f"| {row['route']} | {row['free_flow_minutes']:.2f} | {row['signal_count']} | "
            f"{row['mean_travel_minutes']:.2f} | {row['median_travel_minutes']:.2f} | "
            f"{row['std_travel_minutes']:.2f} | {row['p90_travel_minutes']:.2f} | "
            f"{row['mean_eta']} | {row['p90_eta']} |"
        )
    lines.extend([
        "",
        "## Verification",
        "",
        "| Test | Result | Detail |",
        "|---|---|---|",
    ])
    for row in checks:
        lines.append(f"| {row['test']} | {row['result']} | {row['detail']} |")
    if file_statistics:
        lines.extend([
            "",
            "## Raw dataset coverage",
            "",
            "All four ETH Zurich CSV files were included. The model extracted complete red-green phase pairs from signal `sg1` during the 07:00-10:00 window using timestamps inside each file.",
            "",
            "| File | First date | Last date | Days with observations | Peak-window rows | Valid signal rows | Complete red-green pairs |",
            "|---|---|---|---:|---:|---:|---:|",
        ])
        for row in file_statistics:
            lines.append(
                f"| {row['file']} | {row['first_date']} | {row['last_date']} | "
                f"{row['days_with_observations']} | {row['peak_window_rows']} | "
                f"{row['valid_signal_rows']} | {row['complete_red_green_pairs']} |"
            )
    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "The signal-phase input is sourced from ETH Zurich research data or published empirical summary statistics. The sample route distances, average speeds, and intersection counts are illustrative assumptions. The resulting route ETAs are scenario simulations, not measured travel times for a Philippine road. The data describes a single actuated Zurich intersection, so it does not establish the signal timing at other intersections.",
        "",
        "Cycles are selected in proportion to their duration before the vehicle arrival offset is sampled uniformly within the selected cycle. This accounts for the greater chance that a random-time arrival occurs during a longer cycle.",
        "In summary mode, the Gamma distributions are moment-matched to the published red and green means and variances, with an exact length-biased sampling step for independent Gamma phases. In raw-data mode, actual observed red-green phase pairs from all four CSV files are sampled with replacement and weighted by cycle duration. The model uses one representative signal column (`sg1`) and the 07:00-10:00 period for every file.",
        "Queue length and queue-clearance time are not modeled because the selected signal data does not provide matched queue counts or clearance observations for `sg1`. The results represent signal-phase waiting only, not total queueing delay.",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stochastic traffic-light travel-time simulation")
    parser.add_argument("--runs", type=int, default=RUNS_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 100:
        raise ValueError("Use at least 100 simulation runs for the summary statistics.")

    for folder in (FIGURE_DIR, TABLE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    routes = read_routes(ROUTE_FILE)
    data_mode, phase_source, file_statistics = load_phase_source(force_summary=args.summary_only)
    print(f"Signal timing input: {data_mode}")
    if data_mode == "published_summary_gamma_approximation":
        print("Raw CSV not found. Using published empirical means and variances with a Gamma approximation.")
        print("Place all four ETH Zurich CSV files in data/raw/ to use record-level observations.")
    else:
        print(f"Signal column: {SIGNAL_COLUMN}")
        print(f"Peak window: {PEAK_START_HOUR:02d}:00-{PEAK_END_HOUR:02d}:00")
        print(f"Raw files used: {len(file_statistics)}")
        for row in file_statistics:
            print(
                f"{row['file']}: {row['first_date']} to {row['last_date']}, "
                f"{row['days_with_observations']} days, "
                f"{row['complete_red_green_pairs']:,} complete red-green pairs"
            )
        print(f"Combined phase pairs: {len(phase_source):,}")

    raw_results: dict[str, dict[str, np.ndarray | float | int]] = {}
    summaries = []
    for index, (name, segments) in enumerate(routes.items()):
        rng = np.random.default_rng(args.seed + index)
        result = simulate_route(segments, args.runs, rng, phase_source)
        raw_results[name] = result
        route_summary = summarize_route(name, result)
        route_summary["signal_data_mode"] = data_mode
        summaries.append(route_summary)

    red_sensitivity, signal_sensitivity = run_sensitivity(routes, phase_source, args.runs, args.seed)
    checks = run_verification(phase_source)
    sample_rows = []
    for name, result in raw_results.items():
        total = np.asarray(result["total_seconds"], dtype=float)
        delay = np.asarray(result["signal_delay_seconds"], dtype=float)
        for index in range(min(args.runs, 500)):
            eta = DEPARTURE + timedelta(seconds=float(total[index]))
            sample_rows.append({
                "route": name,
                "simulation_run": index + 1,
                "signal_delay_seconds": round(float(delay[index]), 3),
                "total_travel_seconds": round(float(total[index]), 3),
                "total_travel_minutes": round(float(total[index]) / 60.0, 3),
                "arrival_time": eta.strftime("%H:%M:%S"),
            })

    save_csv(TABLE_DIR / "route_summary.csv", summaries)
    save_csv(TABLE_DIR / "red_phase_sensitivity.csv", red_sensitivity)
    save_csv(TABLE_DIR / "signal_count_sensitivity.csv", signal_sensitivity)
    save_csv(TABLE_DIR / "verification_results.csv", checks)
    save_csv(TABLE_DIR / "phase_input_statistics.csv", make_source_statistics(phase_source, file_statistics))
    if file_statistics:
        save_csv(TABLE_DIR / "raw_data_coverage.csv", file_statistics)
    else:
        (TABLE_DIR / "raw_data_coverage.csv").unlink(missing_ok=True)
    save_csv(TABLE_DIR / "sample_simulation_runs.csv", sample_rows)
    plot_results(FIGURE_DIR, summaries, raw_results, phase_source, red_sensitivity, signal_sensitivity)
    write_results_note(
        OUTPUT_DIR / "results_summary.md", data_mode, args.runs, summaries, checks, file_statistics
    )

    print(f"Simulation runs per route: {args.runs:,}")
    print("\nRoute summary:")
    for row in summaries:
        print(
            f"{row['route']}: mean={row['mean_travel_minutes']:.2f} min, "
            f"P90={row['p90_travel_minutes']:.2f} min, mean ETA={row['mean_eta']}"
        )
    failed = [row for row in checks if row["result"] != "PASS"]
    print(f"\nVerification: {len(checks) - len(failed)}/{len(checks)} passed")
    if failed:
        raise RuntimeError(f"Verification failed: {failed}")
    print(f"Results saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
