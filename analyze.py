"""Single-sensor Lab 06 gait recording and signal-processing analysis.

Current hardware assumptions:
    - One Seeed Studio XIAO MG24 Sense
    - USB serial port COM3
    - Sensor mounted on the right shank

Change SERIAL_PORT or SENSOR_ROLE below if the physical setup changes.

Commands:
    py src/analyze.py record
    py src/analyze.py explore
    py src/analyze.py finalize --config-id ID
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial
from scipy import signal as scipy_signal


# ---------------------------------------------------------------------------
# Current hardware configuration
# ---------------------------------------------------------------------------
SERIAL_PORT = "COM3"
SERIAL_BAUD = 230400
SERIAL_TIMEOUT_S = 0.10
SENSOR_ROLE = "RIGHT_SHANK"  # Change to LEFT_SHANK if the board is moved.

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SESSIONS_DIR = PROJECT_ROOT / "sessions"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"

REFERENCE_TOLERANCE_S = 0.15

RAW_COLUMNS = [
    "sample_index",
    "timestamp_us",
    "elapsed_us",
    "sensor_role",
    "ax_g",
    "ay_g",
    "az_g",
    "gx_dps",
    "gy_dps",
    "gz_dps",
]

RECORDED_COLUMNS = ["host_elapsed_s", "serial_port", *RAW_COLUMNS, "condition"]


# ---------------------------------------------------------------------------
# Selected configuration grid
# ---------------------------------------------------------------------------
SIGNAL_NAMES = ("gx_dps", "gy_dps", "gz_dps", "gyro_magnitude")
ENERGY_WINDOWS_MS = (100, 150, 250)
ENERGY_HOPS_MS = (20, 50)
PEAK_DISTANCES_MS = (500, 600, 700)


@dataclass(frozen=True)
class FilterSpec:
    kind: str
    cutoff_or_samples: float = 0.0
    order: int = 0

    @property
    def label(self) -> str:
        if self.kind == "none":
            return "none"
        if self.kind == "moving_average":
            return f"moving_average_{int(self.cutoff_or_samples)}samples"
        if self.kind == "butter_lowpass":
            return (
                f"butter_lowpass_{self.cutoff_or_samples:g}hz_"
                f"order{self.order}"
            )
        raise ValueError(f"Unknown filter kind: {self.kind}")


@dataclass(frozen=True)
class ThresholdSpec:
    kind: str
    value: float

    @property
    def label(self) -> str:
        return f"{self.kind}_{self.value:g}"


@dataclass(frozen=True)
class AnalysisConfig:
    signal_name: str
    filter_spec: FilterSpec
    energy_window_ms: int
    energy_hop_ms: int
    threshold_spec: ThresholdSpec
    peak_distance_ms: int

    @property
    def config_id(self) -> str:
        return (
            f"{self.signal_name}__{self.filter_spec.label}__"
            f"window_{self.energy_window_ms}ms__"
            f"hop_{self.energy_hop_ms}ms__"
            f"{self.threshold_spec.label}__"
            f"peakgap_{self.peak_distance_ms}ms"
        )

    def to_flat_dict(self) -> dict[str, object]:
        return {
            "config_id": self.config_id,
            "signal_name": self.signal_name,
            "filter_kind": self.filter_spec.kind,
            "filter_value": self.filter_spec.cutoff_or_samples,
            "filter_order": self.filter_spec.order,
            "energy_window_ms": self.energy_window_ms,
            "energy_hop_ms": self.energy_hop_ms,
            "threshold_kind": self.threshold_spec.kind,
            "threshold_value": self.threshold_spec.value,
            "peak_distance_ms": self.peak_distance_ms,
        }


FILTER_SPECS = (
    FilterSpec("none"),
    FilterSpec("moving_average", 5),
    FilterSpec("butter_lowpass", 8, 6),
    FilterSpec("butter_lowpass", 12, 1),
)

THRESHOLD_SPECS = (
    ThresholdSpec("mean_sd", 3),
    ThresholdSpec("median_mad", 3),
    ThresholdSpec("percentile", 99),
    ThresholdSpec("hysteresis_mad", 5),
)


def build_configurations() -> list[AnalysisConfig]:
    """Return the 1,152 selected processing combinations."""

    return [
        AnalysisConfig(
            signal_name,
            filter_spec,
            window_ms,
            hop_ms,
            threshold_spec,
            peak_distance_ms,
        )
        for signal_name in SIGNAL_NAMES
        for filter_spec in FILTER_SPECS
        for window_ms in ENERGY_WINDOWS_MS
        for hop_ms in ENERGY_HOPS_MS
        for threshold_spec in THRESHOLD_SPECS
        for peak_distance_ms in PEAK_DISTANCES_MS
    ]


# ---------------------------------------------------------------------------
# Single-sensor recording
# ---------------------------------------------------------------------------
def default_session_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SESSIONS_DIR / f"gait_{timestamp}_raw.csv"


def latest_session_path() -> Path:
    """Return the newest recorded raw CSV with an actionable error if absent."""

    candidates = sorted(
        SESSIONS_DIR.glob("*_raw.csv"), key=lambda path: path.stat().st_mtime
    )
    if not candidates:
        raise FileNotFoundError(
            f"No recorded session was found under {SESSIONS_DIR}. Run 'record' first."
        )
    return candidates[-1]


def resolve_input_path(value: str | None) -> Path:
    """Resolve an explicit path or default to the newest recorded session."""

    if value is None or Path(value).name.upper() == "RECORDING.CSV":
        selected = latest_session_path()
        print(f"Using newest recorded session: {selected}")
        return selected

    supplied = Path(value).expanduser()
    candidate = supplied if supplied.is_absolute() else PROJECT_ROOT / supplied
    if candidate.is_file():
        return candidate.resolve()

    # Recover the common accidental form: sessions\C:\full\path\recording.csv
    text = str(value)
    drive_index = next(
        (index for index in range(len(text) - 2) if text[index + 1 : index + 3] in {":\\", ":/"}),
        None,
    )
    if drive_index is not None:
        embedded = Path(text[drive_index:])
        if embedded.is_file():
            print(f"Using embedded absolute path: {embedded}")
            return embedded.resolve()

    available = sorted(SESSIONS_DIR.glob("*_raw.csv"))
    available_text = "\n".join(f"  {path.name}" for path in available)
    hint = (
        f"\nAvailable recordings:\n{available_text}"
        if available
        else "\nNo recordings are available."
    )
    raise FileNotFoundError(
        f"Recording not found: {candidate}{hint}\n"
        "Either omit --input to use the newest recording or provide its exact filename."
    )


def protocol_phases(args: argparse.Namespace) -> list[tuple[str, float]]:
    return [
        ("still_pre", args.still_seconds),
        ("normal", args.normal_seconds),
        ("still_mid", args.still_seconds),
        (f"simulated_{args.simulated_side}", args.simulated_seconds),
        ("still_post", args.still_seconds),
    ]


def phase_for_elapsed(elapsed_s: float, phases: list[tuple[str, float]]) -> str:
    boundary = 0.0
    for phase_name, duration_s in phases:
        boundary += duration_s
        if elapsed_s < boundary:
            return phase_name
    return "complete"


def parse_board_row(line: str, host_elapsed_s: float) -> dict[str, object] | None:
    if not line or line.startswith("#") or line.startswith("sample_index,"):
        return None

    fields = line.split(",")
    if len(fields) != len(RAW_COLUMNS):
        raise ValueError(f"Expected {len(RAW_COLUMNS)} fields, received {len(fields)}")

    sensor_role = fields[3].strip().upper()
    if sensor_role not in {"LEFT_SHANK", "RIGHT_SHANK"}:
        raise ValueError(f"Unexpected sensor role: {sensor_role}")

    return {
        "host_elapsed_s": host_elapsed_s,
        "serial_port": SERIAL_PORT,
        "sample_index": int(fields[0]),
        "timestamp_us": int(fields[1]),
        "elapsed_us": int(fields[2]),
        "sensor_role": sensor_role,
        "ax_g": float(fields[4]),
        "ay_g": float(fields[5]),
        "az_g": float(fields[6]),
        "gx_dps": float(fields[7]),
        "gy_dps": float(fields[8]),
        "gz_dps": float(fields[9]),
    }


def command_record(args: argparse.Namespace) -> int:
    """Record the fixed COM3 MG24 using the labeled walking protocol."""

    output_path = Path(args.output) if args.output else default_session_path()
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    phases = protocol_phases(args)
    total_duration_s = sum(duration for _, duration in phases)
    serial_messages: list[str] = []
    sample_count = 0
    connection: serial.Serial | None = None

    try:
        print(f"Opening {SENSOR_ROLE} on {SERIAL_PORT} at {SERIAL_BAUD} baud...")
        connection = serial.Serial(
            SERIAL_PORT,
            SERIAL_BAUD,
            timeout=SERIAL_TIMEOUT_S,
            write_timeout=1.0,
        )

        print("Waiting 2 seconds for the board to reset...")
        time.sleep(2.0)
        connection.reset_input_buffer()
        connection.reset_output_buffer()

        print("Protocol:")
        for phase_name, duration_s in phases:
            print(f"  {phase_name}: {duration_s:g} s")
        print("Recording begins in 3 seconds...")
        for seconds in (3, 2, 1):
            print(seconds, flush=True)
            time.sleep(1.0)

        record_start = time.monotonic()
        connection.write(f"START,{SENSOR_ROLE}\n".encode("ascii"))
        connection.flush()

        last_phase: str | None = None
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=RECORDED_COLUMNS)
            writer.writeheader()

            try:
                while True:
                    host_elapsed_s = time.monotonic() - record_start
                    if host_elapsed_s >= total_duration_s:
                        break

                    current_phase = phase_for_elapsed(host_elapsed_s, phases)
                    if current_phase != last_phase:
                        print(f"[{host_elapsed_s:6.1f} s] {current_phase}", flush=True)
                        last_phase = current_phase

                    raw_line = connection.readline()
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace").strip()

                    if line.startswith("#"):
                        serial_messages.append(line)
                        print(line)
                        continue

                    try:
                        row = parse_board_row(line, host_elapsed_s)
                    except ValueError as exc:
                        serial_messages.append(f"PARSE_ERROR: {exc}: {line}")
                        continue

                    if row is None:
                        continue
                    row["condition"] = current_phase
                    writer.writerow(row)
                    sample_count += 1
            except KeyboardInterrupt:
                print("Recording interrupted; saving collected samples...")

        connection.write(b"STOP\n")
        connection.flush()
        stop_deadline = time.monotonic() + 1.0
        while time.monotonic() < stop_deadline:
            stop_line = connection.readline().decode("utf-8", errors="replace").strip()
            if not stop_line:
                continue
            if stop_line.startswith("#"):
                serial_messages.append(stop_line)
                print(stop_line)
            if stop_line.startswith("# STOPPED"):
                break

        metadata_path = output_path.with_suffix(".json")
        metadata = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "output_csv": str(output_path),
            "serial_port": SERIAL_PORT,
            "serial_baud": SERIAL_BAUD,
            "sensor_role": SENSOR_ROLE,
            "simulated_side": args.simulated_side,
            "phases": [
                {"name": phase_name, "duration_s": duration_s}
                for phase_name, duration_s in phases
            ],
            "sample_count": sample_count,
            "serial_messages": serial_messages,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        print(f"Saved raw session: {output_path}")
        print(f"Saved metadata: {metadata_path}")
        print(f"Samples: {sample_count}")
        return 0
    finally:
        if connection is not None and connection.is_open:
            connection.close()


# ---------------------------------------------------------------------------
# Loading and preprocessing
# ---------------------------------------------------------------------------
def load_raw_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)

    # Backward compatibility with the earlier LEFT/RIGHT column name.
    if "sensor_role" not in frame.columns and "sensor_side" in frame.columns:
        frame["sensor_role"] = frame["sensor_side"].map(
            {"LEFT": "LEFT_SHANK", "RIGHT": "RIGHT_SHANK"}
        )

    missing = sorted(set(RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Raw CSV is missing columns: {', '.join(missing)}")

    numeric_columns = [column for column in RAW_COLUMNS if column != "sensor_role"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=numeric_columns).copy()
    frame["sensor_role"] = frame["sensor_role"].astype(str).str.upper()
    frame = frame[frame["sensor_role"].isin(["LEFT_SHANK", "RIGHT_SHANK"])].copy()
    if frame.empty:
        raise ValueError("No valid shank IMU samples were found.")
    if frame["sensor_role"].nunique() != 1:
        raise ValueError("This simplified analysis accepts one sensor role per recording.")

    frame["elapsed_s"] = frame["elapsed_us"] / 1_000_000.0
    if "condition" not in frame.columns:
        frame["condition"] = "unlabeled"
        start = float(frame["elapsed_s"].min())
        frame.loc[frame["elapsed_s"] <= start + 10.0, "condition"] = "still_assumed"
    frame["condition"] = frame["condition"].fillna("unlabeled").astype(str)
    return frame.sort_values(["elapsed_s", "sample_index"]).reset_index(drop=True)


def estimate_sample_rate(frame: pd.DataFrame) -> float:
    differences = np.diff(frame["elapsed_s"].to_numpy(dtype=float))
    valid = differences[(differences > 0.0001) & (differences < 0.1)]
    if valid.size < 3:
        raise ValueError("Not enough timestamps to estimate the sampling rate.")
    return float(1.0 / np.median(valid))


def derive_signal(frame: pd.DataFrame, signal_name: str) -> np.ndarray:
    if signal_name in {"gx_dps", "gy_dps", "gz_dps"}:
        return frame[signal_name].to_numpy(dtype=float)
    if signal_name == "gyro_magnitude":
        values = frame[["gx_dps", "gy_dps", "gz_dps"]].to_numpy(dtype=float)
        return np.linalg.norm(values, axis=1)
    raise ValueError(f"Unknown signal: {signal_name}")


def apply_filter(
    values: np.ndarray, sample_rate_hz: float, spec: FilterSpec
) -> np.ndarray:
    if spec.kind == "none":
        return values.copy()

    if spec.kind == "moving_average":
        samples = max(1, int(spec.cutoff_or_samples))
        return (
            pd.Series(values)
            .rolling(samples, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )

    if spec.kind == "butter_lowpass":
        cutoff_hz = float(spec.cutoff_or_samples)
        if cutoff_hz >= sample_rate_hz / 2:
            raise ValueError(
                f"Cutoff {cutoff_hz:g} Hz is not below Nyquist "
                f"({sample_rate_hz / 2:g} Hz)."
            )
        sections = scipy_signal.butter(
            spec.order,
            cutoff_hz,
            btype="lowpass",
            fs=sample_rate_hz,
            output="sos",
        )
        return scipy_signal.sosfiltfilt(sections, values)

    raise ValueError(f"Unknown filter kind: {spec.kind}")


def calculate_window_energy(
    frame: pd.DataFrame,
    filtered_values: np.ndarray,
    sample_rate_hz: float,
    window_ms: int,
    hop_ms: int,
) -> pd.DataFrame:
    window_samples = max(2, round(sample_rate_hz * window_ms / 1000.0))
    hop_samples = max(1, round(sample_rate_hz * hop_ms / 1000.0))
    if filtered_values.size < window_samples:
        raise ValueError("Recording is shorter than the selected energy window.")

    starts = np.arange(0, filtered_values.size - window_samples + 1, hop_samples)
    cumulative = np.concatenate(([0.0], np.cumsum(np.square(filtered_values))))
    energy = (cumulative[starts + window_samples] - cumulative[starts]) / window_samples
    centers = starts + window_samples // 2

    return pd.DataFrame(
        {
            "elapsed_s": frame["elapsed_s"].to_numpy(dtype=float)[centers],
            "condition": frame["condition"].to_numpy(dtype=str)[centers],
            "energy": energy,
        }
    )


# ---------------------------------------------------------------------------
# Thresholding and gait-event detection
# ---------------------------------------------------------------------------
def stationary_energy(energy_frame: pd.DataFrame) -> np.ndarray:
    still_mask = energy_frame["condition"].str.startswith("still", na=False)
    baseline = energy_frame.loc[still_mask, "energy"].to_numpy(dtype=float)
    if baseline.size >= 5:
        return baseline

    start = float(energy_frame["elapsed_s"].min())
    baseline = energy_frame.loc[
        energy_frame["elapsed_s"] <= start + 10.0, "energy"
    ].to_numpy(dtype=float)
    if baseline.size < 5:
        raise ValueError("A stationary segment is required to estimate thresholds.")
    return baseline


def calculate_thresholds(
    energy_frame: pd.DataFrame, spec: ThresholdSpec
) -> tuple[float, float]:
    baseline = stationary_energy(energy_frame)
    mean = float(np.mean(baseline))
    standard_deviation = float(np.std(baseline, ddof=1))
    median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - median)))
    robust_sigma = 1.4826 * mad

    if spec.kind == "mean_sd":
        high = mean + spec.value * standard_deviation
        return high, high
    if spec.kind == "median_mad":
        high = median + spec.value * robust_sigma
        return high, high
    if spec.kind == "percentile":
        high = float(np.percentile(baseline, spec.value))
        return high, high
    if spec.kind == "hysteresis_mad":
        high = median + spec.value * robust_sigma
        low = median + 0.5 * spec.value * robust_sigma
        return high, low
    raise ValueError(f"Unknown threshold kind: {spec.kind}")


def detect_activity(
    energy_frame: pd.DataFrame, high_threshold: float, low_threshold: float
) -> pd.DataFrame:
    result = energy_frame.copy()
    energy = result["energy"].to_numpy(dtype=float)
    above = np.zeros(energy.size, dtype=bool)

    active = False
    for index, value in enumerate(energy):
        if not active and value >= high_threshold:
            active = True
        elif active and value < low_threshold:
            active = False
        above[index] = active

    activity_ids = np.zeros(energy.size, dtype=int)
    current_id = 0
    previous = False
    for index, is_active in enumerate(above):
        if is_active and not previous:
            current_id += 1
        if is_active:
            activity_ids[index] = current_id
        previous = is_active

    result["threshold_high"] = high_threshold
    result["threshold_low"] = low_threshold
    result["above_threshold"] = above.astype(int)
    result["activity_id"] = activity_ids
    return result


def detect_gait_peaks(
    frame: pd.DataFrame,
    filtered_values: np.ndarray,
    activity: pd.DataFrame,
    sample_rate_hz: float,
    peak_distance_ms: int,
) -> pd.DataFrame:
    sample_times = frame["elapsed_s"].to_numpy(dtype=float)
    activity_times = activity["elapsed_s"].to_numpy(dtype=float)
    activity_flags = activity["above_threshold"].to_numpy(dtype=bool)

    nearest = np.searchsorted(activity_times, sample_times, side="left")
    nearest = np.clip(nearest, 0, activity_times.size - 1)
    previous = np.clip(nearest - 1, 0, activity_times.size - 1)
    use_previous = np.abs(sample_times - activity_times[previous]) < np.abs(
        sample_times - activity_times[nearest]
    )
    nearest[use_previous] = previous[use_previous]
    active_samples = activity_flags[nearest]
    active_samples &= sample_times >= activity_times[0]
    active_samples &= sample_times <= activity_times[-1]

    columns = [
        "event_id",
        "event_time_s",
        "event_amplitude",
        "event_prominence",
        "event_energy",
        "condition",
    ]
    if not active_samples.any():
        return pd.DataFrame(columns=columns)

    normal_mask = frame["condition"].str.startswith("normal", na=False).to_numpy()
    polarity_mask = active_samples & normal_mask
    if not polarity_mask.any():
        polarity_mask = active_samples
    reference_values = filtered_values[polarity_mask]
    positive_strength = float(np.percentile(reference_values, 95))
    negative_strength = float(np.percentile(-reference_values, 95))
    polarity = 1.0 if positive_strength >= negative_strength else -1.0
    peak_signal = polarity * filtered_values

    still_mask = frame["condition"].str.startswith("still", na=False).to_numpy()
    noise = peak_signal[still_mask]
    if noise.size < 5:
        noise = peak_signal[~active_samples]
    noise_median = float(np.median(noise)) if noise.size else 0.0
    noise_mad = (
        float(np.median(np.abs(noise - noise_median))) if noise.size else 0.0
    )
    noise_prominence = 5.0 * 1.4826 * noise_mad
    active_spread = float(
        np.percentile(peak_signal[active_samples], 95)
        - np.percentile(peak_signal[active_samples], 50)
    )
    minimum_prominence = max(
        noise_prominence, 0.10 * active_spread, np.finfo(float).eps
    )
    minimum_distance = max(1, round(sample_rate_hz * peak_distance_ms / 1000.0))

    peak_indices, properties = scipy_signal.find_peaks(
        peak_signal,
        distance=minimum_distance,
        prominence=minimum_prominence,
    )
    keep = active_samples[peak_indices]
    peak_indices = peak_indices[keep]
    prominences = properties["prominences"][keep]

    energy_values = activity["energy"].to_numpy(dtype=float)
    event_rows: list[dict[str, object]] = []
    for event_id, (sample_index, prominence) in enumerate(
        zip(peak_indices, prominences), start=1
    ):
        energy_index = int(nearest[sample_index])
        event_rows.append(
            {
                "event_id": event_id,
                "event_time_s": float(sample_times[sample_index]),
                "event_amplitude": float(filtered_values[sample_index]),
                "event_prominence": float(prominence),
                "event_energy": float(energy_values[energy_index]),
                "condition": str(frame.iloc[sample_index]["condition"]),
            }
        )
    return pd.DataFrame(event_rows, columns=columns)


# ---------------------------------------------------------------------------
# Evaluation and configuration search
# ---------------------------------------------------------------------------
def duration_for_condition(frame: pd.DataFrame, prefix: str) -> float:
    selected = frame[frame["condition"].str.startswith(prefix, na=False)]
    if selected.empty:
        return math.nan
    return float(len(selected) / estimate_sample_rate(frame))


def match_reference_events(
    detected_times: np.ndarray,
    reference_times: np.ndarray,
    tolerance_s: float = REFERENCE_TOLERANCE_S,
) -> tuple[int, int, int, float]:
    detected = np.sort(np.asarray(detected_times, dtype=float))
    reference = np.sort(np.asarray(reference_times, dtype=float))
    used = np.zeros(reference.size, dtype=bool)
    errors: list[float] = []

    for detected_time in detected:
        available = np.where(~used)[0]
        if available.size == 0:
            break
        differences = np.abs(reference[available] - detected_time)
        nearest = int(np.argmin(differences))
        if differences[nearest] <= tolerance_s:
            reference_index = int(available[nearest])
            used[reference_index] = True
            errors.append(float(differences[nearest]))

    true_positive = len(errors)
    false_positive = int(detected.size - true_positive)
    false_negative = int(reference.size - true_positive)
    timing_mae = float(np.mean(errors)) if errors else math.nan
    return true_positive, false_positive, false_negative, timing_mae


def load_references(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    references = pd.read_csv(path)
    if "event_time_s" not in references.columns:
        raise ValueError("Reference CSV must contain event_time_s.")
    references["event_time_s"] = pd.to_numeric(
        references["event_time_s"], errors="coerce"
    )
    return references.dropna(subset=["event_time_s"]).copy()


def evaluate_detection(
    frame: pd.DataFrame,
    activity: pd.DataFrame,
    events: pd.DataFrame,
    references: pd.DataFrame | None,
) -> dict[str, float | int]:
    event_conditions = events["condition"].astype(str)
    stationary_events = int(event_conditions.str.startswith("still").sum())
    normal_events = int(event_conditions.str.startswith("normal").sum())
    simulated_events = int(event_conditions.str.startswith("simulated").sum())

    normal_duration = duration_for_condition(frame, "normal")
    simulated_duration = duration_for_condition(frame, "simulated")
    normal_rate = (
        60.0 * normal_events / normal_duration
        if math.isfinite(normal_duration) and normal_duration > 0
        else math.nan
    )
    simulated_rate = (
        60.0 * simulated_events / simulated_duration
        if math.isfinite(simulated_duration) and simulated_duration > 0
        else math.nan
    )

    all_intervals: list[float] = []
    plausible_intervals: list[float] = []
    for prefix in ("normal", "simulated"):
        times = events.loc[
            event_conditions.str.startswith(prefix), "event_time_s"
        ].to_numpy(dtype=float)
        intervals = np.diff(np.sort(times))
        all_intervals.extend(intervals.tolist())
        plausible_intervals.extend(
            intervals[(intervals >= 0.5) & (intervals <= 2.0)].tolist()
        )
    plausible_fraction = (
        len(plausible_intervals) / len(all_intervals) if all_intervals else 0.0
    )

    still_mask = activity["condition"].str.startswith("still", na=False)
    walking_mask = activity["condition"].str.startswith(
        ("normal", "simulated"), na=False
    )
    still_median = float(activity.loc[still_mask, "energy"].median())
    walking_median = float(activity.loc[walking_mask, "energy"].median())
    if not math.isfinite(still_median):
        still_median = 0.0
    if not math.isfinite(walking_median):
        walking_median = 0.0
    separation_ratio = walking_median / max(still_median, np.finfo(float).eps)

    stationary_score = 1.0 / (1.0 + stationary_events)
    rate_score = 1.0 if 25.0 <= normal_rate <= 120.0 else 0.0
    separation_score = 1.0 - math.exp(-max(separation_ratio - 1.0, 0.0) / 5.0)
    screening_score = (
        0.35 * stationary_score
        + 0.35 * plausible_fraction
        + 0.20 * rate_score
        + 0.10 * separation_score
    )

    metrics: dict[str, float | int] = {
        "stationary_events": stationary_events,
        "normal_events": normal_events,
        "simulated_events": simulated_events,
        "normal_events_per_minute": normal_rate,
        "simulated_events_per_minute": simulated_rate,
        "plausible_interval_fraction": plausible_fraction,
        "walking_still_energy_ratio": separation_ratio,
        "screening_score": screening_score,
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "precision": math.nan,
        "recall": math.nan,
        "f1": math.nan,
        "timing_mae_s": math.nan,
    }

    if references is not None and not references.empty:
        tp, fp, fn, timing_mae = match_reference_events(
            events["event_time_s"].to_numpy(dtype=float),
            references["event_time_s"].to_numpy(dtype=float),
        )
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics.update(
            {
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "timing_mae_s": timing_mae,
            }
        )
    return metrics


def command_explore(args: argparse.Namespace) -> int:
    input_path = resolve_input_path(args.input)
    frame = load_raw_data(input_path)
    references = load_references(args.references)

    output_path = (
        Path(args.output) if args.output else RESULTS_DIR / "exploration_results.csv"
    )
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample_rate_hz = estimate_sample_rate(frame)
    configurations = build_configurations()
    rows: list[dict[str, object]] = []
    completed = 0

    print(f"Loaded {len(frame):,} samples at approximately {sample_rate_hz:.2f} Hz")
    print(f"Testing {len(configurations):,} configurations...")

    for signal_name in SIGNAL_NAMES:
        raw_signal = derive_signal(frame, signal_name)
        for filter_spec in FILTER_SPECS:
            filtered = apply_filter(raw_signal, sample_rate_hz, filter_spec)
            for window_ms in ENERGY_WINDOWS_MS:
                for hop_ms in ENERGY_HOPS_MS:
                    energy = calculate_window_energy(
                        frame,
                        filtered,
                        sample_rate_hz,
                        window_ms,
                        hop_ms,
                    )
                    for threshold_spec in THRESHOLD_SPECS:
                        high, low = calculate_thresholds(energy, threshold_spec)
                        activity = detect_activity(energy, high, low)
                        for peak_distance_ms in PEAK_DISTANCES_MS:
                            config = AnalysisConfig(
                                signal_name,
                                filter_spec,
                                window_ms,
                                hop_ms,
                                threshold_spec,
                                peak_distance_ms,
                            )
                            events = detect_gait_peaks(
                                frame,
                                filtered,
                                activity,
                                sample_rate_hz,
                                peak_distance_ms,
                            )
                            metrics = evaluate_detection(
                                frame, activity, events, references
                            )
                            rows.append(
                                {
                                    **config.to_flat_dict(),
                                    "sensor_role": str(frame.iloc[0]["sensor_role"]),
                                    "sample_rate_hz": sample_rate_hz,
                                    "threshold_high": high,
                                    "threshold_low": low,
                                    **metrics,
                                }
                            )
                            completed += 1
                            if completed % 200 == 0:
                                print(
                                    f"Evaluated {completed}/{len(configurations)}...",
                                    flush=True,
                                )

    results = pd.DataFrame(rows)
    if results["f1"].notna().any():
        results = results.sort_values(
            ["f1", "timing_mae_s", "stationary_events", "screening_score"],
            ascending=[False, True, True, False],
        )
    else:
        results = results.sort_values(
            ["screening_score", "stationary_events", "walking_still_energy_ratio"],
            ascending=[False, True, False],
        )
    results = results.reset_index(drop=True)
    results.to_csv(output_path, index=False)

    columns = [
        "config_id",
        "screening_score",
        "stationary_events",
        "normal_events",
        "simulated_events",
        "walking_still_energy_ratio",
    ]
    if results["f1"].notna().any():
        columns.insert(1, "f1")

    print(f"Saved comparison: {output_path}")
    print("\nTop candidates:")
    print(results[columns].head(args.top).to_string(index=False))
    if references is None:
        print(
            "\nNo reference timestamps were supplied. screening_score is only "
            "a provisional ranking; inspect detections before selecting a result."
        )
    return 0


# ---------------------------------------------------------------------------
# Final processing, summaries, figures, and export
# ---------------------------------------------------------------------------
def configuration_from_row(row: pd.Series) -> AnalysisConfig:
    return AnalysisConfig(
        signal_name=str(row["signal_name"]),
        filter_spec=FilterSpec(
            str(row["filter_kind"]),
            float(row["filter_value"]),
            int(row["filter_order"]),
        ),
        energy_window_ms=int(row["energy_window_ms"]),
        energy_hop_ms=int(row["energy_hop_ms"]),
        threshold_spec=ThresholdSpec(
            str(row["threshold_kind"]), float(row["threshold_value"])
        ),
        peak_distance_ms=int(row["peak_distance_ms"]),
    )


def process_final_configuration(
    frame: pd.DataFrame, config: AnalysisConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample_rate_hz = estimate_sample_rate(frame)
    raw_signal = derive_signal(frame, config.signal_name)
    filtered_signal = apply_filter(raw_signal, sample_rate_hz, config.filter_spec)

    filtered = pd.DataFrame(
        {
            "elapsed_s": frame["elapsed_s"],
            "sensor_role": frame["sensor_role"],
            "condition": frame["condition"],
            "signal_name": config.signal_name,
            "raw_signal": raw_signal,
            "filtered_signal": filtered_signal,
        }
    )

    energy = calculate_window_energy(
        frame,
        filtered_signal,
        sample_rate_hz,
        config.energy_window_ms,
        config.energy_hop_ms,
    )
    high, low = calculate_thresholds(energy, config.threshold_spec)
    activity = detect_activity(energy, high, low)
    activity.insert(1, "sensor_role", str(frame.iloc[0]["sensor_role"]))

    events = detect_gait_peaks(
        frame,
        filtered_signal,
        activity,
        sample_rate_hz,
        config.peak_distance_ms,
    )
    events.insert(1, "sensor_role", str(frame.iloc[0]["sensor_role"]))
    return filtered, activity, events


def summarize_events(
    frame: pd.DataFrame, events: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_rows: list[dict[str, object]] = []
    for condition_name in ("normal", "simulated"):
        selected = events[
            events["condition"].str.startswith(condition_name, na=False)
        ].sort_values("event_time_s")
        event_times = selected["event_time_s"].to_numpy(dtype=float)
        intervals = np.diff(event_times)
        duration_s = duration_for_condition(frame, condition_name)
        event_count = len(selected)
        event_rate = (
            60.0 * event_count / duration_s
            if math.isfinite(duration_s) and duration_s > 0
            else math.nan
        )
        interval_mean = float(np.mean(intervals)) if intervals.size else math.nan
        interval_sd = (
            float(np.std(intervals, ddof=1)) if intervals.size > 1 else math.nan
        )
        interval_cv = (
            100.0 * interval_sd / interval_mean
            if math.isfinite(interval_sd) and interval_mean != 0
            else math.nan
        )
        feature_rows.append(
            {
                "sensor_role": str(frame.iloc[0]["sensor_role"]),
                "condition": condition_name,
                "event_count": event_count,
                "condition_duration_s": duration_s,
                "events_per_minute": event_rate,
                "mean_same_shank_interval_s": interval_mean,
                "sd_same_shank_interval_s": interval_sd,
                "same_shank_interval_cv_percent": interval_cv,
                "mean_abs_peak_dps": float(selected["event_amplitude"].abs().mean()),
                "mean_event_prominence": float(selected["event_prominence"].mean()),
                "mean_event_energy": float(selected["event_energy"].mean()),
            }
        )

    features = pd.DataFrame(feature_rows)
    metrics = [
        "events_per_minute",
        "mean_same_shank_interval_s",
        "same_shank_interval_cv_percent",
        "mean_abs_peak_dps",
        "mean_event_prominence",
        "mean_event_energy",
    ]
    normal = features[features["condition"] == "normal"].iloc[0]
    simulated = features[features["condition"] == "simulated"].iloc[0]

    change_rows: list[dict[str, object]] = []
    for metric in metrics:
        normal_value = float(normal[metric])
        simulated_value = float(simulated[metric])
        percent_change = (
            100.0 * (simulated_value - normal_value) / abs(normal_value)
            if math.isfinite(normal_value)
            and math.isfinite(simulated_value)
            and normal_value != 0
            else math.nan
        )
        change_rows.append(
            {
                "sensor_role": str(frame.iloc[0]["sensor_role"]),
                "metric": metric,
                "normal_value": normal_value,
                "simulated_value": simulated_value,
                "simulated_vs_normal_change_percent": percent_change,
            }
        )
    return features, pd.DataFrame(change_rows)


def save_final_figures(
    filtered: pd.DataFrame, activity: pd.DataFrame, events: pd.DataFrame
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(filtered["elapsed_s"], filtered["raw_signal"], linewidth=0.8)
    axis.set(title="Raw candidate gait signal", xlabel="Elapsed time (s)", ylabel="Raw signal")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "data.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(filtered["elapsed_s"], filtered["filtered_signal"], linewidth=0.9)
    axis.scatter(
        events["event_time_s"],
        events["event_amplitude"],
        marker="x",
        color="red",
        label="Detected swing event",
    )
    axis.set(
        title="Final filtered gait signal and detected swing events",
        xlabel="Elapsed time (s)",
        ylabel="Filtered signal",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "filtered.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(activity["elapsed_s"], activity["energy"], label="Window energy")
    axis.plot(
        activity["elapsed_s"],
        activity["threshold_high"],
        linestyle="--",
        label="High threshold",
    )
    if not np.allclose(activity["threshold_high"], activity["threshold_low"]):
        axis.plot(
            activity["elapsed_s"],
            activity["threshold_low"],
            linestyle=":",
            label="Low threshold",
        )
    axis.set(title="Window energy", xlabel="Elapsed time (s)", ylabel="Energy")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "energy.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(activity["elapsed_s"], activity["energy"], label="Window energy")
    axis.plot(
        activity["elapsed_s"],
        activity["threshold_high"],
        linestyle="--",
        label="Threshold",
    )
    axis.fill_between(
        activity["elapsed_s"],
        0,
        activity["energy"],
        where=activity["above_threshold"].astype(bool),
        alpha=0.25,
        label="Active interval",
    )
    axis.scatter(
        events["event_time_s"],
        events["event_energy"],
        marker="x",
        color="red",
        label="Detected swing event",
        zorder=3,
    )
    axis.set(
        title="Threshold decisions and detected events",
        xlabel="Elapsed time (s)",
        ylabel="Energy",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "threshhold.png", dpi=180)
    plt.close(figure)


def command_finalize(args: argparse.Namespace) -> int:
    input_path = resolve_input_path(args.input)
    results_path = Path(args.results)
    frame = load_raw_data(input_path)
    results = pd.read_csv(results_path)
    if results.empty:
        raise ValueError("Exploration results are empty.")

    if args.config_id == "best":
        selected_row = results.iloc[0]
        selection_method = "first ranked row"
    else:
        match = results[results["config_id"] == args.config_id]
        if match.empty:
            raise ValueError(f"Configuration not found: {args.config_id}")
        selected_row = match.iloc[0]
        selection_method = "explicit config id"

    config = configuration_from_row(selected_row)
    filtered, activity, events = process_final_configuration(frame, config)
    features, changes = summarize_events(frame, events)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DATA_DIR / "data.csv", index=False)
    filtered.to_csv(DATA_DIR / "filtered.csv", index=False)
    activity[
        [
            "elapsed_s",
            "sensor_role",
            "condition",
            "energy",
            "threshold_high",
            "threshold_low",
        ]
    ].to_csv(DATA_DIR / "energy.csv", index=False)
    activity.to_csv(DATA_DIR / "threshhold.csv", index=False)

    events.to_csv(RESULTS_DIR / "final_events.csv", index=False)
    features.to_csv(RESULTS_DIR / "final_features.csv", index=False)
    changes.to_csv(RESULTS_DIR / "condition_changes.csv", index=False)

    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_raw_csv": str(input_path.resolve()),
        "source_results_csv": str(results_path.resolve()),
        "selection_method": selection_method,
        "configuration": {
            **config.to_flat_dict(),
            "filter_spec": asdict(config.filter_spec),
            "threshold_spec": asdict(config.threshold_spec),
        },
        "selected_metrics": selected_row.to_dict(),
        "detected_event_count": len(events),
    }
    (RESULTS_DIR / "final_config.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    save_final_figures(filtered, activity, events)

    print(f"Final configuration: {config.config_id}")
    print(f"Wrote required CSV files to: {DATA_DIR}")
    print(f"Wrote required figures to: {FIGURES_DIR}")
    print(f"Wrote feature summaries to: {RESULTS_DIR}")
    return 0


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record and analyze one COM3 shank-mounted MG24 Sense."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    record_parser = subparsers.add_parser(
        "record", help="Record the fixed COM3 sensor using the labeled protocol."
    )
    record_parser.add_argument(
        "--simulated-side", choices=("left", "right"), default="right"
    )
    record_parser.add_argument("--still-seconds", type=float, default=10.0)
    record_parser.add_argument("--normal-seconds", type=float, default=30.0)
    record_parser.add_argument("--simulated-seconds", type=float, default=30.0)
    record_parser.add_argument("--output", help="Optional raw-session CSV path.")
    record_parser.set_defaults(function=command_record)

    explore_parser = subparsers.add_parser(
        "explore", help="Evaluate all 1,152 selected configurations."
    )
    explore_parser.add_argument(
        "--input", help="Raw session CSV; defaults to the newest sessions/*_raw.csv."
    )
    explore_parser.add_argument(
        "--references", help="Optional CSV containing event_time_s annotations."
    )
    explore_parser.add_argument(
        "--output", help="Defaults to results/exploration_results.csv."
    )
    explore_parser.add_argument("--top", type=int, default=10)
    explore_parser.set_defaults(function=command_explore)

    finalize_parser = subparsers.add_parser(
        "finalize", help="Export one selected configuration."
    )
    finalize_parser.add_argument(
        "--input", help="Raw session CSV; defaults to the newest sessions/*_raw.csv."
    )
    finalize_parser.add_argument(
        "--results",
        default=str(RESULTS_DIR / "exploration_results.csv"),
        help="Exploration-results CSV.",
    )
    finalize_parser.add_argument(
        "--config-id",
        default="best",
        help="Exact config_id or 'best' for the first ranked row.",
    )
    finalize_parser.set_defaults(function=command_finalize)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.function(args))
    except (ValueError, OSError, serial.SerialException) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
