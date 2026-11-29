#!/usr/bin/env python3
"""
gait_simple.py - simple walking analysis for the XIAO MG24 Sense

  python gait_simple.py record  --port COM5 --label walk1     (record new data, then analyse)
  python gait_simple.py analyze data/walk1.csv                (re-analyse a saved file)

Before = raw signal, After = band-pass filtered signal (zero-phase Butterworth).
Output: 3 figures in figures/ and a small table in the terminal (+ metrics CSV).
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

# ---- settings you may change -------------------------------------------------
LOW_HZ, HIGH_HZ, ORDER = 0.25, 20.0, 4   # band-pass: removes gravity/drift and noise
MIN_PROMINENCE_G = 0.10                  # smallest bump counted as a step
MIN_STEP_S = 0.30                        # steps can't be closer than this
# (peaks lower than 30 % of the typical peak are also dropped as noise)
# ------------------------------------------------------------------------------


def record(port, path, countdown=5, baud=115200):
    import serial
    ser = serial.Serial(port, baud, timeout=2)
    time.sleep(2)
    ser.reset_input_buffer()
    for k in range(countdown, 0, -1):
        print(f"Starting in {k} ...", end="\r", flush=True)
        time.sleep(1)
    ser.write(b"r")
    rows, meta, rec = [], {}, False
    t_end = time.time() + 120
    while time.time() < t_end:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line == "START":
            print("RECORDING - walk now (stand still at start and end)")
        elif line == "BEGIN":
            rec = True
        elif line == "END":
            break
        elif rec and line.startswith("#") and "=" in line:
            k, v = line[1:].split("=", 1)
            meta[k.strip()] = v.strip()
        elif rec and (line.startswith("sample,") or line[:1].isdigit()):
            rows.append(line)
    else:
        raise TimeoutError("No data received - check port / firmware")
    ser.close()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for k, v in meta.items():
            f.write(f"# {k}={v}\n")
        f.write("\n".join(rows) + "\n")
    print("Saved", path)


def load(path):
    meta = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") and "=" in line:
                k, v = line[1:].split("=", 1)
                meta[k.strip()] = v.strip()
    df = pd.read_csv(path, comment="#")
    fs = float(meta.get("sample_rate_hz", 104))
    if "t_us" in df:                                   # measured rate beats nominal rate
        fs = 1e6 / np.median(np.diff(df["t_us"]))
    return df[["ax", "ay", "az"]].to_numpy(float), fs, float(meta.get("accel_range_g", 0))


def bandpass(x, fs):
    sos = signal.butter(ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, padlen=min(int(3 * fs), len(x) - 2)), sos


def step_metrics(x, fs):
    pk, _ = signal.find_peaks(x, distance=int(MIN_STEP_S * fs), prominence=MIN_PROMINENCE_G)
    if len(pk) > 3:                                    # drop tiny false peaks (noise spikes)
        pk = pk[x[pk] >= 0.3 * np.median(x[pk])]
    st = np.diff(pk) / fs
    m = {"steps": len(pk)}
    if len(st) >= 3:
        m["cadence_steps_per_min"] = 60 / st.mean()
        m["step_time_mean_s"] = st.mean()
        m["step_time_sd_s"] = st.std(ddof=1)
        m["step_time_cv_pct"] = 100 * st.std(ddof=1) / st.mean()
        o, e = st[0::2].mean(), st[1::2].mean()
        m["odd_even_difference_pct"] = 100 * abs(o - e) / st.mean()
    return pk, m


def analyze(path):
    acc, fs, rng = load(path)
    t = np.arange(len(acc)) / fs
    mag = np.linalg.norm(acc, axis=1)          # orientation-independent
    before = mag - np.median(mag)              # raw, gravity offset removed
    after, sos = bandpass(mag, fs)             # filtered

    if rng and np.any(np.abs(acc) >= 0.99 * rng):
        print(f"WARNING: sensor hit its +/-{rng:.0f} g limit (clipping)")

    pk_b, m_b = step_metrics(before, fs)
    pk_a, m_a = step_metrics(after, fs)
    base = os.path.splitext(os.path.basename(path))[0]
    os.makedirs("figures", exist_ok=True)

    # 1) filter response
    f, h = signal.sosfreqz(sos, worN=4096, fs=fs)
    plt.figure(figsize=(7, 4))
    plt.semilogx(f[1:], 20 * np.log10(np.abs(h[1:]) + 1e-9))
    plt.ylim(-60, 5)
    plt.axvline(LOW_HZ, ls=":", c="k")
    plt.axvline(HIGH_HZ, ls=":", c="k")
    plt.grid(alpha=0.3)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Gain (dB)")
    plt.title(f"Band-pass filter {LOW_HZ}-{HIGH_HZ} Hz (Butterworth, order {ORDER})")
    plt.tight_layout()
    plt.savefig(f"figures/{base}_1_filter.png", dpi=150)
    plt.close()

    # 2) before / after in time, with detected steps
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True)
    for a, x, pk, c, name in ((ax[0], before, pk_b, "gray", "Before (raw)"),
                              (ax[1], after, pk_a, "tab:blue", "After (filtered)")):
        a.plot(t, x, c=c, lw=1)
        a.plot(t[pk], x[pk], "rv")
        a.set_title(f"{name}: {len(pk)} steps detected")
        a.set_ylabel("Acceleration (g)")
        a.grid(alpha=0.3)
    ax[1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(f"figures/{base}_2_before_after.png", dpi=150)
    plt.close(fig)

    # 3) spectrum before / after
    plt.figure(figsize=(7, 4))
    for x, c, lab in ((before, "gray", "before"), (after, "tab:blue", "after")):
        fr, p = signal.welch(x - x.mean(), fs=fs, nperseg=min(len(x), 256), nfft=1024)
        plt.semilogy(fr, p, c=c, label=lab)
    plt.ylim(bottom=1e-8)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power (g$^2$/Hz)")
    plt.title("Spectrum before vs after filtering")
    plt.tight_layout()
    plt.savefig(f"figures/{base}_3_spectrum.png", dpi=150)
    plt.close()

    # table
    table = pd.DataFrame({"before": pd.Series(m_b), "after": pd.Series(m_a)})
    table.to_csv(f"figures/{base}_metrics.csv")
    print(f"\n{base}: {len(acc)} samples, {len(acc) / fs:.1f} s, fs = {fs:.1f} Hz")
    print(table.round(3).to_string())
    if m_a["steps"] < 10:
        print("\nNOTE: fewer than 10 steps - record a longer walk before trusting these numbers.")
    print("Figures saved in figures/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("record")
    r.add_argument("--port", required=True)
    r.add_argument("--label", required=True)
    a = s.add_parser("analyze")
    a.add_argument("csv")
    args = p.parse_args()
    if args.cmd == "record":
        path = os.path.join("data", args.label + ".csv")
        record(args.port, path)
        analyze(path)
    else:
        analyze(args.csv)


if __name__ == "__main__":
    main()
