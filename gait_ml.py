#!/usr/bin/env python3
"""
gait_ml.py - Lab 9 (feature extraction) and Lab 10 (end-to-end pipeline with SVM)

Data: record several trials per class with gait_simple.py and name the file
<class>_<number>, e.g.  normal_1.csv ... normal_8.csv  and  limp_1.csv ... limp_8.csv
(the class is the text before the first underscore).

  python gait_ml.py features                 Lab 9: FFT plots, features, ranking, t-SNE
  python gait_ml.py classify                 Lab 10: SVM, leave-one-trial-out validation
  python gait_ml.py predict data/new.csv     classify a new recording (trained on data/)
  python gait_ml.py live --port COM5         record a new walk and classify it
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import f_classif
from sklearn.manifold import TSNE
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, silhouette_score)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import gait_simple as gs   # reuse: load(), bandpass(), step_metrics()

# ---- settings -----------------------------------------------------------------
WIN_S, HOP_S = 4.0, 1.0        # analysis window length / step (seconds)
MIN_WALK_RMS = 0.05            # g; windows quieter than this are "standing", not walking
NFFT = 2048

TIME_FEATS = ["rms", "ptp", "skew", "kurt", "autocorr_peak", "cadence", "step_time_cv", "odd_even_diff"]
FFT_FEATS = ["dom_freq", "dom_peak_ratio", "spec_entropy", "band_low", "band_mid", "band_high", "harmonic2_ratio"]
ALL_FEATS = TIME_FEATS + FFT_FEATS
# -------------------------------------------------------------------------------


# =============================== Lab 9: features ================================

def spectrum(x, fs):
    """Amplitude spectrum (FFT) of one Hann-windowed segment."""
    x = x - x.mean()
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=NFFT)) / len(x)
    return np.fft.rfftfreq(NFFT, 1 / fs), X


def window_features(x, fs):
    """Feature vector of one window. x = acceleration magnitude without gravity (g)."""
    x = x - x.mean()
    f, X = spectrum(x, fs)
    band = (f >= 0.5) & (f <= 20)
    fb, P = f[band], X[band] ** 2
    tot = P.sum() + 1e-12
    dom = fb[np.argmax(P)]
    near = np.abs(fb - dom) < 0.3
    p = P / tot
    h2 = np.abs(fb - 2 * dom) < 0.3
    amp = X[band]

    n = len(x)
    sp = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(sp * np.conj(sp))[:n]
    ac = ac / (ac[0] + 1e-12)
    ac_peak = ac[int(0.3 * fs):min(int(1.6 * fs), n - 1)].max()

    _, m = gs.step_metrics(x, fs)
    rel = lambda lo, hi: P[(fb >= lo) & (fb < hi)].sum() / tot
    return {
        "rms": np.sqrt(np.mean(x ** 2)),
        "ptp": np.ptp(x),
        "skew": stats.skew(x),
        "kurt": stats.kurtosis(x),
        "autocorr_peak": ac_peak,
        "cadence": m.get("cadence_steps_per_min", np.nan),
        "step_time_cv": m.get("step_time_cv_pct", np.nan),
        "odd_even_diff": m.get("odd_even_difference_pct", np.nan),
        "dom_freq": dom,
        "dom_peak_ratio": P[near].sum() / tot,
        "spec_entropy": -(p * np.log2(p + 1e-12)).sum() / np.log2(len(p)),
        "band_low": rel(0.5, 3),
        "band_mid": rel(3, 8),
        "band_high": rel(8, 20),
        "harmonic2_ratio": (amp[h2].max() / (amp[np.abs(fb - dom) < 0.3].max() + 1e-12)) if h2.any() else 0.0,
    }


def trial_windows(path, label=None):
    """Cut one recording into walking windows; features for RAW and FILTERED signal."""
    acc, fs, _ = gs.load(path)
    mag = np.linalg.norm(acc, axis=1)
    raw = mag - np.median(mag)
    filt, _ = gs.bandpass(mag, fs)
    n, hop = int(WIN_S * fs), int(HOP_S * fs)
    starts = np.arange(0, len(mag) - n + 1, hop)
    rms = np.array([np.sqrt(np.mean(filt[s:s + n] ** 2)) for s in starts])
    walking = rms >= max(MIN_WALK_RMS, 0.5 * np.percentile(rms, 90))

    name = os.path.splitext(os.path.basename(path))[0]
    rows, spec = [], {"cls": [], "raw": [], "filt": []}
    for s in starts[walking]:
        fr = window_features(raw[s:s + n], fs)
        ff = window_features(filt[s:s + n], fs)
        row = {"trial": name, "cls": label or name.split("_")[0].lower(), "start_s": s / fs}
        row.update({"raw_" + k: v for k, v in fr.items()})
        row.update({"filt_" + k: v for k, v in ff.items()})
        rows.append(row)
        f, Xr = spectrum(raw[s:s + n], fs)
        _, Xf = spectrum(filt[s:s + n], fs)
        spec["cls"].append(row["cls"])
        spec["raw"].append(Xr)
        spec["filt"].append(Xf)
    spec["f"] = f if rows else None
    return pd.DataFrame(rows), spec


def load_dataset(data_dir):
    files = sorted(p for p in glob.glob(os.path.join(data_dir, "*.csv"))
                   if not os.path.basename(p).startswith("_"))
    dfs, spec = [], {"cls": [], "raw": [], "filt": [], "f": None}
    for p in files:
        d, s = trial_windows(p)
        if len(d):
            dfs.append(d)
            for k in ("cls", "raw", "filt"):
                spec[k] += s[k]
            spec["f"] = s["f"]
        else:
            print(f"  (no walking found in {os.path.basename(p)} - skipped)")
    if not dfs:
        raise SystemExit(f"No usable recordings in {data_dir}/ - record some first (see README).")
    df = pd.concat(dfs, ignore_index=True)
    cols = [c for c in df.columns if c.startswith(("raw_", "filt_"))]
    bad = df[cols].isna().any(axis=1)
    if bad.any():
        print(f"  dropped {bad.sum()} windows with too few steps to compute step features")
        keep = ~bad.to_numpy()
        df = df[keep].reset_index(drop=True)
        for k in ("cls", "raw", "filt"):
            spec[k] = [v for v, kp in zip(spec[k], keep) if kp]
    spec["raw"], spec["filt"], spec["cls"] = np.array(spec["raw"]), np.array(spec["filt"]), np.array(spec["cls"])
    if df["cls"].nunique() < 2:
        raise SystemExit("Need at least 2 classes (e.g. normal_1.csv and limp_1.csv).")
    counts = df.groupby("cls").agg(trials=("trial", "nunique"), windows=("trial", "size"))
    print("\nDataset:\n", counts.to_string(), "\n")
    return df, spec


def class_colors(classes):
    return {c: plt.cm.tab10(i) for i, c in enumerate(sorted(set(classes)))}


def cmd_features(data_dir, out):
    os.makedirs(out, exist_ok=True)
    df, spec = load_dataset(data_dir)
    col = class_colors(df["cls"])
    f = spec["f"]
    show = f <= 30

    # ---- (1) FFT of the target signals ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, c, lab in (("raw", "gray", "before (raw)"), ("filt", "tab:blue", "after (filtered)")):
        ax[0].semilogy(f[show], spec[key].mean(0)[show], c=c, label=lab)
    ax[0].axvspan(gs.LOW_HZ, gs.HIGH_HZ, color="green", alpha=0.08, label="filter pass band")
    ax[0].set(xlabel="Frequency (Hz)", ylabel="Mean FFT amplitude (g)", title="FFT before vs after filtering (all windows)")
    ax[0].set_ylim(bottom=1e-6)
    ax[0].legend()
    for c in sorted(col):
        S = spec["filt"][spec["cls"] == c]
        m, s = S.mean(0), S.std(0)
        ax[1].plot(f[f <= 12], m[f <= 12], color=col[c], label=f"{c} (n={len(S)})")
        ax[1].fill_between(f[f <= 12], (m - s)[f <= 12], (m + s)[f <= 12], color=col[c], alpha=0.15)
        k = np.argmax(np.where((f > 0.5) & (f < 12), m, 0))
        ax[1].annotate(f"{f[k]:.2f} Hz", (f[k], m[k]), textcoords="offset points", xytext=(5, 5), color=col[c])
    ax[1].set(xlabel="Frequency (Hz)", ylabel="FFT amplitude (g)", title="Filtered FFT per class (mean +/- SD) - key peaks")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/lab9_1_fft.png", dpi=150)
    plt.close(fig)

    # ---- (2) key features: how well does each feature separate the classes? ----
    X = df[["filt_" + k for k in ALL_FEATS]].to_numpy()
    F, _ = f_classif(X, df["cls"])
    rank = pd.Series(F, index=ALL_FEATS).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(rank.index[::-1], rank.values[::-1],
            color=["tab:orange" if k in FFT_FEATS else "tab:blue" for k in rank.index[::-1]])
    ax.set(xlabel="ANOVA F-score (higher = separates classes better)", title="Feature ranking (blue = time domain, orange = FFT)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/lab9_2_feature_ranking.png", dpi=150)
    plt.close(fig)
    print("Feature ranking (F-score):\n", rank.round(1).to_string())

    # ---- (3) distributions of the best features ----
    top = list(rank.index[:6])
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    classes = sorted(col)
    for a, k in zip(axs.ravel(), top):
        bp = a.boxplot([df.loc[df.cls == c, "filt_" + k] for c in classes], patch_artist=True)
        a.set_xticklabels(classes)
        for patch, c in zip(bp["boxes"], classes):
            patch.set_facecolor(col[c])
            patch.set_alpha(0.6)
        a.set_title(k)
        a.grid(alpha=0.3)
    fig.suptitle("Top features by class")
    fig.tight_layout()
    fig.savefig(f"{out}/lab9_3_top_features.png", dpi=150)
    plt.close(fig)

    # ---- (4) t-SNE: raw features vs filtered features ----
    def embed(prefix):
        Z = StandardScaler().fit_transform(df[[prefix + k for k in ALL_FEATS]])
        perp = int(min(30, max(5, (len(df) - 1) // 3)))
        emb = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(Z)
        sil = silhouette_score(Z, df["cls"])
        return emb, sil

    e_raw, s_raw = embed("raw_")
    e_fil, s_fil = embed("filt_")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for a, emb, ttl in ((ax[0], e_raw, f"RAW features (silhouette {s_raw:.2f})"),
                        (ax[1], e_fil, f"FILTERED features (silhouette {s_fil:.2f})")):
        for c in classes:
            m = (df.cls == c).to_numpy()
            a.scatter(emb[m, 0], emb[m, 1], s=22, color=col[c], label=c, alpha=0.8)
        a.set_title(ttl)
        a.legend()
    trials = sorted(df.trial.unique())
    cmap = plt.cm.tab20(np.linspace(0, 1, len(trials)))
    for t, c in zip(trials, cmap):
        m = (df.trial == t).to_numpy()
        ax[2].scatter(e_fil[m, 0], e_fil[m, 1], s=22, color=c, label=t)
    ax[2].set_title("same filtered embedding, coloured by TRIAL")
    if len(trials) <= 16:
        ax[2].legend(fontsize=6, ncol=2)
    for a in ax:
        a.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/lab9_4_tsne.png", dpi=150)
    plt.close(fig)
    print(f"\nSilhouette score (class separation in feature space): raw {s_raw:.2f}  ->  filtered {s_fil:.2f}")
    df.to_csv(f"{out}/features.csv", index=False)
    print(f"Saved figures + {out}/features.csv")


# ============================ Lab 10: SVM pipeline ===============================

def make_model():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))


def evaluate(df, cols):
    """Leave-one-TRIAL-out: a trial is never in train and test at the same time."""
    y, g = df["cls"].to_numpy(), df["trial"].to_numpy()
    if min(df.groupby("cls")["trial"].nunique()) < 2:
        raise SystemExit("Need at least 2 trials per class for validation (ideally 6+).")
    pred = cross_val_predict(make_model(), df[cols].to_numpy(), y, groups=g, cv=LeaveOneGroupOut())
    win_acc = accuracy_score(y, pred)
    t = pd.DataFrame({"trial": g, "true": y, "pred": pred}).groupby("trial").agg(
        true=("true", "first"), pred=("pred", lambda s: s.value_counts().idxmax()))
    return win_acc, (t.true == t.pred).mean(), pred


def cmd_classify(data_dir, out):
    os.makedirs(out, exist_ok=True)
    df, _ = load_dataset(data_dir)
    sets = {
        "raw signal\nall features": ["raw_" + k for k in ALL_FEATS],
        "filtered\ntime features": ["filt_" + k for k in TIME_FEATS],
        "filtered\nFFT features": ["filt_" + k for k in FFT_FEATS],
        "filtered\nall features": ["filt_" + k for k in ALL_FEATS],
    }
    res = {}
    for name, cols in sets.items():
        w, t, pred = evaluate(df, cols)
        res[name] = (w, t, pred)
    chance = df["cls"].value_counts(normalize=True).max()

    table = pd.DataFrame({k.replace("\n", " "): {"window accuracy": v[0], "trial accuracy (majority vote)": v[1]}
                          for k, v in res.items()}).T
    print("SVM (RBF), leave-one-trial-out validation")
    print(table.round(3).to_string())
    print(f"(always guessing the biggest class would give {chance:.3f})")
    table.to_csv(f"{out}/lab10_accuracy.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(res))
    ax.bar(xs - 0.2, [v[0] for v in res.values()], 0.4, label="per window")
    ax.bar(xs + 0.2, [v[1] for v in res.values()], 0.4, label="per trial (majority vote)")
    ax.axhline(chance, color="r", ls="--", label="chance level")
    ax.set_xticks(xs)
    ax.set_xticklabels(list(res.keys()), fontsize=8)
    ax.set(ylim=(0, 1.05), ylabel="Accuracy", title="Does the feature extraction help? SVM accuracy by feature set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{out}/lab10_accuracy.png", dpi=150)
    plt.close(fig)

    best = "filtered\nall features"
    classes = sorted(df.cls.unique())
    cm = confusion_matrix(df.cls, res[best][2], labels=classes)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (filtered, all features)\nleave-one-trial-out")
    fig.tight_layout()
    fig.savefig(f"{out}/lab10_confusion.png", dpi=150)
    plt.close(fig)
    print(f"Saved figures in {out}/")


def cmd_predict(csv, data_dir):
    df, _ = load_dataset(data_dir)
    cols = ["filt_" + k for k in ALL_FEATS]
    model = make_model().fit(df[cols].to_numpy(), df["cls"])
    new, _ = trial_windows(csv, label="?")
    new = new.dropna()
    if new.empty:
        raise SystemExit("No walking found in the new recording.")
    pred = pd.Series(model.predict(new[cols].to_numpy()))
    share = pred.value_counts(normalize=True)
    print(f"\n{os.path.basename(csv)}: {len(pred)} walking windows")
    print((100 * share).round(0).astype(int).astype(str).add(" %").to_string())
    print(f"\n=> predicted class: {share.idxmax()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="figures")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("features")
    s.add_parser("classify")
    pr = s.add_parser("predict")
    pr.add_argument("csv")
    lv = s.add_parser("live")
    lv.add_argument("--port", required=True)
    a = p.parse_args()
    if a.cmd == "features":
        cmd_features(a.data, a.out)
    elif a.cmd == "classify":
        cmd_classify(a.data, a.out)
    elif a.cmd == "predict":
        cmd_predict(a.csv, a.data)
    else:
        path = os.path.join(a.data, "_live.csv")      # '_' prefix: never used for training
        gs.record(a.port, path)
        cmd_predict(path, a.data)


if __name__ == "__main__":
    main()
