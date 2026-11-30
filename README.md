commit test -- foo

# Gait detection - XIAO MG24 Sense (Labs 6, 9 and 10 combined)

Record walking -> filter -> FFT + features -> SVM -> normal vs. abnormal gait.
No report is generated; you write and interpret the results yourself.

## Files
| File | Purpose |
|---|---|
| `firmware/GaitLogger/GaitLogger.ino` | upload to the board (Arduino IDE, same setup as Lab 06) |
| `gait_simple.py` | record + filter + before/after graphs + step metrics (Lab 6 part) |
| `gait_ml.py` | Lab 9 feature extraction + Lab 10 SVM pipeline |
| `data/` | your recordings (empty - record new data) |
| `figures/` | all graphs/tables are written here |

## 1. Collect NEW data
Strap the board flat on the lower back. Per trial: stand still ~2 s, walk ~15 s, stand still ~2 s.
**Name every file `<class>_<number>`** - the class is the text before the first underscore.

```bash
pip install -r requirements.txt
python gait_simple.py record --port COM5 --label normal_1
python gait_simple.py record --port COM5 --label normal_2     # ... at least 6-8 trials
python gait_simple.py record --port COM5 --label limp_1       # simulated abnormal gait
python gait_simple.py record --port COM5 --label limp_2       # ... at least 6-8 trials
```
Simulated abnormal gait must be safe and repeatable, e.g. stiff-legged walking, a weight on one ankle,
or one thick sole. Collect every trial separately (re-strap the board between some trials).
You can add more classes (e.g. `shuffle_1`) - the code handles any number.

Each `record` also writes before/after graphs (`figures/<name>_1_filter.png`, `_2_before_after.png`,
`_3_spectrum.png`) and a step table.

## 2. Lab 9 - Feature extraction
```bash
python gait_ml.py features
```
| Deliverable | Output |
|---|---|
| (1) FFT of target signals | `lab9_1_fft.png` - FFT before vs. after filtering, and filtered FFT per class with peak frequencies |
| (2) key features | `lab9_2_feature_ranking.png` (ANOVA F-score) + `lab9_3_top_features.png` (box plots of the best 6) |
| (3) feature extraction design | `window_features()` in `gait_ml.py`: 4 s windows, 1 s hop, walking windows only, 15 features per window |
| (4) visualise + effectiveness | `lab9_4_tsne.png` - t-SNE of raw vs. filtered features (+ silhouette score), and coloured by trial; `features.csv` |

Features (computed on the acceleration magnitude, gravity removed)
- Time domain: RMS, peak-to-peak, skewness, kurtosis, autocorrelation peak (regularity), cadence, step-time CV, odd/even step difference
- FFT: dominant frequency, share of power at the dominant peak, spectral entropy, power in 0.5-3 / 3-8 / 8-20 Hz, 2nd-harmonic ratio

## 3. Lab 10 - End-to-end pipeline
```bash
python gait_ml.py classify             # validate: SVM accuracy
python gait_ml.py predict data/x.csv   # classify a saved recording
python gait_ml.py live --port COM5     # record a new walk on the board and classify it
```
Pipeline: raw acceleration -> band-pass filter -> windows -> features -> StandardScaler -> SVM (RBF, C=1).

Validation is **leave-one-trial-out**: all windows of a trial are either in training or in testing, never both
(overlapping windows from the same trial are nearly identical, so a normal random split would give fake-high accuracy).
`classify` compares: raw features vs. filtered features, and time-only vs. FFT-only vs. all features
(`lab10_accuracy.png`, `lab10_accuracy.csv`, `lab10_confusion.png`). This is the "validate feature extraction
with classifier accuracy" step.

