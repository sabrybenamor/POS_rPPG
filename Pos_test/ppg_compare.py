import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, correlation_lags

# ============================================================
# Comparative waveform analysis with shift compensation
#   1) Ground-truth PPG from TXT
#   2) BVP with preprocessing
#   3) BVP without preprocessing
#
# Main improvement:
#   - estimate lag by cross-correlation
#   - shift signals before display and scoring
# ============================================================

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
GT_PATH = r"E:\pos_test\Pos_test\ground_truth_42.txt"
BVP_WITH_PROCESSING_PATH    = r"E:\pos_test\bvp_subject42_preproc_v4.npy"
BVP_WITHOUT_PROCESSING_PATH = r"E:\pos_test\bvp_subject42_pos_core.npy"

FPS_BVP = 30.0

# display smoothing only
SMOOTH_SEC = 0.50
LOCAL_CORR_WIN_SEC = 8.0

# maximum allowed lag to search when aligning
MAX_LAG_SEC = 2.0

# ------------------------------------------------------------
# Ground-truth loader
# ------------------------------------------------------------
def load_ground_truth(path):
    with open(path, "r") as f:
        lines = f.read().strip().split("\n")

    if len(lines) >= 3:
        try:
            ppg  = np.array([float(x) for x in lines[0].split()], dtype=np.float64)
            hr   = np.array([float(x) for x in lines[1].split()], dtype=np.float64)
            time = np.array([float(x) for x in lines[2].split()], dtype=np.float64)
            if len(ppg) > 10 and len(ppg) == len(hr) == len(time):
                return ppg, hr, time
        except ValueError:
            pass

    tokens = " ".join(lines).split()
    vals   = np.array([float(x) for x in tokens], dtype=np.float64)
    vals   = vals[np.isfinite(vals)]

    M = len(vals) - (len(vals) % 3)
    vals = vals[:M]
    N = M // 3

    ppg  = vals[:N]
    hr   = vals[N:2*N]
    time = vals[2*N:3*N]

    order = np.argsort(time)
    time, ppg, hr = time[order], ppg[order], hr[order]

    dt = np.diff(time)
    keep = np.ones(len(time), dtype=bool)
    keep[1:] = dt > 0

    return ppg[keep], hr[keep], time[keep]


def load_npy_1d(path):
    x = np.load(path)
    x = np.asarray(x, dtype=np.float64).squeeze()
    if x.ndim != 1:
        raise ValueError(f"Expected 1D signal in {path}, got shape {x.shape}")
    return x


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def zscore(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / (np.std(x) + eps)


def moving_average(x, win):
    win = max(1, int(win))
    return uniform_filter1d(x, size=win, mode="nearest")


def resample_to_timebase(x, t_src, t_dst):
    f = interp1d(
        t_src, x,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate"
    )
    return f(t_dst)


def corrcoef_safe(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sa = np.std(a)
    sb = np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def local_correlation(x, y, win):
    vals = np.full(len(x), np.nan, dtype=np.float64)
    half = win // 2
    for i in range(half, len(x) - half):
        xs = x[i-half:i+half]
        ys = y[i-half:i+half]
        vals[i] = corrcoef_safe(xs, ys)
    return vals


def estimate_lag_samples(ref, sig, max_lag_samples):
    """
    Estimate lag that best aligns sig to ref using cross-correlation.
    Positive lag means sig is delayed relative to ref.
    """
    ref = zscore(ref)
    sig = zscore(sig)

    xc = correlate(sig, ref, mode="full")
    lags = correlation_lags(len(sig), len(ref), mode="full")

    keep = np.abs(lags) <= max_lag_samples
    xc = xc[keep]
    lags = lags[keep]

    best_idx = np.argmax(xc)
    best_lag = int(lags[best_idx])
    best_corr_value = float(xc[best_idx])

    return best_lag, best_corr_value


def shift_signal_by_lag(x, lag):
    """
    Shift x to compensate lag.
    If lag > 0, x is delayed, so shift left.
    If lag < 0, x is advanced, so shift right.
    Output same length, padded with NaN.
    """
    y = np.full_like(x, np.nan, dtype=np.float64)

    if lag > 0:
        y[:-lag] = x[lag:]
    elif lag < 0:
        y[-lag:] = x[:lag]
    else:
        y[:] = x

    return y


def valid_pair(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask], mask


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
ppg_gt, hr_gt, time_gt = load_ground_truth(GT_PATH)
bvp_with = load_npy_1d(BVP_WITH_PROCESSING_PATH)
bvp_without = load_npy_1d(BVP_WITHOUT_PROCESSING_PATH)

t_with = np.arange(len(bvp_with)) / FPS_BVP
t_without = np.arange(len(bvp_without)) / FPS_BVP

# common interval before alignment
t_start = max(time_gt[0], t_with[0], t_without[0])
t_end   = min(time_gt[-1], t_with[-1], t_without[-1])

if t_end <= t_start:
    raise RuntimeError("No common time interval found.")

gt_mask      = (time_gt >= t_start) & (time_gt <= t_end)
with_mask    = (t_with >= t_start) & (t_with <= t_end)
without_mask = (t_without >= t_start) & (t_without <= t_end)

time_gt_c     = time_gt[gt_mask]
ppg_gt_c      = ppg_gt[gt_mask]
t_with_c      = t_with[with_mask]
bvp_with_c    = bvp_with[with_mask]
t_without_c   = t_without[without_mask]
bvp_without_c = bvp_without[without_mask]

# common plotting timebase
L = min(len(t_with_c), len(t_without_c))
t_plot = t_with_c[:L]

gt_plot      = resample_to_timebase(ppg_gt_c, time_gt_c, t_plot)
with_plot    = resample_to_timebase(bvp_with_c, t_with_c, t_plot)
without_plot = resample_to_timebase(bvp_without_c, t_without_c, t_plot)

# normalize
gt_n      = zscore(gt_plot)
with_n    = zscore(with_plot)
without_n = zscore(without_plot)

# smoothed signals for more robust lag estimation
smooth_win = max(3, int(round(SMOOTH_SEC * FPS_BVP)))
gt_s      = moving_average(gt_n, smooth_win)
with_s    = moving_average(with_n, smooth_win)
without_s = moving_average(without_n, smooth_win)

# ------------------------------------------------------------
# Shift compensation using cross-correlation
# ------------------------------------------------------------
max_lag_samples = int(round(MAX_LAG_SEC * FPS_BVP))

lag_with, xc_with = estimate_lag_samples(gt_s, with_s, max_lag_samples)
lag_without, xc_without = estimate_lag_samples(gt_s, without_s, max_lag_samples)

with_aligned_raw    = shift_signal_by_lag(with_n, lag_with)
without_aligned_raw = shift_signal_by_lag(without_n, lag_without)

with_aligned_s      = shift_signal_by_lag(with_s, lag_with)
without_aligned_s   = shift_signal_by_lag(without_s, lag_without)

# paired valid data after alignment
gt_vs_with_raw, with_raw_valid, mask_with_raw = valid_pair(gt_n, with_aligned_raw)
gt_vs_without_raw, without_raw_valid, mask_without_raw = valid_pair(gt_n, without_aligned_raw)

gt_vs_with_s, with_s_valid, mask_with_s = valid_pair(gt_s, with_aligned_s)
gt_vs_without_s, without_s_valid, mask_without_s = valid_pair(gt_s, without_aligned_s)

# metrics after alignment
r_with_raw = corrcoef_safe(gt_vs_with_raw, with_raw_valid)
r_without_raw = corrcoef_safe(gt_vs_without_raw, without_raw_valid)

r_with_s = corrcoef_safe(gt_vs_with_s, with_s_valid)
r_without_s = corrcoef_safe(gt_vs_without_s, without_s_valid)

rmse_with_s = rmse(gt_vs_with_s, with_s_valid)
rmse_without_s = rmse(gt_vs_without_s, without_s_valid)

# residuals after alignment
res_with = np.full_like(gt_s, np.nan)
res_without = np.full_like(gt_s, np.nan)
res_with[mask_with_s] = with_s_valid - gt_vs_with_s
res_without[mask_without_s] = without_s_valid - gt_vs_without_s

# local correlation after alignment
loccorr_with = np.full_like(gt_s, np.nan)
loccorr_without = np.full_like(gt_s, np.nan)

local_win = max(5, int(round(LOCAL_CORR_WIN_SEC * FPS_BVP)))

if np.sum(mask_with_s) > local_win:
    loccorr_with_valid = local_correlation(gt_vs_with_s, with_s_valid, local_win)
    loccorr_with[mask_with_s] = loccorr_with_valid

if np.sum(mask_without_s) > local_win:
    loccorr_without_valid = local_correlation(gt_vs_without_s, without_s_valid, local_win)
    loccorr_without[mask_without_s] = loccorr_without_valid

# ------------------------------------------------------------
# Figure 1a: raw aligned overlay
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, gt_n, label="Ground truth PPG", linewidth=1.4)
plt.plot(t_plot, with_aligned_raw, label=f"With preprocessing (aligned, lag={lag_with/FPS_BVP:+.3f}s)", alpha=0.85)
plt.plot(t_plot, without_aligned_raw, label=f"Without preprocessing (aligned, lag={lag_without/FPS_BVP:+.3f}s)", alpha=0.85)
plt.title(
    f"Raw aligned overlay | corr(with,GT)={r_with_raw:.3f}, corr(without,GT)={r_without_raw:.3f}"
)
plt.xlabel("Time (s)")
plt.ylabel("z-score")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 1b: smoothed aligned overlay
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, gt_s, label="Ground truth PPG", linewidth=2.0)
plt.plot(t_plot, with_aligned_s, label="With preprocessing (aligned)", linewidth=1.6)
plt.plot(t_plot, without_aligned_s, label="Without preprocessing (aligned)", linewidth=1.6)
plt.title(
    f"Smoothed aligned overlay ({SMOOTH_SEC:.2f}s MA) | corr(with,GT)={r_with_s:.3f}, corr(without,GT)={r_without_s:.3f}"
)
plt.xlabel("Time (s)")
plt.ylabel("smoothed z-score")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 1c: residuals relative to GT
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, res_with, label=f"With preprocessing - GT | RMSE={rmse_with_s:.3f}")
plt.plot(t_plot, res_without, label=f"Without preprocessing - GT | RMSE={rmse_without_s:.3f}")
plt.axhline(0, linewidth=1)
plt.title("Residuals relative to ground truth after lag compensation")
plt.xlabel("Time (s)")
plt.ylabel("error")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 1d: local correlation
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, loccorr_with, label="With preprocessing")
plt.plot(t_plot, loccorr_without, label="Without preprocessing")
plt.axhline(0, linewidth=1)
plt.title(f"Local correlation with GT after alignment ({LOCAL_CORR_WIN_SEC:.1f}s windows)")
plt.xlabel("Time (s)")
plt.ylabel("corr")
plt.ylim(-1.05, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 1e: direct difference between BVPs
# ------------------------------------------------------------
diff_bvp = with_aligned_s - without_aligned_s
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, diff_bvp, label="With preprocessing - Without preprocessing")
plt.axhline(0, linewidth=1)
plt.title("Direct difference between both aligned BVPs")
plt.xlabel("Time (s)")
plt.ylabel("difference")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 2a: GT vs with preprocessing
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, gt_s, label="GT", linewidth=2.0)
plt.plot(t_plot, with_aligned_s, label="With preprocessing", linewidth=1.5)
plt.title(f"GT vs with preprocessing | lag={lag_with/FPS_BVP:+.3f}s, corr={r_with_s:.3f}, RMSE={rmse_with_s:.3f}")
plt.xlabel("Time (s)")
plt.ylabel("smoothed z-score")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 2b: GT vs without preprocessing
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, gt_s, label="GT", linewidth=2.0)
plt.plot(t_plot, without_aligned_s, label="Without preprocessing", linewidth=1.5)
plt.title(f"GT vs without preprocessing | lag={lag_without/FPS_BVP:+.3f}s, corr={r_without_s:.3f}, RMSE={rmse_without_s:.3f}")
plt.xlabel("Time (s)")
plt.ylabel("smoothed z-score")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 2c: residual with preprocessing
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, res_with)
plt.axhline(0, linewidth=1)
plt.title("Residual: with preprocessing - GT")
plt.xlabel("Time (s)")
plt.ylabel("error")
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Figure 2d: residual without preprocessing
# ------------------------------------------------------------
plt.figure(figsize=(15, 4.5))
plt.plot(t_plot, res_without)
plt.axhline(0, linewidth=1)
plt.title("Residual: without preprocessing - GT")
plt.xlabel("Time (s)")
plt.ylabel("error")
plt.grid(True)
plt.tight_layout()
plt.show()