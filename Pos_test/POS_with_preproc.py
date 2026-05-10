import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# ============================================================
# Robust POS rPPG pipeline v4 - final display version
#
# Same extraction logic as v4:
#   - separate ROI RGB traces
#   - separate POS extraction per ROI
#   - consensus-adaptive fusion
#
# Changes requested:
#   1) HR estimated with Welch method
#   2) Display only fused BVP + fused PSD + fusion weights
# ============================================================

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
VIDEO_PATH = r"E:\pos_test\test_videos\subject42_ubfc2.avi"

SAVE_BVP_FUSED_PATH    = r"E:\pos_test\bvp_subject42_preproc_v4.npy"
SAVE_BVP_FOREHEAD_PATH = r"E:\pos_test\bvp_subject42_forehead_v4.npy"
SAVE_BVP_LEFT_PATH     = r"E:\pos_test\bvp_subject42_leftcheek_v4.npy"
SAVE_BVP_RIGHT_PATH    = r"E:\pos_test\bvp_subject42_rightcheek_v4.npy"

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
FPS = 30.0

# POS window
WIN_SEC = 1.6
WINDOW_LEN = int(round(FPS * WIN_SEC))

# Pulse band
F_LO = 0.75   # 45 BPM
F_HI = 3.0    # 180 BPM

# Tracking
USE_TRACKING   = True
REDETECT_EVERY = int(round(FPS * 2.0))
MAX_TRACK_LOSS = int(round(FPS * 0.5))
MIN_TRACK_PTS  = 10

# Quality
MOTION_THRESH = 8.0
QUALITY_MIN   = 0.15

# Fusion windows
FUSION_WIN_SEC = 8.0
FUSION_HOP_SEC = 1.0

# Welch HR estimate
ANALYSIS_SEC      = 20.0
WELCH_WIN_SEC     = 8.0
WELCH_OVERLAP     = 0.75
WELCH_NFFT        = 4096
USE_HANN          = True

# Display
SHOW_FACE_BOX     = False
DEBUG_WINDOW_NAME = "Robust POS v4 Final"

EPS = 1e-8


# ------------------------------------------------------------
# Basic helpers
# ------------------------------------------------------------
def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def clamp_box(x, y, w, h, W, H):
    x = int(clamp(x, 0, W - 2))
    y = int(clamp(y, 0, H - 2))
    w = int(clamp(w, 2, W - x))
    h = int(clamp(h, 2, H - y))
    return x, y, w, h


def skin_mask_ycrcb(bgr_roi):
    ycrcb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2YCrCb)
    _, Cr, Cb = cv2.split(ycrcb)
    mask = (Cr >= 133) & (Cr <= 182) & (Cb >= 83) & (Cb <= 137)
    return mask.astype(np.uint8)


def reject_saturated_pixels(bgr_roi, sat_thresh=245):
    return np.all(bgr_roi < sat_thresh, axis=2).astype(np.uint8)


def roi_mean_rgb(frame_bgr, x, y, w, h):
    Hf, Wf = frame_bgr.shape[:2]
    x, y, w, h = clamp_box(x, y, w, h, Wf, Hf)
    roi = frame_bgr[y:y+h, x:x+w]

    if roi.size == 0:
        return None, 0.0

    m_skin = skin_mask_ycrcb(roi)
    m_sat  = reject_saturated_pixels(roi)
    m      = (m_skin & m_sat).astype(np.uint8)

    valid       = int(np.sum(m))
    valid_ratio = valid / (int(m.size) + EPS)

    if valid < 30:
        return None, float(valid_ratio)

    roi_flat = roi.reshape(-1, 3)
    m_flat   = m.reshape(-1).astype(bool)
    mean_bgr = np.mean(roi_flat[m_flat], axis=0)
    mean_rgb = mean_bgr[::-1].astype(np.float64)  # BGR -> RGB

    return mean_rgb, float(valid_ratio)


def make_subrois(face_xywh):
    x, y, w, h = face_xywh
    return [
        (x + int(0.25*w), y + int(0.10*h), int(0.50*w), int(0.18*h)),   # forehead
        (x + int(0.05*w), y + int(0.45*h), int(0.25*w), int(0.20*h)),   # left cheek
        (x + int(0.70*w), y + int(0.45*h), int(0.25*w), int(0.20*h)),   # right cheek
    ]


def motion_score(gray_prev, gray_curr):
    return float(np.mean(cv2.absdiff(gray_prev, gray_curr)))


# ------------------------------------------------------------
# Signal helpers
# ------------------------------------------------------------
def zscore(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / (np.std(x) + eps)


def winsorize_mad(x, k=3.0, eps=1e-8):
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + eps
    scale = 1.4826 * mad
    lo = med - k * scale
    hi = med + k * scale
    return np.clip(x, lo, hi)


def moving_average_1d(x, win):
    x = np.asarray(x, dtype=np.float64)
    win = max(1, int(win))
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(x, kernel, mode="same")


def repair_low_quality_rgb(RGB, quality, qmin=0.15):
    RGB = np.asarray(RGB, dtype=np.float64)
    q   = np.asarray(quality, dtype=np.float64)

    out = RGB.copy()
    valid_idx = np.where(q >= qmin)[0]

    if len(valid_idx) < 2:
        return out

    for ch in range(3):
        out[:, ch] = np.interp(np.arange(len(RGB)), valid_idx, RGB[valid_idx, ch])

    out[q >= qmin] = RGB[q >= qmin]
    return out


def bandpass_zero_phase(x, fs, f_lo, f_hi, order=3):
    sos = butter(order, [f_lo / (fs / 2), f_hi / (fs / 2)],
                 btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)


# ------------------------------------------------------------
# POS extraction
# ------------------------------------------------------------
def pos_extract(RGB, window_len):
    RGB = np.asarray(RGB, dtype=np.float64)
    N   = RGB.shape[0]

    H = np.zeros(N, dtype=np.float64)
    W = np.zeros(N, dtype=np.float64)

    P = np.array([
        [0.0,  1.0, -1.0],
        [-2.0, 1.0,  1.0]
    ], dtype=np.float64)

    for n in range(window_len, N + 1):
        m = n - window_len
        C = RGB[m:n].T

        mean_color = np.mean(C, axis=1, keepdims=True)
        Cn = C / (mean_color + EPS)

        S = P @ Cn
        s0 = S[0, :]
        s1 = S[1, :]

        alpha = np.std(s0) / (np.std(s1) + EPS)
        h = s0 + alpha * s1
        h = h - np.mean(h)

        H[m:n] += h
        W[m:n] += 1.0

    return H / (W + EPS)


# ------------------------------------------------------------
# Spectral analysis / quality
# ------------------------------------------------------------
def welch_simple(x, fs, nfft=1024):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    if len(x) < 4:
        freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
        return freqs, np.zeros_like(freqs)

    X = np.fft.rfft(x * np.hanning(len(x)), n=nfft)
    psd = np.abs(X) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, psd


def roi_bvp_quality(bvp, fs, f_lo=0.75, f_hi=3.0):
    freqs, psd = welch_simple(bvp, fs, nfft=1024)
    band = (freqs >= f_lo) & (freqs <= f_hi)

    if not np.any(band):
        return 0.0

    p = psd[band]
    if len(p) < 3:
        return 0.0

    peak = np.max(p)
    mean_band = np.mean(p)
    median_band = np.median(p)
    score = (peak / (mean_band + EPS)) * (peak / (median_band + EPS))
    return float(score)


def corrcoef_safe(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sa = np.std(a)
    sb = np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------
# ROI extraction
# ------------------------------------------------------------
def extract_roi_bvp(rgb_roi, q_roi, fs):
    rgb_roi = np.asarray(rgb_roi, dtype=np.float64).copy()

    for ch in range(3):
        rgb_roi[:, ch] = winsorize_mad(rgb_roi[:, ch], k=3.0)

    rgb_roi = repair_low_quality_rgb(rgb_roi, q_roi, qmin=QUALITY_MIN)

    h = pos_extract(rgb_roi, WINDOW_LEN)
    h = h - np.mean(h)

    bvp = bandpass_zero_phase(h, fs, F_LO, F_HI, order=3)
    return bvp


# ------------------------------------------------------------
# Consensus-adaptive fusion
# ------------------------------------------------------------
def fuse_bvps_consensus_adaptive(bvp_list, fs, win_sec=8.0, hop_sec=1.0):
    bvp_list = [np.asarray(b, dtype=np.float64) for b in bvp_list]
    N = min(len(b) for b in bvp_list)
    bvp_list = [b[:N] for b in bvp_list]

    L = int(round(win_sec * fs))
    H = max(1, int(round(hop_sec * fs)))

    fused = np.zeros(N, dtype=np.float64)
    norm  = np.zeros(N, dtype=np.float64)

    weight_tracks = np.zeros((len(bvp_list), N), dtype=np.float64)
    weight_norm   = np.zeros(N, dtype=np.float64)

    start = 0
    while start + L <= N:
        segs = [b[start:start+L] for b in bvp_list]
        segs_n = [zscore(s) for s in segs]

        q_spec = np.array([roi_bvp_quality(s, fs, F_LO, F_HI) for s in segs_n], dtype=np.float64)

        n_roi = len(segs_n)
        q_cons = np.zeros(n_roi, dtype=np.float64)
        for i in range(n_roi):
            corr_vals = []
            for j in range(n_roi):
                if i == j:
                    continue
                c = corrcoef_safe(segs_n[i], segs_n[j])
                corr_vals.append(max(0.0, c))
            q_cons[i] = np.mean(corr_vals) if len(corr_vals) > 0 else 0.0

        q = q_spec * (0.25 + q_cons)

        if np.sum(q) < EPS:
            w = np.ones(n_roi, dtype=np.float64) / n_roi
        else:
            w = q / (np.sum(q) + EPS)

        seg_fused = np.zeros(L, dtype=np.float64)
        for wi, si in zip(w, segs_n):
            seg_fused += wi * si

        fused[start:start+L] += seg_fused
        norm[start:start+L]  += 1.0

        for i in range(n_roi):
            weight_tracks[i, start:start+L] += w[i]
        weight_norm[start:start+L] += 1.0

        start += H

    mask = norm > 0
    fused[mask] /= norm[mask]

    if np.any(~mask):
        valid = np.where(mask)[0]
        if len(valid) >= 2:
            fused[~mask] = np.interp(np.where(~mask)[0], valid, fused[valid])

    fused = fused - np.mean(fused)
    fused = moving_average_1d(fused, max(3, int(round(0.10 * fs))))
    fused = bandpass_zero_phase(fused, fs, F_LO, F_HI, order=2)

    weight_mask = weight_norm > 0
    for i in range(len(bvp_list)):
        weight_tracks[i, weight_mask] /= weight_norm[weight_mask]
        if np.any(~weight_mask):
            valid = np.where(weight_mask)[0]
            if len(valid) >= 2:
                weight_tracks[i, ~weight_mask] = np.interp(np.where(~weight_mask)[0], valid, weight_tracks[i, valid])

        weight_tracks[i] = moving_average_1d(weight_tracks[i], max(3, int(round(1.0 * fs))))

    return fused, weight_tracks


# ------------------------------------------------------------
# Welch HR estimation
# ------------------------------------------------------------
def welch_psd(x, fs, win_sec, overlap, nfft, use_hann=True):
    x = np.asarray(x, dtype=np.float64)
    L = int(round(win_sec * fs))
    step = max(1, int(round(L * (1.0 - overlap))))
    N = len(x)

    if N < L:
        w = np.hanning(N) if use_hann else np.ones(N)
        X = np.fft.rfft((x - np.mean(x)) * w, n=nfft)
        psd = np.abs(X) ** 2
        return np.fft.rfftfreq(nfft, d=1.0 / fs), psd

    win = np.hanning(L) if use_hann else np.ones(L)
    psds = []

    start = 0
    while start + L <= N:
        seg = x[start:start+L]
        seg = seg - np.mean(seg)
        X = np.fft.rfft(seg * win, n=nfft)
        psds.append(np.abs(X) ** 2)
        start += step

    psd = np.mean(psds, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, psd


def parabolic_interpolation(freqs, psd, peak_idx):
    k = peak_idx
    if k <= 0 or k >= len(psd) - 1:
        return freqs[k]

    p_prev = psd[k - 1]
    p_curr = psd[k]
    p_next = psd[k + 1]

    denom = p_prev - 2.0 * p_curr + p_next
    if abs(denom) < EPS:
        return freqs[k]

    delta = 0.5 * (p_prev - p_next) / denom
    df = freqs[1] - freqs[0]
    return float(freqs[k] + delta * df)


def estimate_hr_welch(bvp, fs, f_lo, f_hi,
                      win_sec=WELCH_WIN_SEC,
                      overlap=WELCH_OVERLAP,
                      nfft=WELCH_NFFT,
                      use_hann=USE_HANN):
    x = np.asarray(bvp, dtype=np.float64)
    if len(x) < int(fs * 4):
        return None, None, None

    freqs, psd = welch_psd(x, fs, win_sec, overlap, nfft, use_hann)

    band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band):
        return None, freqs, psd

    idx_band = np.where(band)[0]
    pk_local = np.argmax(psd[idx_band])
    pk = idx_band[pk_local]

    f0 = parabolic_interpolation(freqs, psd, pk)
    f0 = clamp(f0, f_lo, f_hi)
    hr_bpm = float(f0 * 60.0)

    return hr_bpm, freqs, psd


# ------------------------------------------------------------
# Main video loop
# ------------------------------------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Could not open video.")

rgb_forehead = []
rgb_left     = []
rgb_right    = []

q_forehead = []
q_left     = []
q_right    = []

face_box   = None
prev_gray  = None
track_pts  = None
track_loss = 0
frame_idx  = 0

last_f = None
last_l = None
last_r = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    Hf, Wf = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    need_detect = (
        face_box is None
        or (frame_idx % REDETECT_EVERY == 0)
        or (track_loss > MAX_TRACK_LOSS)
    )

    if need_detect:
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)
        if len(faces) > 0:
            faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
            face_box = tuple(map(int, faces[0]))
            track_loss = 0

            if USE_TRACKING:
                x, y, w, h = face_box
                x, y, w, h = clamp_box(x, y, w, h, Wf, Hf)
                face_roi_gray = gray[y:y+h, x:x+w]
                pts = cv2.goodFeaturesToTrack(
                    face_roi_gray, maxCorners=80, qualityLevel=0.01, minDistance=5
                )
                if pts is not None and len(pts) >= MIN_TRACK_PTS:
                    pts[:, 0, 0] += x
                    pts[:, 0, 1] += y
                    track_pts = pts.astype(np.float32)
                else:
                    track_pts = None
        else:
            face_box = None
            track_pts = None
            track_loss += 1
    else:
        if (USE_TRACKING and prev_gray is not None
                and track_pts is not None
                and len(track_pts) >= MIN_TRACK_PTS):

            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, track_pts, None
            )
            st = status.reshape(-1).astype(bool)
            good_new = next_pts[st]
            good_old = track_pts[st]

            if good_new is not None and len(good_new) >= MIN_TRACK_PTS:
                flow = (good_new - good_old).reshape(-1, 2)
                dx = float(np.median(flow[:, 0]))
                dy = float(np.median(flow[:, 1]))

                x, y, w, h = face_box
                x, y = x + dx, y + dy
                x, y, w, h = clamp_box(
                    int(round(x)), int(round(y)), int(w), int(h), Wf, Hf
                )
                face_box = (x, y, w, h)
                track_pts = good_new.reshape(-1, 1, 2).astype(np.float32)
                track_loss = 0
            else:
                track_loss += 1
        else:
            track_loss += 1

    motion = 0.0
    if prev_gray is not None:
        motion = motion_score(prev_gray, gray)
    prev_gray = gray.copy()

    if face_box is None:
        if last_f is not None:
            rgb_forehead.append(last_f)
            q_forehead.append(0.0)
        if last_l is not None:
            rgb_left.append(last_l)
            q_left.append(0.0)
        if last_r is not None:
            rgb_right.append(last_r)
            q_right.append(0.0)
        frame_idx += 1
        continue

    subrois = make_subrois(face_box)
    roi_results = []
    for (sx, sy, sw, sh) in subrois:
        mean_rgb, valid_ratio = roi_mean_rgb(frame, sx, sy, sw, sh)
        roi_results.append((mean_rgb, valid_ratio))

    mean_rgb, valid_ratio = roi_results[0]
    if mean_rgb is None:
        if last_f is None:
            last_f = np.zeros(3, dtype=np.float64)
        rgb_forehead.append(last_f)
        q_forehead.append(0.0)
    else:
        motion_penalty = np.exp(-0.15 * max(0.0, motion - MOTION_THRESH))
        q = float(valid_ratio * motion_penalty)
        last_f = mean_rgb
        rgb_forehead.append(mean_rgb)
        q_forehead.append(q)

    mean_rgb, valid_ratio = roi_results[1]
    if mean_rgb is None:
        if last_l is None:
            last_l = np.zeros(3, dtype=np.float64)
        rgb_left.append(last_l)
        q_left.append(0.0)
    else:
        motion_penalty = np.exp(-0.15 * max(0.0, motion - MOTION_THRESH))
        q = float(valid_ratio * motion_penalty)
        last_l = mean_rgb
        rgb_left.append(mean_rgb)
        q_left.append(q)

    mean_rgb, valid_ratio = roi_results[2]
    if mean_rgb is None:
        if last_r is None:
            last_r = np.zeros(3, dtype=np.float64)
        rgb_right.append(last_r)
        q_right.append(0.0)
    else:
        motion_penalty = np.exp(-0.15 * max(0.0, motion - MOTION_THRESH))
        q = float(valid_ratio * motion_penalty)
        last_r = mean_rgb
        rgb_right.append(mean_rgb)
        q_right.append(q)

    if SHOW_FACE_BOX:
        disp = frame.copy()
        x, y, w, h = face_box
        cv2.rectangle(disp, (x, y), (x+w, y+h), (0, 255, 0), 2)
        for (sx, sy, sw, sh) in subrois:
            cv2.rectangle(disp, (sx, sy), (sx+sw, sy+sh), (255, 0, 0), 1)
        cv2.imshow(DEBUG_WINDOW_NAME, disp)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    frame_idx += 1

cap.release()
if SHOW_FACE_BOX:
    cv2.destroyAllWindows()

# ------------------------------------------------------------
# Convert arrays
# ------------------------------------------------------------
rgb_forehead = np.array(rgb_forehead, dtype=np.float64)
rgb_left     = np.array(rgb_left, dtype=np.float64)
rgb_right    = np.array(rgb_right, dtype=np.float64)

q_forehead = np.array(q_forehead, dtype=np.float64)
q_left     = np.array(q_left, dtype=np.float64)
q_right    = np.array(q_right, dtype=np.float64)

N = min(len(rgb_forehead), len(rgb_left), len(rgb_right))
rgb_forehead = rgb_forehead[:N]
rgb_left     = rgb_left[:N]
rgb_right    = rgb_right[:N]

q_forehead = q_forehead[:N]
q_left     = q_left[:N]
q_right    = q_right[:N]

if N < WINDOW_LEN + 10:
    raise RuntimeError(f"Not enough frames: N={N}, need > {WINDOW_LEN + 10}")

# ------------------------------------------------------------
# Per-ROI extraction
# ------------------------------------------------------------
bvp_forehead = extract_roi_bvp(rgb_forehead, q_forehead, FPS)
bvp_left     = extract_roi_bvp(rgb_left, q_left, FPS)
bvp_right    = extract_roi_bvp(rgb_right, q_right, FPS)

# ------------------------------------------------------------
# Consensus-adaptive fusion
# ------------------------------------------------------------
bvp_fused, weight_tracks = fuse_bvps_consensus_adaptive(
    [bvp_forehead, bvp_left, bvp_right],
    FPS,
    win_sec=FUSION_WIN_SEC,
    hop_sec=FUSION_HOP_SEC
)

bvp_fused = bvp_fused - np.mean(bvp_fused)

# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------
np.save(SAVE_BVP_FOREHEAD_PATH, bvp_forehead)
np.save(SAVE_BVP_LEFT_PATH, bvp_left)
np.save(SAVE_BVP_RIGHT_PATH, bvp_right)
np.save(SAVE_BVP_FUSED_PATH, bvp_fused)

print("Saved:")
print("  forehead :", SAVE_BVP_FOREHEAD_PATH)
print("  left     :", SAVE_BVP_LEFT_PATH)
print("  right    :", SAVE_BVP_RIGHT_PATH)
print("  fused    :", SAVE_BVP_FUSED_PATH)

# ------------------------------------------------------------
# HR estimate with Welch
# ------------------------------------------------------------
L = int(round(ANALYSIS_SEC * FPS))
segment = bvp_fused[-L:] if len(bvp_fused) >= L else bvp_fused

hr_bpm, freqs, psd = estimate_hr_welch(
    segment, FPS, F_LO, F_HI,
    win_sec=WELCH_WIN_SEC,
    overlap=WELCH_OVERLAP,
    nfft=WELCH_NFFT,
    use_hann=USE_HANN
)

if hr_bpm is not None:
    print(f"Estimated HR (Welch): {hr_bpm:.1f} BPM")
else:
    print("HR estimate failed.")

# ------------------------------------------------------------
# Display - fused only
# ------------------------------------------------------------
t = np.arange(N) / FPS

fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=False)

axes[0].plot(t, bvp_fused)
ttl = "Fused BVP v4 (consensus-adaptive ROI fusion)"
if hr_bpm is not None:
    ttl += f" | HR={hr_bpm:.1f} BPM (Welch)"
axes[0].set_title(ttl)
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

axes[1].plot(t, weight_tracks[0], label="Forehead weight")
axes[1].plot(t, weight_tracks[1], label="Left cheek weight")
axes[1].plot(t, weight_tracks[2], label="Right cheek weight")
axes[1].set_title("Adaptive ROI fusion weights")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Weight")
axes[1].legend()
axes[1].grid(True)

if freqs is not None and psd is not None:
    bpm_axis = freqs * 60.0
    axes[2].plot(bpm_axis, psd)
    if hr_bpm is not None:
        axes[2].axvline(hr_bpm, linestyle="--", color="red",
                        label=f"HR={hr_bpm:.1f} BPM")
        axes[2].legend()
    axes[2].set_xlim(40, 180)
    axes[2].set_title("Welch PSD of fused BVP")
    axes[2].set_xlabel("BPM")
    axes[2].set_ylabel("Power")
    axes[2].grid(True)
else:
    axes[2].text(0.5, 0.5, "PSD unavailable", ha="center",
                 transform=axes[2].transAxes)

plt.tight_layout()
plt.show()