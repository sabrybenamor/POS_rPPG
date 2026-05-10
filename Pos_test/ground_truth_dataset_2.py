import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.interpolate import interp1d

# ============================================================
# Evaluation rPPG vs Ground Truth — comparaison temporelle
#
# Probleme initial : comparer une HR globale rPPG (derniere fenetre)
# avec une HR moyenne GT sur toute la duree => biais garanti si la
# HR varie dans le temps (ce qu elle fait toujours).
#
# Solution : estimation HR glissante sur les deux signaux + MAE/RMSE
#
# Format Ground Truth (4 colonnes) :
#   Colonne 1 : Timestep (ms)
#   Colonne 2 : Heart Rate (HR)
#   Colonne 3 : SpO2
#   Colonne 4 : PPG signal
# ============================================================

# -------------------------------
# Chemins
# -------------------------------
GT_PATH  = r"E:\pos_test\Pos_test\ground_truth_7.txt"
BVP_PATH = r"E:\pos_test\bvp_subject7.npy"   # Chemin vers le BVP rPPG sauvegarde en .npy
                                               # ou laisser None pour utiliser le PPG GT comme proxy

# FPS de la video rPPG
FPS_RPPG = 30.0

# Parametres Welch glissant
SLIDE_WIN_SEC  = 10.0    # longueur fenetre d analyse HR (secondes)
SLIDE_HOP_SEC  =  1.0    # pas de glissement (secondes)
WELCH_WIN_SEC  =  8.0    # sous-fenetre Welch a l interieur
WELCH_OVERLAP  =  0.75
WELCH_NFFT     =  4096
F_LO, F_HI     =  0.75, 3.0
EPS            =  1e-10

# Filtre passe-bande (pre-traitement PPG GT)
BP_ORDER = 3

# Duree de la fenetre globale finale (secondes)
ANALYSIS_SEC = 20.0

# -------------------------------
# Chargement Ground Truth — format 4 colonnes
# -------------------------------

def load_ground_truth(path):
    """
    Format 4 colonnes :
      Colonne 1 : Timestep (ms)
      Colonne 2 : Heart Rate (HR, BPM)
      Colonne 3 : SpO2
      Colonne 4 : PPG signal
    """
    df = pd.read_csv(
        path,
        header=None,
        names=["Timestep", "HR", "SpO2", "PPG"],
        sep=r"[,\s]+",
        engine="python"
    )
    for c in ["Timestep", "HR", "SpO2", "PPG"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna().sort_values("Timestep")
    df = df[~df["Timestep"].duplicated(keep="first")].reset_index(drop=True)

    t_ms  = df["Timestep"].to_numpy()
    t_s   = (t_ms - t_ms[0]) / 1000.0          # ms -> secondes, origine a 0
    ppg   = df["PPG"].to_numpy()
    hr    = df["HR"].to_numpy()

    return ppg, hr, t_s


def estimate_fs(time):
    dt = np.diff(time)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    return 1.0 / np.median(dt)


# -------------------------------
# Welch PSD + interpolation parabolique
# -------------------------------

def welch_psd(x, fs, win_sec, overlap, nfft):
    x    = np.asarray(x, dtype=np.float64)
    x    = x - np.mean(x)
    x    = x - np.linspace(x[0], x[-1], len(x))   # detrend lineaire
    L    = int(round(win_sec * fs))
    step = max(1, int(round(L * (1.0 - overlap))))
    N    = len(x)

    if N < L:
        w   = np.hanning(N)
        X   = np.fft.rfft(x * w, n=nfft)
        return np.fft.rfftfreq(nfft, d=1.0/fs), np.abs(X)**2

    win  = np.hanning(L)
    psds = []
    s    = 0
    while s + L <= N:
        seg = x[s:s+L] - np.mean(x[s:s+L])
        psds.append(np.abs(np.fft.rfft(seg * win, n=nfft))**2)
        s += step

    return np.fft.rfftfreq(nfft, d=1.0/fs), np.mean(psds, axis=0)


def hr_from_psd(freqs, psd, f_lo, f_hi):
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return np.nan
    idx_band = np.where(mask)[0]
    pk       = idx_band[np.argmax(psd[idx_band])]
    k = pk
    if 0 < k < len(psd) - 1:
        p_prev, p_curr, p_next = psd[k-1], psd[k], psd[k+1]
        denom = p_prev - 2.0*p_curr + p_next
        if abs(denom) > EPS:
            delta = 0.5 * (p_prev - p_next) / denom
            f0    = freqs[k] + delta * (freqs[1] - freqs[0])
            f0    = float(np.clip(f0, f_lo, f_hi))
            return f0 * 60.0
    return float(freqs[pk] * 60.0)


# -------------------------------
# HR glissante sur un signal BVP/PPG quelconque
# -------------------------------

def sliding_hr(signal, fs, slide_win_sec, slide_hop_sec,
               welch_win_sec, welch_overlap, nfft, f_lo, f_hi):
    """
    Calcule la HR toutes les `slide_hop_sec` secondes sur une fenetre
    de `slide_win_sec` secondes.

    Retourne
    --------
    hr_vec   : HR estimee a chaque pas (BPM)
    t_center : timestamp du centre de chaque fenetre (secondes)
    """
    L     = int(round(slide_win_sec * fs))
    step  = max(1, int(round(slide_hop_sec * fs)))
    N     = len(signal)
    hr_vec    = []
    t_centers = []

    s = 0
    while s + L <= N:
        seg        = signal[s:s+L]
        freqs, psd = welch_psd(seg, fs, welch_win_sec, welch_overlap, nfft)
        hr         = hr_from_psd(freqs, psd, f_lo, f_hi)
        hr_vec.append(hr)
        t_centers.append((s + L / 2.0) / fs)
        s += step

    return np.array(hr_vec), np.array(t_centers)


# -------------------------------
# Metriques d evaluation
# -------------------------------

def compute_metrics(hr_pred, hr_true):
    """
    MAE, RMSE, biais moyen et correlation de Pearson.
    Les deux vecteurs doivent etre de meme longueur.
    """
    err  = hr_pred - hr_true
    mae  = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    r    = float(np.corrcoef(hr_pred, hr_true)[0, 1]) if len(hr_pred) > 1 else np.nan
    return mae, rmse, bias, r


# ============================================================
# Pipeline principal
# ============================================================

# --- 1. Charger la ground truth ---
ppg_gt, hr_gt, time_gt = load_ground_truth(GT_PATH)
fs_gt = estimate_fs(time_gt)
print(f"Ground truth : {len(ppg_gt)} samples, fs={fs_gt:.2f} Hz, "
      f"duree={time_gt[-1]:.1f}s")
print(f"HR GT moyenne = {np.mean(hr_gt):.1f} BPM  "
      f"[min={np.min(hr_gt):.0f}, max={np.max(hr_gt):.0f}]")

# --- 1b. Rééchantillonnage sur grille uniforme + filtre passe-bande ---
t_uniform = np.arange(time_gt[0], time_gt[-1], 1.0 / fs_gt)
ppg_u     = interp1d(time_gt, ppg_gt, kind="linear", fill_value="extrapolate")(t_uniform)

b, a      = butter(BP_ORDER, [F_LO / (fs_gt / 2.0), F_HI / (fs_gt / 2.0)], btype="bandpass")
ppg_bp    = filtfilt(b, a, ppg_u - np.mean(ppg_u))

# --- 2. HR glissante sur le PPG ground truth (signal filtre) ---
hr_gt_sliding, t_gt = sliding_hr(
    ppg_bp, fs_gt,
    SLIDE_WIN_SEC, SLIDE_HOP_SEC,
    WELCH_WIN_SEC, WELCH_OVERLAP, WELCH_NFFT,
    F_LO, F_HI
)
print(f"\nHR glissante GT (Welch) : "
      f"moy={np.nanmean(hr_gt_sliding):.1f} BPM  "
      f"std={np.nanstd(hr_gt_sliding):.1f} BPM")

# --- 3. Charger / simuler le BVP rPPG ---
# Si tu as sauvegarde le BVP avec np.save("bvp.npy", bvp) :
#   bvp_rppg = np.load(BVP_PATH)
#   fs_rppg  = FPS_RPPG
#
# Pour l instant on utilise le PPG GT filtre comme proxy pour tester
# le pipeline d evaluation — remplace bvp_rppg par ton vrai BVP rPPG.

try:
    bvp_rppg = np.load(BVP_PATH)
    fs_rppg  = FPS_RPPG
    print(f"\n[INFO] BVP rPPG charge depuis {BVP_PATH}  "
          f"({len(bvp_rppg)} samples, fs={fs_rppg:.1f} Hz)")
except Exception:
    print("\n[INFO] Aucun BVP rPPG fourni — utilisation du PPG GT filtre comme proxy.")
    print("       Remplace 'bvp_rppg' par ton vrai signal BVP rPPG.")
    bvp_rppg = np.load(BVP_PATH)      # <-- REMPLACE PAR TON VRAI BVP
    fs_rppg  = FPS_RPPG        # <-- REMPLACE PAR FPS_RPPG si signal different

# --- 4. HR glissante sur le BVP rPPG ---
hr_rppg_sliding, t_rppg = sliding_hr(
    bvp_rppg, fs_rppg,
    SLIDE_WIN_SEC, SLIDE_HOP_SEC,
    WELCH_WIN_SEC, WELCH_OVERLAP, WELCH_NFFT,
    F_LO, F_HI
)
print(f"HR glissante rPPG       : "
      f"moy={np.nanmean(hr_rppg_sliding):.1f} BPM  "
      f"std={np.nanstd(hr_rppg_sliding):.1f} BPM")

# --- 5. Alignement temporel : interpoler rPPG sur la grille GT ---
# On ne garde que la plage commune
t_min = max(t_gt[0],   t_rppg[0])
t_max = min(t_gt[-1],  t_rppg[-1])

mask_gt   = (t_gt   >= t_min) & (t_gt   <= t_max)
mask_rppg = (t_rppg >= t_min) & (t_rppg <= t_max)

t_common  = t_gt[mask_gt]
hr_gt_c   = hr_gt_sliding[mask_gt]
hr_rppg_c = np.interp(t_common, t_rppg[mask_rppg],
                       hr_rppg_sliding[mask_rppg])

# Retirer les NaN eventuels
valid = np.isfinite(hr_gt_c) & np.isfinite(hr_rppg_c)
t_c, hr_gt_c, hr_rppg_c = t_common[valid], hr_gt_c[valid], hr_rppg_c[valid]

# --- 6. Metriques ---
if len(hr_gt_c) > 0:
    mae, rmse, bias, r = compute_metrics(hr_rppg_c, hr_gt_c)
    print(f"\n{'='*50}")
    print(f"Evaluation temporellement alignee ({len(hr_gt_c)} points)")
    print(f"  MAE  = {mae:.2f} BPM")
    print(f"  RMSE = {rmse:.2f} BPM")
    print(f"  Biais (rPPG - GT) = {bias:+.2f} BPM")
    print(f"  Correlation r     = {r:.3f}")
    print(f"{'='*50}")
else:
    print("[ERREUR] Aucun point commun apres alignement.")
    mae = rmse = bias = r = np.nan

# --- 7. HR ponctuelle globale (pour comparaison avec ton resultat rPPG) ---
t_end          = time_gt[-1]
t_start_global = t_end - ANALYSIS_SEC

seg_gt_mask  = time_gt >= t_start_global
seg_gt_ppg   = ppg_gt[seg_gt_mask]
seg_gt_hr    = hr_gt[seg_gt_mask]

freqs_g, psd_g = welch_psd(seg_gt_ppg, fs_gt,
                            WELCH_WIN_SEC, WELCH_OVERLAP, WELCH_NFFT)
hr_gt_global   = hr_from_psd(freqs_g, psd_g, F_LO, F_HI)
hr_gt_col_mean = float(np.mean(seg_gt_hr))

# HR rPPG globale sur le meme intervalle final
L_rppg_global  = int(round(ANALYSIS_SEC * fs_rppg))
seg_rppg_final = bvp_rppg[-L_rppg_global:] if len(bvp_rppg) >= L_rppg_global else bvp_rppg
freqs_r, psd_r = welch_psd(seg_rppg_final, fs_rppg,
                            WELCH_WIN_SEC, WELCH_OVERLAP, WELCH_NFFT)
hr_rppg_global = hr_from_psd(freqs_r, psd_r, F_LO, F_HI)

print(f"\nComparaison sur les {ANALYSIS_SEC:.0f}s finales :")
print(f"  HR GT (colonne HR, moy) = {hr_gt_col_mean:.1f} BPM")
print(f"  HR GT (Welch sur PPG)   = {hr_gt_global:.1f} BPM")
print(f"  HR rPPG (Welch)         = {hr_rppg_global:.1f} BPM")
print(f"  => Ecart rPPG - GT Welch = {hr_rppg_global - hr_gt_global:+.1f} BPM")
print(f"     (Si la HR variait sur cette plage, un biais temporel est attendu)")

# ============================================================
# Affichage
# ============================================================

fig, axes = plt.subplots(3, 1, figsize=(13, 10))

# --- Signal PPG GT (brut) ---
axes[0].plot(time_gt, ppg_gt, linewidth=0.8)
axes[0].set_title("Signal PPG ground truth (brut)")
axes[0].set_xlabel("Temps (s)")
axes[0].set_ylabel("Amplitude PPG")
axes[0].grid(True)

# --- HR ground truth column vs glissante ---
axes[1].plot(time_gt, hr_gt, alpha=0.5, label="HR GT (colonne dataset)", linewidth=0.9)
axes[1].plot(t_gt, hr_gt_sliding, label=f"HR GT Welch glissant ({SLIDE_WIN_SEC:.0f}s)",
             linewidth=1.5, color="blue")
if len(t_c) > 0:
    axes[1].plot(t_c, hr_rppg_c, label="HR rPPG glissante", linewidth=1.5,
                 color="red", linestyle="--")
axes[1].set_title("Evolution temporelle de la HR")
axes[1].set_xlabel("Temps (s)")
axes[1].set_ylabel("HR (BPM)")
axes[1].legend(fontsize=9)
axes[1].grid(True)

# --- Bland-Altman ou message si pas assez de points ---
if len(hr_gt_c) > 2:
    mean_hr = (hr_gt_c + hr_rppg_c) / 2.0
    diff_hr = hr_rppg_c - hr_gt_c
    axes[2].scatter(mean_hr, diff_hr, alpha=0.6, s=20, color="steelblue")
    axes[2].axhline(0,      color="black", linewidth=0.8)
    axes[2].axhline(bias,   color="red",   linewidth=1.2, linestyle="--",
                    label=f"Biais moyen = {bias:+.2f} BPM")
    axes[2].axhline(bias + 1.96*np.std(diff_hr), color="orange", linewidth=1,
                    linestyle=":", label=f"±1.96σ = ±{1.96*np.std(diff_hr):.1f} BPM")
    axes[2].axhline(bias - 1.96*np.std(diff_hr), color="orange", linewidth=1,
                    linestyle=":")
    axes[2].set_title(f"Bland-Altman  |  MAE={mae:.2f} BPM  RMSE={rmse:.2f} BPM  r={r:.3f}")
    axes[2].set_xlabel("Moyenne HR (BPM)")
    axes[2].set_ylabel("rPPG − GT (BPM)")
    axes[2].legend(fontsize=9)
    axes[2].grid(True)
else:
    axes[2].text(0.5, 0.5, "Pas assez de points communs pour Bland-Altman\n"
                 "(Fournir le vrai BVP rPPG pour l evaluation complete)",
                 ha="center", va="center", transform=axes[2].transAxes, fontsize=11)
    axes[2].set_title("Bland-Altman (en attente du BVP rPPG)")

plt.tight_layout()
plt.show()