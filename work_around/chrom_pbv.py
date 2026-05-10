"""
PBV and CHROM demo (with detailed intermediate plots)

Implements (from the uploaded paper):
- DC-removed temporally-normalized color variation: C̃n(t) = Cn(t) - 1  :contentReference[oaicite:0]{index=0}
- PBV: p̂(t) = C̃n(t)^T z  and  z ∝ Σ̃^{-1} upbv  :contentReference[oaicite:1]{index=1} :contentReference[oaicite:2]{index=2}
- CHROM: S = Pc M C̃n(t),  p̂(t) = S1(t) - α S2(t),  α = std(S1)/std(S2)  :contentReference[oaicite:3]{index=3} :contentReference[oaicite:4]{index=4}
- CHROM matrices: Pc and uskin -> Pc·M ≈ [[3,-2,0],[1.5,1,-1.5]]  :contentReference[oaicite:5]{index=5}

Run:
  pip install numpy matplotlib
  python pbv_chrom_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Synthetic rPPG-like RGB model
# -----------------------------
def make_synthetic_rgb(fs=30.0, T=20.0, hr_bpm=72.0, seed=0):
    """
    Create synthetic RGB traces roughly consistent with the paper's mixture idea:
    C(t) has:
      - DC skin color
      - intensity variation i(t) (same direction on all channels after norm)
      - specular-like variation s(t) (some direction)
      - pulse p(t) (different relative amplitudes per channel; upbv-like)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, 1 / fs)

    # Pulse (PPG-like): fundamental + small harmonic
    f0 = hr_bpm / 60.0
    p = np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t + 0.6)
    p = (p - p.mean()) / (p.std() + 1e-12)

    # Intensity variation (motion-ish): low-frequency + some bursts
    i = 0.6 * np.sin(2 * np.pi * 0.25 * t + 0.4) + 0.25 * np.sin(2 * np.pi * 0.12 * t)
    i += 0.15 * rng.standard_normal(len(t))
    i = (i - i.mean()) / (i.std() + 1e-12)

    # Specular-like variation: different direction than pulse
    s = 0.7 * np.sin(2 * np.pi * 0.45 * t + 1.2) + 0.25 * rng.standard_normal(len(t))
    s = (s - s.mean()) / (s.std() + 1e-12)

    # Choose a DC skin color (camera-space average RGB)
    # (arbitrary but plausible)
    dc = np.array([0.62, 0.48, 0.40])  # R,G,B baseline

    # Directions (relative channel strengths)
    # Pulse direction: use the PBV paper's example vector upbv = [0.33, 0.77, 0.53]^T :contentReference[oaicite:6]{index=6}
    upbv = np.array([0.33, 0.77, 0.53])

    # Specular direction (arbitrary, different from upbv)
    uspec = np.array([0.55, 0.60, 0.70])

    # Mix strengths
    A_p = 0.015
    A_i = 0.08
    A_s = 0.03

    # Build RGB (positive, with small sensor noise)
    C = dc[None, :] * (1.0 + A_i * i[:, None]) + A_s * s[:, None] * uspec[None, :] + A_p * p[:, None] * upbv[None, :]
    C += 0.002 * rng.standard_normal(C.shape)

    # Ensure strictly positive for normalization (avoid divide-by-zero)
    C = np.clip(C, 1e-6, None)
    return t, C, p, i, s, upbv


# -----------------------------
# Core preprocessing (paper)
# -----------------------------
def temporal_normalize(C):
    """
    Temporal normalization (divide by temporal mean per channel),
    consistent with the paper's idea of removing dependence on DC/skin-tone. :contentReference[oaicite:7]{index=7}
    """
    mu = C.mean(axis=0)
    Cn = C / (mu + 1e-12)
    return Cn, mu


def dc_remove(Cn):
    """
    C̃n(t) = Cn(t) - 1  :contentReference[oaicite:8]{index=8}
    """
    return Cn - 1.0


# -----------------------------
# PBV (paper)
# -----------------------------
def pbv_extract(C_tilde, upbv):
    """
    PBV:
      p̂(t) = C̃n(t)^T z  :contentReference[oaicite:9]{index=9}
      z ∝ Σ̃^{-1} upbv     :contentReference[oaicite:10]{index=10}
    where Σ̃ is the 3x3 temporal covariance-like matrix from C̃n(t). :contentReference[oaicite:11]{index=11}
    """
    # Σ̃ = { C̃n(t) C̃n(t)^T } (temporal averaging) :contentReference[oaicite:12]{index=12}
    # Here: (3xN) @ (Nx3) / N
    Sigma = (C_tilde.T @ C_tilde) / max(len(C_tilde), 1)

    # Regularize a bit for numerical stability (real videos can be near-singular)
    eps = 1e-8 * np.trace(Sigma)
    Sigma_reg = Sigma + eps * np.eye(3)

    z = np.linalg.solve(Sigma_reg, upbv)
    z = z / (np.linalg.norm(z) + 1e-12)  # unit length (k chosen so z has unit length) :contentReference[oaicite:13]{index=13}

    # p̂(t) = C̃n(t)^T z
    p_hat = C_tilde @ z
    p_hat = (p_hat - p_hat.mean()) / (p_hat.std() + 1e-12)
    return p_hat, z, Sigma


# -----------------------------
# CHROM (paper)
# -----------------------------
def chrom_extract(C_tilde, use_paper_final_matrix=True):
    """
    CHROM pipeline (as summarized in the paper):
      - standardized skin-tone + diagonal mapping matrix M:  M^{-1} uskin = 1  :contentReference[oaicite:14]{index=14}
      - S(t) = Pc * M * C̃n(t)                                :contentReference[oaicite:15]{index=15}
      - alpha-tuning: p̂(t) = S1(t) - α S2(t), α = std(S1)/std(S2) :contentReference[oaicite:16]{index=16}
    """
    # Initial Pc and the mapped version reported in the paper :contentReference[oaicite:17]{index=17}
    Pc_init = np.array([[1.0, -1.0, 0.0],
                        [0.5, 0.5, -1.0]])

    uskin = np.array([0.77, 0.51, 0.38])  # standardized skin-tone vector (example from CHROM paper) :contentReference[oaicite:18]{index=18}

    # From M^{-1} uskin = 1 (22). :contentReference[oaicite:19]{index=19}
    # A simple diagonal choice satisfying it:
    #   M^{-1} = diag(1/uskin)  =>  M = diag(uskin)
    M = np.diag(uskin)

    if use_paper_final_matrix:
        # Use the final matrix directly as given: Pc·M ≈ [[3,-2,0],[1.5,1,-1.5]] :contentReference[oaicite:20]{index=20}
        P = np.array([[3.0, -2.0, 0.0],
                      [1.5, 1.0, -1.5]])
    else:
        # Or compute Pc·M ourselves (less aligned with the paper's reported approximation)
        P = Pc_init @ M

    S = (P @ C_tilde.T)  # 2xN
    S1 = S[0, :]
    S2 = S[1, :]

    alpha = (S1.std() + 1e-12) / (S2.std() + 1e-12)  # :contentReference[oaicite:21]{index=21}
    p_hat = S1 - alpha * S2                           # :contentReference[oaicite:22]{index=22}
    p_hat = (p_hat - p_hat.mean()) / (p_hat.std() + 1e-12)
    return p_hat, (S1, S2), alpha, P, uskin


# -----------------------------
# Plotting helpers
# -----------------------------
def plot_time_series(t, series, labels, title, xlabel="Time (s)"):
    plt.figure(figsize=(12, 4))
    for y, lab in zip(series, labels):
        plt.plot(t, y, label=lab)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right")
    plt.tight_layout()


def plot_3d_scatter(C_tilde, z_pbv, P_chrom, title):
    # 3D scatter of C̃n(t) and the PBV direction
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(C_tilde[:, 0], C_tilde[:, 1], C_tilde[:, 2], s=5, alpha=0.35)
    ax.set_xlabel("R̃n")
    ax.set_ylabel("G̃n")
    ax.set_zlabel("B̃n")
    ax.set_title(title)

    # PBV direction line
    # draw line centered at origin (since C̃n is zero-mean-ish)
    L = np.max(np.linalg.norm(C_tilde, axis=1))
    line = np.vstack([-L * z_pbv, L * z_pbv])
    ax.plot(line[:, 0], line[:, 1], line[:, 2], linewidth=3)

    # CHROM plane: defined by rows of P (2 vectors in RGB space)
    # show the two row vectors as arrows from origin
    v1 = P_chrom[0, :]
    v2 = P_chrom[1, :]
    # normalize for display
    v1 = v1 / (np.linalg.norm(v1) + 1e-12) * L
    v2 = v2 / (np.linalg.norm(v2) + 1e-12) * L
    ax.quiver(0, 0, 0, v1[0], v1[1], v1[2], length=1.0, normalize=False)
    ax.quiver(0, 0, 0, v2[0], v2[1], v2[2], length=1.0, normalize=False)

    plt.tight_layout()


# -----------------------------
# Main demo
# -----------------------------
def main():
    fs = 30.0
    T = 20.0
    hr = 78.0

    t, C, p_true, i_true, s_true, upbv = make_synthetic_rgb(fs=fs, T=T, hr_bpm=hr, seed=2)

    # Preprocess like in the paper: temporal normalization then DC removal :contentReference[oaicite:23]{index=23}
    Cn, mu = temporal_normalize(C)
    C_tilde = dc_remove(Cn)

    # Extract
    p_pbv, z_pbv, Sigma = pbv_extract(C_tilde, upbv)
    p_chrom, (S1, S2), alpha, P_chrom, uskin = chrom_extract(C_tilde, use_paper_final_matrix=True)

    # --- Plots (detailed) ---
    # 1) Raw RGB
    plot_time_series(
        t,
        [C[:, 0], C[:, 1], C[:, 2]],
        ["R(t)", "G(t)", "B(t)"],
        "Raw RGB traces (synthetic)"
    )

    # 2) Temporally normalized RGB (Cn)
    plot_time_series(
        t,
        [Cn[:, 0], Cn[:, 1], Cn[:, 2]],
        ["Rn(t)", "Gn(t)", "Bn(t)"],
        "Temporally normalized RGB (Cn = C / mean(C))"
    )

    # 3) DC-removed C̃n
    plot_time_series(
        t,
        [C_tilde[:, 0], C_tilde[:, 1], C_tilde[:, 2]],
        ["R̃n(t)", "G̃n(t)", "B̃n(t)"],
        "DC-removed color variations (C̃n = Cn - 1)"
    )

    # 4) PBV output vs ground truth pulse
    plot_time_series(
        t,
        [p_true, p_pbv],
        ["True pulse p(t)", "PBV p̂(t)"],
        f"PBV pulse estimate (z ∝ Σ̃⁻¹ upbv).  z = {np.round(z_pbv, 3)}"
    )

    # 5) CHROM intermediate signals S1,S2 and final output
    plot_time_series(
        t,
        [S1, S2],
        ["S1(t)", "S2(t)"],
        f"CHROM projected signals S(t)=Pc·M·C̃n(t).  α = std(S1)/std(S2) = {alpha:.3f}"
    )

    plot_time_series(
        t,
        [p_true, p_chrom],
        ["True pulse p(t)", "CHROM p̂(t)"],
        "CHROM pulse estimate p̂(t) = S1(t) - α S2(t)"
    )

    # 6) Compare PBV vs CHROM directly
    plot_time_series(
        t,
        [p_true, p_pbv, p_chrom],
        ["True pulse p(t)", "PBV p̂(t)", "CHROM p̂(t)"],
        "Pulse estimates comparison"
    )

    # 7) 3D view: C̃n(t) cloud + PBV direction + CHROM row-vectors
    plot_3d_scatter(
        C_tilde,
        z_pbv,
        P_chrom,
        "3D view in (R̃n,G̃n,B̃n): points = C̃n(t), thick line = PBV z, arrows = CHROM rows (Pc·M)"
    )

    

    plt.show()


if __name__ == "__main__":
    main()
