"""Generate English-only verification figures and summary JSON for 03_exploratory_cfolded_vfork.

Uses cached E:\\openEMS simulation outputs, results/cfolded_vfork_torcwa_artifact.csv,
and the unit-cell geometry builder in cfolded_vfork_geometry_and_gds.py without
re-running FDTD or overwriting the existing GDSII file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from shapely import affinity

SCRIPT_DIR = Path(__file__).resolve().parent
SUBPROJECT_DIR = SCRIPT_DIR.parent
REPO_ROOT = SUBPROJECT_DIR.parent
RESULTS_DIR = SUBPROJECT_DIR / "results"
COMMON_DIR = REPO_ROOT / "common"
OPENEMS_ROOT = Path(r"E:\openEMS")

for path_entry in (str(COMMON_DIR), str(SCRIPT_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import cfolded_vfork_geometry_and_gds as gds_mod  # noqa: E402

Z0_VAC = 376.73031346177


def compute_lumped_port_dft(
    sim_dir: Path,
    f_hz: np.ndarray,
    feed_r_ohm: float = 500.0,
) -> dict[str, np.ndarray | float]:
    """Compute fine-grid DFT Z_11, |S_1,1|, and resonance metrics from cached port probes."""
    ut = np.loadtxt(sim_dir / "port_ut_1", comments="%")
    it = np.loadtxt(sim_dir / "port_it_1", comments="%")
    t, u, i = ut[:, 0], ut[:, 1], it[:, 1]
    dt = np.gradient(t)

    omega = 2.0 * np.pi * f_hz[:, None]
    exp_kern = np.exp(-1j * omega * t[None, :]) * dt[None, :]
    uf = np.sum(u[None, :] * exp_kern, axis=1)
    if_ = np.sum(i[None, :] * exp_kern, axis=1)

    z11 = uf / if_
    s11 = (z11 - feed_r_ohm) / (z11 + feed_r_ohm)
    s11_mag = np.abs(s11)
    s11_db = 20.0 * np.log10(np.maximum(1e-6, s11_mag))
    abs_power = 1.0 - s11_mag**2

    f_thz = f_hz / 1e12
    re_z = np.real(z11)
    im_z = np.imag(z11)

    idx_dip = int(np.argmin(s11_db))
    idx_zpk = int(np.argmax(re_z))
    idx_abs = int(np.argmax(abs_power))
    above_half = f_thz[abs_power >= 0.5 * abs_power[idx_abs]]
    fwhm_ghz = float((above_half[-1] - above_half[0]) * 1000.0)
    q_factor = float(f_thz[idx_abs] * 1000.0 / fwhm_ghz)

    series_im0 = [
        round(float(f_thz[k]), 3)
        for k in range(1, len(im_z))
        if im_z[k - 1] < 0.0 and im_z[k] >= 0.0 and re_z[k] < 100.0
    ]

    return {
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "abs_power": abs_power,
        "s11_dip_thz": float(f_thz[idx_dip]),
        "s11_dip_db": float(s11_db[idx_dip]),
        "re_z_at_dip_ohm": float(re_z[idx_dip]),
        "re_z_peak_thz": float(f_thz[idx_zpk]),
        "re_z_peak_ohm": float(re_z[idx_zpk]),
        "fwhm_ghz": fwhm_ghz,
        "q_factor": q_factor,
        "series_im0_thz": series_im0,
    }


def compute_waveguide_tem_fft(
    sim_dir: Path,
    sub_eps: float,
    n_fft: int = 8192,
) -> dict[str, np.ndarray]:
    """Compute TEM transmittance T and reflectance R from cached WaveguidePort probes."""
    u1 = np.loadtxt(sim_dir / "port_ut_1", comments="%")
    i1 = np.loadtxt(sim_dir / "port_it_1", comments="%")
    u2 = np.loadtxt(sim_dir / "port_ut_2", comments="%")
    dt = float(u1[1, 0] - u1[0, 0])
    f_thz = np.fft.rfftfreq(n_fft, dt) / 1e12

    U1 = np.fft.rfft(u1[:, 1], n=n_fft)
    I1 = np.fft.rfft(i1[:, 1], n=n_fft)
    U2 = np.fft.rfft(u2[:, 1], n=n_fft)

    U_inc = 0.5 * (U1 - Z0_VAC * I1)
    U_ref = 0.5 * (U1 + Z0_VAC * I1)
    z_sub = Z0_VAC / float(np.sqrt(sub_eps))

    P_inc = (np.abs(U_inc) ** 2) / Z0_VAC
    P_ref = (np.abs(U_ref) ** 2) / Z0_VAC
    P_trn = (np.abs(U2) ** 2) / z_sub

    R = P_ref / np.maximum(1e-30, P_inc)
    T = P_trn / np.maximum(1e-30, P_inc)
    return {"f_thz": f_thz, "T": T, "R": R}


def plot_unit_cell_layout(out_png: Path) -> dict:
    """Render Figure 1: English 3-panel C-folded V-fork geometry verification plot."""
    left_arm, right_arm = gds_mod.build_unit_cell_arms()
    metrics = gds_mod.verify_geometry(left_arm, right_arm)
    period = gds_mod.PERIOD_UM

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # Panel A: Full 44x44 um unit cell
    ax = axes[0]
    ax.set_facecolor("#EDF4FA")
    for arm in (left_arm, right_arm):
        gds_mod._plot_polygon_with_holes(ax, arm, facecolor="#D4AF37", edgecolor="#5A460C", linewidth=1.2)
    half_p = period / 2.0
    ax.plot(
        [-half_p, half_p, half_p, -half_p, -half_p],
        [-half_p, -half_p, half_p, half_p, -half_p],
        "k--",
        lw=1.2,
    )
    ax.set_xlim(-25, 25)
    ax.set_ylim(-25, 25)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(
        f"A) Verified Unit Cell (44 × 44 µm)\n"
        f"Footprint: {metrics['footprint_width_um']:.1f} × {metrics['footprint_height_um']:.1f} µm | "
        f"Fill: {metrics['fill_factor_pct']:.2f}%",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle=":")

    # Panel B: 80 nm nanogap zoom
    ax = axes[1]
    ax.set_facecolor("#EDF4FA")
    for arm in (left_arm, right_arm):
        gds_mod._plot_polygon_with_holes(ax, arm, facecolor="#D4AF37", edgecolor="#5A460C", linewidth=1.4)
    ax.annotate("", xy=(-0.04, 0.0), xytext=(0.04, 0.0), arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8))
    ax.text(
        0.0,
        0.22,
        f"Gap = {metrics['nanogap_um'] * 1000:.0f} nm\nTip = {gds_mod.TIP_WIDTH_UM:.2f} µm",
        color="crimson",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.7, 0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("B) Central 80 nm Nanogap Zoom", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle=":")

    # Panel C: 3x3 periodic preview
    ax = axes[2]
    ax.set_facecolor("#EDF4FA")
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            dx, dy = ix * period, iy * period
            for arm in (left_arm, right_arm):
                shifted = affinity.translate(arm, xoff=dx, yoff=dy)
                gds_mod._plot_polygon_with_holes(ax, shifted, facecolor="#D4AF37", edgecolor="#5A460C", linewidth=0.7)
    ax.set_xlim(-68, 68)
    ax.set_ylim(-68, 68)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(
        f"C) 3 × 3 Periodic Array Preview\n"
        f"f_Wood = {metrics['rayleigh_wood_thz']:.3f} THz | Bridge: {metrics['hole_to_hole_bridge_um']:.4f} µm",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle=":")

    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return metrics


def plot_2d_vs_3d_200nm_au(out_png: Path) -> dict:
    """Render Figure 2: 2D ConductingSheet vs. 3D 200 nm Au_Bulk FDTD comparison."""
    f_hz = np.linspace(0.5e12, 3.5e12, 1501)  # df = 2 GHz
    c2_n10 = compute_lumped_port_dft(OPENEMS_ROOT / "run_cvfork_lossy_n10", f_hz)
    c3_n10 = compute_lumped_port_dft(OPENEMS_ROOT / "run_s1_c3d_n10", f_hz)
    c3_n15 = compute_lumped_port_dft(OPENEMS_ROOT / "run_s1_c3d_n15", f_hz)

    dip_2d = round(float(c2_n10["s11_dip_thz"]), 2)
    dip_3d_n10 = round(float(c3_n10["s11_dip_thz"]), 2)
    dip_3d_n15 = round(float(c3_n15["s11_dip_thz"]), 2)
    sens_rounded = round((dip_3d_n10 - dip_3d_n15) / 0.5 * 1000.0, 1)
    sens_exact = round((float(c3_n10["s11_dip_thz"]) - float(c3_n15["s11_dip_thz"])) / 0.5 * 1000.0, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)
    fig.patch.set_facecolor("white")

    ax1.plot(
        c2_n10["f_thz"],
        c2_n10["re_z"],
        "--",
        lw=1.9,
        color="#1B4F72",
        label=f"2D ConductingSheet (peak {c2_n10['re_z_peak_thz']:.2f} THz, {c2_n10['re_z_peak_ohm']:.0f} Ω)",
    )
    ax1.plot(
        c3_n10["f_thz"],
        c3_n10["re_z"],
        "-",
        lw=2.1,
        color="#D35400",
        label=f"3D 200 nm Au_Bulk + 3D Port (peak {c3_n10['re_z_peak_thz']:.2f} THz, {c3_n10['re_z_peak_ohm']:.0f} Ω)",
    )
    ax1.set_title(r"C-Folded V-Fork: 2D Sheet vs. 3D 200 nm Au_Bulk $\mathrm{Re}(Z_{1,1})$", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frequency (THz)")
    ax1.set_ylabel(r"Input Resistance $\mathrm{Re}(Z_{1,1})$ (Ω)")
    ax1.set_xlim(0.5, 3.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.4)

    ax2.plot(
        c2_n10["f_thz"],
        c2_n10["s11_db"],
        "--",
        lw=1.8,
        color="#1B4F72",
        label=f"2D Sheet n=1.0 ({dip_2d:.2f} THz, {c2_n10['s11_dip_db']:.2f} dB, Q≈{c2_n10['q_factor']:.2f})",
    )
    ax2.plot(
        c3_n10["f_thz"],
        c3_n10["s11_db"],
        "-",
        lw=2.1,
        color="#D35400",
        label=f"3D 200 nm Au n=1.0 ({dip_3d_n10:.2f} THz, {c3_n10['s11_dip_db']:.2f} dB)",
    )
    ax2.plot(
        c3_n15["f_thz"],
        c3_n15["s11_db"],
        ":",
        lw=2.2,
        color="#117864",
        label=f"3D 200 nm Au n=1.5 ({dip_3d_n15:.2f} THz, {sens_rounded:.1f} GHz/RIU)",
    )
    ax2.set_title(
        f"3D Face Port $|S_{{1,1}}|$ & 13 µm Analyte Redshift ({sens_rounded:.1f} GHz/RIU)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel(r"Reflection Coefficient $|S_{1,1}|$ (dB)")
    ax2.set_xlim(0.5, 3.5)
    ax2.set_ylim(-11.8, 0.6)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="center left", fontsize=8.3, framealpha=0.94)

    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    return {
        "dft_points": len(f_hz),
        "df_ghz": 2.0,
        "2d_conducting_sheet_n10": {
            "s11_dip_thz_exact": round(float(c2_n10["s11_dip_thz"]), 3),
            "s11_dip_thz": dip_2d,
            "s11_dip_db": round(float(c2_n10["s11_dip_db"]), 2),
            "re_z_peak_thz": round(float(c2_n10["re_z_peak_thz"]), 3),
            "re_z_peak_ohm": round(float(c2_n10["re_z_peak_ohm"]), 1),
            "fwhm_ghz": round(float(c2_n10["fwhm_ghz"]), 1),
            "q_factor": round(float(c2_n10["q_factor"]), 2),
            "series_im0_thz": c2_n10["series_im0_thz"],
        },
        "3d_200nm_au_n10": {
            "s11_dip_thz_exact": round(float(c3_n10["s11_dip_thz"]), 3),
            "s11_dip_thz": dip_3d_n10,
            "s11_dip_db": round(float(c3_n10["s11_dip_db"]), 2),
            "re_z_peak_thz": round(float(c3_n10["re_z_peak_thz"]), 3),
            "re_z_peak_ohm": round(float(c3_n10["re_z_peak_ohm"]), 1),
            "fwhm_ghz": round(float(c3_n10["fwhm_ghz"]), 1),
            "q_factor": round(float(c3_n10["q_factor"]), 2),
            "series_im0_thz": c3_n10["series_im0_thz"],
        },
        "3d_200nm_au_n15_13um": {
            "s11_dip_thz_exact": round(float(c3_n15["s11_dip_thz"]), 3),
            "s11_dip_thz": dip_3d_n15,
            "s11_dip_db": round(float(c3_n15["s11_dip_db"]), 2),
            "re_z_peak_thz": round(float(c3_n15["re_z_peak_thz"]), 3),
            "re_z_peak_ohm": round(float(c3_n15["re_z_peak_ohm"]), 1),
            "fwhm_ghz": round(float(c3_n15["fwhm_ghz"]), 1),
            "q_factor": round(float(c3_n15["q_factor"]), 2),
            "sensitivity_rounded_ghz_per_riu": sens_rounded,
            "sensitivity_exact_ghz_per_riu": sens_exact,
        },
    }


def plot_tem_calibration_and_rcwa_artifact(out_png: Path) -> dict:
    """Render Figure 3: WaveguidePort TEM FDTD calibration vs. torcwa artifact & SIE 2025."""
    f_grid = np.linspace(0.60, 3.60, 151)

    q_ref = compute_waveguide_tem_fft(OPENEMS_ROOT / "run_wg_qref", sub_eps=3.81)
    c_10 = compute_waveguide_tem_fft(OPENEMS_ROOT / "run_wg_c10", sub_eps=3.81)
    c_15 = compute_waveguide_tem_fft(OPENEMS_ROOT / "run_wg_c15", sub_eps=3.81)

    Tq_abs = np.interp(f_grid, q_ref["f_thz"], q_ref["T"])
    Rq_abs = np.interp(f_grid, q_ref["f_thz"], q_ref["R"])
    Tc10_abs = np.interp(f_grid, c_10["f_thz"], c_10["T"])
    Tc15_abs = np.interp(f_grid, c_15["f_thz"], c_15["T"])
    Tc10_norm = Tc10_abs / np.maximum(1e-6, Tq_abs)
    Tc15_norm = Tc15_abs / np.maximum(1e-6, Tq_abs)

    si_ref = compute_waveguide_tem_fft(OPENEMS_ROOT / "run_wg_siref", sub_eps=11.68)
    s_10 = compute_waveguide_tem_fft(OPENEMS_ROOT / "run_wg_s10", sub_eps=11.68)

    Tsi_abs = np.interp(f_grid, si_ref["f_thz"], si_ref["T"])
    Rsi_abs = np.interp(f_grid, si_ref["f_thz"], si_ref["R"])
    Ts10_abs = np.interp(f_grid, s_10["f_thz"], s_10["T"])
    Rs10_abs = np.interp(f_grid, s_10["f_thz"], s_10["R"])
    Ts10_norm = Ts10_abs / np.maximum(1e-6, Tsi_abs)

    m_c = (f_grid >= 0.8) & (f_grid <= 3.2)
    dip_c10_abs = float(f_grid[m_c][int(np.argmin(Tc10_abs[m_c]))])
    dip_c10 = float(f_grid[m_c][int(np.argmin(Tc10_norm[m_c]))])
    dip_c15 = float(f_grid[m_c][int(np.argmin(Tc15_norm[m_c]))])
    sens_tem = round((dip_c10 - dip_c15) / 0.5 * 1000.0, 1)

    m_s = (f_grid >= 0.8) & (f_grid <= 3.4)
    dip_sie_t = float(f_grid[m_s][int(np.argmin(Ts10_norm[m_s]))])
    peak_sie_r = float(f_grid[m_s][int(np.argmax(Rs10_abs[m_s]))])

    rcwa_data = np.genfromtxt(RESULTS_DIR / "cfolded_vfork_torcwa_artifact.csv", delimiter=",", names=True)
    i_rcwa_min = int(np.argmin(rcwa_data["T_norm_air_Ex"]))
    f_rcwa_min = float(rcwa_data["freq_thz"][i_rcwa_min])

    t_quartz_theory = float(4.0 * 1.0 * np.sqrt(3.81) / ((1.0 + np.sqrt(3.81)) ** 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.2), constrained_layout=True)
    fig.patch.set_facecolor("white")

    ax1.plot(
        f_grid,
        Tq_abs,
        ":",
        lw=1.7,
        color="gray",
        label=f"Blank Quartz TEM Ref (T = {np.mean(Tq_abs):.3f}, Theory = {t_quartz_theory:.3f})",
    )
    ax1.plot(
        f_grid,
        Tc10_abs,
        "-",
        lw=2.0,
        color="#1B4F72",
        label="Portless FDTD T_abs (n=1.0)",
    )
    ax1.plot(
        f_grid,
        Tc10_norm,
        "--",
        lw=2.1,
        color="#D35400",
        label=f"Chip-Calibrated T_ant / T_Quartz n=1.0 ({dip_c10:.2f} THz)",
    )
    ax1.plot(
        f_grid,
        Tc15_norm,
        "-.",
        lw=1.9,
        color="#117864",
        label=f"Chip-Calibrated n=1.5 ({dip_c15:.2f} THz, {sens_tem:.1f} GHz/RIU)",
    )
    ax1.plot(
        rcwa_data["freq_thz"],
        rcwa_data["T_norm_air_Ex"],
        "o",
        ms=3.3,
        alpha=0.72,
        color="#8E44AD",
        label=f"torcwa ord=9 ({f_rcwa_min:.2f} THz: Fourier gap-bridging artifact)",
    )
    ax1.set_title("C-Folded WaveguidePort TEM FDTD vs. torcwa Artifact", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frequency (THz)")
    ax1.set_ylabel(r"Transmittance $T$ / $T_{\mathrm{norm}}$")
    ax1.set_xlim(0.5, 3.6)
    ax1.set_ylim(0.0, 1.12)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.1, framealpha=0.95)

    ax2.plot(
        f_grid,
        Tsi_abs,
        ":",
        lw=1.6,
        color="gray",
        label=f"Blank Si Ref (T = {np.mean(Tsi_abs):.3f}, R = {np.mean(Rsi_abs):.3f})",
    )
    ax2.plot(
        f_grid,
        Ts10_abs,
        "-",
        lw=2.0,
        color="#1B4F72",
        label="SIE 2025 T_abs",
    )
    ax2.plot(
        f_grid,
        Ts10_norm,
        "--",
        lw=2.0,
        color="#D35400",
        label=f"SIE 2025 T_ant / T_Si ({dip_sie_t:.2f} THz)",
    )
    ax2.plot(
        f_grid,
        Rs10_abs,
        "-.",
        lw=1.9,
        color="#C0392B",
        label=f"SIE 2025 R_abs ({peak_sie_r:.2f} THz peak)",
    )
    ax2.axvline(1.6, color="black", ls=":", lw=1.2, label="Poster / Thesis 1.6 THz Target")
    ax2.set_title(
        "SIE 2025 WaveguidePort TEM FDTD (60 nm Gap Resolved, Semi-Infinite Si)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel(r"Transmittance $T$ & Reflectance $R$")
    ax2.set_xlim(0.6, 3.6)
    ax2.set_ylim(0.0, 1.12)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.1, framealpha=0.95)

    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    return {
        "method": "openEMS_WaveguidePort_TEM_PEC_PMC",
        "n_fft": 8192,
        "blank_quartz_T_mean": round(float(np.mean(Tq_abs)), 4),
        "blank_quartz_R_mean": round(float(np.mean(Rq_abs)), 4),
        "blank_quartz_T_theory": round(t_quartz_theory, 4),
        "cvfork_Tabs_dip_n10_thz": round(dip_c10_abs, 3),
        "cvfork_Tnorm_dip_n10_thz": round(dip_c10, 3),
        "cvfork_Tnorm_min_n10": round(float(np.min(Tc10_norm[m_c])), 4),
        "cvfork_Tnorm_dip_n15_thz": round(dip_c15, 3),
        "cvfork_Tnorm_min_n15": round(float(np.min(Tc15_norm[m_c])), 4),
        "cvfork_tem_sensitivity_ghz_per_riu": sens_tem,
        "torcwa_ord9_artifact_dip_thz": round(f_rcwa_min, 3),
        "torcwa_ord9_T_norm_min": round(float(rcwa_data["T_norm_air_Ex"][i_rcwa_min]), 4),
        "blank_si_T_mean": round(float(np.mean(Tsi_abs)), 4),
        "blank_si_R_mean": round(float(np.mean(Rsi_abs)), 4),
        "sie2025_Tnorm_dip_thz": round(dip_sie_t, 3),
        "sie2025_Tnorm_min": round(float(np.min(Ts10_norm[m_s])), 4),
        "sie2025_Rabs_peak_thz": round(peak_sie_r, 3),
        "sie2025_Rabs_peak": round(float(np.max(Rs10_abs[m_s])), 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig1_path = RESULTS_DIR / "cfolded_vfork_unit_cell_layout.png"
    fig2_path = RESULTS_DIR / "cfolded_vfork_2d_vs_3d_200nm_au.png"
    fig3_path = RESULTS_DIR / "portless_tem_calibration_and_rcwa_artifact.png"

    geom_metrics = plot_unit_cell_layout(fig1_path)
    fdtd_2d_3d_metrics = plot_2d_vs_3d_200nm_au(fig2_path)
    tem_vs_rcwa_metrics = plot_tem_calibration_and_rcwa_artifact(fig3_path)

    # Calculate Figure of Merit (FoM = Sensitivity / FWHM) to quantify broad-linewidth limitation
    fwhm_2d = fdtd_2d_3d_metrics["2d_conducting_sheet_n10"]["fwhm_ghz"]
    fwhm_3d = fdtd_2d_3d_metrics["3d_200nm_au_n10"]["fwhm_ghz"]
    sens_3d = fdtd_2d_3d_metrics["3d_200nm_au_n15_13um"]["sensitivity_rounded_ghz_per_riu"]

    summary = {
        "design_role": "Exploratory Quartz/EBL Methodology Testbench (Not a 1.6 THz Clinical Candidate)",
        "target_benchmark_thz": 1.6,
        "geometry_and_substrate": {
            "period_um": gds_mod.PERIOD_UM,
            "substrate": "Fused Quartz",
            "substrate_eps_r": gds_mod.SUBSTRATE_EPS,
            "substrate_thickness_um": gds_mod.SUBSTRATE_THICKNESS_UM,
            "au_thickness_nm": int(round(gds_mod.AU_THICKNESS_UM * 1000)),
            "gds_file": "results/cfolded_vfork_44um_polifab_3x3mm.gds",
            "array_grid": "68x68",
            "total_antennas": 4624,
            **geom_metrics,
        },
        "fdtd_2d_vs_3d_200nm_au": fdtd_2d_3d_metrics,
        "waveguide_port_tem_vs_torcwa_artifact": tem_vs_rcwa_metrics,
        "verified_limitations": {
            "missed_1_6_thz_target": (
                "Lower permittivity of Fused Quartz (eps_r=3.81 vs. Si eps_r=11.68) combined with a compact "
                "33.86 um C-folded path length places the fundamental resonance at 2.46 THz (2D sheet), "
                "2.50 THz (3D 200 nm Au), and 2.58 THz (TEM periodic), ~0.86-0.98 THz above the 1.6 THz target."
            ),
            "broad_q_and_low_fom": {
                "2d_sheet_q_factor": fdtd_2d_3d_metrics["2d_conducting_sheet_n10"]["q_factor"],
                "2d_sheet_fwhm_ghz": fwhm_2d,
                "3d_200nm_au_q_factor": fdtd_2d_3d_metrics["3d_200nm_au_n10"]["q_factor"],
                "3d_200nm_au_fwhm_ghz": fwhm_3d,
                "fom_3d_per_riu": round(sens_3d / fwhm_3d, 3),
                "note": "Q ≈ 3.06 (FWHM = 804 GHz) yields FoM < 0.7 RIU^-1, too broad for trace clinical sensing.",
            },
            "torcwa_fourier_gap_bridging_artifact": (
                "torcwa RCWA at order [9,9] over a 44 um period has ~4.9 um spatial harmonic cutoff, "
                "smearing across the 80 nm nanogap and creating an unphysical bridged-gap dip at 1.12 THz."
            ),
        },
        "generated_figures": [
            f"results/{fig1_path.name}",
            f"results/{fig2_path.name}",
            f"results/{fig3_path.name}",
        ],
    }

    summary_path = RESULTS_DIR / "cfolded_vfork_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {fig1_path.name}, {fig2_path.name}, {fig3_path.name}, and {summary_path.name}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
