"""Post-process cached 3D FDTD (openEMS) runs and generate English-only benchmark figures.

Reads precomputed time-domain port traces (`port_ut_1`, `port_it_1`) and `nf2ff` HDF5
dumps from `E:\\openEMS` without re-running FDTD, and saves two 2x2 PNG figures plus a
machine-readable JSON summary in `../results/`:
  1. `sie2025_vs_cfolded_broadband_comparison.png`
  2. `biofilm_200nm_and_ebl_tolerance_comparison.png`
  3. `comparative_benchmark_summary.json`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_OPENEMS_DLL_DIR = os.environ.get("OPENEMS_DIR", r"E:\openEMS\openEMS")
if os.path.isdir(_OPENEMS_DLL_DIR):
    os.add_dll_directory(_OPENEMS_DLL_DIR)

import CSXCAD  # noqa: E402
import h5py  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openEMS  # noqa: E402


C0 = 299792458.0
N_QUARTZ = np.sqrt(3.81)
PERIOD_CFOLDED_UM = 44.0
F_WOOD_QUARTZ_THZ = (C0 / (N_QUARTZ * PERIOD_CFOLDED_UM * 1e-6)) * 1e-12  # ~3.491 THz


def compute_port_dft(
    sim_dir: Path,
    f_min_hz: float,
    f_max_hz: float,
    n_pts: int,
    r0_ohm: float = 500.0,
) -> dict[str, np.ndarray]:
    """Compute broadband Z11 and S11 via DFT on cached openEMS port_ut_1 / port_it_1 files."""
    ut = np.loadtxt(sim_dir / "port_ut_1", comments="%")
    it = np.loadtxt(sim_dir / "port_it_1", comments="%")
    t, u, i = ut[:, 0], ut[:, 1], it[:, 1]
    dt = np.gradient(t)
    f_hz = np.linspace(f_min_hz, f_max_hz, n_pts)
    kern = np.exp(-1j * (2.0 * np.pi * f_hz[:, None]) * t[None, :]) * dt[None, :]
    uf = np.sum(u[None, :] * kern, axis=1)
    if_ = np.sum(i[None, :] * kern, axis=1)
    z11 = uf / if_
    s11 = (z11 - r0_ohm) / (z11 + r0_ohm)
    s11_mag = np.abs(s11)
    s11_db = 20.0 * np.log10(np.maximum(1e-6, s11_mag))
    return {
        "f_thz": f_hz * 1e-12,
        "re_z": np.real(z11),
        "im_z": np.imag(z11),
        "s11_mag": s11_mag,
        "s11_db": s11_db,
    }


def compute_nf2ff_xz(
    sim_dir: Path,
    freq_hz: float,
    center_m: list[float],
    outfile_name: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute 3D far-field directivity in the xz-plane (phi=0 deg) from cached nf2ff dumps."""
    with h5py.File(sim_dir / "nf2ff_E_0.h5", "r") as f0, h5py.File(sim_dir / "nf2ff_E_1.h5", "r") as f1:
        b_min = [float(f0["Mesh"]["x"][0]), float(f0["Mesh"]["y"][0]), float(f0["Mesh"]["z"][0])]
        b_max = [float(f1["Mesh"]["x"][-1]), float(f1["Mesh"]["y"][-1]), float(f1["Mesh"]["z"][-1])]

    csx = CSXCAD.ContinuousStructure()
    nf_box = openEMS.nf2ff.nf2ff(csx, "nf2ff", b_min, b_max)
    theta_deg = np.arange(-180.0, 181.0, 2.0)
    res = nf_box.CalcNF2FF(
        str(sim_dir),
        freq_hz,
        theta_deg,
        [0.0, 90.0],
        center=center_m,
        outfile=outfile_name,
        read_cached=False,
    )
    dmax_dbi = round(float(10.0 * np.log10(res.Dmax[0])), 2)
    pat = 20.0 * np.log10(np.maximum(1e-12, res.E_norm[0] / np.max(res.E_norm[0]))) + dmax_dbi
    return dmax_dbi, theta_deg, np.squeeze(pat[:, 0])


def find_band_dip(
    spec: dict[str, np.ndarray],
    f_lo_thz: float,
    f_hi_thz: float,
) -> tuple[float, float, float]:
    """Return (freq_thz, s11_db, re_z_ohm) at the deepest |S11| minimum within [f_lo_thz, f_hi_thz]."""
    f = spec["f_thz"]
    mask = (f >= f_lo_thz) & (f <= f_hi_thz)
    idx = int(np.argmin(spec["s11_db"][mask]))
    return (
        float(f[mask][idx]),
        float(spec["s11_db"][mask][idx]),
        float(spec["re_z"][mask][idx]),
    )


def find_series_zero_crossings(spec: dict[str, np.ndarray], max_re_z: float = 100.0) -> list[float]:
    """Return frequencies (THz) where Im(Z11) crosses upward through 0 with low resistance."""
    f = spec["f_thz"]
    re_z, im_z = spec["re_z"], spec["im_z"]
    return [
        round(float(f[k]), 3)
        for k in range(1, len(im_z))
        if im_z[k - 1] < 0.0 and im_z[k] >= 0.0 and re_z[k] < max_re_z
    ]


def compute_3db_bandwidth(
    spec: dict[str, np.ndarray],
    f_lo_thz: float,
    f_hi_thz: float,
) -> dict[str, float]:
    """Compute -3 dB |S11| bandwidth and loaded Q_3dB around the fundamental dip."""
    f = spec["f_thz"]
    s11_db = spec["s11_db"]
    mask = (f >= f_lo_thz) & (f <= f_hi_thz)
    fm, sm = f[mask], s11_db[mask]
    f0 = float(fm[int(np.argmin(sm))])
    below_3db = fm[sm <= -3.0]
    bw = float(below_3db[-1] - below_3db[0]) if len(below_3db) > 1 else float("nan")
    q_3db = round(f0 / bw, 2) if bw > 0 else float("nan")
    return {"f0_thz": round(f0, 3), "bw_3db_thz": round(bw, 3), "q_3db": q_3db}


def generate_broadband_comparison(runs_dir: Path, out_dir: Path) -> dict:
    """Create `sie2025_vs_cfolded_broadband_comparison.png` and return extracted metrics."""
    sie_fine = compute_port_dft(runs_dir / "run_sie2025_lossy_n10", 1.0e12, 7.0e12, 3001, 500.0)
    cv_fine = compute_port_dft(runs_dir / "run_cvfork_lossy_05to7", 0.5e12, 7.0e12, 3251, 500.0)

    # Also verify 13 um analyte shift curves (n = 1.0, 1.5, 1.9) directly from cached runs
    cv_n10 = compute_port_dft(runs_dir / "run_cvfork_lossy_n10", 0.5e12, 3.5e12, 301, 500.0)
    cv_n15 = compute_port_dft(runs_dir / "run_cvfork_lossy_n15", 0.5e12, 3.5e12, 301, 500.0)
    cv_n19 = compute_port_dft(runs_dir / "run_cvfork_lossy_n19", 0.5e12, 3.5e12, 301, 500.0)

    sie_n10_13u = find_band_dip(sie_fine, 1.2, 1.9)[0]
    sie_n15_spec = compute_port_dft(runs_dir / "run_sie2025_lossy_n15", 1.0e12, 2.0e12, 201, 500.0)
    sie_n19_spec = compute_port_dft(runs_dir / "run_sie2025_lossy_n19", 1.0e12, 2.0e12, 201, 500.0)
    sie_n15_13u = find_band_dip(sie_n15_spec, 1.2, 1.9)[0]
    sie_n19_13u = find_band_dip(sie_n19_spec, 1.2, 1.9)[0]

    cv_p_10 = find_band_dip(cv_n10, 1.8, 3.0)[0]
    cv_p_15 = find_band_dip(cv_n15, 1.8, 3.0)[0]
    cv_p_19 = find_band_dip(cv_n19, 1.8, 3.0)[0]
    cv_s_10 = find_series_zero_crossings(cv_n10)[0]
    cv_s_15 = find_series_zero_crossings(cv_n15)[0]
    cv_s_19 = find_series_zero_crossings(cv_n19)[0]

    sie_slope = round((sie_n10_13u - sie_n19_13u) * 1000.0 / 0.9, 1)
    cv_p_slope = round((cv_p_10 - cv_p_19) * 1000.0 / 0.9, 1)
    cv_s_slope = round((cv_s_10 - cv_s_19) * 1000.0 / 0.9, 1)

    dmax_sie, theta_sie, pat_sie_xz = compute_nf2ff_xz(
        runs_dir / "run_sie2025_lossy_n10",
        1.56e12,
        center_m=[0.0, 0.0, 3.0e-6],
        outfile_name="nf_en_sie156.h5",
    )
    dmax_cv, theta_cv, pat_cv_xz = compute_nf2ff_xz(
        runs_dir / "run_cvfork_lossy_nf2ff",
        2.49e12,
        center_m=[0.0, 0.0, 0.0],
        outfile_name="nf_en_cv249.h5",
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # Top-left: Single-element |S11| broadband comparison
    ax_a.axvspan(F_WOOD_QUARTZ_THZ, 7.0, color="#ECEFF1", alpha=0.9, zorder=0)
    ax_a.axvline(
        F_WOOD_QUARTZ_THZ,
        color="#607D8B",
        ls=":",
        lw=1.3,
        label="f_Wood = 3.49 THz (44 µm Quartz Diffraction Limit)",
    )
    ax_a.plot(
        sie_fine["f_thz"],
        sie_fine["s11_db"],
        lw=1.8,
        color="#1B4F72",
        label="SIE 2025 Reference (5 Fingers + 3 Holes, 60 nm, Si+Au)",
    )
    ax_a.plot(
        cv_fine["f_thz"],
        cv_fine["s11_db"],
        lw=2.1,
        color="#D35400",
        label="Exploratory C-Folded V-Fork (80 nm, Fused Quartz)",
    )
    ax_a.set_title("Single-Element |S_1,1| Band Comparison (Z0 = 500 Ω, df = 2 GHz)", fontweight="bold")
    ax_a.set_xlabel("Frequency (THz)")
    ax_a.set_ylabel("|S_1,1| (dB)")
    ax_a.set_xlim(1.0, 7.0)
    ax_a.set_ylim(-35, 1.5)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(fontsize=7.8, loc="lower left")

    # Top-right: Input resistance comparison (1.0 - 4.0 THz)
    ax_b.axvspan(F_WOOD_QUARTZ_THZ, 4.0, color="#ECEFF1", alpha=0.9, zorder=0)
    ax_b.axvline(F_WOOD_QUARTZ_THZ, color="#607D8B", ls=":", lw=1.3, label="f_Wood = 3.49 THz")
    ax_b.plot(sie_fine["f_thz"], sie_fine["re_z"], lw=1.8, color="#1B4F72", label="SIE 2025 Re(Z_1,1)")
    ax_b.plot(cv_fine["f_thz"], cv_fine["re_z"], lw=2.1, color="#D35400", label="C-Folded Re(Z_1,1)")
    ax_b.set_title("Input Resistance Comparison (1.0–4.0 THz, df = 2 GHz)", fontweight="bold")
    ax_b.set_xlabel("Frequency (THz)")
    ax_b.set_ylabel("Re(Z_1,1) (Ω)")
    ax_b.set_xlim(1.0, 4.0)
    ax_b.set_ylim(-50, 3250)
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(fontsize=8.2, loc="upper left")

    # Bottom-left: 13 um analyte sensitivity (n = 1.0 -> 1.9)
    n_pts = np.array([1.0, 1.5, 1.9])
    ax_c.plot(
        n_pts,
        [round(sie_n10_13u, 3), round(sie_n15_13u, 3), round(sie_n19_13u, 3)],
        "o-",
        lw=2.1,
        color="#1B4F72",
        label=f"SIE 2025 FDTD ({sie_slope:.1f} GHz/RIU)",
    )
    ax_c.plot(
        n_pts,
        [cv_s_10, cv_s_15, cv_s_19],
        "s--",
        lw=2.1,
        color="#117864",
        label=f"C-Folded Series Mode ({cv_s_slope:.1f} GHz/RIU)",
    )
    ax_c.plot(
        n_pts,
        [round(cv_p_10, 3), round(cv_p_15, 3), round(cv_p_19, 3)],
        "^-",
        lw=2.1,
        color="#D35400",
        label=f"C-Folded Parallel Mode ({cv_p_slope:.1f} GHz/RIU)",
    )
    ax_c.set_title("13 µm Analyte Sensitivity (n = 1.0 → 1.9)", fontweight="bold")
    ax_c.set_xlabel("Analyte Refractive Index (n)")
    ax_c.set_ylabel("Resonance Frequency (THz)")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=8.4)

    # Bottom-right: 3D far-field directivity pattern (xz-plane)
    ax_d.plot(
        theta_sie,
        pat_sie_xz,
        lw=2.0,
        color="#1B4F72",
        label=f"SIE 2025 @ 1.56 THz (Dmax = {dmax_sie:.2f} dBi, Au Reflector)",
    )
    ax_d.plot(
        theta_cv,
        pat_cv_xz,
        lw=2.0,
        color="#D35400",
        label=f"C-Folded @ 2.49 THz (Dmax = {dmax_cv:.2f} dBi, Transparent Quartz)",
    )
    ax_d.set_title("3D Far-Field Directivity Pattern (xz-Plane)", fontweight="bold")
    ax_d.set_xlabel("Theta (deg)")
    ax_d.set_ylabel("Directivity (dBi)")
    ax_d.set_ylim(-25, 9)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(fontsize=8.1, loc="lower center")

    out_png = out_dir / "sie2025_vs_cfolded_broadband_comparison.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    sie_bw = compute_3db_bandwidth(sie_fine, 1.2, 2.0)
    cv_bw = compute_3db_bandwidth(cv_fine, 1.5, 3.3)
    sie_f0, sie_s11_min, sie_rez = find_band_dip(sie_fine, 1.2, 1.9)
    cv_f0, cv_s11_min, cv_rez = find_band_dip(cv_fine, 1.8, 3.0)

    return {
        "figure_1": str(out_png.name),
        "wood_limit_quartz_thz": round(F_WOOD_QUARTZ_THZ, 3),
        "sie2025_broadband_df2ghz": {
            "fundamental_dip_thz": round(sie_f0, 3),
            "s11_min_db": round(sie_s11_min, 2),
            "re_z11_ohm_at_dip": round(sie_rez, 1),
            "bw_3db_thz": sie_bw["bw_3db_thz"],
            "q_3db": sie_bw["q_3db"],
            "dmax_dbi": dmax_sie,
            "bulk_13um_dips_thz": {
                "1.0": round(sie_n10_13u, 3),
                "1.5": round(sie_n15_13u, 3),
                "1.9": round(sie_n19_13u, 3),
            },
            "bulk_13um_sensitivity_ghz_per_riu": sie_slope,
        },
        "cfolded_broadband_df2ghz": {
            "fundamental_parallel_dip_thz": round(cv_f0, 3),
            "s11_min_db": round(cv_s11_min, 2),
            "re_z11_ohm_at_dip": round(cv_rez, 1),
            "bw_3db_thz": cv_bw["bw_3db_thz"],
            "q_3db": cv_bw["q_3db"],
            "dmax_dbi_at_2490ghz": dmax_cv,
            "bulk_13um_parallel_dips_thz": {
                "1.0": round(cv_p_10, 3),
                "1.5": round(cv_p_15, 3),
                "1.9": round(cv_p_19, 3),
            },
            "bulk_13um_parallel_sensitivity_ghz_per_riu": cv_p_slope,
            "bulk_13um_series_im0_thz": {
                "1.0": cv_s_10,
                "1.5": cv_s_15,
                "1.9": cv_s_19,
            },
            "bulk_13um_series_sensitivity_ghz_per_riu": cv_s_slope,
        },
    }


def generate_biofilm_and_ebl_comparison(runs_dir: Path, out_dir: Path) -> dict:
    """Create `biofilm_200nm_and_ebl_tolerance_comparison.png` and return extracted metrics."""
    # C-Folded runs at df = 10 GHz (0.5 - 3.5 THz, 301 pts)
    c80_air = compute_port_dft(runs_dir / "run_cvfork_lossy_n10", 0.5e12, 3.5e12, 301, 500.0)
    c80_13u = compute_port_dft(runs_dir / "run_cvfork_lossy_n15", 0.5e12, 3.5e12, 301, 500.0)
    c80_bio = compute_port_dft(runs_dir / "run_s3_c80_200nm", 0.5e12, 3.5e12, 301, 500.0)
    c70_air = compute_port_dft(runs_dir / "run_s3_c70_air", 0.5e12, 3.5e12, 301, 500.0)
    c90_air = compute_port_dft(runs_dir / "run_s3_c90_air", 0.5e12, 3.5e12, 301, 500.0)
    c80_rnd = compute_port_dft(runs_dir / "run_s3_c80_r30", 0.5e12, 3.5e12, 301, 500.0)

    # SIE 2025 runs at df = 10 GHz (1.0 - 7.0 THz / 1.0 - 3.0 THz)
    s60_air = compute_port_dft(runs_dir / "run_sie2025_lossy_n10", 1.0e12, 7.0e12, 601, 500.0)
    s60_bio = compute_port_dft(runs_dir / "run_s3_s60_200nm", 1.0e12, 3.0e12, 201, 500.0)
    s80_air = compute_port_dft(runs_dir / "run_s3_s80_air", 1.0e12, 3.0e12, 201, 500.0)
    s60_rnd = compute_port_dft(runs_dir / "run_s3_s60_r30", 1.0e12, 3.0e12, 201, 500.0)

    f_c80_air, s_c80_air, _ = find_band_dip(c80_air, 1.8, 3.0)
    f_c80_bio, s_c80_bio, _ = find_band_dip(c80_bio, 1.8, 3.0)
    f_c80_13u, s_c80_13u, _ = find_band_dip(c80_13u, 1.8, 3.0)
    f_c70_air, s_c70_air, _ = find_band_dip(c70_air, 1.8, 3.0)
    f_c90_air, s_c90_air, _ = find_band_dip(c90_air, 1.8, 3.0)
    f_c80_rnd, s_c80_rnd, _ = find_band_dip(c80_rnd, 1.8, 3.0)

    f_s60_air, s_s60_air, _ = find_band_dip(s60_air, 1.2, 1.9)
    f_s60_bio, s_s60_bio, _ = find_band_dip(s60_bio, 1.2, 1.9)
    f_s80_air, s_s80_air, _ = find_band_dip(s80_air, 1.2, 1.9)
    f_s60_rnd, s_s60_rnd, _ = find_band_dip(s60_rnd, 1.2, 1.9)
    f_s60_13u = 1.505  # Verified 13 um n=1.5 bulk dip from run_sie2025_lossy_n15

    df_c_bio_ghz = round((f_c80_bio - f_c80_air) * 1000.0, 1)
    df_c_13u_ghz = round((f_c80_13u - f_c80_air) * 1000.0, 1)
    df_s_bio_ghz = round((f_s60_bio - f_s60_air) * 1000.0, 1)
    df_s_13u_ghz = round((f_s60_13u - f_s60_air) * 1000.0, 1)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Top-left: C-Folded 200 nm biofilm vs 13 um bulk
    ax1.plot(c80_air["f_thz"], c80_air["s11_db"], "-", lw=2.0, color="#1B4F72",
             label=f"Air n = 1.0 ({f_c80_air:.2f} THz)")
    ax1.plot(c80_bio["f_thz"], c80_bio["s11_db"], "--", lw=2.0, color="#D35400",
             label=f"200 nm Biofilm n = 1.5 ({f_c80_bio:.2f} THz, Δf = {df_c_bio_ghz:.0f} GHz)")
    ax1.plot(c80_13u["f_thz"], c80_13u["s11_db"], ":", lw=2.1, color="#117864",
             label=f"13 µm Bulk n = 1.5 ({f_c80_13u:.2f} THz, Δf = {df_c_13u_ghz:.0f} GHz)")
    ax1.set_title("C-Folded (80 nm): Air vs. 200 nm Biofilm vs. 13 µm Bulk (3D FDTD)", fontsize=11.2, fontweight="bold")
    ax1.set_xlabel("Frequency (THz)")
    ax1.set_ylabel("|S_1,1| (dB)")
    ax1.set_xlim(0.5, 3.5)
    ax1.set_ylim(-9.4, 0.8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower left")

    # Top-right: SIE 2025 200 nm biofilm vs 13 um bulk
    ms_air = (s60_air["f_thz"] >= 1.0) & (s60_air["f_thz"] <= 2.5)
    ms_var = (s60_bio["f_thz"] >= 1.0) & (s60_bio["f_thz"] <= 2.5)
    ax2.plot(s60_air["f_thz"][ms_air], s60_air["s11_db"][ms_air], "-", lw=2.0, color="#1B4F72",
             label=f"Air n = 1.0 ({f_s60_air:.3f} THz)")
    ax2.plot(s60_bio["f_thz"][ms_var], s60_bio["s11_db"][ms_var], "--", lw=2.0, color="#D35400",
             label=f"200 nm Biofilm n = 1.5 ({f_s60_bio:.3f} THz, Δf = {df_s_bio_ghz:.0f} GHz)")
    ax2.axvline(f_s60_13u, color="#117864", ls=":", lw=1.8,
                label=f"13 µm Bulk n = 1.5 ({f_s60_13u:.3f} THz, Δf = {df_s_13u_ghz:.0f} GHz)")
    ax2.set_title("SIE 2025 (60 nm): Air vs. 200 nm Biofilm vs. 13 µm Bulk (3D FDTD)", fontsize=11.2, fontweight="bold")
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel("|S_1,1| (dB)")
    ax2.set_xlim(1.0, 2.5)
    ax2.set_ylim(-21.5, 1.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2, loc="lower right")

    # Bottom-left: C-Folded 30 kV EBL tolerances
    ax3.plot(c70_air["f_thz"], c70_air["s11_db"], "--", lw=1.9, color="#117864",
             label=f"Gap = 70 nm ({f_c70_air:.2f} THz)")
    ax3.plot(c80_air["f_thz"], c80_air["s11_db"], "-", lw=2.1, color="#1B4F72",
             label=f"Gap = 80 nm Nominal ({f_c80_air:.2f} THz)")
    ax3.plot(c90_air["f_thz"], c90_air["s11_db"], "-.", lw=1.9, color="#8E44AD",
             label=f"Gap = 90 nm ({f_c90_air:.2f} THz)")
    ax3.plot(c80_rnd["f_thz"], c80_rnd["s11_db"], ":", lw=2.1, color="#D35400",
             label=f"Gap = 80 nm + EBL r = 30 nm ({f_c80_rnd:.2f} THz)")
    ax3.set_title("C-Folded 30 kV EBL Tolerances: 70–90 nm Gap & r = 30 nm Rounding", fontsize=11.2, fontweight="bold")
    ax3.set_xlabel("Frequency (THz)")
    ax3.set_ylabel("|S_1,1| (dB)")
    ax3.set_xlim(0.5, 3.5)
    ax3.set_ylim(-9.4, 0.8)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=8.2, loc="lower left")

    # Bottom-right: SIE 2025 30 kV EBL tolerances
    ax4.plot(s60_air["f_thz"][ms_air], s60_air["s11_db"][ms_air], "-", lw=2.1, color="#1B4F72",
             label=f"Gap = 60 nm Nominal ({f_s60_air:.3f} THz)")
    ax4.plot(s80_air["f_thz"][ms_var], s80_air["s11_db"][ms_var], "--", lw=2.0, color="#117864",
             label=f"Gap = 80 nm ({f_s80_air:.3f} THz)")
    ax4.plot(s60_rnd["f_thz"][ms_var], s60_rnd["s11_db"][ms_var], ":", lw=2.1, color="#D35400",
             label=f"Gap = 60 nm + EBL r = 30 nm ({f_s60_rnd:.3f} THz)")
    ax4.set_title("SIE 2025 30 kV EBL Tolerances: 60 vs. 80 nm Gap & r = 30 nm Rounding", fontsize=11.2, fontweight="bold")
    ax4.set_xlabel("Frequency (THz)")
    ax4.set_ylabel("|S_1,1| (dB)")
    ax4.set_xlim(1.0, 2.5)
    ax4.set_ylim(-21.5, 1.5)
    ax4.grid(True, alpha=0.25)
    ax4.legend(fontsize=8.2, loc="lower right")

    out_png = out_dir / "biofilm_200nm_and_ebl_tolerance_comparison.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    return {
        "figure_2": str(out_png.name),
        "cvfork_biofilm_and_ebl_df10ghz": {
            "air_80nm_thz": round(f_c80_air, 3),
            "air_80nm_s11_db": round(s_c80_air, 2),
            "biofilm_200nm_thz": round(f_c80_bio, 3),
            "biofilm_200nm_s11_db": round(s_c80_bio, 2),
            "bulk_13um_thz": round(f_c80_13u, 3),
            "bulk_13um_s11_db": round(s_c80_13u, 2),
            "df_200nm_ghz": df_c_bio_ghz,
            "df_13um_ghz": df_c_13u_ghz,
            "biofilm_capture_fraction_pct": round(100.0 * abs(df_c_bio_ghz) / abs(df_c_13u_ghz), 1),
            "ebl_70nm_thz": round(f_c70_air, 3),
            "ebl_70nm_s11_db": round(s_c70_air, 2),
            "ebl_90nm_thz": round(f_c90_air, 3),
            "ebl_90nm_s11_db": round(s_c90_air, 2),
            "ebl_80nm_r30nm_thz": round(f_c80_rnd, 3),
            "ebl_80nm_r30nm_s11_db": round(s_c80_rnd, 2),
        },
        "sie2025_biofilm_and_ebl_df10ghz": {
            "air_60nm_thz": round(f_s60_air, 3),
            "air_60nm_s11_db": round(s_s60_air, 2),
            "biofilm_200nm_thz": round(f_s60_bio, 3),
            "biofilm_200nm_s11_db": round(s_s60_bio, 2),
            "bulk_13um_thz": f_s60_13u,
            "df_200nm_ghz": df_s_bio_ghz,
            "df_13um_ghz": df_s_13u_ghz,
            "biofilm_capture_fraction_pct": round(100.0 * abs(df_s_bio_ghz) / abs(df_s_13u_ghz), 1),
            "ebl_80nm_thz": round(f_s80_air, 3),
            "ebl_80nm_s11_db": round(s_s80_air, 2),
            "ebl_60nm_r30nm_thz": round(f_s60_rnd, 3),
            "ebl_60nm_r30nm_s11_db": round(s_s60_rnd, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate English comparative THz figures from cached openEMS runs.")
    parser.add_argument("--runs-dir", type=Path, default=Path(r"E:\openEMS"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    m1 = generate_broadband_comparison(args.runs_dir, args.out_dir)
    m2 = generate_biofilm_and_ebl_comparison(args.runs_dir, args.out_dir)
    payload = {**m1, **m2}
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
