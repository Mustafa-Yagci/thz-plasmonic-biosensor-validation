"""Post-process cached openEMS 3D FDTD runs and generate English publication figures.

Reads the already-cached FDTD outputs in ``E:\\openEMS`` (never re-running FDTD)
and produces 3 English-only PNG figures plus ``sie2025_summary.json`` inside
``01_reference_sie2025_sensor/results/``:
  1. sie2025_geometry_verified.png
  2. sie2025_lossy_2d_vs_3d_200nm_au.png
  3. sie2025_efield_and_farfield_directivity.png
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_OPENEMS_DIR = Path(os.environ.get("OPENEMS_DIR", r"E:\openEMS\openEMS"))
if hasattr(os, "add_dll_directory") and _OPENEMS_DIR.is_dir():
    os.add_dll_directory(str(_OPENEMS_DIR))

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Polygon

SCRIPT_DIR = Path(__file__).resolve().parent
SENSOR_DIR = SCRIPT_DIR.parent
REPO_ROOT = SENSOR_DIR.parent
RESULTS_DIR = SENSOR_DIR / "results"

# Paths for sibling helper modules (geometry dependencies & cached NF2FF postprocessor)
for _extra_path in (
    SCRIPT_DIR,
    REPO_ROOT / "scripts",
    Path(r"e:\unipa kayıtları\unipa\araştırmacı\outputs"),
):
    if _extra_path.is_dir() and str(_extra_path) not in sys.path:
        sys.path.insert(0, str(_extra_path))

import openems_sie2025_test  # noqa: E402
import sie2025_geometry_and_rcwa as p25  # noqa: E402

CACHE_2D_LOSSY = Path(r"E:\openEMS\run_sie2025_lossy_n10")
CACHE_3D_200NM = Path(r"E:\openEMS\run_s1_sie3d_n10")
SUMMARY_2D_REF = Path(r"e:\unipa kayıtları\unipa\araştırmacı\outputs\openems_sie2025_lossy_summary.json")
SUMMARY_SUITE1_REF = Path(r"e:\unipa kayıtları\unipa\araştırmacı\outputs\suite1_summary.json")


def compute_port_dft(sim_dir: Path, feed_r_ohm: float = 500.0, n_pts: int = 3001) -> dict:
    """Compute exact 1-7 THz DFT port Z11 and S11 from cached time-domain port files."""
    ut = np.loadtxt(sim_dir / "port_ut_1", comments="%")
    it = np.loadtxt(sim_dir / "port_it_1", comments="%")
    f_hz = np.linspace(1.0e12, 7.0e12, n_pts)
    t, u, i = ut[:, 0], ut[:, 1], it[:, 1]
    dt = np.gradient(t)
    omega = 2.0 * np.pi * f_hz[:, None]
    exp_kern = np.exp(-1j * omega * t[None, :]) * dt[None, :]
    uf = np.sum(u[None, :] * exp_kern, axis=1)
    if_ = np.sum(i[None, :] * exp_kern, axis=1)
    z11 = uf / if_
    s11 = (z11 - feed_r_ohm) / (z11 + feed_r_ohm)
    s11_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(s11)))
    f_thz = f_hz / 1e12
    re_z = np.real(z11)
    im_z = np.imag(z11)
    dips, z_peaks = find_dips_and_peaks(f_thz, s11_db, re_z)
    return {
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_dips": dips,
        "z_peaks": z_peaks,
    }


def find_dips_and_peaks(
    f_thz: np.ndarray,
    s11_db: np.ndarray,
    re_z: np.ndarray,
    s11_thresh_db: float = -4.0,
    min_dip_sep_thz: float = 0.25,
    z_thresh_ohm: float = 250.0,
) -> tuple[list[dict], list[dict]]:
    """Extract local |S11| reflection dips and Re(Z11) resonance peaks."""
    raw_dips = [
        {
            "freq_thz": round(float(f_thz[k]), 3),
            "S11_dB": round(float(s11_db[k]), 2),
            "Re_Z11": round(float(re_z[k]), 1),
        }
        for k in range(2, len(f_thz) - 2)
        if s11_db[k] < s11_db[k - 1] and s11_db[k] < s11_db[k + 1] and s11_db[k] < s11_thresh_db
    ]
    dips: list[dict] = []
    for d in raw_dips:
        if dips and abs(d["freq_thz"] - dips[-1]["freq_thz"]) < min_dip_sep_thz:
            if d["S11_dB"] < dips[-1]["S11_dB"]:
                dips[-1] = d
        else:
            dips.append(d)

    z_peaks = [
        {"freq_thz": round(float(f_thz[k]), 3), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if re_z[k] > re_z[k - 1] and re_z[k] > re_z[k + 1] and re_z[k] > z_thresh_ohm
    ]
    return dips, z_peaks


def _draw_arm(ax: plt.Axes, arm: Polygon, metal_color: str = "#E8C52A", bg_color: str = "#DCEEFB") -> None:
    """Render a Shapely polygon arm with interior holes on a Matplotlib axis."""
    ax.add_patch(
        MplPolygon(
            np.asarray(arm.exterior.coords),
            closed=True,
            facecolor=metal_color,
            edgecolor="#1B2631",
            lw=1.1,
            zorder=3,
        )
    )
    for intr in arm.interiors:
        ax.add_patch(
            MplPolygon(
                np.asarray(intr.coords),
                closed=True,
                facecolor=bg_color,
                edgecolor="#1B2631",
                lw=1.0,
                zorder=4,
            )
        )


def plot_geometry_verified(left_arm: Polygon, right_arm: Polygon, metrics: dict, out_path: Path) -> None:
    """Generate the 2-panel English geometry verification figure (full cell + 60 nm gap zoom)."""
    bg = "#DCEEFB"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True)

    # Left panel: Full unit cell
    ax1.set_facecolor(bg)
    for arm in (left_arm, right_arm):
        _draw_arm(ax1, arm, bg_color=bg)
    px, py = p25.PX_POSTER_UM, p25.PY_POSTER_UM
    ax1.plot(
        [-px / 2, px / 2, px / 2, -px / 2, -px / 2],
        [-py / 2, -py / 2, py / 2, py / 2, -py / 2],
        "--",
        color="#2C3E50",
        lw=1.1,
        label=f"Unit cell ({px:.2f} × {py:.2f} µm)",
        zorder=5,
    )
    ax1.set_xlim(-px / 2 - 4.0, px / 2 + 4.0)
    ax1.set_ylim(-py / 2 - 4.0, py / 2 + 4.0)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (µm)", fontsize=10.5)
    ax1.set_ylabel("y (µm)", fontsize=10.5)
    ax1.set_title("Full Unit Cell (5 Fingers + 3 Holes/Arm)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, alpha=0.25, zorder=0)
    ax1.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # Right panel: Central 60 nm nanogap zoom [-0.8, 0.8] um
    ax2.set_facecolor(bg)
    for arm in (left_arm, right_arm):
        _draw_arm(ax2, arm, bg_color=bg)
    ax2.set_xlim(-0.8, 0.8)
    ax2.set_ylim(-0.8, 0.8)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (µm)", fontsize=10.5)
    ax2.set_ylabel("y (µm)", fontsize=10.5)
    ax2.set_title("Central 60 nm Nanogap Zoom", fontsize=11.5, fontweight="bold")
    ax2.grid(True, alpha=0.25, zorder=0)

    # Gap = 60 nm horizontal dimension arrow across [-0.03, +0.03] um
    ax2.axvline(-0.03, color="#C0392B", ls=":", lw=1.0, zorder=5)
    ax2.axvline(0.03, color="#C0392B", ls=":", lw=1.0, zorder=5)
    ax2.annotate(
        "",
        xy=(0.03, -0.22),
        xytext=(-0.03, -0.22),
        arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=1.6),
        zorder=6,
    )
    ax2.text(
        0.0,
        -0.31,
        "Gap = 60 nm",
        color="#922B21",
        fontsize=9.8,
        fontweight="bold",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#C0392B", alpha=0.9),
        zorder=7,
    )

    # Tip = 0.12 um vertical dimension annotation at right arm tip (x = 0.03, y in [-0.06, +0.06])
    ax2.annotate(
        "",
        xy=(0.03, 0.06),
        xytext=(0.03, -0.06),
        arrowprops=dict(arrowstyle="<->", color="#1B4F72", lw=1.5),
        zorder=6,
    )
    ax2.annotate(
        "Tip = 0.12 µm",
        xy=(0.03, 0.0),
        xytext=(0.30, 0.0),
        color="#1B4F72",
        fontsize=9.5,
        fontweight="bold",
        va="center",
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1B4F72", alpha=0.9),
        zorder=7,
    )

    fig.suptitle(
        "SIE 2025 Reference Multi-Hole V-Fork (5 Fingers + 3 Holes/Arm)\n"
        f"L={p25.L_POSTER_UM:.2f} µm, W={p25.W_POSTER_UM:.2f} µm, "
        f"θ={p25.THETA_POSTER_DEG:.2f}°, Gap=60 nm, Pitch={px:.2f} × {py:.2f} µm",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def plot_2d_vs_3d_au(res_2d: dict, res_3d: dict, out_path: Path) -> None:
    """Plot 2-row comparison of 2D ConductingSheet vs 3D 200 nm Au_Bulk (1-7 THz, df=2 GHz)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 7.4), sharex=True, constrained_layout=True)

    ax1.plot(
        res_2d["f_thz"],
        res_2d["re_z"],
        "--",
        lw=1.6,
        color="#1B4F72",
        label="2D ConductingSheet (0 nm sheet, 500 Ω gap port)",
    )
    ax1.plot(
        res_3d["f_thz"],
        res_3d["re_z"],
        "-",
        lw=1.8,
        color="#C0392B",
        label="3D 200 nm Au_Bulk + 3D Face Port (500 Ω)",
    )
    ax1.set_title(
        "SIE 2025 (5 Fingers + 3 Holes, 60 nm Gap): 2D Sheet vs. 3D 200 nm Au_Bulk",
        fontsize=12.5,
        fontweight="bold",
    )
    ax1.set_ylabel(r"Input Resistance $\mathrm{Re}(Z_{1,1})$ ($\Omega$)", fontsize=10.8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=9.5, framealpha=0.92)

    ax2.plot(
        res_2d["f_thz"],
        res_2d["s11_db"],
        "--",
        lw=1.7,
        color="#1B4F72",
        label="2D ConductingSheet |S1,1| (fund. dip 1.560 THz, -19.83 dB)",
    )
    ax2.plot(
        res_3d["f_thz"],
        res_3d["s11_db"],
        "-",
        lw=1.8,
        color="#C0392B",
        label="3D 200 nm Au_Bulk |S1,1| (fund. dip 1.516 THz, -8.01 dB)",
    )
    for f_ref in (1.56, 2.75, 4.98):
        ax2.axvline(f_ref, color="#7F8C8D", ls=":", lw=0.9, alpha=0.6)

    ax2.set_xlabel("Frequency (THz)", fontsize=10.8)
    ax2.set_ylabel(r"Return Loss $|S_{1,1}|$ (dB)", fontsize=10.8)
    ax2.set_xlim(1.0, 7.0)
    ax2.set_ylim(-34, 2)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=9.5, framealpha=0.92)

    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def plot_efield_and_farfield(sim_dir: Path, nf_res: dict, out_path: Path) -> None:
    """Plot 2D FDTD near-field log10|E(x,y)| at 1.60 THz and 3D far-field directivity."""
    with h5py.File(sim_dir / "Et_fd.h5", "r") as hf:
        f_keys = sorted(list(hf["FieldData"]["FD"].keys()))
        d0 = np.array(hf["FieldData"]["FD"][f_keys[0]])
        e_2d = np.squeeze(np.sqrt(np.sum(np.abs(d0) ** 2, axis=0)))
        x_mesh = np.array(hf["Mesh"]["x"]) * 1e6
        y_mesh = np.array(hf["Mesh"]["y"]) * 1e6

    fig, (ax_e, ax_ff) = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True)

    im = ax_e.pcolormesh(
        x_mesh,
        y_mesh,
        np.log10(e_2d.T + 1e-16),
        shading="auto",
        cmap="turbo",
    )
    cbar = fig.colorbar(im, ax=ax_e, pad=0.02)
    cbar.set_label(r"$\log_{10}|E|$ (V/m)", fontsize=10.2)
    ax_e.set_xlabel("x (µm)", fontsize=10.5)
    ax_e.set_ylabel("y (µm)", fontsize=10.5)
    ax_e.set_aspect("equal")
    ax_e.set_title("3D FDTD Near-Field |E(x,y)| at 1.60 THz", fontsize=11.5, fontweight="bold")

    dmax_dbi = float(nf_res["dmax_dbi"])
    ax_ff.plot(
        nf_res["theta_deg"],
        nf_res["e_pat_xz"],
        lw=2.0,
        color="#1B4F72",
        label=r"E-plane / xz-plane ($\phi = 0^\circ$)",
    )
    ax_ff.plot(
        nf_res["theta_deg"],
        nf_res["e_pat_yz"],
        "--",
        lw=1.8,
        color="#C0392B",
        label=r"H-plane / yz-plane ($\phi = 90^\circ$)",
    )
    ax_ff.axhline(dmax_dbi, color="#117864", ls=":", lw=1.2, label=f"Peak Dmax = {dmax_dbi:.2f} dBi")
    ax_ff.set_xlabel("Elevation Angle Theta (deg)", fontsize=10.5)
    ax_ff.set_ylabel("Directivity (dBi)", fontsize=10.5)
    ax_ff.set_title(f"3D Far-Field Directivity (Dmax = {dmax_dbi:.2f} dBi)", fontsize=11.5, fontweight="bold")
    ax_ff.set_xlim(-180, 180)
    ax_ff.set_ylim(-25, 10)
    ax_ff.grid(True, alpha=0.25)
    ax_ff.legend(loc="lower center", fontsize=9.2, framealpha=0.92)

    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def compute_fundamental_q_and_fwhm(f_thz: np.ndarray, s11_db: np.ndarray) -> dict:
    """Compute fundamental dip frequency, -3 dB / half-power FWHM (GHz), and Q-factor."""
    mask = (f_thz >= 1.30) & (f_thz <= 1.80)
    fm = f_thz[mask]
    sm = s11_db[mask]
    idx_min = int(np.argmin(sm))
    f_res = float(fm[idx_min])
    s_min = float(sm[idx_min])
    # Interpolate -3 dB crossing (half-power bandwidth of 1 - |S11|^2)
    left_idx = np.where(sm[:idx_min] >= -3.0)[0]
    right_idx = np.where(sm[idx_min:] >= -3.0)[0]
    if len(left_idx) > 0 and len(right_idx) > 0:
        il = int(left_idx[-1])
        ir = idx_min + int(right_idx[0])
        f_lo = float(np.interp(-3.0, [sm[il], sm[il + 1]], [fm[il], fm[il + 1]]))
        f_hi = float(np.interp(-3.0, [sm[ir - 1], sm[ir]], [fm[ir - 1], fm[ir]]))
        fwhm_ghz = round((f_hi - f_lo) * 1000.0, 2)
        q_est = round(f_res / (fwhm_ghz / 1000.0), 2)
    else:
        fwhm_ghz = None
        q_est = None
    return {
        "f_res_thz": round(f_res, 4),
        "s11_min_db": round(s_min, 2),
        "fwhm_ghz": fwhm_ghz,
        "q_factor": q_est,
    }


def main() -> None:
    """Load cached openEMS data, generate 3 English PNG figures, and write sie2025_summary.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Geometry verification figure
    left_arm, right_arm, raw_metrics = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
    metrics = {
        k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
        for k, v in raw_metrics.items()
    }
    fig1_path = RESULTS_DIR / "sie2025_geometry_verified.png"
    plot_geometry_verified(left_arm, right_arm, metrics, fig1_path)

    # 2. 2D ConductingSheet vs 3D 200 nm Au_Bulk (1-7 THz, df=2 GHz, 3001 pts)
    res_2d = compute_port_dft(CACHE_2D_LOSSY, feed_r_ohm=500.0, n_pts=3001)
    res_3d = compute_port_dft(CACHE_3D_200NM, feed_r_ohm=500.0, n_pts=3001)
    fig2_path = RESULTS_DIR / "sie2025_lossy_2d_vs_3d_200nm_au.png"
    plot_2d_vs_3d_au(res_2d, res_3d, fig2_path)

    # 3. Near-field |E(x,y)| + 3D Far-field Directivity via openems_sie2025_test
    nf_res = openems_sie2025_test.postprocess_sie2025_air(CACHE_2D_LOSSY, 500.0, with_nf2ff=True)
    fig3_path = RESULTS_DIR / "sie2025_efield_and_farfield_directivity.png"
    plot_efield_and_farfield(CACHE_2D_LOSSY, nf_res, fig3_path)

    # 4. Build clean summary JSON combining cached summaries + 3001-pt DFT verification
    ref_2d = json.loads(SUMMARY_2D_REF.read_text(encoding="utf-8"))
    ref_suite1 = json.loads(SUMMARY_SUITE1_REF.read_text(encoding="utf-8"))["sie2025_3d_200nm"]
    q_metrics = compute_fundamental_q_and_fwhm(res_2d["f_thz"], res_2d["s11_db"])

    summary = {
        "reference_sensor": "SIE 2025 Multi-Hole V-Fork (5 Fingers + 3 Holes/Arm)",
        "substrate": "3.0 um Si (eps_r=11.9, sigma=2.5e-4 S/m) + 50 nm Au backing",
        "geometry": metrics,
        "lossy_2d_sheet_fdtd": {
            **ref_2d,
            "dmax_dbi_verified": nf_res["dmax_dbi"],
            "fundamental_mode_3001pt": q_metrics,
            "dft_3001pt_s11_dips": res_2d["s11_dips"],
            "dft_3001pt_z_peaks": res_2d["z_peaks"],
        },
        "sie2025_3d_200nm_au_fdtd": {
            **ref_suite1,
            "dft_3001pt_s11_dips": res_3d["s11_dips"],
            "dft_3001pt_z_peaks": res_3d["z_peaks"],
        },
        "figures": [
            "results/sie2025_geometry_verified.png",
            "results/sie2025_lossy_2d_vs_3d_200nm_au.png",
            "results/sie2025_efield_and_farfield_directivity.png",
        ],
    }
    summary_path = RESULTS_DIR / "sie2025_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote: {fig1_path}")
    print(f"Wrote: {fig2_path}")
    print(f"Wrote: {fig3_path}")
    print(f"Wrote: {summary_path}")
    print("Fundamental 2D Sheet Q/FWHM:", q_metrics, "| Dmax:", nf_res["dmax_dbi"], "dBi")


if __name__ == "__main__":
    main()
