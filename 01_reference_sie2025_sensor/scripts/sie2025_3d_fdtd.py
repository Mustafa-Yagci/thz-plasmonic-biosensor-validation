"""3D FDTD Full-Wave Validation with openEMS.

Replicates the single-antenna + lumped-port setup of the SIE 2025 reference
(5 fingers + 3 holes/arm, L=65.66 um, W=50.88 um, Theta=105.19 deg, Gap=60 nm,
on 3 um Si + 50 nm Au backing) AND computes:
  - Z11 (Re/Im Ohm) & |S11| (dB) across 1 - 7 THz
  - 2D |E(x,y)| hotspot map + 3D Farfield Directivity (dBi)
  - R_1,1 = |S11| wavelength shift for 13 um analyte (n = 1.0, 1.5, 1.9)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_openems_dir = os.environ.get("OPENEMS_DIR")
if _openems_dir and hasattr(os, "add_dll_directory") and os.path.isdir(_openems_dir):
    os.add_dll_directory(_openems_dir)

import h5py
import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely.geometry import box
from shapely.ops import unary_union
from CSXCAD import ContinuousStructure, SmoothMeshLines
from openEMS import openEMS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sie2025_5finger_3hole_benchmark as p25  # noqa: E402


def polygon_to_simple_pieces(poly: shapely.Polygon) -> list[np.ndarray]:
    """Split a Shapely Polygon with interior holes into hole-free simple coordinate arrays."""
    if not poly.interiors:
        return [np.asarray(poly.exterior.coords[:-1])]
    xs_cut = sorted(set(round(shapely.Polygon(intr).centroid.x, 4) for intr in poly.interiors))
    cutters = [box(xc - 5e-4, -100.0, xc + 5e-4, 100.0) for xc in xs_cut]
    sliced = poly.difference(unary_union(cutters))
    geoms = [sliced] if sliced.geom_type == "Polygon" else list(sliced.geoms)
    pieces = []
    for g in geoms:
        assert len(g.interiors) == 0, "Remaining interior hole after slice!"
        pieces.append(np.asarray(g.exterior.coords[:-1]))
    return pieces


def run_sie2025_fdtd(
    sim_dir: Path,
    n_analyte: float = 1.0,
    analyte_thick_um: float = 13.0,
    feed_r_ohm: float = 500.0,
    with_dump_nf2ff: bool = False,
    band_1to2_only: bool = False,
) -> dict:
    """Run one 3D FDTD simulation in openEMS (1-7 THz broadband or 0.7-2.3 THz redshift band)."""
    t0 = time.perf_counter()
    if sim_dir.exists():
        import shutil
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    f0 = 1.5e12 if band_1to2_only else 4.0e12
    fc = 0.8e12 if band_1to2_only else 3.0e12
    nr_ts = 35000 if band_1to2_only else 55000
    FDTD = openEMS(NrTS=nr_ts, EndCriteria=5e-4)
    FDTD.SetGaussExcite(f0, fc)
    FDTD.SetBoundaryCond(["PML_8"] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)  # 1 unit = 1 um

    # Substrate & generous air box so PML_8 and CreateNF2FFBox sit completely in homogeneous air!
    sub_hx, sub_hy = 45.0, 37.0
    si_h = 3.0
    box_hx, box_hy = 95.0, 85.0

    # Two-zone smooth graded mesh (ratio <= 1.45): 1.5 um resolution inside antenna, 60 nm single cell gap [-0.03, +0.03]
    x_in = SmoothMeshLines.SmoothMeshLines([-sub_hx, -33.0, -9.2, -0.03, 0.03, 9.2, 33.0, sub_hx], 1.5, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-sub_hy, -25.5, -6.2, -0.06, 0.06, 6.2, 25.5, sub_hy], 1.5, 1.45)
    x_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.5, 1.45)
    y_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.5, 1.45)
    z_full = SmoothMeshLines.SmoothMeshLines([-45.0, 0.0, 0.75, 1.5, 2.25, si_h, 65.0], 4.0, 1.45)
    mesh.AddLine("x", x_full)
    mesh.AddLine("y", y_full)
    mesh.AddLine("z", z_full)

    # Silicon substrate (eps_r = 11.9, sigma = 2.5e-4 S/m) + Au ground plane (z=0)
    si = CSX.AddMaterial("Silicon", epsilon=11.9, kappa=2.5e-4)
    si.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, si_h], priority=1)

    # Stable PEC metal sheets for openEMS FDTD (no nanometric ConductingSheet ADE pole instability)
    gnd = CSX.AddMetal("Au_Back")
    gnd.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, 0.0], priority=10)

    ant = CSX.AddMetal("Au_VFork")
    left_arm, right_arm, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
    for arm in (left_arm, right_arm):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=si_h, priority=10)

    # Optional 13 um dielectric analyte slab above antenna (priority 2 < 10)
    if n_analyte > 1.0 and analyte_thick_um > 0.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
        ana.AddBox([-sub_hx, -sub_hy, si_h], [sub_hx, sub_hy, si_h + analyte_thick_um], priority=2)

    # Discrete Lumped Port across the 60 nm gap along x (exact tip width [-0.06, +0.06] um)
    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-0.03, -0.06, si_h], [0.03, 0.06, si_h], "x", 1.0, priority=15)

    efield_dump = None
    nf2ff = None
    if with_dump_nf2ff:
        efield_dump = CSX.AddDump("Et_fd", dump_type=10, dump_mode=2, file_type=1, frequency=[1.60e12, 2.80e12])
        efield_dump.AddBox([-38.0, -30.0, si_h], [38.0, 30.0, si_h])
        nf2ff = FDTD.CreateNF2FFBox()

    FDTD.Run(str(sim_dir), verbose=1, cleanup=False)

    f = np.linspace(1.0e12, 2.0e12, 201) if band_1to2_only else np.linspace(1.0e12, 7.0e12, 601)
    port.CalcPort(str(sim_dir), f, ref_impedance=feed_r_ohm)
    z11 = port.uf_tot / port.if_tot
    s11 = port.uf_ref / port.uf_inc
    s11_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(s11)))

    # Identify clean local minima in |S11| (dB) below -4 dB (spaced >= 0.25 THz) and Re(Z11) peaks
    f_thz = f / 1e12
    re_z = np.real(z11)
    im_z = np.imag(z11)
    raw_dips = [
        {"freq_thz": round(float(f_thz[k]), 3), "S11_dB": round(float(s11_db[k]), 2), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if s11_db[k] < s11_db[k - 1] and s11_db[k] < s11_db[k + 1] and s11_db[k] < -4.0
    ]
    s11_dips = []
    for d in raw_dips:
        if s11_dips and abs(d["freq_thz"] - s11_dips[-1]["freq_thz"]) < 0.25:
            if d["S11_dB"] < s11_dips[-1]["S11_dB"]:
                s11_dips[-1] = d
        else:
            s11_dips.append(d)

    z_peaks = [
        {"freq_thz": round(float(f_thz[k]), 3), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if re_z[k] > re_z[k - 1] and re_z[k] > re_z[k + 1] and re_z[k] > 250.0
    ]

    # Farfield directivity at fundamental dip if requested (note: CalcNF2FF center is in meters!)
    dmax_dbi = None
    theta_deg = None
    e_pat_xz = None
    e_pat_yz = None
    if with_dump_nf2ff and nf2ff is not None and (s11_dips or z_peaks):
        f_fund = (s11_dips[0]["freq_thz"] if s11_dips else z_peaks[0]["freq_thz"]) * 1e12
        theta_deg = np.arange(-180.0, 181.0, 4.0)
        nf_res = nf2ff.CalcNF2FF(
            str(sim_dir), f_fund, theta_deg, [0.0, 90.0],
            center=[0.0, 0.0, si_h * 1e-6], read_cached=False,
        )
        print("nf2ff Dmax raw:", nf_res.Dmax[0], "Prad raw:", nf_res.Prad[0])
        if nf_res.Dmax[0] > 0 and np.max(nf_res.E_norm[0]) > 0:
            dmax_dbi = round(float(10.0 * np.log10(nf_res.Dmax[0])), 2)
            pat = 20.0 * np.log10(np.maximum(1e-12, nf_res.E_norm[0] / np.max(nf_res.E_norm[0]))) + dmax_dbi
            e_pat_xz = np.squeeze(pat[:, 0])
            e_pat_yz = np.squeeze(pat[:, 1])

    return {
        "n_analyte": n_analyte,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_mag": np.abs(s11),
        "s11_dips": s11_dips,
        "z_peaks": z_peaks,
        "dmax_dbi": dmax_dbi,
        "theta_deg": theta_deg,
        "e_pat_xz": e_pat_xz,
        "e_pat_yz": e_pat_yz,
        "sim_dir": str(sim_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-only", action="store_true")
    parser.add_argument("--feed-r", type=float, default=500.0)
    parser.add_argument("--work-dir", type=Path, default=Path("fdtd_runs"))
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_air = run_sie2025_fdtd(args.work_dir / "run_sie2025_n10", n_analyte=1.0, feed_r_ohm=args.feed_r, with_dump_nf2ff=True)
    print("\nOPENEMS SIE2025 (n=1.0) Z_PEAKS:", json.dumps(res_air["z_peaks"], indent=2))
    print("OPENEMS SIE2025 (n=1.0) DIPS:", json.dumps(res_air["s11_dips"], indent=2))
    print("Dmax (dBi):", res_air["dmax_dbi"], "| runtime:", res_air["runtime_sec"], "s")

    # Save Fig. 2 equivalent plot (Z11 & S11 1-7 THz)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True, constrained_layout=True)
    ax1.plot(res_air["f_thz"], res_air["re_z"], "-", lw=1.8, color="#1B4F72", label="Re($Z_{1,1}$)")
    ax1.plot(res_air["f_thz"], res_air["im_z"], "--", lw=1.6, color="#C0392B", label="Im($Z_{1,1}$)")
    for zp in res_air["z_peaks"][:6]:
        ax1.annotate(f"{zp['freq_thz']:.2f}", xy=(zp["freq_thz"], zp["Re_Z11"]),
                     xytext=(zp["freq_thz"], zp["Re_Z11"] + 150), fontsize=8, color="#1B4F72", ha="center")
    ax1.axhline(0, color="k", ls=":", lw=0.9)
    ax1.set_ylabel("Port Empedansı $Z_{1,1}$ (Ω)")
    ax1.set_title("openEMS 3B FDTD (60 nm Ayrık Gap Portu): SIE 2025 Poster Fig. 2 Replikasyonu", fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right")

    ax2.plot(res_air["f_thz"], res_air["s11_db"], "-", lw=1.9, color="#117864", label=f"$|S_{{1,1}}|$ (Z0={args.feed_r:.0f} Ω)")
    for idx_d, d in enumerate(res_air["s11_dips"][:8]):
        y_off = -3.2 if (idx_d % 2 == 0) else -6.2
        ax2.annotate(f"{d['freq_thz']:.2f} THz\n({d['S11_dB']:.1f} dB)", xy=(d["freq_thz"], d["S11_dB"]),
                     xytext=(d["freq_thz"] + 0.08, max(-28, d["S11_dB"] + y_off)), fontsize=8.5, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="#117864"))
    for fp in (1.6, 2.8, 4.0, 5.2, 6.4):
        ax2.axvline(fp, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel("Frekans (THz)")
    ax2.set_ylabel("$|S_{1,1}|$ (dB)")
    ax2.set_ylim(-25, 2)
    ax2.set_xlim(1.0, 7.0); ax2.grid(True, alpha=0.25); ax2.legend(loc="lower left")
    fig.savefig(out_dir / "openems_sie2025_z_s_1to7thz.png", dpi=220)
    plt.close(fig)

    # Save 2D E-field dump + Farfield pattern if available
    h5_file = Path(res_air["sim_dir"]) / "Et_fd.h5"
    if h5_file.exists():
        with h5py.File(h5_file, "r") as hf:
            f_keys = sorted(list(hf["FieldData"]["FD"].keys()))
            d0 = np.array(hf["FieldData"]["FD"][f_keys[0]])
            e_2d = np.squeeze(np.sqrt(np.sum(np.abs(d0) ** 2, axis=0)))
            x_mesh = np.array(hf["Mesh"]["x"]) * 1e6
            y_mesh = np.array(hf["Mesh"]["y"]) * 1e6
            fig, (ax_e, ax_ff) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
            im = ax_e.pcolormesh(x_mesh, y_mesh, np.log10(e_2d.T + 1e-16), shading="auto", cmap="turbo")
            fig.colorbar(im, ax=ax_e, label=r"$\log_{10}|E|$ (V/m)")
            ax_e.set_xlabel("x (µm)"); ax_e.set_ylabel("y (µm)"); ax_e.set_aspect("equal")
            ax_e.set_title("openEMS 3B FDTD |E(x,y)| (f = 1.60 THz)", fontweight="bold")
            if res_air["e_pat_xz"] is not None:
                ax_ff.plot(res_air["theta_deg"], res_air["e_pat_xz"], lw=2.0, color="#1B4F72", label="xz-plane (phi=0)")
                ax_ff.plot(res_air["theta_deg"], res_air["e_pat_yz"], "--", lw=1.8, color="#C0392B", label="yz-plane (phi=90)")
                ax_ff.set_xlabel("Theta (deg)"); ax_ff.set_ylabel("Directivity (dBi)")
                ax_ff.set_title(f"3D Farfield Directivity (Dmax = {res_air['dmax_dbi']} dBi)", fontweight="bold")
                ax_ff.set_ylim(-25, 10); ax_ff.grid(True, alpha=0.25); ax_ff.legend()
            fig.savefig(out_dir / "openems_sie2025_efield_farfield.png", dpi=220)
            plt.close(fig)

    summary = {
        "n10_z_peaks": res_air["z_peaks"],
        "n10_s11_dips": res_air["s11_dips"],
        "dmax_dbi": res_air["dmax_dbi"],
        "n10_runtime_sec": res_air["runtime_sec"],
    }

    if args.single_only:
        (out_dir / "openems_sie2025_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    # Analyte redshift test (13 um slab: n = 1.0, 1.5, 1.9) across 1.0 - 2.0 THz (300 - 150 um)
    runs = {1.0: res_air}
    for n_val in (1.5, 1.9):
        runs[n_val] = run_sie2025_fdtd(
            args.work_dir / f"run_sie2025_n{int(n_val*10)}",
            n_analyte=n_val, analyte_thick_um=13.0, feed_r_ohm=args.feed_r, band_1to2_only=True,
        )

    mask_air = (res_air["f_thz"] >= 1.0) & (res_air["f_thz"] <= 2.0)
    lam_nm = 299792.458 / res_air["f_thz"][mask_air]
    fig, ax = plt.subplots(figsize=(9.5, 5.0), constrained_layout=True)
    dips_n = {}
    for nv, col in ((1.0, "#C0392B"), (1.5, "#117864"), (1.9, "#8E44AD")):
        if nv == 1.0:
            mag = runs[nv]["s11_mag"][mask_air]
            f_sub = runs[nv]["f_thz"][mask_air]
            lam_sub = lam_nm
        else:
            mag = runs[nv]["s11_mag"]
            f_sub = runs[nv]["f_thz"]
            lam_sub = 299792.458 / f_sub
        f_dip = float(f_sub[int(np.argmin(mag))])
        dips_n[str(nv)] = round(f_dip, 3)
        ax.plot(lam_sub, mag, lw=2.1, color=col, label=f"n = {nv} (dip {f_dip:.3f} THz)")
    slope = abs(dips_n["1.9"] - dips_n["1.0"]) / 0.9 * 1000.0
    ax.set_xlabel("Wavelength / nm ($1.5\\times 10^5 - 3.0\\times 10^5$ nm)")
    ax.set_ylabel("$R_{1,1} = |S_{1,1}|$ Magnitude")
    ax.set_title(f"openEMS 3B FDTD Poster Fig. 4 Redshift (13 µm Analit): ~{slope:.0f} GHz/RIU", fontweight="bold")
    ax.grid(True, alpha=0.25); ax.legend()
    fig.savefig(out_dir / "openems_sie2025_fig4_redshift.png", dpi=220)
    plt.close(fig)
    summary["redshift_dips_thz"] = dips_n
    summary["redshift_ghz_per_riu"] = round(slope, 1)
    (out_dir / "openems_sie2025_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OPENEMS REDSHIFT DIPS:", dips_n, f"| slope ~{slope:.1f} GHz/RIU")


if __name__ == "__main__":
    main()
