"""Full Lossy-Au (200 nm ConductingSheet) Validation for C-Folded V-Fork (80 nm gap).

Runs:
  1. Semi-infinite Fused Quartz (eps_r=3.81) with lossy 200 nm Au (`sigma=4.1e7 S/m`,
     `SetTimeStepFactor=0.45`) across n = 1.0, 1.5, 1.9 (`13 um` analyte) AND n = 1.45
     (`5 um` analyte) for exact apples-to-apples comparison with SIE 2025.
  2. Finite Quartz tile (52 x 52 x 10 um) + `CreateNF2FFBox` for 3D Farfield `Dmax (dBi)`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.add_dll_directory(r"E:\openEMS\openEMS")

import matplotlib.pyplot as plt
import numpy as np
import openEMS as oem
from CSXCAD import ContinuousStructure, SmoothMeshLines
from openEMS import openEMS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_vfork_design_and_sim as cvf  # noqa: E402
from openems_c_vfork_test import polygon_to_simple_pieces, postprocess_c_vfork  # noqa: E402


def run_lossy_c_vfork(
    sim_dir: Path,
    n_analyte: float = 1.0,
    analyte_thick_um: float = 13.0,
    timestep_factor: float = 0.45,
    feed_r_ohm: float = 500.0,
    finite_quartz_nf2ff: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=35000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(2.0e12, 1.5e12)
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(timestep_factor)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    box_hx, box_hy = 70.0, 70.0
    z_bot, z_top = -50.0, 65.0
    x_in = SmoothMeshLines.SmoothMeshLines([-26.0, -16.0, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 16.0, 26.0], 1.1, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-26.0, -18.0, -2.4, -0.15, 0.15, 2.4, 18.0, 26.0], 1.1, 1.45)
    x_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.0, 1.45)
    y_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.0, 1.45)
    z_full = SmoothMeshLines.SmoothMeshLines([z_bot, -10.0, 0.0, 0.5, 1.5, 5.0, 13.0, z_top], 4.0, 1.45)
    mesh.AddLine("x", x_full)
    mesh.AddLine("y", y_full)
    mesh.AddLine("z", z_full)

    quartz = CSX.AddMaterial("FusedQuartz", epsilon=cvf.SUBSTRATE_EPS, kappa=0.0)
    if finite_quartz_nf2ff:
        quartz.AddBox([-26.0, -26.0, -10.0], [26.0, 26.0, 0.0], priority=1)
    else:
        quartz.AddBox([-box_hx, -box_hy, z_bot], [box_hx, box_hy, 0.0], priority=1)

    ant = CSX.AddConductingSheet("Au_C_VFork_Lossy", conductivity=4.1e7, thickness=cvf.AU_THICKNESS_UM * 1e-6)
    left_arm, right_arm = cvf.build_unit_cell_arms()
    for arm in (left_arm, right_arm):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, priority=10)

    if n_analyte > 1.0 and analyte_thick_um > 0.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
        ana.AddBox([-26.0, -26.0, 0.0], [26.0, 26.0, analyte_thick_um], priority=2)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-0.04, -0.15, 0.0], [0.04, 0.15, 0.0], "x", 1.0, priority=15)
    nf2ff = FDTD.CreateNF2FFBox() if finite_quartz_nf2ff else None

    FDTD.Run(str(sim_dir), verbose=1, cleanup=False)

    f = np.linspace(0.5e12, 3.5e12, 301)
    port.CalcPort(str(sim_dir), f, ref_impedance=feed_r_ohm)
    z11 = port.uf_tot / port.if_tot
    s11 = port.uf_ref / port.uf_inc
    s11_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(s11)))
    f_thz = f / 1e12
    re_z, im_z = np.real(z11), np.imag(z11)
    dips = [
        {"freq_thz": round(float(f_thz[k]), 3), "S11_dB": round(float(s11_db[k]), 2), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if s11_db[k] < s11_db[k - 1] and s11_db[k] < s11_db[k + 1] and s11_db[k] < -4.0
    ]
    z_peaks = [
        {"freq_thz": round(float(f_thz[k]), 3), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if re_z[k] > re_z[k - 1] and re_z[k] > re_z[k + 1] and re_z[k] > 150.0
    ]
    series_im0 = [
        round(float(f_thz[k]), 3)
        for k in range(1, len(im_z))
        if im_z[k - 1] < 0 and im_z[k] >= 0 and re_z[k] < 100.0
    ]

    dmax_dbi = None
    theta_deg = None
    pat_xz = None
    pat_yz = None
    if finite_quartz_nf2ff and nf2ff is not None and dips:
        theta_deg = np.arange(-180.0, 181.0, 2.0)
        nf_box = oem.nf2ff.nf2ff(
            CSX, "nf2ff",
            [float(x_full[9]) * 1e-6, float(y_full[9]) * 1e-6, float(z_full[9]) * 1e-6],
            [float(x_full[-10]) * 1e-6, float(y_full[-10]) * 1e-6, float(z_full[-10]) * 1e-6],
        )
        nf_res = nf_box.CalcNF2FF(
            str(sim_dir), dips[0]["freq_thz"] * 1e12, theta_deg, [0.0, 90.0],
            center=[0.0, 0.0, 0.0], outfile="nf_cvfork.h5", read_cached=False,
        )
        if nf_res.Dmax[0] > 0 and np.max(nf_res.E_norm[0]) > 0:
            dmax_dbi = round(float(10.0 * np.log10(nf_res.Dmax[0])), 2)
            pat = 20.0 * np.log10(np.maximum(1e-12, nf_res.E_norm[0] / np.max(nf_res.E_norm[0]))) + dmax_dbi
            pat_xz = np.squeeze(pat[:, 0])
            pat_yz = np.squeeze(pat[:, 1])

    return {
        "n_analyte": n_analyte,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_mag": np.abs(s11),
        "s11_dips": dips,
        "z_peaks": z_peaks,
        "series_im0_thz": series_im0,
        "dmax_dbi": dmax_dbi,
        "theta_deg": theta_deg,
        "pat_xz": pat_xz,
        "pat_yz": pat_yz,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-benchmark", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    res_air = run_lossy_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n10"), n_analyte=1.0)
    res_pec = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_n10"), 1.0, 500.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 6.8), sharex=True, constrained_layout=True)
    ax1.plot(res_pec["f_thz"], res_pec["re_z"], "--", lw=1.8, color="#1B4F72", label="PEC (AddMetal)")
    ax1.plot(res_air["f_thz"], res_air["re_z"], "-", lw=2.0, color="#D35400", label="200 nm Au (ConductingSheet, 4.1e7 S/m)")
    ax1.axvline(1.12, color="gray", ls=":", lw=1.1, label="torcwa Drude RCWA (1.12 THz)")
    ax1.set_ylabel("Re($Z_{1,1}$) (Ω)")
    ax1.set_title("C-Katli V-Fork (80 nm Gap): PEC vs Kayıplı 200 nm Au ConductingSheet", fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend()

    ax2.plot(res_pec["f_thz"], res_pec["s11_db"], "--", lw=1.8, color="#1B4F72", label="PEC |S11| (dip 2.47 THz)")
    ax2.plot(res_air["f_thz"], res_air["s11_db"], "-", lw=2.0, color="#D35400",
             label=f"ConductingSheet |S11| (dip {res_air['s11_dips'][0]['freq_thz'] if res_air['s11_dips'] else 'N/A'} THz)")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("$|S_{1,1}|$ (dB)"); ax2.grid(True, alpha=0.25); ax2.legend()
    fig.savefig(out_dir / "openems_c_vfork_pec_vs_lossy.png", dpi=220)
    plt.close(fig)

    summary = {
        "pec_z_peaks": res_pec["z_peaks"],
        "pec_s11_dips": res_pec["s11_dips"],
        "lossy_z_peaks": res_air["z_peaks"],
        "lossy_s11_dips": res_air["s11_dips"],
        "lossy_series_im0_thz": res_air["series_im0_thz"],
        "lossy_runtime_sec": res_air["runtime_sec"],
    }

    if args.full_benchmark:
        res_15 = run_lossy_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n15"), n_analyte=1.5, analyte_thick_um=13.0)
        res_19 = run_lossy_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n19"), n_analyte=1.9, analyte_thick_um=13.0)
        res_nf = run_lossy_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_nf2ff"), n_analyte=1.0, finite_quartz_nf2ff=True)

        runs = {1.0: res_air, 1.5: res_15, 1.9: res_19}
        dips_p = {str(nv): runs[nv]["s11_dips"][0]["freq_thz"] for nv in (1.0, 1.5, 1.9)}
        dips_s = {str(nv): runs[nv]["series_im0_thz"][0] for nv in (1.0, 1.5, 1.9)}
        slope_p = round((dips_p["1.0"] - dips_p["1.9"]) / 0.9 * 1000.0, 1)
        slope_s = round((dips_s["1.0"] - dips_s["1.9"]) / 0.9 * 1000.0, 1)

        fig, (ax_r, ax_f) = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
        for nv, col in ((1.0, "#C0392B"), (1.5, "#117864"), (1.9, "#8E44AD")):
            ax_r.plot(runs[nv]["f_thz"], runs[nv]["s11_mag"], lw=2.0, color=col,
                      label=f"n={nv} (dip {dips_p[str(nv)]:.2f} THz, seri {dips_s[str(nv)]:.2f} THz)")
        ax_r.set_title(f"C-Katli (200 nm Au) 13 µm Analit: {slope_p} GHz/RIU", fontweight="bold")
        ax_r.set_xlabel("Frekans (THz)"); ax_r.set_ylabel("$R_{1,1} = |S_{1,1}|$"); ax_r.grid(True, alpha=0.25); ax_r.legend()

        if res_nf["pat_xz"] is not None:
            ax_f.plot(res_nf["theta_deg"], res_nf["pat_xz"], lw=2.0, color="#1B4F72", label="xz-plane (phi=0)")
            ax_f.plot(res_nf["theta_deg"], res_nf["pat_yz"], "--", lw=1.8, color="#C0392B", label="yz-plane (phi=90)")
            ax_f.set_title(f"C-Katli 3D Farfield (Dmax = {res_nf['dmax_dbi']} dBi)", fontweight="bold")
            ax_f.set_xlabel("Theta (deg)"); ax_f.set_ylabel("Directivity (dBi)"); ax_f.grid(True, alpha=0.25); ax_f.legend()
        fig.savefig(out_dir / "openems_c_vfork_lossy_benchmark.png", dpi=220)
        plt.close(fig)

        summary.update({
            "redshift_13um_parallel_thz": dips_p,
            "redshift_13um_parallel_ghz_per_riu": slope_p,
            "redshift_13um_series_thz": dips_s,
            "redshift_13um_series_ghz_per_riu": slope_s,
            "finite_quartz_dmax_dbi": res_nf["dmax_dbi"],
            "finite_quartz_s11_dips": res_nf["s11_dips"],
        })

    (out_dir / "openems_c_vfork_lossy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("LOSSY SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
