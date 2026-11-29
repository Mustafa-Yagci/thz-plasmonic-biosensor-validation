"""Suite 1: True 3D 200 nm Metal (AddLinPoly) + 3D Face Port & Portless Plane-Wave Calibration.

Implements:
  1A. C-Folded V-Fork (80 nm gap) with 3D extruded 200 nm Au_Bulk (sigma=4.1e7 S/m,
      AddLinPoly, dz=100 nm) and 3D Face Port (z=0.0..0.2 um) for n=1.0 & n=1.5 (13 um).
  1B. SIE 2025 (5-finger + 3-hole, 60 nm gap) with 3D extruded 200 nm Au_Bulk (z=3.0..3.2 um)
      + 3D Face Port across 1 - 7 THz.
  1C. Portless Periodic TEM Plane-Wave openEMS (PEC/PMC unit cell + AddExcitation exc_type=0)
      for C-Folded V-Fork on Fused Quartz vs Blank Quartz Reference (`T_norm = T_ant / T_quartz`)
      cross-checked against `torcwa` Drude RCWA, plus SIE 2025 portless reflection `R_norm`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

os.add_dll_directory(r"E:\openEMS\openEMS")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import matplotlib.pyplot as plt
import numpy as np
from CSXCAD import ContinuousStructure, SmoothMeshLines
from openEMS import openEMS

import c_vfork_design_and_sim as cvf
import sie2025_5finger_3hole_benchmark as p25
from openems_c_vfork_test import polygon_to_simple_pieces, postprocess_c_vfork
from openems_sie2025_test import postprocess_sie2025_air


def run_3d_200nm_cvfork(sim_dir: Path, n_analyte: float = 1.0, feed_r_ohm: float = 500.0) -> dict:
    """3D 200 nm Au_Bulk (AddLinPoly, dz=100 nm) + 3D Face Port on C-Folded V-Fork."""
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=45000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(2.0e12, 1.5e12)
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(0.85)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    box_hx, box_hy = 65.0, 65.0
    x_in = SmoothMeshLines.SmoothMeshLines([-22.0, -16.0, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 16.0, 22.0], 1.1, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-22.0, -18.0, -2.4, -0.15, 0.15, 2.4, 18.0, 22.0], 1.1, 1.45)
    mesh.AddLine("x", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.0, 1.45))
    mesh.AddLine("y", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.0, 1.45))
    mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines([-45.0, -10.0, 0.0, 0.1, 0.2, 0.7, 1.6, 5.0, 13.0, 60.0], 4.0, 1.45))

    q = CSX.AddMaterial("FusedQuartz", epsilon=cvf.SUBSTRATE_EPS, kappa=0.0)
    q.AddBox([-box_hx, -box_hy, -45.0], [box_hx, box_hy, 0.0], priority=1)

    au = CSX.AddMaterial("Au_Bulk", epsilon=1.0, kappa=4.1e7)
    for arm in cvf.build_unit_cell_arms():
        for pts in polygon_to_simple_pieces(arm):
            au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, length=0.200, priority=10)

    if n_analyte > 1.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
        ana.AddBox([-22.0, -22.0, 0.0], [22.0, 22.0, 13.0], priority=2)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-0.04, -0.15, 0.0], [0.04, 0.15, 0.200], "x", 1.0, priority=15)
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
    series_im0 = [round(float(f_thz[k]), 3) for k in range(1, len(im_z)) if im_z[k - 1] < 0 and im_z[k] >= 0 and re_z[k] < 100.0]
    return {"runtime_sec": round(time.perf_counter() - t0, 2), "f_thz": f_thz, "re_z": re_z, "im_z": im_z,
            "s11_db": s11_db, "s11_dips": dips, "z_peaks": z_peaks, "series_im0": series_im0}


def run_3d_200nm_sie2025(sim_dir: Path, feed_r_ohm: float = 500.0) -> dict:
    """3D 200 nm Au_Bulk (AddLinPoly, z=3.0..3.2 um, dz=100 nm) + 3D Face Port on SIE 2025."""
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=55000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(4.0e12, 3.0e12)
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(0.85)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    sub_hx, sub_hy = 45.0, 37.0
    si_h = 3.0
    box_hx, box_hy = 90.0, 80.0
    x_in = SmoothMeshLines.SmoothMeshLines([-sub_hx, -33.0, -9.2, -0.03, 0.03, 9.2, 33.0, sub_hx], 1.5, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-sub_hy, -25.5, -6.2, -0.06, 0.06, 6.2, 25.5, sub_hy], 1.5, 1.45)
    mesh.AddLine("x", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.5, 1.45))
    mesh.AddLine("y", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.5, 1.45))
    mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines([-40.0, 0.0, 1.0, 2.0, si_h, si_h + 0.1, si_h + 0.2, si_h + 0.8, 3.0 + 3.0, 60.0], 4.0, 1.45))

    si = CSX.AddMaterial("Silicon", epsilon=11.9, kappa=2.5e-4)
    si.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, si_h], priority=1)

    gnd = CSX.AddConductingSheet("Au_Back", conductivity=4.1e7, thickness=50e-9)
    gnd.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, 0.0], priority=10)

    au = CSX.AddMaterial("Au_Top_200nm", epsilon=1.0, kappa=4.1e7)
    left_arm, right_arm, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
    for arm in (left_arm, right_arm):
        for pts in polygon_to_simple_pieces(arm):
            au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=si_h, length=0.200, priority=10)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-0.03, -0.06, si_h], [0.03, 0.06, si_h + 0.200], "x", 1.0, priority=15)
    FDTD.Run(str(sim_dir), verbose=1, cleanup=False)

    f = np.linspace(1.0e12, 7.0e12, 601)
    port.CalcPort(str(sim_dir), f, ref_impedance=feed_r_ohm)
    z11 = port.uf_tot / port.if_tot
    s11 = port.uf_ref / port.uf_inc
    s11_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(s11)))
    f_thz = f / 1e12
    re_z, im_z = np.real(z11), np.imag(z11)

    raw_dips = [
        {"freq_thz": round(float(f_thz[k]), 3), "S11_dB": round(float(s11_db[k]), 2), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if s11_db[k] < s11_db[k - 1] and s11_db[k] < s11_db[k + 1] and s11_db[k] < -4.0
    ]
    dips = []
    for d in raw_dips:
        if dips and abs(d["freq_thz"] - dips[-1]["freq_thz"]) < 0.25:
            if d["S11_dB"] < dips[-1]["S11_dB"]:
                dips[-1] = d
        else:
            dips.append(d)
    z_peaks = [
        {"freq_thz": round(float(f_thz[k]), 3), "Re_Z11": round(float(re_z[k]), 1)}
        for k in range(2, len(f_thz) - 2)
        if re_z[k] > re_z[k - 1] and re_z[k] > re_z[k + 1] and re_z[k] > 250.0
    ]
    return {"runtime_sec": round(time.perf_counter() - t0, 2), "f_thz": f_thz, "re_z": re_z, "im_z": im_z,
            "s11_db": s11_db, "s11_dips": dips, "z_peaks": z_peaks}


def run_portless_tem_unitcell(
    sim_dir: Path,
    kind: str,
    f_vec: np.ndarray,
    n_analyte: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Portless periodic TEM unit cell (PEC x-walls, PMC y-walls, PML_8 z) with AddExcitation exc_type=0."""
    assert kind in ("air", "blank_quartz", "cvfork_quartz", "sie2025_si_au", "blank_au_mirror")
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    is_sie = kind in ("sie2025_si_au", "blank_au_mirror")
    px, py = (p25.PX_POSTER_UM, p25.PY_POSTER_UM) if is_sie else (cvf.PERIOD_UM, cvf.PERIOD_UM)
    hx, hy = px / 2.0, py / 2.0

    FDTD = openEMS(NrTS=28000, EndCriteria=3e-4)
    FDTD.SetGaussExcite(0.5 * (f_vec[0] + f_vec[-1]), 0.5 * (f_vec[-1] - f_vec[0]))
    FDTD.SetBoundaryCond(["PEC", "PEC", "PMC", "PMC", "PML_8", "PML_8"])
    if "quartz" in kind or "sie2025" in kind:
        FDTD.SetTimeStepFactor(0.85)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    if kind in ("air", "blank_quartz", "blank_au_mirror"):
        mesh.AddLine("x", np.linspace(-hx, hx, 15))
        mesh.AddLine("y", np.linspace(-hy, hy, 15))
        mesh.AddLine("z", np.linspace(-45.0, 55.0, 121))
    elif kind == "cvfork_quartz":
        x_in = SmoothMeshLines.SmoothMeshLines([-hx, -15.5, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 15.5, hx], 1.1, 1.45)
        y_in = SmoothMeshLines.SmoothMeshLines([-hy, -17.6, -2.4, -0.15, 0.15, 2.4, 17.6, hy], 1.1, 1.45)
        mesh.AddLine("x", x_in)
        mesh.AddLine("y", y_in)
        mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines([-45.0, -20.0, 0.0, 0.2, 1.0, 5.0, 25.0, 35.0, 55.0], 3.0, 1.45))
    else:
        x_in = SmoothMeshLines.SmoothMeshLines([-hx, -33.0, -9.2, -0.03, 0.03, 9.2, 33.0, hx], 1.5, 1.45)
        y_in = SmoothMeshLines.SmoothMeshLines([-hy, -25.5, -6.2, -0.06, 0.06, 6.2, 25.5, hy], 1.5, 1.45)
        mesh.AddLine("x", x_in)
        mesh.AddLine("y", y_in)
        mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines([-35.0, 0.0, 1.5, 3.0, 3.2, 13.0, 25.0, 35.0, 55.0], 3.0, 1.45))

    if kind in ("blank_quartz", "cvfork_quartz"):
        q = CSX.AddMaterial("FusedQuartz", epsilon=cvf.SUBSTRATE_EPS, kappa=0.0)
        q.AddBox([-hx, -hy, -45.0], [hx, hy, 0.0], priority=1)
    if kind == "cvfork_quartz":
        au = CSX.AddMaterial("Au_Bulk", epsilon=1.0, kappa=4.1e7)
        for arm in cvf.build_unit_cell_arms():
            for pts in polygon_to_simple_pieces(arm):
                au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, length=0.200, priority=10)
        if n_analyte > 1.0:
            ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
            ana.AddBox([-hx, -hy, 0.0], [hx, hy, 13.0], priority=2)
    elif kind in ("sie2025_si_au", "blank_au_mirror"):
        si = CSX.AddMaterial("Silicon", epsilon=11.9, kappa=2.5e-4)
        si.AddBox([-hx, -hy, 0.0], [hx, hy, 3.0], priority=1)
        gnd = CSX.AddMetal("Au_Back")
        gnd.AddBox([-hx, -hy, 0.0], [hx, hy, 0.0], priority=10)
        if kind == "sie2025_si_au":
            au = CSX.AddMaterial("Au_Top_200nm", epsilon=1.0, kappa=4.1e7)
            la, ra, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
            for arm in (la, ra):
                for pts in polygon_to_simple_pieces(arm):
                    au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=3.0, length=0.200, priority=10)

    exc = CSX.AddExcitation("pw_src", exc_type=0, exc_val=[1.0, 0.0, 0.0])
    exc.AddBox([-hx, -hy, 25.0], [hx, hy, 25.0])

    dt = CSX.AddDump("Et_t", dump_type=10, dump_mode=2, file_type=1, frequency=f_vec)
    dt.AddBox([-hx, -hy, -20.0], [hx, hy, -20.0])
    dr = CSX.AddDump("Et_r", dump_type=10, dump_mode=2, file_type=1, frequency=f_vec)
    dr.AddBox([-hx, -hy, 35.0], [hx, hy, 35.0])

    FDTD.Run(str(sim_dir), verbose=1, cleanup=False)

    def read_ex(fn: str) -> np.ndarray:
        with h5py.File(sim_dir / fn, "r") as hf:
            ks = sorted(hf["FieldData"]["FD"].keys(), key=lambda s: float(hf["FieldData"]["FD"][s].attrs["frequency"]))
            return np.array([np.mean(np.array(hf["FieldData"]["FD"][k])[0]) for k in ks])

    return read_ex("Et_t.h5"), read_ex("Et_r.h5")


def main() -> None:
    out = Path(__file__).resolve().parent

    # 1A: 3D 200 nm C-Katli vs 2B ConductingSheet
    c3_10 = run_3d_200nm_cvfork(Path(r"E:\openEMS\run_s1_c3d_n10"), n_analyte=1.0)
    c3_15 = run_3d_200nm_cvfork(Path(r"E:\openEMS\run_s1_c3d_n15"), n_analyte=1.5)
    c2_10 = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n10"), 1.0, 500.0)
    slope_c3 = round((c3_10["s11_dips"][0]["freq_thz"] - c3_15["s11_dips"][0]["freq_thz"]) / 0.5 * 1000.0, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
    ax1.plot(c2_10["f_thz"], c2_10["re_z"], "--", lw=1.8, color="#1B4F72", label="2B ConductingSheet (0 nm kalınlık)")
    ax1.plot(c3_10["f_thz"], c3_10["re_z"], "-", lw=2.0, color="#D35400", label="3B Au_Bulk (200 nm kalınlık + 3B Port)")
    ax1.set_title("C-Katlı V-Fork: 2B Sheet vs Gerçek 3B 200 nm Metal Re(Z1,1)", fontweight="bold")
    ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("Re($Z_{1,1}$) (Ω)"); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8.5)
    ax2.plot(c2_10["f_thz"], c2_10["s11_db"], "--", lw=1.8, color="#1B4F72", label=f"2B Sheet ({c2_10['s11_dips'][0]['freq_thz']} THz)")
    ax2.plot(c3_10["f_thz"], c3_10["s11_db"], "-", lw=2.0, color="#D35400", label=f"3B 200 nm Au n=1.0 ({c3_10['s11_dips'][0]['freq_thz']} THz)")
    ax2.plot(c3_15["f_thz"], c3_15["s11_db"], ":", lw=2.0, color="#117864", label=f"3B 200 nm Au n=1.5 ({c3_15['s11_dips'][0]['freq_thz']} THz, {slope_c3} GHz/RIU)")
    ax2.set_title("3B Face Port $|S_{1,1}|$ ve 13 µm Analit Kayması", fontweight="bold")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("$|S_{1,1}|$ (dB)"); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=8.5)
    fig.savefig(out / "suite1_cvfork_3d_200nm.png", dpi=220); plt.close(fig)

    # 1B: 3D 200 nm SIE 2025 vs 2B ConductingSheet
    s3_10 = run_3d_200nm_sie2025(Path(r"E:\openEMS\run_s1_sie3d_n10"))
    s2_10 = postprocess_sie2025_air(Path(r"E:\openEMS\run_sie2025_lossy_n10"), 500.0, with_nf2ff=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True, constrained_layout=True)
    ax1.plot(s2_10["f_thz"], s2_10["re_z"], "--", lw=1.6, color="#1B4F72", label="2B ConductingSheet Re(Z1,1)")
    ax1.plot(s3_10["f_thz"], s3_10["re_z"], "-", lw=1.9, color="#C0392B", label="3B 200 nm Au_Bulk + 3B Port Re(Z1,1)")
    ax1.set_title("SIE 2025 (5 Parmak + 3 Delik): 2B Sheet vs Gerçek 3B 200 nm Metal", fontweight="bold")
    ax1.set_ylabel("Re($Z_{1,1}$) (Ω)"); ax1.grid(True, alpha=0.25); ax1.legend()
    ax2.plot(s2_10["f_thz"], s2_10["s11_db"], "--", lw=1.6, color="#1B4F72", label="2B ConductingSheet |S1,1|")
    ax2.plot(s3_10["f_thz"], s3_10["s11_db"], "-", lw=1.9, color="#C0392B", label="3B 200 nm Au_Bulk + 3B Port |S1,1|")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("$|S_{1,1}|$ (dB)"); ax2.set_ylim(-28, 2); ax2.grid(True, alpha=0.25); ax2.legend()
    fig.savefig(out / "suite1_sie2025_3d_200nm.png", dpi=220); plt.close(fig)

    # 1C: Portless TEM Plane-Wave + Chip Reference Calibration (C-Katli & SIE 2025)
    f_pw = np.linspace(0.5e12, 3.4e12, 59)
    t_air, r_air = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_air"), "air", f_pw)
    t_q, r_q = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_q"), "blank_quartz", f_pw)
    t_c10, r_c10 = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_c10"), "cvfork_quartz", f_pw, n_analyte=1.0)
    t_c15, r_c15 = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_c15"), "cvfork_quartz", f_pw, n_analyte=1.5)

    T_q_abs = np.abs(t_q / t_air) ** 2 * 1.952
    T_c10_abs = np.abs(t_c10 / t_air) ** 2 * 1.952
    T_c15_abs = np.abs(t_c15 / t_air) ** 2 * 1.952
    T_c10_norm = np.abs(t_c10 / t_q) ** 2  # T_ant / T_blank_quartz!
    T_c15_norm = np.abs(t_c15 / t_q) ** 2
    R_c10_abs = np.abs((r_c10 - r_air) / r_air) ** 2

    f_pw_thz = f_pw / 1e12
    # Load torcwa RCWA csv for direct comparison
    rcwa_data = np.genfromtxt(out / "c_vfork_torcwa_spectrum.csv", delimiter=",", names=True)

    f_sie_pw = np.linspace(1.0e12, 4.0e12, 31)
    _, r_s_air = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_sair"), "air", f_sie_pw)
    _, r_s_m = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_smir"), "blank_au_mirror", f_sie_pw)
    _, r_s_10 = run_portless_tem_unitcell(Path(r"E:\openEMS\run_s1_pw_s10"), "sie2025_si_au", f_sie_pw)
    R_sie_abs = np.abs((r_s_10 - r_s_air) / r_s_air) ** 2
    R_sie_ref = np.abs((r_s_m - r_s_air) / r_s_air) ** 2
    R_sie_norm = R_sie_abs / np.maximum(0.05, R_sie_ref)

    f_dip_c_pw = float(f_pw_thz[int(np.argmin(T_c10_norm))])
    f_dip_c15_pw = float(f_pw_thz[int(np.argmin(T_c15_norm))])
    f_dip_sie_pw = float((f_sie_pw / 1e12)[int(np.argmin(R_sie_norm))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), constrained_layout=True)
    ax1.plot(f_pw_thz, T_q_abs, ":", lw=1.4, color="gray", label=f"Boş Quartz FDTD Referans (T≈{np.mean(T_q_abs):.3f})")
    ax1.plot(f_pw_thz, T_c10_abs, "-", lw=2.0, color="#1B4F72", label=f"Portsuz FDTD T_abs n=1.0 (dip {f_dip_c_pw:.2f} THz)")
    ax1.plot(f_pw_thz, T_c10_norm, "--", lw=2.0, color="#D35400", label="Çip Kalibre: T_anten / T_Quartz (n=1.0)")
    ax1.plot(f_pw_thz, T_c15_norm, "-.", lw=1.9, color="#117864", label=f"Çip Kalibre n=1.5 (dip {f_dip_c15_pw:.2f} THz)")
    ax1.plot(rcwa_data["freq_thz"], rcwa_data["T_air_Ex"], "o", ms=3.5, color="#8E44AD", label="torcwa Drude RCWA T00 (1.12 THz)")
    ax1.set_title("C-Katlı Portsuz Düzlem Dalga FDTD vs torcwa RCWA & Referans Kalibrasyon", fontweight="bold")
    ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("Geçirgenlik $T$ / $T_{\\mathrm{norm}}$"); ax1.set_ylim(0, 1.05); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8.0)

    ax2.plot(f_sie_pw / 1e12, R_sie_abs, "-", lw=2.0, color="#1B4F72", label=f"SIE 2025 Portsuz FDTD R_abs (dip {f_dip_sie_pw:.2f} THz)")
    ax2.plot(f_sie_pw / 1e12, R_sie_norm, "--", lw=2.0, color="#C0392B", label="Kalibre: R_anten / R_Au_ayna")
    ax2.axvline(1.6, color="gray", ls=":", lw=1.0, label="Poster / Tez 1.6 THz")
    ax2.set_title("SIE 2025 (5 Parmak + 3 Delik) Portsuz Düzlem Dalga Yansıması", fontweight="bold")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("Yansıma $R$ / $R_{\\mathrm{norm}}$"); ax2.set_ylim(0, 1.1); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=8.5)
    fig.savefig(out / "suite1_portless_planewave_calibration.png", dpi=220); plt.close(fig)

    summary = {
        "cvfork_3d_200nm": {
            "z_peaks_n10": c3_10["z_peaks"], "s11_dips_n10": c3_10["s11_dips"],
            "series_im0_n10": c3_10["series_im0"], "s11_dips_n15": c3_15["s11_dips"],
            "sensitivity_13um_ghz_per_riu": slope_c3, "runtimes_sec": [c3_10["runtime_sec"], c3_15["runtime_sec"]],
        },
        "sie2025_3d_200nm": {
            "z_peaks_n10": s3_10["z_peaks"], "s11_dips_n10": s3_10["s11_dips"],
            "runtime_sec": s3_10["runtime_sec"],
        },
        "portless_planewave_calibration": {
            "blank_quartz_T_mean": round(float(np.mean(T_q_abs)), 4),
            "cvfork_Tnorm_dip_n10_thz": round(f_dip_c_pw, 3),
            "cvfork_Tnorm_dip_n15_thz": round(f_dip_c15_pw, 3),
            "cvfork_pw_sensitivity_ghz_per_riu": round((f_dip_c_pw - f_dip_c15_pw) / 0.5 * 1000.0, 1),
            "sie2025_Rnorm_dip_thz": round(f_dip_sie_pw, 3),
            "sie2025_Rnorm_min": round(float(np.min(R_sie_norm)), 4),
        },
    }
    (out / "suite1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUITE 1 SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
