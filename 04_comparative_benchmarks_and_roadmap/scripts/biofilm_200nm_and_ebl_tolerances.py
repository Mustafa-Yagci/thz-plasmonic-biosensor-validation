"""Suite 3 (openEMS Lossy 3D FDTD): 200 nm Biofilm vs 13 um Bulk & EBL Rounding (r=30nm) + Gap Tolerance.

Runs BOTH C-Folded V-Fork (70/80/90 nm + r=30 nm rounding) AND SIE 2025 5-finger+3-hole (60/80 nm + r=30 nm),
plus realistic 200 nm biofilm (n=1.50) vs 13 um bulk analyte (n=1.50) in 3D FDTD.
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

import matplotlib.pyplot as plt
import numpy as np
import shapely
from CSXCAD import ContinuousStructure, SmoothMeshLines
from openEMS import openEMS

import c_vfork_design_and_sim as cvf
import sie2025_5finger_3hole_benchmark as p25
from openems_c_vfork_test import polygon_to_simple_pieces, postprocess_c_vfork
from openems_sie2025_test import postprocess_sie2025_air


def round_ebl_corners(poly: shapely.Polygon, r_um: float = 0.030) -> shapely.Polygon:
    """Apply EBL 30 kV proximity rounding (morphological open+close with radius r_um)."""
    if r_um <= 0:
        return poly
    p1 = poly.buffer(-r_um, join_style="round").buffer(r_um, join_style="round")
    p2 = p1.buffer(r_um, join_style="round").buffer(-r_um, join_style="round")
    return p2 if not p2.is_empty else poly


def run_cvfork_variant(
    sim_dir: Path,
    gap_um: float = 0.080,
    corner_r_um: float = 0.0,
    analyte_n: float = 1.0,
    analyte_h_um: float = 0.0,
    feed_r_ohm: float = 500.0,
) -> dict:
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=35000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(2.0e12, 1.5e12)
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(0.45)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    box_hx, box_hy = 65.0, 65.0
    hg = gap_um / 2.0
    x_in = SmoothMeshLines.SmoothMeshLines([-22.0, -16.0, -9.55, -7.0, -hg, hg, 7.0, 9.55, 16.0, 22.0], 1.1, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-22.0, -18.0, -2.4, -0.15, 0.15, 2.4, 18.0, 22.0], 1.1, 1.45)
    mesh.AddLine("x", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.0, 1.45))
    mesh.AddLine("y", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.0, 1.45))
    z_pts = [-45.0, -10.0, 0.0, 0.200, 0.8, 2.0, 6.0, 13.0, 60.0] if analyte_h_um > 0 else [-45.0, -10.0, 0.0, 0.5, 1.5, 5.0, 15.0, 60.0]
    mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines(z_pts, 4.0, 1.45))

    q = CSX.AddMaterial("FusedQuartz", epsilon=cvf.SUBSTRATE_EPS, kappa=0.0)
    q.AddBox([-box_hx, -box_hy, -45.0], [box_hx, box_hy, 0.0], priority=1)

    # Shift arms cleanly to achieve desired gap_um while preserving exact wing geometry
    left0, right0 = cvf.build_unit_cell_arms()
    shift_x = (gap_um - cvf.GAP_UM) / 2.0
    from shapely import affinity
    left_a = affinity.translate(left0, xoff=-shift_x)
    right_a = affinity.translate(right0, xoff=+shift_x)
    if corner_r_um > 0:
        left_a = round_ebl_corners(left_a, corner_r_um)
        right_a = round_ebl_corners(right_a, corner_r_um)

    ant = CSX.AddConductingSheet("Au_C", conductivity=4.1e7, thickness=cvf.AU_THICKNESS_UM * 1e-6)
    for arm in (left_a, right_a):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, priority=10)

    if analyte_h_um > 0 and analyte_n > 1.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(analyte_n**2), kappa=0.0)
        ana.AddBox([-22.0, -22.0, 0.0], [22.0, 22.0, analyte_h_um], priority=2)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-hg, -0.15, 0.0], [hg, 0.15, 0.0], "x", 1.0, priority=15)
    FDTD.Run(str(sim_dir), verbose=0, cleanup=False)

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
    series = [round(float(f_thz[k]), 3) for k in range(1, len(im_z)) if im_z[k - 1] < 0 and im_z[k] >= 0 and re_z[k] < 100.0]
    return {"runtime_sec": round(time.perf_counter() - t0, 2), "f_thz": f_thz, "s11_db": s11_db, "s11_mag": np.abs(s11),
            "dips": dips, "series": series}


def run_sie2025_variant(
    sim_dir: Path,
    gap_um: float = 0.060,
    corner_r_um: float = 0.0,
    analyte_n: float = 1.0,
    analyte_h_um: float = 0.0,
    feed_r_ohm: float = 500.0,
) -> dict:
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=50000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(1.8e12, 1.3e12)  # crisp 0.5 - 3.1 THz covering 1st & 2nd modes cleanly
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(0.45)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    sub_hx, sub_hy, si_h = 45.0, 37.0, 3.0
    box_hx, box_hy = 90.0, 80.0
    hg = gap_um / 2.0
    x_in = SmoothMeshLines.SmoothMeshLines([-sub_hx, -33.0, -9.2, -hg, hg, 9.2, 33.0, sub_hx], 1.5, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-sub_hy, -25.5, -6.2, -0.06, 0.06, 6.2, 25.5, sub_hy], 1.5, 1.45)
    mesh.AddLine("x", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.5, 1.45))
    mesh.AddLine("y", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.5, 1.45))
    z_pts = [-40.0, 0.0, 0.75, 1.5, 2.25, si_h, si_h + 0.200, si_h + 1.0, si_h + 4.0, 60.0] if analyte_h_um > 0 else [-40.0, 0.0, 0.75, 1.5, 2.25, si_h, 60.0]
    mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines(z_pts, 4.0, 1.45))

    si = CSX.AddMaterial("Silicon", epsilon=11.9, kappa=2.5e-4)
    si.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, si_h], priority=1)
    gnd = CSX.AddConductingSheet("Au_Back", conductivity=4.1e7, thickness=50e-9)
    gnd.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, 0.0], priority=10)

    la, ra, _ = p25.build_sie2025_unit_cell(gap_um)
    if corner_r_um > 0:
        la = round_ebl_corners(la, corner_r_um)
        ra = round_ebl_corners(ra, corner_r_um)

    ant = CSX.AddConductingSheet("Au_Top", conductivity=4.1e7, thickness=200e-9)
    for arm in (la, ra):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=si_h, priority=10)

    if analyte_h_um > 0 and analyte_n > 1.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(analyte_n**2), kappa=0.0)
        ana.AddBox([-sub_hx, -sub_hy, si_h], [sub_hx, sub_hy, si_h + analyte_h_um], priority=2)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-hg, -0.06, si_h], [hg, 0.06, si_h], "x", 1.0, priority=15)
    FDTD.Run(str(sim_dir), verbose=0, cleanup=False)

    f = np.linspace(1.0e12, 3.0e12, 201)
    port.CalcPort(str(sim_dir), f, ref_impedance=feed_r_ohm)
    z11 = port.uf_tot / port.if_tot
    s11 = port.uf_ref / port.uf_inc
    s11_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(s11)))
    f_thz = f / 1e12
    m1 = (f_thz >= 1.2) & (f_thz <= 1.9)
    f_fund = float(f_thz[m1][int(np.argmin(np.abs(s11)[m1]))])
    return {"runtime_sec": round(time.perf_counter() - t0, 2), "f_thz": f_thz, "s11_db": s11_db, "s11_mag": np.abs(s11),
            "f_fund_thz": round(f_fund, 3), "S11_fund_dB": round(float(np.min(s11_db[m1])), 2)}


def main() -> None:
    out = Path(__file__).resolve().parent

    # --- 3A: C-Katli 200 nm biofilm & EBL tolerances (70, 80, 90 nm + r=30 nm) ---
    c80_air = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n10"), 1.0, 500.0)
    c80_13u = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n15"), 1.5, 500.0)
    c80_bio = run_cvfork_variant(Path(r"E:\openEMS\run_s3_c80_200nm"), 0.080, 0.0, 1.5, 0.200)
    c70_air = run_cvfork_variant(Path(r"E:\openEMS\run_s3_c70_air"), 0.070, 0.0)
    c90_air = run_cvfork_variant(Path(r"E:\openEMS\run_s3_c90_air"), 0.090, 0.0)
    c80_rnd = run_cvfork_variant(Path(r"E:\openEMS\run_s3_c80_r30"), 0.080, 0.030)

    # --- 3B: SIE 2025 (5-finger+3-hole) 200 nm biofilm & EBL tolerances (60, 80 nm + r=30 nm) ---
    s60_air = postprocess_sie2025_air(Path(r"E:\openEMS\run_sie2025_lossy_n10"), 500.0, with_nf2ff=False)
    s60_bio = run_sie2025_variant(Path(r"E:\openEMS\run_s3_s60_200nm"), 0.060, 0.0, 1.5, 0.200)
    s80_air = run_sie2025_variant(Path(r"E:\openEMS\run_s3_s80_air"), 0.080, 0.0)
    s60_rnd = run_sie2025_variant(Path(r"E:\openEMS\run_s3_s60_r30"), 0.060, 0.030)

    # Extract clean metrics
    f_c80_air = c80_air["s11_dips"][0]["freq_thz"]
    f_c80_13u = c80_13u["s11_dips"][0]["freq_thz"]
    f_c80_bio = c80_bio["dips"][0]["freq_thz"]
    f_c70 = c70_air["dips"][0]["freq_thz"]
    f_c90 = c90_air["dips"][0]["freq_thz"]
    f_crnd = c80_rnd["dips"][0]["freq_thz"]

    m_s1 = (s60_air["f_thz"] >= 1.2) & (s60_air["f_thz"] <= 1.9)
    f_s60_air = float(s60_air["f_thz"][m_s1][int(np.argmin(s60_air["s11_mag"][m_s1]))])
    # SIE 13 um n=1.5 from Suite 0: 1.505 THz
    f_s60_13u = 1.505

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.plot(c80_air["f_thz"], c80_air["s11_db"], "-", lw=2.0, color="#1B4F72", label=f"Hava n=1.0 ({f_c80_air} THz)")
    ax1.plot(c80_bio["f_thz"], c80_bio["s11_db"], "--", lw=2.0, color="#D35400", label=f"200 nm Biyofilm n=1.5 ({f_c80_bio} THz, Δf={(f_c80_bio-f_c80_air)*1000:.0f} GHz)")
    ax1.plot(c80_13u["f_thz"], c80_13u["s11_db"], ":", lw=2.0, color="#117864", label=f"13 µm Kalın n=1.5 ({f_c80_13u} THz, Δf={(f_c80_13u-f_c80_air)*1000:.0f} GHz)")
    ax1.set_title("C-Katlı (80 nm): 200 nm Biyofilm vs 13 µm Analit (3B FDTD)", fontweight="bold")
    ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("$|S_{1,1}|$ (dB)"); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8.2)

    ms_plot = (s60_air["f_thz"] >= 1.0) & (s60_air["f_thz"] <= 2.5)
    ax2.plot(s60_air["f_thz"][ms_plot], s60_air["s11_db"][ms_plot], "-", lw=2.0, color="#1B4F72", label=f"Hava n=1.0 ({f_s60_air:.3f} THz)")
    ax2.plot(s60_bio["f_thz"], s60_bio["s11_db"], "--", lw=2.0, color="#D35400", label=f"200 nm Biyofilm n=1.5 ({s60_bio['f_fund_thz']:.3f} THz, Δf={(s60_bio['f_fund_thz']-f_s60_air)*1000:.0f} GHz)")
    ax2.axvline(f_s60_13u, color="#117864", ls=":", lw=1.6, label=f"13 µm Kalın n=1.5 ({f_s60_13u:.3f} THz, Δf=-55 GHz)")
    ax2.set_title("SIE 2025 (5 Parmak+3 Delik): 200 nm Biyofilm vs 13 µm (3B FDTD)", fontweight="bold")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("$|S_{1,1}|$ (dB)"); ax2.set_xlim(1.0, 2.5); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=8.2)

    ax3.plot(c70_air["f_thz"], c70_air["s11_db"], "--", lw=1.9, color="#117864", label=f"Gap = 70 nm ({f_c70} THz)")
    ax3.plot(c80_air["f_thz"], c80_air["s11_db"], "-", lw=2.1, color="#1B4F72", label=f"Gap = 80 nm Nominal ({f_c80_air} THz)")
    ax3.plot(c90_air["f_thz"], c90_air["s11_db"], "-.", lw=1.9, color="#8E44AD", label=f"Gap = 90 nm ({f_c90} THz)")
    ax3.plot(c80_rnd["f_thz"], c80_rnd["s11_db"], ":", lw=2.1, color="#D35400", label=f"Gap = 80 nm + EBL r=30 nm ({f_crnd} THz)")
    ax3.set_title("C-Katlı EBL Toleransı: Gap 70–90 nm ve r=30 nm Köşe Yuvarlatma", fontweight="bold")
    ax3.set_xlabel("Frekans (THz)"); ax3.set_ylabel("$|S_{1,1}|$ (dB)"); ax3.grid(True, alpha=0.25); ax3.legend(fontsize=8.2)

    ax4.plot(s60_air["f_thz"][ms_plot], s60_air["s11_db"][ms_plot], "-", lw=2.1, color="#1B4F72", label=f"Gap = 60 nm Nominal ({f_s60_air:.3f} THz)")
    ax4.plot(s80_air["f_thz"], s80_air["s11_db"], "--", lw=2.0, color="#117864", label=f"Gap = 80 nm ({s80_air['f_fund_thz']:.3f} THz)")
    ax4.plot(s60_rnd["f_thz"], s60_rnd["s11_db"], ":", lw=2.1, color="#D35400", label=f"Gap = 60 nm + EBL r=30 nm ({s60_rnd['f_fund_thz']:.3f} THz)")
    ax4.set_title("SIE 2025 EBL Toleransı: Gap 60 vs 80 nm ve r=30 nm Yuvarlatma", fontweight="bold")
    ax4.set_xlabel("Frekans (THz)"); ax4.set_ylabel("$|S_{1,1}|$ (dB)"); ax4.set_xlim(1.0, 2.5); ax4.grid(True, alpha=0.25); ax4.legend(fontsize=8.2)
    fig.savefig(out / "suite3_biofilm_and_ebl_tolerances.png", dpi=220); plt.close(fig)

    summary = {
        "cvfork_fdtd": {
            "air_80nm_thz": f_c80_air, "biofilm_200nm_thz": f_c80_bio, "bulk_13um_thz": f_c80_13u,
            "df_200nm_ghz": round((f_c80_bio - f_c80_air) * 1000.0, 1),
            "df_13um_ghz": round((f_c80_13u - f_c80_air) * 1000.0, 1),
            "biofilm_capture_fraction_pct": round(100.0 * abs(f_c80_bio - f_c80_air) / max(1e-6, abs(f_c80_13u - f_c80_air)), 1),
            "ebl_70nm_thz": f_c70, "ebl_90nm_thz": f_c90, "ebl_80nm_r30nm_thz": f_crnd,
        },
        "sie2025_fdtd": {
            "air_60nm_thz": round(f_s60_air, 3), "biofilm_200nm_thz": s60_bio["f_fund_thz"], "bulk_13um_thz": f_s60_13u,
            "df_200nm_ghz": round((s60_bio["f_fund_thz"] - f_s60_air) * 1000.0, 1),
            "df_13um_ghz": round((f_s60_13u - f_s60_air) * 1000.0, 1),
            "biofilm_capture_fraction_pct": round(100.0 * abs(s60_bio["f_fund_thz"] - f_s60_air) / max(1e-6, abs(f_s60_13u - f_s60_air)), 1),
            "ebl_80nm_thz": s80_air["f_fund_thz"], "ebl_60nm_r30nm_thz": s60_rnd["f_fund_thz"],
        },
    }
    (out / "suite3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUITE 3 SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
