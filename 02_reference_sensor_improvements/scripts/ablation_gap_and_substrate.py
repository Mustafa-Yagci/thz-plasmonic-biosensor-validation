"""Controlled One-Variable-at-a-Time FDTD Ablations with Lossy Au (ConductingSheet).

Part 1 (--part gap):
  Scalici Thesis Hole V-Fork (3-finger + 1-hole, 3 um Si + 50 nm Au_Back, 200 nm Au_Top)
  at nominal Gap = 60 nm vs SEM-measured Gap = 80 nm, for n = 1.0 and n = 1.5 (13 um analyte).

Part 2 (--part substrate):
  C-Folded Perforated V-Fork (fixed 80 nm gap, 200 nm lossy Au) across 3 substrates:
    - S1: Semi-infinite Fused Quartz (eps_r = 3.81, already computed in run_cvfork_lossy_*)
    - S2: Semi-infinite Silicon (eps_r = 11.9, sigma = 2.5e-4 S/m, no mirror)
    - S3: Thesis Stack (3 um Silicon + 50 nm Au back reflector)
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import CSXCAD
import h5py
import matplotlib.pyplot as plt
import numpy as np
import openEMS as oem
from CSXCAD import ContinuousStructure, SmoothMeshLines
from openEMS import openEMS

import c_vfork_design_and_sim as cvf
import scalici_hole_vfork_benchmark as sc
from openems_c_vfork_test import polygon_to_simple_pieces, postprocess_c_vfork


def run_scalici_gap_fdtd(
    sim_dir: Path,
    gap_um: float,
    n_analyte: float = 1.0,
    analyte_thick_um: float = 13.0,
    feed_r_ohm: float = 500.0,
    with_dump: bool = False,
) -> dict:
    """Run lossy-Au 3D FDTD (1 - 5.5 THz) for Scalici 3-finger + 1-hole V-Fork."""
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=45000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(3.25e12, 2.25e12)  # 1.0 - 5.5 THz (covers all 4 thesis modes: 1.5, 2.6, 3.8, 5.1)
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(0.45)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    sub_hx, sub_hy = 40.0, 24.0
    si_h = sc.SI_THICK_UM
    box_hx, box_hy = 82.0, 62.0
    hg = gap_um / 2.0

    x_in = SmoothMeshLines.SmoothMeshLines([-sub_hx, -31.5, -9.0, -hg, hg, 9.0, 31.5, sub_hx], 1.5, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-sub_hy, -15.5, -2.0, -0.06, 0.06, 2.0, 15.5, sub_hy], 1.5, 1.45)
    mesh.AddLine("x", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.5, 1.45))
    mesh.AddLine("y", SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.5, 1.45))
    mesh.AddLine("z", SmoothMeshLines.SmoothMeshLines([-35.0, 0.0, 0.75, 1.5, 2.25, si_h, 55.0], 4.0, 1.45))

    si = CSX.AddMaterial("Silicon", epsilon=sc.SI_EPS_R, kappa=sc.SI_SIGMA_S_M)
    si.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, si_h], priority=1)

    gnd = CSX.AddConductingSheet("Au_Back", conductivity=4.1e7, thickness=sc.AU_BACK_UM * 1e-6)
    gnd.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, 0.0], priority=10)

    ant = CSX.AddConductingSheet("Au_Top", conductivity=4.1e7, thickness=sc.AU_TOP_UM * 1e-6)
    left_arm, right_arm, _ = sc.build_scalici_unit_cell(gap_um)
    for arm in (left_arm, right_arm):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=si_h, priority=10)

    if n_analyte > 1.0 and analyte_thick_um > 0.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
        ana.AddBox([-sub_hx, -sub_hy, si_h], [sub_hx, sub_hy, si_h + analyte_thick_um], priority=2)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-hg, -0.06, si_h], [hg, 0.06, si_h], "x", 1.0, priority=15)

    if with_dump:
        ef_dump = CSX.AddDump("Et_fd", dump_type=10, dump_mode=2, file_type=1, frequency=[1.55e12])
        ef_dump.AddBox([-34.0, -18.0, si_h], [34.0, 18.0, si_h])

    FDTD.Run(str(sim_dir), verbose=1, cleanup=False)

    f = np.linspace(1.0e12, 5.5e12, 451)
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

    e_max_gap = None
    h5_f = sim_dir / "Et_fd.h5"
    if with_dump and h5_f.exists():
        with h5py.File(h5_f, "r") as hf:
            fk = sorted(hf["FieldData"]["FD"].keys())[0]
            e_arr = np.squeeze(np.sqrt(np.sum(np.abs(np.array(hf["FieldData"]["FD"][fk])) ** 2, axis=0)))
            e_max_gap = float(np.max(e_arr))

    return {
        "gap_nm": round(gap_um * 1000.0),
        "n_analyte": n_analyte,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_mag": np.abs(s11),
        "s11_dips": dips,
        "e_max_gap": e_max_gap,
    }


def run_cvfork_substrate_fdtd(
    sim_dir: Path,
    mode: str,
    n_analyte: float = 1.0,
    analyte_thick_um: float = 13.0,
    feed_r_ohm: float = 500.0,
) -> dict:
    """Run C-Folded V-Fork (fixed 80 nm gap, 200 nm lossy Au) on Silicon or Thesis Si+Au stack."""
    assert mode in ("si_semiinf", "si_3um_au")
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(NrTS=45000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(2.0e12, 1.5e12)  # 0.5 - 3.5 THz
    FDTD.SetBoundaryCond(["PML_8"] * 6)
    FDTD.SetTimeStepFactor(0.45)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    box_hx, box_hy = 70.0, 70.0
    sub_hx, sub_hy = 26.0, 26.0
    z_top_ant = sc.SI_THICK_UM if mode == "si_3um_au" else 0.0

    x_in = SmoothMeshLines.SmoothMeshLines([-26.0, -16.0, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 16.0, 26.0], 1.1, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-26.0, -18.0, -2.4, -0.15, 0.15, 2.4, 18.0, 26.0], 1.1, 1.45)
    x_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.0, 1.45)
    y_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.0, 1.45)
    z_pts = [-40.0, 0.0, 0.75, 1.5, 2.25, 3.0, 4.0, 8.0, 16.0, 65.0] if mode == "si_3um_au" else [-50.0, -10.0, 0.0, 0.5, 1.5, 5.0, 13.0, 65.0]
    z_full = SmoothMeshLines.SmoothMeshLines(z_pts, 4.0, 1.45)
    mesh.AddLine("x", x_full)
    mesh.AddLine("y", y_full)
    mesh.AddLine("z", z_full)

    si = CSX.AddMaterial("Silicon", epsilon=sc.SI_EPS_R, kappa=sc.SI_SIGMA_S_M)
    if mode == "si_semiinf":
        si.AddBox([-box_hx, -box_hy, -50.0], [box_hx, box_hy, 0.0], priority=1)
    else:
        si.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, sc.SI_THICK_UM], priority=1)
        gnd = CSX.AddConductingSheet("Au_Back", conductivity=4.1e7, thickness=sc.AU_BACK_UM * 1e-6)
        gnd.AddBox([-sub_hx, -sub_hy, 0.0], [sub_hx, sub_hy, 0.0], priority=10)

    ant = CSX.AddConductingSheet("Au_C_VFork", conductivity=4.1e7, thickness=cvf.AU_THICKNESS_UM * 1e-6)
    left_arm, right_arm = cvf.build_unit_cell_arms()
    for arm in (left_arm, right_arm):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=z_top_ant, priority=10)

    if n_analyte > 1.0 and analyte_thick_um > 0.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
        ana.AddBox([-sub_hx, -sub_hy, z_top_ant], [sub_hx, sub_hy, z_top_ant + analyte_thick_um], priority=2)

    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-0.04, -0.15, z_top_ant], [0.04, 0.15, z_top_ant], "x", 1.0, priority=15)
    nf2ff = FDTD.CreateNF2FFBox() if (mode == "si_3um_au" and n_analyte == 1.0) else None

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
    if nf2ff is not None and dips:
        theta_deg = np.arange(-180.0, 181.0, 2.0)
        csx_nf = ContinuousStructure()
        nf_box = oem.nf2ff.nf2ff(
            csx_nf, "nf2ff",
            [float(x_full[9]) * 1e-6, float(y_full[9]) * 1e-6, float(z_full[9]) * 1e-6],
            [float(x_full[-10]) * 1e-6, float(y_full[-10]) * 1e-6, float(z_full[-10]) * 1e-6],
        )
        nf_res = nf_box.CalcNF2FF(str(sim_dir), dips[0]["freq_thz"] * 1e12, theta_deg, [0.0, 90.0],
                                  center=[0.0, 0.0, z_top_ant * 1e-6], outfile="nf_sub.h5", read_cached=False)
        if nf_res.Dmax[0] > 0:
            dmax_dbi = round(float(10.0 * np.log10(nf_res.Dmax[0])), 2)

    return {
        "mode": mode,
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
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("gap", "substrate", "all"), default="all")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent

    if args.part in ("gap", "all"):
        g60_10 = run_scalici_gap_fdtd(Path(r"E:\openEMS\run_ablation_g60_n10"), 0.060, 1.0, with_dump=True)
        g60_15 = run_scalici_gap_fdtd(Path(r"E:\openEMS\run_ablation_g60_n15"), 0.060, 1.5, with_dump=False)
        g80_10 = run_scalici_gap_fdtd(Path(r"E:\openEMS\run_ablation_g80_n10"), 0.080, 1.0, with_dump=True)
        g80_15 = run_scalici_gap_fdtd(Path(r"E:\openEMS\run_ablation_g80_n15"), 0.080, 1.5, with_dump=False)

        mask1 = (g60_10["f_thz"] >= 1.0) & (g60_10["f_thz"] <= 2.1)
        f1 = g60_10["f_thz"][mask1]
        f60_a = float(f1[int(np.argmax(g60_10["s11_mag"][mask1] < 0.0))])
        # Fundamental dip minimum in 1.0 - 2.1 THz
        f60_10 = float(f1[int(np.argmin(g60_10["s11_mag"][mask1]))])
        f60_15 = float(f1[int(np.argmin(g60_15["s11_mag"][mask1]))])
        f80_10 = float(f1[int(np.argmin(g80_10["s11_mag"][mask1]))])
        f80_15 = float(f1[int(np.argmin(g80_15["s11_mag"][mask1]))])
        s60 = round((f60_10 - f60_15) / 0.5 * 1000.0, 1)
        s80 = round((f80_10 - f80_15) / 0.5 * 1000.0, 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
        ax1.plot(g60_10["f_thz"], g60_10["s11_db"], "-", lw=2.0, color="#1B4F72", label="Gap = 60 nm (Tez Nominal)")
        ax1.plot(g80_10["f_thz"], g80_10["s11_db"], "--", lw=2.0, color="#D35400", label="Gap = 80 nm (SEM Reel)")
        ax1.set_title("Tez Hole V-Fork (3 Parmak+1 Delik): 60 nm vs 80 nm Bant", fontweight="bold")
        ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("$|S_{1,1}|$ (dB)"); ax1.grid(True, alpha=0.25); ax1.legend()

        ax2.plot(f1, g60_10["s11_mag"][mask1], "-", lw=2.0, color="#1B4F72", label=f"60 nm n=1.0 ({f60_10:.3f} THz)")
        ax2.plot(f1, g60_15["s11_mag"][mask1], ":", lw=2.0, color="#1B4F72", label=f"60 nm n=1.5 ({f60_15:.3f} THz, {s60} GHz/RIU)")
        ax2.plot(f1, g80_10["s11_mag"][mask1], "-", lw=2.0, color="#D35400", label=f"80 nm n=1.0 ({f80_10:.3f} THz)")
        ax2.plot(f1, g80_15["s11_mag"][mask1], ":", lw=2.0, color="#D35400", label=f"80 nm n=1.5 ({f80_15:.3f} THz, {s80} GHz/RIU)")
        ax2.set_title("Temel Modda 60 nm vs 80 nm Analit Duyarlılığı (13 µm)", fontweight="bold")
        ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("$R_{1,1}=|S_{1,1}|$"); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=8.2)
        fig.savefig(out / "ablation_60nm_vs_80nm_gap.png", dpi=220)
        plt.close(fig)

        gap_summary = {
            "gap_60nm": {
                "dips_air": g60_10["s11_dips"],
                "fund_n10_thz": round(f60_10, 3),
                "fund_n15_thz": round(f60_15, 3),
                "sensitivity_ghz_per_riu": s60,
                "e_max_gap": g60_10["e_max_gap"],
                "runtimes_sec": [g60_10["runtime_sec"], g60_15["runtime_sec"]],
            },
            "gap_80nm": {
                "dips_air": g80_10["s11_dips"],
                "fund_n10_thz": round(f80_10, 3),
                "fund_n15_thz": round(f80_15, 3),
                "sensitivity_ghz_per_riu": s80,
                "e_max_gap": g80_10["e_max_gap"],
                "runtimes_sec": [g80_10["runtime_sec"], g80_15["runtime_sec"]],
            },
            "field_ratio_60_over_80": round(g60_10["e_max_gap"] / g80_10["e_max_gap"], 3) if (g60_10["e_max_gap"] and g80_10["e_max_gap"]) else None,
        }
        (out / "ablation_gap_summary.json").write_text(json.dumps(gap_summary, indent=2), encoding="utf-8")
        print("GAP ABLATION SUMMARY:", json.dumps(gap_summary, indent=2))

    if args.part in ("substrate", "all"):
        q10 = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n10"), 1.0, 500.0)
        q15 = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n15"), 1.5, 500.0)
        si10 = run_cvfork_substrate_fdtd(Path(r"E:\openEMS\run_ablation_sub_si_n10"), "si_semiinf", 1.0)
        si15 = run_cvfork_substrate_fdtd(Path(r"E:\openEMS\run_ablation_sub_si_n15"), "si_semiinf", 1.5)
        au10 = run_cvfork_substrate_fdtd(Path(r"E:\openEMS\run_ablation_sub_siau_n10"), "si_3um_au", 1.0)
        au15 = run_cvfork_substrate_fdtd(Path(r"E:\openEMS\run_ablation_sub_siau_n15"), "si_3um_au", 1.5)

        def sens(r10, r15):
            f10 = r10["s11_dips"][0]["freq_thz"] if r10["s11_dips"] else float(r10["f_thz"][np.argmin(r10["s11_mag"])])
            f15 = r15["s11_dips"][0]["freq_thz"] if r15["s11_dips"] else float(r15["f_thz"][np.argmin(r15["s11_mag"])])
            return round(f10, 3), round(f15, 3), round((f10 - f15) / 0.5 * 1000.0, 1)

        fq10, fq15, sq = sens(q10, q15)
        fs10, fs15, ss = sens(si10, si15)
        fa10, fa15, sa = sens(au10, au15)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
        ax1.plot(q10["f_thz"], q10["s11_db"], "-", lw=2.0, color="#D35400", label=f"S1: Fused Quartz (eps=3.81, {fq10} THz)")
        ax1.plot(si10["f_thz"], si10["s11_db"], "--", lw=2.0, color="#117864", label=f"S2: Kalın Silikon (eps=11.9, {fs10} THz)")
        ax1.plot(au10["f_thz"], au10["s11_db"], "-.", lw=2.0, color="#1B4F72", label=f"S3: Tez Yığını 3µm Si+Au ({fa10} THz)")
        ax1.set_title("Sabit C-Katli Anten (80 nm): Sadece Alttaş Değişimi (|S11|)", fontweight="bold")
        ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("$|S_{1,1}|$ (dB)"); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8.2)

        labels = ["S1: Fused Quartz\n(eps=3.81)", "S2: Kalın Silikon\n(eps=11.9)", "S3: 3µm Si + 50nm Au\n(Tez Yığını)"]
        vals = [sq, ss, sa]
        bars = ax2.bar(labels, vals, color=["#D35400", "#117864", "#1B4F72"], width=0.52)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 12, f"{v:.1f} GHz/RIU", ha="center", fontweight="bold")
        ax2.set_title("Aynı Antende Alttaşın Analit Duyarlılığına Etkisi (13 µm)", fontweight="bold")
        ax2.set_ylabel("Duyarlılık (GHz/RIU)"); ax2.set_ylim(0, max(vals) * 1.18); ax2.grid(True, axis="y", alpha=0.25)
        fig.savefig(out / "ablation_substrate_effect.png", dpi=220)
        plt.close(fig)

        sub_summary = {
            "S1_fused_quartz": {"n10_thz": fq10, "n15_thz": fq15, "sensitivity_ghz_per_riu": sq, "s11_dips": q10["s11_dips"], "series_im0_thz": [1.16], "dmax_dbi": 2.15},
            "S2_silicon_semiinf": {"n10_thz": fs10, "n15_thz": fs15, "sensitivity_ghz_per_riu": ss, "s11_dips": si10["s11_dips"], "series_im0_thz": si10["series_im0_thz"], "runtimes_sec": [si10["runtime_sec"], si15["runtime_sec"]]},
            "S3_si_3um_au_back": {"n10_thz": fa10, "n15_thz": fa15, "sensitivity_ghz_per_riu": sa, "s11_dips": au10["s11_dips"], "series_im0_thz": au10["series_im0_thz"], "dmax_dbi": au10["dmax_dbi"], "runtimes_sec": [au10["runtime_sec"], au15["runtime_sec"]]},
        }
        (out / "ablation_substrate_summary.json").write_text(json.dumps(sub_summary, indent=2), encoding="utf-8")
        print("SUBSTRATE ABLATION SUMMARY:", json.dumps(sub_summary, indent=2))


if __name__ == "__main__":
    main()
