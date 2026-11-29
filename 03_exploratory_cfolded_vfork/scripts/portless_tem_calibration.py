"""Suite 1C Fix: Exact WaveguidePort Periodic TEM Calibration for C-Katli (80 nm) & SIE 2025 (60 nm)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.add_dll_directory(r"E:\openEMS\openEMS")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
from CSXCAD import ContinuousStructure
from CSXCAD.SmoothMeshLines import SmoothMeshLines
from openEMS import openEMS

import c_vfork_design_and_sim as cvf
import sie2025_5finger_3hole_benchmark as p25
from openems_c_vfork_test import polygon_to_simple_pieces

Z0_VAC = 376.73031346177


def run_wg_tem(
    sim_dir: Path,
    family: str,
    mode: str,
    n_analyte: float = 1.0,
    n_fft: int = 8192,
) -> dict[str, np.ndarray]:
    """Run periodic TEM (PEC x-walls, PMC y-walls) WaveguidePort FDTD with matched graded mesh."""
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    if family == "cvfork":
        px = py = 44.0
        sub_eps = float(cvf.SUBSTRATE_EPS)
        nr_ts = 60000
        x_lines = SmoothMeshLines([-px / 2, -16.0, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 16.0, px / 2], 1.1, 1.45)
        y_lines = SmoothMeshLines([-py / 2, -18.0, -2.4, -0.15, 0.15, 2.4, 18.0, py / 2], 1.1, 1.45)
    else:
        px = float(p25.PX_POSTER_UM)
        py = float(p25.PY_POSTER_UM)
        sub_eps = float(getattr(p25.sc, "SUBSTRATE_EPS", 11.68))
        nr_ts = 55000
        x_lines = SmoothMeshLines([-px / 2, -33.0, -18.0, -5.0, -0.03, 0.03, 5.0, 18.0, 33.0, px / 2], 1.6, 1.45)
        y_lines = SmoothMeshLines([-py / 2, -26.0, -12.0, -2.0, -0.2, 0.2, 2.0, 12.0, 26.0, py / 2], 1.6, 1.45)

    n_sub = float(np.sqrt(sub_eps))
    z_sub = Z0_VAC / n_sub

    FDTD = openEMS(NrTS=nr_ts, EndCriteria=2e-4)
    FDTD.SetGaussExcite(2.2e12, 1.8e12)
    FDTD.SetBoundaryCond(["PEC", "PEC", "PMC", "PMC", "PML_8", "PML_8"])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)

    sub = CSX.AddMaterial("Substrate", epsilon=sub_eps)
    sub.AddBox([-px / 2, -py / 2, -32.0], [px / 2, py / 2, 0.0], priority=1)

    if mode != "ref":
        au = CSX.AddMaterial("Au_Bulk", epsilon=1.0, kappa=4.1e7)
        arms = cvf.build_unit_cell_arms() if family == "cvfork" else p25.build_sie2025_unit_cell()[:2]
        for arm in arms:
            for pts in polygon_to_simple_pieces(arm):
                au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, length=0.200, priority=10)
        if n_analyte > 1.0:
            ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte ** 2))
            ana.AddBox([-px / 2, -py / 2, 0.0], [px / 2, py / 2, 13.0], priority=5)

    z_lines = SmoothMeshLines([-32.0, -22.0, -18.0, -4.0, 0.0, 0.1, 0.2, 2.0, 13.0, 20.0, 26.0, 32.0], 1.2, 1.4)
    mesh.SetLines("x", x_lines)
    mesh.SetLines("y", y_lines)
    mesh.SetLines("z", z_lines)

    FDTD.AddWaveGuidePort(
        1, [-px / 2, -py / 2, 26.0], [px / 2, py / 2, 20.0], "z",
        E_func=["1", "0", "0"], H_func=["0", "-1", "0"], kc=0.0, excite=1
    )
    FDTD.AddWaveGuidePort(
        2, [-px / 2, -py / 2, -18.0], [px / 2, py / 2, -22.0], "z",
        E_func=["1", "0", "0"], H_func=["0", "-1", "0"], kc=0.0, excite=0
    )

    FDTD.Run(str(sim_dir), cleanup=True, verbose=0)

    u1 = np.loadtxt(str(sim_dir / "port_ut_1"), comments="%")
    i1 = np.loadtxt(str(sim_dir / "port_it_1"), comments="%")
    u2 = np.loadtxt(str(sim_dir / "port_ut_2"), comments="%")
    dt = float(u1[1, 0] - u1[0, 0])
    f_thz = np.fft.rfftfreq(n_fft, dt) / 1e12

    U1 = np.fft.rfft(u1[:, 1], n=n_fft)
    I1 = np.fft.rfft(i1[:, 1], n=n_fft)
    U2 = np.fft.rfft(u2[:, 1], n=n_fft)

    # -z propagating incident wave has E = +x, H = -y -> U_inc = 0.5*(U1 - Z0*I1), U_ref = 0.5*(U1 + Z0*I1)
    U_inc = 0.5 * (U1 - Z0_VAC * I1)
    U_ref = 0.5 * (U1 + Z0_VAC * I1)

    P_inc = (np.abs(U_inc) ** 2) / Z0_VAC
    P_ref = (np.abs(U_ref) ** 2) / Z0_VAC
    P_trn = (np.abs(U2) ** 2) / z_sub

    R = P_ref / np.maximum(1e-30, P_inc)
    T = P_trn / np.maximum(1e-30, P_inc)
    return {"f_thz": f_thz, "T": T, "R": R, "U2": U2, "U_inc": U_inc, "U_ref": U_ref}


def main() -> None:
    out = Path(__file__).resolve().parent
    f_grid = np.linspace(0.60, 3.60, 151)

    print("Running C-Katli WaveguidePort TEM calibration...")
    q_ref = run_wg_tem(Path(r"E:\openEMS\run_wg_qref"), "cvfork", "ref")
    c_10 = run_wg_tem(Path(r"E:\openEMS\run_wg_c10"), "cvfork", "ant", 1.0)
    c_15 = run_wg_tem(Path(r"E:\openEMS\run_wg_c15"), "cvfork", "ant", 1.5)

    Tq_abs = np.interp(f_grid, q_ref["f_thz"], q_ref["T"])
    Rq_abs = np.interp(f_grid, q_ref["f_thz"], q_ref["R"])
    Tc10_abs = np.interp(f_grid, c_10["f_thz"], c_10["T"])
    Tc15_abs = np.interp(f_grid, c_15["f_thz"], c_15["T"])
    Tc10_norm = Tc10_abs / np.maximum(1e-6, Tq_abs)
    Tc15_norm = Tc15_abs / np.maximum(1e-6, Tq_abs)

    print("Running SIE 2025 WaveguidePort TEM calibration...")
    si_ref = run_wg_tem(Path(r"E:\openEMS\run_wg_siref"), "sie2025", "ref")
    s_10 = run_wg_tem(Path(r"E:\openEMS\run_wg_s10"), "sie2025", "ant", 1.0)

    Tsi_abs = np.interp(f_grid, si_ref["f_thz"], si_ref["T"])
    Rsi_abs = np.interp(f_grid, si_ref["f_thz"], si_ref["R"])
    Ts10_abs = np.interp(f_grid, s_10["f_thz"], s_10["T"])
    Rs10_abs = np.interp(f_grid, s_10["f_thz"], s_10["R"])
    Ts10_norm = Ts10_abs / np.maximum(1e-6, Tsi_abs)

    m_c = (f_grid >= 0.8) & (f_grid <= 3.2)
    dip_c10 = round(float(f_grid[m_c][int(np.argmin(Tc10_norm[m_c]))]), 3)
    dip_c15 = round(float(f_grid[m_c][int(np.argmin(Tc15_norm[m_c]))]), 3)
    dip_c10_abs = round(float(f_grid[m_c][int(np.argmin(Tc10_abs[m_c]))]), 3)

    m_s = (f_grid >= 0.8) & (f_grid <= 3.4)
    dip_sie_t = round(float(f_grid[m_s][int(np.argmin(Ts10_norm[m_s]))]), 3)
    dip_sie_r = round(float(f_grid[m_s][int(np.argmax(Rs10_abs[m_s]))]), 3)

    rcwa_data = np.genfromtxt(out / "c_vfork_torcwa_spectrum.csv", delimiter=",", names=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    ax1.plot(f_grid, Tq_abs, ":", lw=1.6, color="gray", label=f"Boş Quartz TEM Ref (T={np.mean(Tq_abs):.3f}, Teori=0.896)")
    ax1.plot(f_grid, Tc10_abs, "-", lw=2.0, color="#1B4F72", label=f"Portsuz FDTD T_abs n=1.0 (dip {dip_c10_abs:.2f} THz)")
    ax1.plot(f_grid, Tc10_norm, "--", lw=2.1, color="#D35400", label=f"Çip Kalibre T_ant/T_Quartz n=1.0 ({dip_c10:.2f} THz)")
    ax1.plot(f_grid, Tc15_norm, "-.", lw=1.9, color="#117864", label=f"Çip Kalibre n=1.5 ({dip_c15:.2f} THz)")
    ax1.plot(rcwa_data["freq_thz"], rcwa_data["T_norm_air_Ex"], "o", ms=3.0, alpha=0.65, color="#8E44AD", label="torcwa ord=9 (1.12 THz: gap bulanma artefaktı)")
    ax1.set_title("1C-1) C-Katlı WaveguidePort TEM FDTD vs Çip Kalibrasyon", fontweight="bold")
    ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("Geçirgenlik $T$ / $T_{\\mathrm{norm}}$"); ax1.set_ylim(0, 1.12); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=7.6)

    ax2.plot(f_grid, Tsi_abs, ":", lw=1.5, color="gray", label=f"Boş Si Ref (T={np.mean(Tsi_abs):.3f}, R={np.mean(Rsi_abs):.3f})")
    ax2.plot(f_grid, Ts10_abs, "-", lw=2.0, color="#1B4F72", label=f"SIE 2025 T_abs (dip {dip_sie_t:.2f} THz)")
    ax2.plot(f_grid, Ts10_norm, "--", lw=2.0, color="#D35400", label=f"SIE 2025 T_ant / T_Si")
    ax2.plot(f_grid, Rs10_abs, "-.", lw=1.9, color="#C0392B", label=f"SIE 2025 Yansıma R_abs (pik {dip_sie_r:.2f} THz)")
    ax2.axvline(1.6, color="black", ls=":", lw=1.1, label="Poster / Tez 1.6 THz")
    ax2.set_title("1C-2) SIE 2025 WaveguidePort TEM FDTD (60 nm Gap Çözümlü)", fontweight="bold")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("Geçirgenlik $T$ & Yansıma $R$"); ax2.set_ylim(0, 1.12); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=7.8)

    fig.savefig(out / "suite1_portless_planewave_calibration.png", dpi=220)
    plt.close(fig)

    s1 = json.loads((out / "suite1_summary.json").read_text(encoding="utf-8"))
    s1["portless_planewave_calibration"] = {
        "method": "openEMS_WaveguidePort_TEM_PEC_PMC",
        "blank_quartz_T_mean": round(float(np.mean(Tq_abs)), 4),
        "blank_quartz_R_mean": round(float(np.mean(Rq_abs)), 4),
        "blank_si_T_mean": round(float(np.mean(Tsi_abs)), 4),
        "blank_si_R_mean": round(float(np.mean(Rsi_abs)), 4),
        "cvfork_Tabs_dip_n10_thz": dip_c10_abs,
        "cvfork_Tnorm_dip_n10_thz": dip_c10,
        "cvfork_Tnorm_min_n10": round(float(np.min(Tc10_norm[m_c])), 4),
        "cvfork_Tnorm_dip_n15_thz": dip_c15,
        "cvfork_pw_sensitivity_ghz_per_riu": round((dip_c10 - dip_c15) / 0.5 * 1000.0, 1),
        "sie2025_Tnorm_dip_thz": dip_sie_t,
        "sie2025_Tnorm_min": round(float(np.min(Ts10_norm[m_s])), 4),
        "sie2025_Rabs_peak_thz": dip_sie_r,
        "sie2025_Rabs_peak": round(float(np.max(Rs10_abs[m_s])), 4),
    }
    (out / "suite1_summary.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")
    print("DONE 1C:", json.dumps(s1["portless_planewave_calibration"], indent=2))


if __name__ == "__main__":
    main()
