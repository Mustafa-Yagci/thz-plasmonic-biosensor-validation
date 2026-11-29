"""Clean Fix for Suite 1C (Matched-Grid Area-Weighted Portless TEM Calibration) & Suite 2C (500 um FP Time-Gating)."""

from __future__ import annotations

import json
import os
import shutil
import sys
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
from openems_c_vfork_test import polygon_to_simple_pieces
from thz_physics_tools import fabry_perot_echo, window_and_fft_thz_tds  # noqa: E402


def run_matched_tem(sim_dir: Path, family: str, mode: str, f_vec: np.ndarray, n_analyte: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Run periodic TEM unit cell with IDENTICAL (x, y, z) grid across air, ref, and sample."""
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    if family == "cvfork":
        hx, hy = cvf.PERIOD_UM / 2.0, cvf.PERIOD_UM / 2.0
        x_grid = SmoothMeshLines.SmoothMeshLines([-hx, -15.5, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 15.5, hx], 1.1, 1.45)
        y_grid = SmoothMeshLines.SmoothMeshLines([-hy, -17.6, -2.4, -0.15, 0.15, 2.4, 17.6, hy], 1.1, 1.45)
        z_grid = SmoothMeshLines.SmoothMeshLines([-75.0, -55.0, -25.0, 0.0, 0.2, 1.0, 5.0, 13.0, 25.0, 38.0, 55.0, 75.0], 2.0, 1.45)
    else:
        hx, hy = p25.PX_POSTER_UM / 2.0, p25.PY_POSTER_UM / 2.0
        x_grid = SmoothMeshLines.SmoothMeshLines([-hx, -33.0, -9.2, -0.03, 0.03, 9.2, 33.0, hx], 1.5, 1.45)
        y_grid = SmoothMeshLines.SmoothMeshLines([-hy, -25.5, -6.2, -0.06, 0.06, 6.2, 25.5, hy], 1.5, 1.45)
        z_grid = SmoothMeshLines.SmoothMeshLines([-75.0, -55.0, 0.0, 1.5, 3.0, 3.2, 13.0, 25.0, 38.0, 55.0, 75.0], 2.0, 1.45)

    FDTD = openEMS(NrTS=24000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(0.5 * (f_vec[0] + f_vec[-1]), 0.5 * (f_vec[-1] - f_vec[0]))
    FDTD.SetBoundaryCond(["PEC", "PEC", "PMC", "PMC", "PML_8", "PML_8"])
    FDTD.SetTimeStepFactor(0.85)  # IDENTICAL dt across air, ref, and sample!

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)
    mesh.AddLine("x", x_grid)
    mesh.AddLine("y", y_grid)
    mesh.AddLine("z", z_grid)

    if family == "cvfork":
        if mode in ("ref", "ant_n10", "ant_n15"):
            q = CSX.AddMaterial("FusedQuartz", epsilon=cvf.SUBSTRATE_EPS, kappa=0.0)
            q.AddBox([-hx, -hy, -75.0], [hx, hy, 0.0], priority=1)
        if mode in ("ant_n10", "ant_n15"):
            au = CSX.AddMaterial("Au_Bulk", epsilon=1.0, kappa=4.1e7)
            for arm in cvf.build_unit_cell_arms():
                for pts in polygon_to_simple_pieces(arm):
                    au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, length=0.200, priority=10)
            if n_analyte > 1.0:
                ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
                ana.AddBox([-hx, -hy, 0.0], [hx, hy, 13.0], priority=2)
    else:
        if mode in ("ref", "ant_n10"):
            si = CSX.AddMaterial("Silicon", epsilon=11.9, kappa=2.5e-4)
            si.AddBox([-hx, -hy, 0.0], [hx, hy, 3.0], priority=1)
            gnd = CSX.AddMetal("Au_Back")
            gnd.AddBox([-hx, -hy, 0.0], [hx, hy, 0.0], priority=10)
        if mode == "ant_n10":
            au = CSX.AddMaterial("Au_Top_200nm", epsilon=1.0, kappa=4.1e7)
            la, ra, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
            for arm in (la, ra):
                for pts in polygon_to_simple_pieces(arm):
                    au.AddLinPoly([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=3.0, length=0.200, priority=10)

    exc = CSX.AddExcitation("pw_src", exc_type=0, exc_val=[1.0, 0.0, 0.0])
    exc.AddBox([-hx, -hy, 25.0], [hx, hy, 25.0])
    dt_d = CSX.AddDump("Et_t", dump_type=10, dump_mode=2, file_type=1, frequency=f_vec)
    dt_d.AddBox([-hx, -hy, -25.0], [hx, hy, -25.0])
    dr_d = CSX.AddDump("Et_r", dump_type=10, dump_mode=2, file_type=1, frequency=f_vec)
    dr_d.AddBox([-hx, -hy, 38.0], [hx, hy, 38.0])

    FDTD.Run(str(sim_dir), verbose=0, cleanup=False)

    def read_area_avg_ex(fn: str) -> np.ndarray:
        with h5py.File(sim_dir / fn, "r") as hf:
            xm = np.array(hf["Mesh"]["x"])
            ym = np.array(hf["Mesh"]["y"])
            dx = np.gradient(xm)
            dy = np.gradient(ym)
            w = np.outer(dx, dy)
            w /= np.sum(w)
            ks = sorted(hf["FieldData"]["FD"].keys(), key=lambda s: float(hf["FieldData"]["FD"][s].attrs["frequency"]))
            return np.array([float(np.real(np.sum(np.array(hf["FieldData"]["FD"][k])[0, :, :, 0] * w)))
                             + 1j * float(np.imag(np.sum(np.array(hf["FieldData"]["FD"][k])[0, :, :, 0] * w))) for k in ks])

    return read_area_avg_ex("Et_t.h5"), read_area_avg_ex("Et_r.h5")


def fix_2c_timegating(out: Path) -> dict:
    """Compute coherent 500 um Fused Quartz Fabry-Perot response and clean Time-Gating (< 7 ps)."""
    rcwa_data = np.genfromtxt(out / "c_vfork_torcwa_spectrum.csv", delimiter=",", names=True)
    f_src = rcwa_data["freq_thz"]
    T_int_src = rcwa_data["T_air_Ex"]
    R_int_src = rcwa_data["R_air_Ex"]
    # Estimate smooth single-interface phase-free complex amplitudes (t01, r01, t10, r10) on fine grid 0..3.0 THz
    f_fine = np.arange(0.0, 3.01, 0.01)  # 10 GHz step -> 100 ps unambiguous window
    T_ant_i = np.interp(f_fine, f_src, T_int_src, left=T_int_src[0], right=T_int_src[-1])
    R_ant_i = np.interp(f_fine, f_src, R_int_src, left=R_int_src[0], right=R_int_src[-1])

    # Bare Quartz-Air back interface Fresnel coefficients: n2=1.952 -> n3=1.0
    n_q = cvf.SUBSTRATE_N
    r_back = (n_q - 1.0) / (n_q + 1.0)
    t_back = 2.0 * n_q / (n_q + 1.0)  # amplitude E_out / E_in
    # Antenna interface (Air -> Quartz): approximate phase-locked single-pass amplitude
    t_ant_fwd = np.sqrt(np.maximum(1e-6, T_ant_i / n_q))  # since T = n_q * |t|^2
    r_ant_back = np.sqrt(np.maximum(0.0, R_ant_i)) * (-1.0)  # reflection inside Quartz off antenna/Air

    # Reference bare Quartz slab (Air -> Quartz -> Air):
    r01_q = (1.0 - n_q) / (1.0 + n_q)
    t01_q = 2.0 * 1.0 / (1.0 + n_q)
    r10_q = (n_q - 1.0) / (n_q + 1.0)

    L_m = 500.0e-6
    C0 = 299792458.0
    omega = 2.0 * np.pi * (f_fine * 1e12)
    # Causal time-delay phase exp(-j * omega * n * L / c) matches numpy irfft (exp(+j * omega * t))!
    prop = np.exp(-1j * omega * n_q * L_m / C0)

    # Airy slab transmission
    t_ref_slab = (t01_q * t_back * prop) / (1.0 - r10_q * r_back * (prop ** 2))
    t_sam_slab = (t_ant_fwd * t_back * prop) / (1.0 - r_ant_back * r_back * (prop ** 2))

    # Synthesize realistic THz-TDS time-domain pulse (centered at 1.35 THz, bandwidth 0.7 THz)
    pulse_env = np.exp(-0.5 * ((f_fine - 1.35) / 0.75) ** 2) * (f_fine >= 0.35) * (f_fine <= 3.0)
    # Zero-pad positive spectrum slightly if needed -> already 301 pts -> 600 time samples -> dt = 1/(2*3.0) = 0.1667 ps
    e_ref_t = np.fft.irfft(t_ref_slab * pulse_env)
    e_sam_t = np.fft.irfft(t_sam_slab * pulse_env)
    t_ps = np.arange(len(e_ref_t)) * (1.0 / (2.0 * f_fine[-1]))

    dt_fp, fsr_ghz = fabry_perot_echo(500.0, n_q)  # 6.511 ps, 153.59 GHz
    # Cut strictly between main pulse (~3.25 ps) and 1st echo (~9.77 ps) -> cutoff = 6.8 ps!
    f_g, T_gated_norm = window_and_fft_thz_tds(t_ps, e_ref_t, e_sam_t, cutoff_ps=6.8)

    T_raw_norm = np.abs(t_sam_slab / t_ref_slab) ** 2
    T_raw_abs = np.abs(t_sam_slab) ** 2
    m_f = (f_fine >= 0.50) & (f_fine <= 2.90)
    m_g = (f_g >= 0.50) & (f_g <= 2.85)

    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)
    ax_t.plot(t_ps, e_ref_t / np.max(np.abs(e_ref_t)), "-", lw=1.6, color="gray", alpha=0.8, label="Boş 500 µm Quartz")
    ax_t.plot(t_ps, e_sam_t / np.max(np.abs(e_ref_t)), "-", lw=1.7, color="#1B4F72", label="C-Katlı Çip (500 µm Quartz)")
    ax_t.axvline(6.8, color="#C0392B", ls="--", lw=1.7, label=f"Time-Gate Kesimi (6.8 ps; 1. yankı @ 9.77 ps)")
    ax_t.set_title("2C-1) THz-TDS Zaman İzi: Ana Darbe (3.25 ps) ve FP Yankısı (+6.51 ps)", fontweight="bold")
    ax_t.set_xlabel("Zaman (ps)"); ax_t.set_ylabel("Normalize $E(t)$"); ax_t.set_xlim(0, 22); ax_t.grid(True, alpha=0.25); ax_t.legend(fontsize=8.2)

    ax_f.plot(f_fine[m_f], T_raw_abs[m_f], "-", lw=1.1, alpha=0.6, color="#7F8C8D", label=f"Ham 500 µm Etalon T_abs (FSR={fsr_ghz:.1f} GHz)")
    ax_f.plot(f_fine[m_f], T_raw_norm[m_f], "--", lw=1.1, alpha=0.7, color="#117864", label="Ham $T_{\\mathrm{ant}} / T_{\\mathrm{Quartz}}$")
    ax_f.plot(f_g[m_g], T_gated_norm[m_g], "-", lw=2.5, color="#D35400", label="Time-Gated Temiz $T_{\\mathrm{norm}}$ (Etalon silindi)")
    ax_f.plot(rcwa_data["freq_thz"], rcwa_data["T_norm_air_Ex"], "o", ms=3.5, color="#1B4F72", label="Yarı-Sonsuz Teorik $T_{\\mathrm{norm}}$ (1.12 THz)")
    ax_f.set_title("2C-2) Etalon Dalgalanması vs Time-Gated Temiz Spektrum", fontweight="bold")
    ax_f.set_xlabel("Frekans (THz)"); ax_f.set_ylabel("Geçirgenlik $T$ / $T_{\\mathrm{norm}}$"); ax_f.set_ylim(0, 1.15); ax_f.grid(True, alpha=0.25); ax_f.legend(fontsize=8.0)
    fig.savefig(out / "suite2_500um_fp_timegating.png", dpi=220); plt.close(fig)

    dip_g = round(float(f_g[m_g][int(np.argmin(T_gated_norm[m_g]))]), 3)
    return {"fp_echo_ps": round(dt_fp, 3), "fp_fsr_ghz": round(fsr_ghz, 2), "gated_dip_thz": dip_g}


def main() -> None:
    out = Path(__file__).resolve().parent

    # 1C matched grid
    f_pw = np.linspace(0.5e12, 3.4e12, 59)
    t_air, r_air = run_matched_tem(Path(r"E:\openEMS\run_s1c_air"), "cvfork", "air", f_pw)
    t_q, r_q = run_matched_tem(Path(r"E:\openEMS\run_s1c_q"), "cvfork", "ref", f_pw)
    t_c10, r_c10 = run_matched_tem(Path(r"E:\openEMS\run_s1c_c10"), "cvfork", "ant_n10", f_pw, 1.0)
    t_c15, r_c15 = run_matched_tem(Path(r"E:\openEMS\run_s1c_c15"), "cvfork", "ant_n15", f_pw, 1.5)

    T_q_abs = np.abs(t_q / t_air) ** 2 * 1.952
    T_c10_abs = np.abs(t_c10 / t_air) ** 2 * 1.952
    T_c10_norm = np.abs(t_c10 / t_q) ** 2
    T_c15_norm = np.abs(t_c15 / t_q) ** 2
    f_thz = f_pw / 1e12

    f_s = np.linspace(1.0e12, 4.0e12, 31)
    _, rs_air = run_matched_tem(Path(r"E:\openEMS\run_s1c_sair"), "sie2025", "air", f_s)
    _, rs_mir = run_matched_tem(Path(r"E:\openEMS\run_s1c_smir"), "sie2025", "ref", f_s)
    _, rs_10 = run_matched_tem(Path(r"E:\openEMS\run_s1c_s10"), "sie2025", "ant_n10", f_s)
    R_s_abs = np.abs((rs_10 - rs_air) / rs_air) ** 2
    R_s_ref = np.abs((rs_mir - rs_air) / rs_air) ** 2
    R_s_norm = R_s_abs / np.maximum(0.1, R_s_ref)

    rcwa_data = np.genfromtxt(out / "c_vfork_torcwa_spectrum.csv", delimiter=",", names=True)
    dip_c10 = round(float(f_thz[int(np.argmin(T_c10_norm))]), 3)
    dip_c15 = round(float(f_thz[int(np.argmin(T_c15_norm))]), 3)
    dip_sie = round(float((f_s / 1e12)[int(np.argmin(R_s_norm))]), 3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), constrained_layout=True)
    ax1.plot(f_thz, T_q_abs, ":", lw=1.5, color="gray", label=f"Boş Quartz FDTD Referans (T≈{np.mean(T_q_abs):.3f})")
    ax1.plot(f_thz, T_c10_abs, "-", lw=2.0, color="#1B4F72", label=f"Portsuz FDTD T_abs n=1.0 (dip {f_thz[int(np.argmin(T_c10_abs))]:.2f} THz)")
    ax1.plot(f_thz, T_c10_norm, "--", lw=2.0, color="#D35400", label=f"Çip Kalibre: T_ant/T_Quartz n=1.0 ({dip_c10:.2f} THz)")
    ax1.plot(f_thz, T_c15_norm, "-.", lw=1.9, color="#117864", label=f"Çip Kalibre n=1.5 ({dip_c15:.2f} THz)")
    ax1.plot(rcwa_data["freq_thz"], rcwa_data["T_air_Ex"], "o", ms=3.5, color="#8E44AD", label="torcwa Drude RCWA T00 (1.12 THz)")
    ax1.set_title("C-Katlı Portsuz Düzlem Dalga FDTD vs torcwa RCWA & Kalibrasyon", fontweight="bold")
    ax1.set_xlabel("Frekans (THz)"); ax1.set_ylabel("Geçirgenlik $T$ / $T_{\\mathrm{norm}}$"); ax1.set_ylim(0, 1.05); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8.0)

    ax2.plot(f_s / 1e12, R_s_abs, "-", lw=2.0, color="#1B4F72", label=f"SIE 2025 Portsuz FDTD R_abs (dip {dip_sie:.2f} THz)")
    ax2.plot(f_s / 1e12, R_s_norm, "--", lw=2.0, color="#C0392B", label="Kalibre: R_ant / R_Au_ayna")
    ax2.axvline(1.6, color="gray", ls=":", lw=1.0, label="Poster / Tez 1.6 THz")
    ax2.set_title("SIE 2025 (5 Parmak + 3 Delik) Portsuz Düzlem Dalga Yansıması", fontweight="bold")
    ax2.set_xlabel("Frekans (THz)"); ax2.set_ylabel("Yansıma $R$ / $R_{\\mathrm{norm}}$"); ax2.set_ylim(0, 1.15); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=8.5)
    fig.savefig(out / "suite1_portless_planewave_calibration.png", dpi=220); plt.close(fig)

    fp_res = fix_2c_timegating(out)

    s1 = json.loads((out / "suite1_summary.json").read_text(encoding="utf-8"))
    s1["portless_planewave_calibration"] = {
        "blank_quartz_T_mean": round(float(np.mean(T_q_abs)), 4),
        "cvfork_Tabs_dip_n10_thz": round(float(f_thz[int(np.argmin(T_c10_abs))]), 3),
        "cvfork_Tnorm_dip_n10_thz": dip_c10,
        "cvfork_Tnorm_dip_n15_thz": dip_c15,
        "cvfork_pw_sensitivity_ghz_per_riu": round((dip_c10 - dip_c15) / 0.5 * 1000.0, 1),
        "sie2025_Rnorm_dip_thz": dip_sie,
        "sie2025_Rnorm_min": round(float(np.min(R_s_norm)), 4),
    }
    (out / "suite1_summary.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")

    s2 = json.loads((out / "suite2_summary.json").read_text(encoding="utf-8"))
    s2.update(fp_res)
    (out / "suite2_summary.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
    print("FIXED 1C & 2C:", json.dumps({"1C": s1["portless_planewave_calibration"], "2C": fp_res}, indent=2))


if __name__ == "__main__":
    main()
