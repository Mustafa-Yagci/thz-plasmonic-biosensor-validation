"""Compute optical S-parameters (S11, S21 in dB), reflectance R00, and input wave impedance Z_in
from torcwa RCWA for both the pixel-matched Scalici Hole V-Fork and our C-Folded V-Fork.

Note: These are plane-wave optical scattering / surface-impedance observables
(Z_in = Z_0 * (1 + r00) / (1 - r00), where Z_0 = 376.73 / n_in Ohm), which torcwa solves directly.
Discrete gap-lumped port Z11 (V_gap/I_gap) requires a 3D FDTD/FEM lumped port solver (CST/COMSOL/MEEP).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torcwa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_vfork_design_and_sim as cv  # noqa: E402
import scalici_hole_vfork_benchmark as sc  # noqa: E402

ETA0_OHM = 376.730313668


def solve_complex_s_z(
    freq_thz: float,
    mask_t: torch.Tensor,
    period_xy: tuple[float, float],
    order: list[int],
    metal_thick_um: float,
    eps_au: complex,
    eps_out: complex,
    extra_layers: list[tuple[float, complex]] | None = None,
    n_analyte: float = 1.0,
    analyte_thick_um: float = 0.0,
) -> dict:
    """Return complex zero-order S11 (=r00), S21 (=t00), R00, T00, and Z_in (Ohm)."""
    lam_um = 299.792458 / freq_thz
    eps_bg = complex(n_analyte**2)
    eps_layer = torch.where(
        mask_t,
        torch.tensor(eps_au, dtype=torch.complex128),
        torch.tensor(eps_bg, dtype=torch.complex128),
    )
    sim = torcwa.rcwa(
        freq=1.0 / lam_um,
        order=order,
        L=list(period_xy),
        dtype=torch.complex128,
        device=torch.device("cpu"),
        stable_eig_grad=False,
        avoid_Pinv_instability=True,
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=eps_out)
    sim.set_incident_angle(0.0, 0.0)
    if analyte_thick_um > 0.0 and n_analyte > 1.0:
        sim.add_layer(thickness=analyte_thick_um, eps=eps_bg)
    sim.add_layer(thickness=metal_thick_um, eps=eps_layer)
    if extra_layers:
        for th_um, eps_val in extra_layers:
            sim.add_layer(thickness=th_um, eps=eps_val)
    sim.solve_global_smatrix()

    s11 = complex(sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization="xx").item())
    s21 = complex(sim.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization="xx").item())

    # Effective plane-wave input impedance at the input interface (input layer = air, eta_in = 376.73 Ohm)
    # Note torcwa reflection S11 convention: check phase sign with bare Fresnel Quartz (n2=1.952 > 1 -> r = (1-n2)/(1+n2) < 0)
    z_in = ETA0_OHM * (1.0 + s11) / (1.0 - s11 + 1e-12)
    r00 = float(abs(s11) ** 2)
    t00 = float(abs(s21) ** 2)
    s11_db = float(20.0 * np.log10(max(1e-6, abs(s11))))
    s21_db = float(20.0 * np.log10(max(1e-6, abs(s21))))
    return {
        "freq_thz": float(freq_thz),
        "R00": r00,
        "T00": t00,
        "S11_dB": s11_db,
        "S21_dB": s21_db,
        "Re_Zin": float(np.real(z_in)),
        "Im_Zin": float(np.imag(z_in)),
        "abs_Zin": float(abs(z_in)),
    }


def parabolic_min(freqs: np.ndarray, vals: np.ndarray) -> tuple[float, float]:
    """Sub-grid quadratic vertex fit around discrete minimum."""
    idx = int(np.argmin(vals))
    if 0 < idx < len(freqs) - 1:
        x0, x1, x2 = freqs[idx - 1], freqs[idx], freqs[idx + 1]
        y0, y1, y2 = vals[idx - 1], vals[idx], vals[idx + 1]
        coef = np.polyfit([x0, x1, x2], [y0, y1, y2], 2)
        if coef[0] > 0:
            xv = float(-coef[1] / (2.0 * coef[0]))
            yv = float(np.polyval(coef, xv))
            if x0 <= xv <= x2:
                return xv, yv
    return float(freqs[idx]), float(vals[idx])


def main() -> None:
    out_dir = Path("outputs")
    t0 = time.perf_counter()

    # Check Fresnel sign convention in torcwa first!
    # At bare Air -> Quartz (n2=1.952), physical r = (1-1.952)/(1+1.952) = -0.3225 -> Z_in = 376.73 / 1.952 = 193.0 Ohm
    lam0 = 299.792458 / 1.5
    s_chk = torcwa.rcwa(freq=1.0 / lam0, order=[3, 3], L=[44.0, 44.0], dtype=torch.complex128, device=torch.device("cpu"))
    s_chk.add_input_layer(1.0); s_chk.add_output_layer(3.81); s_chk.set_incident_angle(0.0, 0.0); s_chk.solve_global_smatrix()
    r_fres = complex(s_chk.S_parameters(orders=[0, 0], port="reflection", polarization="xx").item())
    z_fres = ETA0_OHM * (1.0 + r_fres) / (1.0 - r_fres)
    print(f"Fresnel sign check: r00={r_fres:.4f}, Z_in={z_fres:.2f} Ohm (expected 193.00 Ohm if standard r=(Z-eta)/(Z+eta))")

    # 1. Pixel-matched Scalici Hole V-Fork (1.20 -> 2.05 THz, order=[9,9])
    l_sc, r_sc, _ = sc.build_scalici_unit_cell(sc.GAP_UM)
    mask_sc = torch.tensor(sc.rasterize(l_sc, r_sc, 1560, 904), dtype=torch.bool)
    freqs_sc = np.array([1.20, 1.35, 1.47, 1.53, 1.60, 1.65, 1.68, 1.70, 1.73, 1.78, 1.85, 2.00])

    sc_air, sc_n15 = [], []
    print("\nComputing Z_in, S11(dB), R00 for pixel-matched Scalici Hole V-Fork...")
    for f in freqs_sc:
        eau = sc.cst_thesis_drude_gold_eps(float(f))
        extra = [(sc.SI_THICK_UM, sc.si_permittivity(float(f))), (sc.AU_BACK_UM, eau)]
        sc_air.append(solve_complex_s_z(float(f), mask_sc, (sc.PX_UM, sc.PY_UM), [9, 9], sc.AU_TOP_UM, eau, 1.0, extra, 1.0, 0.0))
        sc_n15.append(solve_complex_s_z(float(f), mask_sc, (sc.PX_UM, sc.PY_UM), [9, 9], sc.AU_TOP_UM, eau, 1.0, extra, 1.5, 13.0))

    f_sc_air, r_sc_air = parabolic_min(freqs_sc, np.array([x["R00"] for x in sc_air]))
    f_sc_n15, r_sc_n15 = parabolic_min(freqs_sc, np.array([x["R00"] for x in sc_n15]))
    df_sc_ghz = 1000.0 * (f_sc_n15 - f_sc_air)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.2, 9.2), sharex=True, constrained_layout=True)
    ax1.plot(freqs_sc, [x["Re_Zin"] for x in sc_air], "o-", lw=2.0, color="#1B4F72", label="Re($Z_{\\text{in}}$) — Hava ($n=1.0$)")
    ax1.plot(freqs_sc, [x["Im_Zin"] for x in sc_air], "s--", lw=1.8, color="#C0392B", label="Im($Z_{\\text{in}}$) — Hava ($n=1.0$)")
    ax1.axhline(0.0, color="black", ls=":", lw=1.0)
    ax1.set_ylabel("Dalga Empedansı $Z_{\\text{in}}$ (Ω)")
    ax1.set_title("Piksel-Eşleşmiş Scalici Hole V-Fork: Düzlem Dalga $Z_{\\text{in}}$, $|S_{11,\\text{opt}}|$ (dB) ve $R_{00}$ ($R_{1,1}$ Karşılığı)", fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(freqs_sc, [x["S11_dB"] for x in sc_air], "o-", lw=2.0, color="#1B4F72", label="$|S_{11,\\text{opt}}|$ (dB) — Hava ($n=1.0$)")
    ax2.plot(freqs_sc, [x["S11_dB"] for x in sc_n15], "s--", lw=2.0, color="#117864", label="$|S_{11,\\text{opt}}|$ (dB) — Analit ($13\\ \\mu\\text{m}, n=1.5$)")
    ax2.set_ylabel("$|S_{11,\\text{opt}}|$ (dB)")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower left", fontsize=9)

    ax3.plot(freqs_sc, [x["R00"] for x in sc_air], "o-", lw=2.0, color="#1B4F72", label="$R_{00}$ (Hava) — Parabolik min: " f"{f_sc_air:.3f} THz (R={r_sc_air:.3f})")
    ax3.plot(freqs_sc, [x["R00"] for x in sc_n15], "s--", lw=2.0, color="#117864", label="$R_{00}$ (n=1.5) — Parabolik min: " f"{f_sc_n15:.3f} THz (Δf={df_sc_ghz:.1f} GHz)")
    ax3.axvline(1.530, color="#C0392B", ls="--", lw=1.4, label="Tez Fig. 6.2 CST (n=1.0): 1.530 THz")
    ax3.axvline(1.471, color="#E67E22", ls="--", lw=1.4, label="Tez Fig. 6.2 CST (n=1.5): 1.471 THz")
    ax3.set_xlabel("Frekans (THz)")
    ax3.set_ylabel("Güç Yansıması $R_{00}$")
    ax3.set_ylim(0.55, 1.0)
    ax3.grid(True, alpha=0.25); ax3.legend(loc="lower left", fontsize=8.6)
    fig.savefig(out_dir / "scalici_z_s_r_matched.png", dpi=220)
    plt.close(fig)

    # 2. Our C-Folded V-Fork (44 um Quartz, 0.50 -> 3.40 THz, order=[9,9])
    l_cv, r_cv = cv.build_unit_cell_arms()
    mask_cv = torch.tensor(cv.rasterize_antenna_mask(l_cv, r_cv, 880, 880), dtype=torch.bool)
    freqs_cv = np.array([0.5, 0.7, 0.9, 1.0, 1.08, 1.12, 1.15, 1.20, 1.30, 1.50, 1.80, 2.00, 2.40, 2.80, 3.20, 3.40])
    cv_air = []
    print("Computing Z_in, S11(dB), S21(dB), R00 for C-Folded V-Fork (44 um Quartz)...")
    for f in freqs_cv:
        eau = complex(cv.drude_gold_eps(np.array([float(f)]))[0])
        cv_air.append(solve_complex_s_z(float(f), mask_cv, (cv.PERIOD_UM, cv.PERIOD_UM), [9, 9], cv.AU_THICKNESS_UM, eau, cv.SUBSTRATE_EPS, None, 1.0, 0.0))

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.2, 9.2), sharex=True, constrained_layout=True)
    ax1.plot(freqs_cv, [x["Re_Zin"] for x in cv_air], "o-", lw=2.0, color="#1B4F72", label="Re($Z_{\\text{in}}$) — C-VFork (Hava)")
    ax1.plot(freqs_cv, [x["Im_Zin"] for x in cv_air], "s--", lw=1.8, color="#C0392B", label="Im($Z_{\\text{in}}$) — C-VFork (Hava)")
    ax1.axhline(0.0, color="black", ls=":", lw=1.0)
    ax1.axhline(193.0, color="gray", ls=":", lw=1.0, label="Boş Quartz Z_in (193 Ω)")
    ax1.set_ylabel("Giriş Empedansı $Z_{\\text{in}}$ (Ω)")
    ax1.set_title("C-Katlı V-Fork (44 µm Fused Quartz): Düzlem Dalga $Z_{\\text{in}}$, $|S_{11,\\text{opt}}|$/$|S_{21,\\text{opt}}|$ ve $R_{00}$", fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(freqs_cv, [x["S11_dB"] for x in cv_air], "o-", lw=2.0, color="#117864", label="$|S_{11,\\text{opt}}|$ (Yansıma dB)")
    ax2.plot(freqs_cv, [x["S21_dB"] for x in cv_air], "s--", lw=2.0, color="#7D3C98", label="$|S_{21,\\text{opt}}|$ (Geçirgenlik dB)")
    ax2.set_ylabel("Saçılma $S$ (dB)")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower right", fontsize=9)

    ax3.plot(freqs_cv, [x["R00"] for x in cv_air], "o-", lw=2.0, color="#117864", label="Yansıma $R_{00} = |S_{11}|^2$")
    ax3.plot(freqs_cv, [x["T00"] for x in cv_air], "s-", lw=2.0, color="#1B4F72", label="Geçirgenlik $T_{00} = |S_{21}|^2$")
    ax3.set_xlabel("Frekans (THz)")
    ax3.set_ylabel("$R_{00}$ / $T_{00}$")
    ax3.set_ylim(0.0, 1.0)
    ax3.grid(True, alpha=0.25); ax3.legend(loc="upper right", fontsize=9)
    fig.savefig(out_dir / "c_vfork_z_s_r.png", dpi=220)
    plt.close(fig)

    out_json = {
        "fresnel_z_in_check_ohm": round(float(np.real(z_fres)), 2),
        "scalici_parabolic": {
            "f_air_thz": round(f_sc_air, 4),
            "R_min_air": round(r_sc_air, 4),
            "f_n15_thz": round(f_sc_n15, 4),
            "R_min_n15": round(r_sc_n15, 4),
            "delta_f_ghz": round(df_sc_ghz, 1),
            "sensitivity_ghz_per_riu": round(abs(df_sc_ghz) / 0.5, 1),
            "max_Re_Zin_ohm": round(max(x["Re_Zin"] for x in sc_air), 1),
            "S11_dB_at_dip_air": round(min(x["S11_dB"] for x in sc_air), 2),
        },
        "c_vfork": {
            "f_T_dip_thz": round(float(freqs_cv[int(np.argmin([x["T00"] for x in cv_air]))]), 3),
            "min_S21_dB": round(min(x["S21_dB"] for x in cv_air), 2),
            "max_R00": round(max(x["R00"] for x in cv_air), 4),
            "max_S11_dB": round(max(x["S11_dB"] for x in cv_air), 2),
            "Re_Zin_range_ohm": [round(min(x["Re_Zin"] for x in cv_air), 1), round(max(x["Re_Zin"] for x in cv_air), 1)],
            "Im_Zin_range_ohm": [round(min(x["Im_Zin"] for x in cv_air), 1), round(max(x["Im_Zin"] for x in cv_air), 1)],
        },
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    with open(out_dir / "z_s_r_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out_json, fh, indent=2)
    print("Z_S_R_SUMMARY:", json.dumps(out_json, indent=2))


if __name__ == "__main__":
    main()
