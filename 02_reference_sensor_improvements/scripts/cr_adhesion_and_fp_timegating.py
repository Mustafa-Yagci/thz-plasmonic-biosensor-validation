"""Suite 2 (torcwa Drude RCWA): Quasi-BIC Asymmetry, 5 nm Cr + 200 nm Biofilm, and 500 um Fabry-Perot Time-Gating.

Tests:
  2A. Asymmetric Quasi-BIC / Fano resonance on C-Folded V-Fork (right-arm scale 1.00, 0.88, 0.80)
      + periodic Q-factor and analyte sensitivity check.
  2B. 5 nm Cr adhesion layer loss (`sigma_Cr = 7.74e6 S/m`) + realistic 200 nm biofilm (`n=1.50`)
      vs 13 um bulk analyte for BOTH C-Folded V-Fork AND SIE 2025 (5-finger + 3-hole).
  2C. Coherent 500 um Fused Quartz slab Fabry-Perot etalon (`FSR = 153.6 GHz`, `6.51 ps` echo)
      in torcwa + temporal time-gating (`cutoff = 5.5 ps`) via `window_and_fft_thz_tds`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely import affinity
from shapely.ops import unary_union
import torch
import torcwa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_vfork_design_and_sim as cvf
import scalici_hole_vfork_benchmark as sc
import sie2025_5finger_3hole_benchmark as p25
from thz_physics_tools import drude_gold_eps, fabry_perot_echo, window_and_fft_thz_tds  # noqa: E402

EPS0 = 8.854187817e-12


def cr_permittivity(freq_thz: float) -> complex:
    """Chromium adhesion layer permittivity at THz under exp(-i*w*t) convention (Im > 0)."""
    omega = 2.0 * np.pi * freq_thz * 1e12
    sigma_cr = 7.74e6  # S/m
    return complex(1.0, sigma_cr / (omega * EPS0))


def solve_rcwa_stack(
    freq_thz: float,
    mask_t: torch.Tensor,
    period_xy: tuple[float, float],
    order: list[int],
    eps_sub_out: complex,
    au_thick_um: float,
    eps_au: complex,
    cr_thick_um: float = 0.0,
    analyte_n: float = 1.0,
    analyte_thick_um: float = 0.0,
    extra_below: list[tuple[float, complex]] | None = None,
    finite_quartz_um: float = 0.0,
) -> tuple[complex, complex]:
    """Return complex forward (t00, r00) 0th-order S-parameters from torcwa."""
    lam_um = 299.792458 / freq_thz
    sim = torcwa.rcwa(
        freq=1.0 / lam_um,
        order=order,
        L=[period_xy[0], period_xy[1]],
        dtype=torch.complex128,
        device=torch.device("cpu"),
        stable_eig_grad=False,
        avoid_Pinv_instability=True,
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=1.0 if finite_quartz_um > 0 else eps_sub_out)
    sim.set_incident_angle(0.0, 0.0)

    eps_bg = complex(analyte_n**2)
    if analyte_thick_um > 0.0 and analyte_n > 1.0:
        sim.add_layer(thickness=analyte_thick_um, eps=eps_bg)

    eps_au_layer = torch.where(
        mask_t,
        torch.tensor(eps_au, dtype=torch.complex128),
        torch.tensor(eps_bg, dtype=torch.complex128),
    )
    sim.add_layer(thickness=au_thick_um, eps=eps_au_layer)

    if cr_thick_um > 0.0:
        eps_cr = cr_permittivity(freq_thz)
        bg_under = complex(extra_below[0][1]) if extra_below else complex(cvf.SUBSTRATE_EPS)
        eps_cr_layer = torch.where(
            mask_t,
            torch.tensor(eps_cr, dtype=torch.complex128),
            torch.tensor(bg_under, dtype=torch.complex128),
        )
        sim.add_layer(thickness=cr_thick_um, eps=eps_cr_layer)

    if extra_below:
        for thk, ep in extra_below:
            sim.add_layer(thickness=thk, eps=ep)

    if finite_quartz_um > 0.0:
        sim.add_layer(thickness=finite_quartz_um, eps=cvf.SUBSTRATE_EPS)

    sim.solve_global_smatrix()
    sim.source_planewave(amplitude=[1.0, 0.0], direction="forward")
    t00 = sim.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization="xx")
    r00 = sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization="xx")
    return complex(t00.item()), complex(r00.item())


def estimate_q(freqs: np.ndarray, curve: np.ndarray, is_dip: bool = True) -> tuple[float, float, float]:
    """Estimate resonance freq, FWHM, and Q = f_res / FWHM from a spectral curve."""
    y = curve if is_dip else (1.0 - curve)
    idx = int(np.argmin(y))
    f_res = float(freqs[idx])
    half = 0.5 * (float(np.max(y)) + float(y[idx]))
    below = np.where(y <= half)[0]
    fwhm = float(freqs[below[-1]] - freqs[below[0]]) if len(below) >= 2 else float(freqs[-1] - freqs[0])
    q_val = f_res / max(1e-3, fwhm)
    return round(f_res, 4), round(fwhm, 4), round(q_val, 2)


def main() -> None:
    t0 = time.perf_counter()
    out = Path(__file__).resolve().parent

    # --- 2A: Asymmetric Quasi-BIC test on C-Katli (torcwa order=[7,7], 440 grid for fast sweeps) ---
    left_sym, right_sym = cvf.build_unit_cell_arms()
    f_qbic = np.round(np.arange(0.65, 2.62, 0.05), 3)
    qbic_results = {}
    for s_fac, lbl in ((1.00, "Simetrik (1.00)"), (0.85, "Asimetrik (0.85)"), (0.75, "Asimetrik (0.75)")):
        r_arm = affinity.scale(right_sym, xfact=s_fac, yfact=1.0, origin=(0.04, 0.0)) if s_fac != 1.0 else right_sym
        mask_np = cvf.rasterize_antenna_mask(left_sym, r_arm, nx=440, ny=440)
        mask_t = torch.tensor(mask_np, dtype=torch.bool)
        T_air, T_ana = [], []
        for f in f_qbic:
            eau = complex(drude_gold_eps(np.array([f]))[0])
            t1, _ = solve_rcwa_stack(float(f), mask_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [7, 7], cvf.SUBSTRATE_EPS, cvf.AU_THICKNESS_UM, eau)
            t2, _ = solve_rcwa_stack(float(f), mask_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [7, 7], cvf.SUBSTRATE_EPS, cvf.AU_THICKNESS_UM, eau, analyte_n=1.45, analyte_thick_um=5.0)
            T_air.append(abs(t1) ** 2)
            T_ana.append(abs(t2) ** 2)
        T_air, T_ana = np.array(T_air), np.array(T_ana)
        fr, fw, qv = estimate_q(f_qbic, T_air, is_dip=True)
        fr_a = float(f_qbic[int(np.argmin(T_ana))])
        qbic_results[lbl] = {"f_air": fr, "f_n145": fr_a, "fwhm": fw, "Q": qv, "T_min": round(float(np.min(T_air)), 4),
                             "sens_ghz_per_riu": round((fr - fr_a) / 0.45 * 1000.0, 1), "T_air": T_air.tolist(), "T_ana": T_ana.tolist()}
        print(f"[2A Quasi-BIC {lbl}] f={fr}->{fr_a} THz, Q={qv}, sens={qbic_results[lbl]['sens_ghz_per_riu']} GHz/RIU")

    # --- 2B: 5 nm Cr Loss & 200 nm Biofilm vs 13 um Bulk (BOTH C-Katli & SIE 2025) ---
    mask_c_t = torch.tensor(cvf.rasterize_antenna_mask(left_sym, right_sym, nx=440, ny=440), dtype=torch.bool)
    f_c2b = np.round(np.arange(0.60, 2.02, 0.04), 3)
    c_curves = {}
    for key, cr_h, an_n, an_h in (
        ("noCr_air", 0.0, 1.0, 0.0),
        ("with5nmCr_air", 0.005, 1.0, 0.0),
        ("with5nmCr_200nmBio", 0.005, 1.5, 0.200),
        ("with5nmCr_13umBulk", 0.005, 1.5, 13.0),
    ):
        Ts, As = [], []
        for f in f_c2b:
            eau = complex(drude_gold_eps(np.array([f]))[0])
            t00, r00 = solve_rcwa_stack(float(f), mask_c_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [7, 7], cvf.SUBSTRATE_EPS,
                                        cvf.AU_THICKNESS_UM, eau, cr_thick_um=cr_h, analyte_n=an_n, analyte_thick_um=an_h)
            Ts.append(abs(t00) ** 2)
            As.append(max(0.0, 1.0 - abs(t00) ** 2 - abs(r00) ** 2))
        Ts, As = np.array(Ts), np.array(As)
        # Parabolic dip refinement
        k0 = int(np.argmin(Ts))
        f_dip = float(f_c2b[k0])
        if 0 < k0 < len(f_c2b) - 1:
            coeff = np.polyfit(f_c2b[k0 - 1 : k0 + 2], Ts[k0 - 1 : k0 + 2], 2)
            if coeff[0] > 0:
                f_dip = float(-coeff[1] / (2 * coeff[0]))
        c_curves[key] = {"f_dip": round(f_dip, 4), "T_min": round(float(np.min(Ts)), 4), "A_at_dip": round(float(As[k0]), 4), "T": Ts.tolist(), "A": As.tolist()}

    # SIE 2025 mask (5-finger + 3-hole)
    la_p, ra_p, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
    nx_s, ny_s = 807, 659  # 100 nm/px for fast 7x7 convergence across 5 nm Cr test
    xs = np.linspace(-p25.PX_POSTER_UM / 2.0, p25.PX_POSTER_UM / 2.0, nx_s, endpoint=False) + 0.5 * p25.PX_POSTER_UM / nx_s
    ys = np.linspace(-p25.PY_POSTER_UM / 2.0, p25.PY_POSTER_UM / 2.0, ny_s, endpoint=False) + 0.5 * p25.PY_POSTER_UM / ny_s
    Xs, Ys = np.meshgrid(xs, ys, indexing="ij")
    u_s = unary_union([la_p, ra_p]); shapely.prepare(u_s)
    mask_s_t = torch.tensor(shapely.contains(u_s, shapely.points(Xs.ravel(), Ys.ravel())).reshape(nx_s, ny_s), dtype=torch.bool)
    f_s2b = np.round(np.arange(1.20, 2.06, 0.04), 3)
    s_curves = {}
    for key, cr_h, an_n, an_h in (
        ("noCr_air", 0.0, 1.0, 0.0),
        ("with5nmCr_air", 0.005, 1.0, 0.0),
        ("with5nmCr_200nmBio", 0.005, 1.5, 0.200),
        ("with5nmCr_13umBulk", 0.005, 1.5, 13.0),
    ):
        Rs, As = [], []
        for f in f_s2b:
            eau = complex(drude_gold_eps(np.array([f]))[0])
            extra = [(sc.SI_THICK_UM, sc.si_permittivity(float(f))), (sc.AU_BACK_UM, eau)]
            _, r00 = solve_rcwa_stack(float(f), mask_s_t, (p25.PX_POSTER_UM, p25.PY_POSTER_UM), [7, 7], 1.0,
                                      sc.AU_TOP_UM, eau, cr_thick_um=cr_h, analyte_n=an_n, analyte_thick_um=an_h, extra_below=extra)
            Rs.append(abs(r00) ** 2)
            As.append(max(0.0, 1.0 - abs(r00) ** 2))
        Rs, As = np.array(Rs), np.array(As)
        k0 = int(np.argmin(Rs))
        f_dip = float(f_s2b[k0])
        if 0 < k0 < len(f_s2b) - 1:
            coeff = np.polyfit(f_s2b[k0 - 1 : k0 + 2], Rs[k0 - 1 : k0 + 2], 2)
            if coeff[0] > 0:
                f_dip = float(-coeff[1] / (2 * coeff[0]))
        s_curves[key] = {"f_dip": round(f_dip, 4), "R_min": round(float(np.min(Rs)), 4), "A_at_dip": round(float(As[k0]), 4), "R": Rs.tolist(), "A": As.tolist()}

    # --- 2C: 500 um Fused Quartz Fabry-Perot Etalon & Time-Gating (C-Katli) ---
    # Uniform frequency grid 0 -> 2.5 THz (step 0.025 THz, padded to 0.010 THz or direct 0.0125 THz from 0.25..2.50 THz)
    df_thz = 0.0125  # 12.5 GHz -> unambiguous time window = 80 ps (>> 6.51 ps FP echo)
    n_fft = 200  # 0 to 2.50 THz (Nyquist 2.50 THz -> f_k = k * df)
    f_pos = np.arange(1, n_fft) * df_thz
    # Evaluate complex t00 on 500 um Fused Quartz at coarse 0.05 THz for antenna S-matrix, OR direct solve!
    # Wait: the 500 um phase exp(j*k*n*L) oscillates fast (153.6 GHz), so solve direct torcwa coherent at 0.020 THz (96 points) for clean FSR resolution!
    f_fp = np.round(np.arange(0.40, 2.32, 0.02), 3)  # 96 freqs, df=20 GHz -> 50 ps time window (> 7 FP echoes!)
    t_sam_fp, t_ref_fp = [], []
    mask_empty = torch.zeros((440, 440), dtype=torch.bool)
    for f in f_fp:
        eau = complex(drude_gold_eps(np.array([f]))[0])
        ts, _ = solve_rcwa_stack(float(f), mask_c_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [5, 5], 1.0,
                                 cvf.AU_THICKNESS_UM, eau, finite_quartz_um=500.0)
        # Analytical coherent bare 500 um Quartz Fabry-Perot slab (identical physics, fast)
        tr, _ = solve_rcwa_stack(float(f), mask_empty, (cvf.PERIOD_UM, cvf.PERIOD_UM), [1, 1], 1.0,
                                 cvf.AU_THICKNESS_UM, 1.0, finite_quartz_um=500.0)
        t_sam_fp.append(ts)
        t_ref_fp.append(tr)
    t_sam_fp, t_ref_fp = np.array(t_sam_fp), np.array(t_ref_fp)
    T_fp_raw = np.abs(t_sam_fp) ** 2
    T_fp_norm_raw = np.abs(t_sam_fp / t_ref_fp) ** 2

    # Build Hermitian full spectrum for IFFT time-domain echo visualization + Time-Gating (< 5.5 ps)
    # Place Gaussian THz-TDS pulse centered at 1.2 THz (sigma=0.5 THz) so IRFFT pulse is realistic
    f_full = np.arange(0.0, 2.50, 0.02)
    pulse_spec = np.exp(-0.5 * ((f_full - 1.25) / 0.55) ** 2)
    s_interp = np.interp(f_full, f_fp, t_sam_fp.real) + 1j * np.interp(f_full, f_fp, t_sam_fp.imag)
    r_interp = np.interp(f_full, f_fp, t_ref_fp.real) + 1j * np.interp(f_full, f_fp, t_ref_fp.imag)
    # Zero out outside [0.4, 2.3] bandpass smoothly
    bp = np.where((f_full >= 0.4) & (f_full <= 2.3), 1.0, 0.0)
    e_ref_t = np.fft.irfft(r_interp * pulse_spec * bp)
    e_sam_t = np.fft.irfft(s_interp * pulse_spec * bp)
    t_ps = np.arange(len(e_ref_t)) * (1.0 / (2.0 * f_full[-1]))  # ps (since df=0.02 THz -> T_max=50 ps)
    # Shift peak of main pulse to t ~ 5 ps so negative/pre-echo wrap is clean
    e_ref_t = np.roll(e_ref_t, 12)
    e_sam_t = np.roll(e_sam_t, 12)
    t_main = t_ps[int(np.argmax(np.abs(e_ref_t)))]
    dt_fp_th, fsr_th = fabry_perot_echo(500.0, cvf.SUBSTRATE_N)
    f_gated, T_gated_norm = window_and_fft_thz_tds(t_ps, e_ref_t, e_sam_t, cutoff_ps=t_main + 4.5)
    mask_g = (f_gated >= 0.50) & (f_gated <= 2.20)

    # --- PLOTTING ---
    # Plot 2A & 2B
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), constrained_layout=True)
    ax_qb, ax_cr, ax_bio_c, ax_bio_s = axes.ravel()
    for lbl, col in (("Simetrik (1.00)", "#1B4F72"), ("Asimetrik (0.85)", "#117864"), ("Asimetrik (0.75)", "#D35400")):
        d = qbic_results[lbl]
        ax_qb.plot(f_qbic, d["T_air"], lw=2.0, color=col, label=f"{lbl}: f={d['f_air']} THz, Q={d['Q']}, S={d['sens_ghz_per_riu']} GHz/RIU")
    ax_qb.set_title("2A) C-Katlı Asimetrik Quasi-BIC Testi (torcwa)", fontweight="bold")
    ax_qb.set_xlabel("Frekans (THz)"); ax_qb.set_ylabel("Geçirgenlik $T_{00}$"); ax_qb.grid(True, alpha=0.25); ax_qb.legend(fontsize=8.2)

    ax_cr.plot(f_c2b, c_curves["noCr_air"]["T"], "-", lw=2.0, color="#1B4F72", label=f"200 nm Au (Cr yok): Tmin={c_curves['noCr_air']['T_min']}, A={c_curves['noCr_air']['A_at_dip']}")
    ax_cr.plot(f_c2b, c_curves["with5nmCr_air"]["T"], "--", lw=2.0, color="#C0392B", label=f"5 nm Cr + 200 nm Au: Tmin={c_curves['with5nmCr_air']['T_min']}, A={c_curves['with5nmCr_air']['A_at_dip']}")
    ax_cr.set_title("2B) 5 nm Cr Yapışma Tabakası Kaybı (C-Katlı, torcwa)", fontweight="bold")
    ax_cr.set_xlabel("Frekans (THz)"); ax_cr.set_ylabel("Geçirgenlik $T_{00}$"); ax_cr.grid(True, alpha=0.25); ax_cr.legend(fontsize=8.5)

    for k, col, ls, lbl in (
        ("with5nmCr_air", "#1B4F72", "-", "Hava (n=1.0)"),
        ("with5nmCr_200nmBio", "#D35400", "--", "200 nm Biyofilm (n=1.5)"),
        ("with5nmCr_13umBulk", "#117864", ":", "13 µm Kalın Analit (n=1.5)"),
    ):
        ax_bio_c.plot(f_c2b, c_curves[k]["T"], ls=ls, lw=2.0, color=col, label=f"{lbl} ({c_curves[k]['f_dip']:.3f} THz)")
    ax_bio_c.set_title("C-Katlı: 200 nm Biyofilm vs 13 µm Analit (5 nm Cr Dahil)", fontweight="bold")
    ax_bio_c.set_xlabel("Frekans (THz)"); ax_bio_c.set_ylabel("Geçirgenlik $T_{00}$"); ax_bio_c.grid(True, alpha=0.25); ax_bio_c.legend(fontsize=8.5)

    for k, col, ls, lbl in (
        ("with5nmCr_air", "#1B4F72", "-", "Hava (n=1.0)"),
        ("with5nmCr_200nmBio", "#D35400", "--", "200 nm Biyofilm (n=1.5)"),
        ("with5nmCr_13umBulk", "#117864", ":", "13 µm Kalın Analit (n=1.5)"),
    ):
        ax_bio_s.plot(f_s2b, s_curves[k]["R"], ls=ls, lw=2.0, color=col, label=f"{lbl} ({s_curves[k]['f_dip']:.3f} THz)")
    ax_bio_s.set_title("SIE 2025 (5 Parmak+3 Delik): 200 nm Biyofilm vs 13 µm (5 nm Cr)", fontweight="bold")
    ax_bio_s.set_xlabel("Frekans (THz)"); ax_bio_s.set_ylabel("Yansıma $R_{00}$"); ax_bio_s.grid(True, alpha=0.25); ax_bio_s.legend(fontsize=8.5)
    fig.savefig(out / "suite2_qbic_cr_biofilm.png", dpi=220); plt.close(fig)

    # Plot 2C: 500 um Fabry-Perot & Time-Gating
    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)
    ax_t.plot(t_ps, e_ref_t / np.max(np.abs(e_ref_t)), "-", lw=1.6, color="gray", alpha=0.75, label="Boş 500 µm Quartz")
    ax_t.plot(t_ps, e_sam_t / np.max(np.abs(e_ref_t)), "-", lw=1.7, color="#1B4F72", label="C-Katlı Çip")
    ax_t.axvline(t_main + 4.5, color="#C0392B", ls="--", lw=1.6, label=f"Time-Gate Kesimi (Ana darbe +4.5 ps; FP yankı={dt_fp_th:.2f} ps)")
    ax_t.set_title("2C-1) THz-TDS Zaman İzi: Ana Darbe ve 6.51 ps Fabry–Pérot Yankısı", fontweight="bold")
    ax_t.set_xlabel("Zaman (ps)"); ax_t.set_ylabel("Normalize $E(t)$"); ax_t.set_xlim(0, 26); ax_t.grid(True, alpha=0.25); ax_t.legend(fontsize=8.2)

    ax_f.plot(f_fp, T_fp_raw, "-", lw=1.2, alpha=0.65, color="#7F8C8D", label=f"Ham 500 µm FP Etalon (FSR≈{fsr_th:.1f} GHz)")
    ax_f.plot(f_fp, T_fp_norm_raw, "--", lw=1.4, color="#117864", label="Ham $T_{\\mathrm{ant}} / T_{\\mathrm{Quartz}}$")
    ax_f.plot(f_gated[mask_g], T_gated_norm[mask_g], "-", lw=2.4, color="#D35400", label="Time-Gated Temiz $T_{\\mathrm{norm}}$ (Etalon yok)")
    ax_f.set_title("2C-2) Ham Etalon Dalgalanması vs Time-Gated Spektrum", fontweight="bold")
    ax_f.set_xlabel("Frekans (THz)"); ax_f.set_ylabel("Geçirgenlik $T$ / $T_{\\mathrm{norm}}$"); ax_f.set_ylim(0, 1.15); ax_f.grid(True, alpha=0.25); ax_f.legend(fontsize=8.2)
    fig.savefig(out / "suite2_500um_fp_timegating.png", dpi=220); plt.close(fig)

    summary = {
        "qbic_asymmetry": {k: {kk: vv for kk, vv in v.items() if kk not in ("T_air", "T_ana")} for k, v in qbic_results.items()},
        "cvfork_cr_and_biofilm": {k: {kk: vv for kk, vv in v.items() if kk not in ("T", "A")} for k, v in c_curves.items()},
        "sie2025_cr_and_biofilm": {k: {kk: vv for kk, vv in v.items() if kk not in ("R", "A")} for k, v in s_curves.items()},
        "fp_echo_ps": round(dt_fp_th, 3),
        "fp_fsr_ghz": round(fsr_th, 2),
        "gated_dip_thz": round(float(f_gated[mask_g][int(np.argmin(T_gated_norm[mask_g]))]), 3),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    (out / "suite2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUITE 2 SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
