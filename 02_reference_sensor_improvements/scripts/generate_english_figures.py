"""Generate clean English-only PNG figures and JSON summary for 02_reference_sensor_improvements.

Uses cached E:\\openEMS FDTD runs (no openEMS simulations are re-run), fast analytical
Airy-slab + time-gating post-processing, and parallelized torcwa RCWA sweeps (2A & 2B).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely import affinity
from shapely.ops import unary_union
import torch
import torcwa

THIS_DIR = Path(__file__).resolve().parent
SUBPROJECT_DIR = THIS_DIR.parent
REPO_ROOT = SUBPROJECT_DIR.parent
RESULTS_DIR = SUBPROJECT_DIR / "results"
OPENEMS_DIR = Path(r"E:\openEMS")

for p in (REPO_ROOT / "scripts", REPO_ROOT / "common"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import c_vfork_design_and_sim as cvf  # noqa: E402
import scalici_hole_vfork_benchmark as sc  # noqa: E402
import sie2025_5finger_3hole_benchmark as p25  # noqa: E402
from thz_physics_tools import drude_gold_eps, fabry_perot_echo, window_and_fft_thz_tds  # noqa: E402

EPS0 = 8.854187817e-12


def postprocess_cached_port(
    sim_dir: Path,
    f_min_thz: float,
    f_max_thz: float,
    n_pts: int,
    feed_r_ohm: float = 500.0,
) -> dict:
    """Compute Z11, S11, dips, and peaks directly from cached openEMS port_ut_1 / port_it_1."""
    f = np.linspace(f_min_thz * 1e12, f_max_thz * 1e12, n_pts)
    ut = np.loadtxt(sim_dir / "port_ut_1", comments="%")
    it = np.loadtxt(sim_dir / "port_it_1", comments="%")
    t, u, i = ut[:, 0], ut[:, 1], it[:, 1]
    dt = np.gradient(t)
    omega = 2.0 * np.pi * f[:, None]
    exp_kern = np.exp(-1j * omega * t[None, :]) * dt[None, :]
    uf = np.sum(u[None, :] * exp_kern, axis=1)
    if_ = np.sum(i[None, :] * exp_kern, axis=1)
    z11 = uf / if_
    s11 = (z11 - feed_r_ohm) / (z11 + feed_r_ohm)
    s11_mag = np.abs(s11)
    s11_db = 20.0 * np.log10(np.maximum(1e-6, s11_mag))
    f_thz = f / 1e12
    re_z, im_z = np.real(z11), np.imag(z11)

    raw_dips = [
        {
            "freq_thz": round(float(f_thz[k]), 4),
            "S11_dB": round(float(s11_db[k]), 2),
            "Re_Z11": round(float(re_z[k]), 1),
        }
        for k in range(2, len(f_thz) - 2)
        if s11_db[k] < s11_db[k - 1] and s11_db[k] < s11_db[k + 1] and s11_db[k] < -4.0
    ]
    dips: list[dict] = []
    for d in raw_dips:
        if dips and abs(d["freq_thz"] - dips[-1]["freq_thz"]) < 0.25:
            if d["S11_dB"] < dips[-1]["S11_dB"]:
                dips[-1] = d
        else:
            dips.append(d)

    series_im0 = [
        round(float(f_thz[k]), 4)
        for k in range(1, len(im_z))
        if im_z[k - 1] < 0 and im_z[k] >= 0 and re_z[k] < 100.0
    ]

    e_max_gap = None
    h5_f = sim_dir / "Et_fd.h5"
    if h5_f.exists():
        with h5py.File(h5_f, "r") as hf:
            fk = sorted(hf["FieldData"]["FD"].keys())[0]
            e_arr = np.squeeze(np.sqrt(np.sum(np.abs(np.array(hf["FieldData"]["FD"][fk])) ** 2, axis=0)))
            e_max_gap = float(np.max(e_arr))

    return {
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_mag": s11_mag,
        "s11_dips": dips,
        "series_im0_thz": series_im0,
        "e_max_gap": e_max_gap,
    }


def generate_fig1_nanogap_ablation(out_dir: Path) -> dict:
    """Figure 1: Controlled 60 nm vs 80 nm nanogap ablation on Thesis Hole V-Fork."""
    # Fine df = 5 GHz (901 pts) for smooth plotting, plus df = 10 GHz (451 pts) matching baseline ablation script
    g60_10_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g60_n10", 1.0, 5.5, 901)
    g60_15_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g60_n15", 1.0, 5.5, 901)
    g80_10_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g80_n10", 1.0, 5.5, 901)
    g80_15_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g80_n15", 1.0, 5.5, 901)

    g60_10_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g60_n10", 1.0, 5.5, 451)
    g60_15_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g60_n15", 1.0, 5.5, 451)
    g80_10_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g80_n10", 1.0, 5.5, 451)
    g80_15_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_g80_n15", 1.0, 5.5, 451)

    def fund_dip(res: dict) -> float:
        m = (res["f_thz"] >= 1.0) & (res["f_thz"] <= 2.1)
        f1 = res["f_thz"][m]
        return float(f1[int(np.argmin(res["s11_mag"][m]))])

    # Baseline 10 GHz DFT grid metrics (exact match to ablation_gap_and_substrate.py)
    f60_10 = fund_dip(g60_10_10g)
    f60_15 = fund_dip(g60_15_10g)
    f80_10 = fund_dip(g80_10_10g)
    f80_15 = fund_dip(g80_15_10g)
    s60 = round((f60_10 - f60_15) / 0.5 * 1000.0, 1)
    s80 = round((f80_10 - f80_15) / 0.5 * 1000.0, 1)

    # Fine 5 GHz DFT grid metrics
    f60_10_5g = fund_dip(g60_10_fine)
    f60_15_5g = fund_dip(g60_15_fine)
    f80_10_5g = fund_dip(g80_10_fine)
    f80_15_5g = fund_dip(g80_15_fine)
    s60_5g = round((f60_10_5g - f60_15_5g) / 0.5 * 1000.0, 1)
    s80_5g = round((f80_10_5g - f80_15_5g) / 0.5 * 1000.0, 1)

    mask1 = (g60_10_fine["f_thz"] >= 1.0) & (g60_10_fine["f_thz"] <= 2.1)
    f1 = g60_10_fine["f_thz"][mask1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), constrained_layout=True)
    ax1.plot(g60_10_fine["f_thz"], g60_10_fine["s11_db"], "-", lw=2.0, color="#1B4F72", label="Gap = 60 nm (Thesis Nominal)")
    ax1.plot(g80_10_fine["f_thz"], g80_10_fine["s11_db"], "--", lw=2.0, color="#D35400", label="Gap = 80 nm (Measured SEM)")
    ax1.set_title("Thesis Hole V-Fork (3 Fingers + 1 Hole): 60 nm vs. 80 nm Band", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("Frequency (THz)")
    ax1.set_ylabel(r"$|S_{1,1}|$ (dB)")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.plot(f1, g60_10_fine["s11_mag"][mask1], "-", lw=2.0, color="#1B4F72", label=f"60 nm n=1.0 ({f60_10:.3f} THz)")
    ax2.plot(f1, g60_15_fine["s11_mag"][mask1], ":", lw=2.0, color="#1B4F72", label=f"60 nm n=1.5 ({f60_15:.3f} THz, {s60:.1f} GHz/RIU)")
    ax2.plot(f1, g80_10_fine["s11_mag"][mask1], "-", lw=2.0, color="#D35400", label=f"80 nm n=1.0 ({f80_10:.3f} THz)")
    ax2.plot(f1, g80_15_fine["s11_mag"][mask1], ":", lw=2.0, color="#D35400", label=f"80 nm n=1.5 ({f80_15:.3f} THz, {s80:.1f} GHz/RIU)")
    ax2.set_title("Fundamental Mode Sensitivity: 60 nm vs. 80 nm (13 µm Analyte)", fontsize=11.0, fontweight="bold")
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel(r"$R_{1,1} = |S_{1,1}|$")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2)

    fig.savefig(out_dir / "ablation_nanogap_60nm_vs_80nm.png", dpi=220)
    plt.close(fig)

    e60 = g60_10_fine["e_max_gap"]
    e80 = g80_10_fine["e_max_gap"]
    return {
        "gap_60nm": {
            "dips_air": g60_10_10g["s11_dips"],
            "fund_n10_thz": round(f60_10, 3),
            "fund_n15_thz": round(f60_15, 3),
            "sensitivity_ghz_per_riu": s60,
            "fine_5ghz_grid": {"fund_n10_thz": round(f60_10_5g, 3), "fund_n15_thz": round(f60_15_5g, 3), "sensitivity_ghz_per_riu": s60_5g},
            "e_max_gap": e60,
        },
        "gap_80nm": {
            "dips_air": g80_10_10g["s11_dips"],
            "fund_n10_thz": round(f80_10, 3),
            "fund_n15_thz": round(f80_15, 3),
            "sensitivity_ghz_per_riu": s80,
            "fine_5ghz_grid": {"fund_n10_thz": round(f80_10_5g, 3), "fund_n15_thz": round(f80_15_5g, 3), "sensitivity_ghz_per_riu": s80_5g},
            "e_max_gap": e80,
        },
        "field_ratio_60_over_80": round(e60 / e80, 3) if (e60 and e80) else None,
    }


def generate_fig2_substrate_ablation(out_dir: Path) -> dict:
    """Figure 2: Controlled substrate ablation (Quartz vs Bulk Si vs 3 um Si + Au) at fixed 80 nm geometry."""
    q10_fine = postprocess_cached_port(OPENEMS_DIR / "run_cvfork_lossy_n10", 0.5, 3.5, 601)
    q15_fine = postprocess_cached_port(OPENEMS_DIR / "run_cvfork_lossy_n15", 0.5, 3.5, 601)
    si10_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_si_n10", 0.5, 3.5, 601)
    si15_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_si_n15", 0.5, 3.5, 601)
    au10_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_siau_n10", 0.5, 3.5, 601)
    au15_fine = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_siau_n15", 0.5, 3.5, 601)

    q10_10g = postprocess_cached_port(OPENEMS_DIR / "run_cvfork_lossy_n10", 0.5, 3.5, 301)
    q15_10g = postprocess_cached_port(OPENEMS_DIR / "run_cvfork_lossy_n15", 0.5, 3.5, 301)
    si10_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_si_n10", 0.5, 3.5, 301)
    si15_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_si_n15", 0.5, 3.5, 301)
    au10_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_siau_n10", 0.5, 3.5, 301)
    au15_10g = postprocess_cached_port(OPENEMS_DIR / "run_ablation_sub_siau_n15", 0.5, 3.5, 301)

    def sens(r10: dict, r15: dict) -> tuple[float, float, float]:
        f10 = r10["s11_dips"][0]["freq_thz"] if r10["s11_dips"] else float(r10["f_thz"][np.argmin(r10["s11_mag"])])
        f15 = r15["s11_dips"][0]["freq_thz"] if r15["s11_dips"] else float(r15["f_thz"][np.argmin(r15["s11_mag"])])
        return round(f10, 3), round(f15, 3), round((f10 - f15) / 0.5 * 1000.0, 1)

    fq10, fq15, sq = sens(q10_10g, q15_10g)
    fs10, fs15, ss = sens(si10_10g, si15_10g)
    fa10, fa15, sa = sens(au10_10g, au15_10g)

    fq10_5, fq15_5, sq_5 = sens(q10_fine, q15_fine)
    fs10_5, fs15_5, ss_5 = sens(si10_fine, si15_fine)
    fa10_5, fa15_5, sa_5 = sens(au10_fine, au15_fine)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)
    ax1.plot(q10_fine["f_thz"], q10_fine["s11_db"], "-", lw=2.0, color="#D35400", label=f"S1: Fused Quartz (eps=3.81, {fq10:.2f} THz)")
    ax1.plot(si10_fine["f_thz"], si10_fine["s11_db"], "--", lw=2.0, color="#117864", label=f"S2: Bulk Silicon (eps=11.9, {fs10:.2f} THz)")
    ax1.plot(au10_fine["f_thz"], au10_fine["s11_db"], "-.", lw=2.0, color="#1B4F72", label=f"S3: Thesis Stack 3 µm Si + Au ({fa10:.2f} THz)")
    ax1.set_title(r"Fixed 80 nm Geometry: Substrate-Only Ablation ($|S_{1,1}|$)", fontweight="bold")
    ax1.set_xlabel("Frequency (THz)")
    ax1.set_ylabel(r"$|S_{1,1}|$ (dB)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.2)

    labels = [
        "S1: Fused Quartz\n(eps=3.81)",
        "S2: Bulk Silicon\n(eps=11.9)",
        "S3: 3 µm Si + 50 nm Au\n(Thesis Stack)",
    ]
    vals = [sq, ss, sa]
    bars = ax2.bar(labels, vals, color=["#D35400", "#117864", "#1B4F72"], width=0.52)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 12, f"{v:.1f} GHz/RIU", ha="center", fontweight="bold")
    ax2.set_title("Substrate Effect on 13 µm Analyte Sensitivity", fontweight="bold")
    ax2.set_ylabel("Sensitivity (GHz/RIU)")
    ax2.set_ylim(0, max(vals) * 1.18)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.savefig(out_dir / "ablation_substrate_quartz_vs_silicon.png", dpi=220)
    plt.close(fig)

    dmax_s3 = None
    nf_file = OPENEMS_DIR / "run_ablation_sub_siau_n10" / "nf_sub.h5"
    if nf_file.exists():
        with h5py.File(nf_file, "r") as hf:
            dmax_val = float(hf["nf2ff"].attrs["Dmax"][0])
            if dmax_val > 0:
                dmax_s3 = round(10.0 * np.log10(dmax_val), 2)

    return {
        "S1_fused_quartz": {
            "n10_thz": fq10,
            "n15_thz": fq15,
            "sensitivity_ghz_per_riu": sq,
            "fine_5ghz_grid": {"n10_thz": fq10_5, "n15_thz": fq15_5, "sensitivity_ghz_per_riu": sq_5},
            "s11_dips": q10_10g["s11_dips"],
            "series_im0_thz": q10_10g["series_im0_thz"],
        },
        "S2_silicon_semiinf": {
            "n10_thz": fs10,
            "n15_thz": fs15,
            "sensitivity_ghz_per_riu": ss,
            "fine_5ghz_grid": {"n10_thz": fs10_5, "n15_thz": fs15_5, "sensitivity_ghz_per_riu": ss_5},
            "s11_dips": si10_10g["s11_dips"],
            "series_im0_thz": si10_10g["series_im0_thz"],
        },
        "S3_si_3um_au_back": {
            "n10_thz": fa10,
            "n15_thz": fa15,
            "sensitivity_ghz_per_riu": sa,
            "fine_5ghz_grid": {"n10_thz": fa10_5, "n15_thz": fa15_5, "sensitivity_ghz_per_riu": sa_5},
            "s11_dips": au10_10g["s11_dips"],
            "series_im0_thz": au10_10g["series_im0_thz"],
            "dmax_dbi": dmax_s3,
        },
        "quartz_over_thesis_stack_ratio_10ghz": round(sq / sa, 2) if sa else None,
        "quartz_over_thesis_stack_ratio_5ghz": round(sq_5 / sa_5, 2) if sa_5 else None,
    }


def cr_permittivity(freq_thz: float) -> complex:
    omega = 2.0 * np.pi * freq_thz * 1e12
    sigma_cr = 7.74e6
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
) -> tuple[complex, complex]:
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
    sim.add_output_layer(eps=eps_sub_out)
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

    sim.solve_global_smatrix()
    sim.source_planewave(amplitude=[1.0, 0.0], direction="forward")
    t00 = sim.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization="xx")
    r00 = sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization="xx")
    return complex(t00.item()), complex(r00.item())


def _worker_rcwa_task(task: tuple) -> tuple:
    """Worker entrypoint for parallel torcwa sweep evaluation."""
    torch.set_num_threads(1)
    kind = task[0]
    if kind == "qbic":
        _, s_fac, idx0, f_arr = task
        left_sym, right_sym = cvf.build_unit_cell_arms()
        r_arm = affinity.scale(right_sym, xfact=s_fac, yfact=1.0, origin=(0.04, 0.0)) if s_fac != 1.0 else right_sym
        mask_t = torch.tensor(cvf.rasterize_antenna_mask(left_sym, r_arm, nx=440, ny=440), dtype=torch.bool)
        T_air, T_ana = [], []
        for f in f_arr:
            eau = complex(drude_gold_eps(np.array([f]))[0])
            t1, _ = solve_rcwa_stack(float(f), mask_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [7, 7], cvf.SUBSTRATE_EPS, cvf.AU_THICKNESS_UM, eau)
            t2, _ = solve_rcwa_stack(float(f), mask_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [7, 7], cvf.SUBSTRATE_EPS, cvf.AU_THICKNESS_UM, eau, analyte_n=1.45, analyte_thick_um=5.0)
            T_air.append(abs(t1) ** 2)
            T_ana.append(abs(t2) ** 2)
        return ("qbic", s_fac, idx0, np.array(T_air), np.array(T_ana))

    if kind == "c2b":
        _, key, cr_h, an_n, an_h, idx0, f_arr = task
        left_sym, right_sym = cvf.build_unit_cell_arms()
        mask_t = torch.tensor(cvf.rasterize_antenna_mask(left_sym, right_sym, nx=440, ny=440), dtype=torch.bool)
        Ts, As = [], []
        for f in f_arr:
            eau = complex(drude_gold_eps(np.array([f]))[0])
            t00, r00 = solve_rcwa_stack(
                float(f), mask_t, (cvf.PERIOD_UM, cvf.PERIOD_UM), [7, 7],
                cvf.SUBSTRATE_EPS, cvf.AU_THICKNESS_UM, eau,
                cr_thick_um=cr_h, analyte_n=an_n, analyte_thick_um=an_h,
            )
            Ts.append(abs(t00) ** 2)
            As.append(max(0.0, 1.0 - abs(t00) ** 2 - abs(r00) ** 2))
        return ("c2b", key, idx0, np.array(Ts), np.array(As))

    if kind == "s2b":
        _, key, cr_h, an_n, an_h, idx0, f_arr = task
        la_p, ra_p, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
        nx_s, ny_s = 807, 659
        xs = np.linspace(-p25.PX_POSTER_UM / 2.0, p25.PX_POSTER_UM / 2.0, nx_s, endpoint=False) + 0.5 * p25.PX_POSTER_UM / nx_s
        ys = np.linspace(-p25.PY_POSTER_UM / 2.0, p25.PY_POSTER_UM / 2.0, ny_s, endpoint=False) + 0.5 * p25.PY_POSTER_UM / ny_s
        Xs, Ys = np.meshgrid(xs, ys, indexing="ij")
        u_s = unary_union([la_p, ra_p])
        shapely.prepare(u_s)
        mask_s_t = torch.tensor(shapely.contains(u_s, shapely.points(Xs.ravel(), Ys.ravel())).reshape(nx_s, ny_s), dtype=torch.bool)
        Rs, As = [], []
        for f in f_arr:
            eau = complex(drude_gold_eps(np.array([f]))[0])
            extra = [(sc.SI_THICK_UM, sc.si_permittivity(float(f))), (sc.AU_BACK_UM, eau)]
            _, r00 = solve_rcwa_stack(
                float(f), mask_s_t, (p25.PX_POSTER_UM, p25.PY_POSTER_UM), [7, 7],
                1.0, sc.AU_TOP_UM, eau,
                cr_thick_um=cr_h, analyte_n=an_n, analyte_thick_um=an_h, extra_below=extra,
            )
            Rs.append(abs(r00) ** 2)
            As.append(max(0.0, 1.0 - abs(r00) ** 2))
        return ("s2b", key, idx0, np.array(Rs), np.array(As))

    raise ValueError(f"Unknown task kind: {kind}")


def estimate_q(freqs: np.ndarray, curve: np.ndarray, is_dip: bool = True) -> tuple[float, float, float]:
    y = curve if is_dip else (1.0 - curve)
    idx = int(np.argmin(y))
    f_res = float(freqs[idx])
    half = 0.5 * (float(np.max(y)) + float(y[idx]))
    below = np.where(y <= half)[0]
    fwhm = float(freqs[below[-1]] - freqs[below[0]]) if len(below) >= 2 else float(freqs[-1] - freqs[0])
    q_val = f_res / max(1e-3, fwhm)
    return round(f_res, 4), round(fwhm, 4), round(q_val, 2)


def parabolic_dip(freqs: np.ndarray, vals: np.ndarray) -> float:
    k0 = int(np.argmin(vals))
    f_dip = float(freqs[k0])
    if 0 < k0 < len(freqs) - 1:
        coeff = np.polyfit(freqs[k0 - 1 : k0 + 2], vals[k0 - 1 : k0 + 2], 2)
        if coeff[0] > 0:
            f_dip = float(-coeff[1] / (2 * coeff[0]))
    return round(f_dip, 4)


def generate_fig3_cr_and_quasibic(out_dir: Path) -> dict:
    """Figure 3: Parallel torcwa 2A (Quasi-BIC asymmetry) & 2B (5 nm Cr adhesion + 200 nm biofilm)."""
    t0 = time.perf_counter()
    f_qbic = np.round(np.arange(0.65, 2.62, 0.05), 3)
    f_c2b = np.round(np.arange(0.60, 2.02, 0.04), 3)
    f_s2b = np.round(np.arange(1.20, 2.06, 0.04), 3)

    qbic_specs = ((1.00, "Symmetric (1.00)"), (0.85, "Asymmetric (0.85)"), (0.75, "Asymmetric (0.75)"))
    c2b_specs = (
        ("noCr_air", 0.0, 1.0, 0.0),
        ("with5nmCr_air", 0.005, 1.0, 0.0),
        ("with5nmCr_200nmBio", 0.005, 1.5, 0.200),
        ("with5nmCr_13umBulk", 0.005, 1.5, 13.0),
    )

    tasks = []
    chunk_q = 8
    for s_fac, _ in qbic_specs:
        for i0 in range(0, len(f_qbic), chunk_q):
            tasks.append(("qbic", s_fac, i0, f_qbic[i0 : i0 + chunk_q]))
    chunk_c = 9
    for k, cr_h, an_n, an_h in c2b_specs:
        for i0 in range(0, len(f_c2b), chunk_c):
            tasks.append(("c2b", k, cr_h, an_n, an_h, i0, f_c2b[i0 : i0 + chunk_c]))
    chunk_s = 6
    for k, cr_h, an_n, an_h in c2b_specs:
        for i0 in range(0, len(f_s2b), chunk_s):
            tasks.append(("s2b", k, cr_h, an_n, an_h, i0, f_s2b[i0 : i0 + chunk_s]))

    max_workers = min(8, os.cpu_count() or 4)
    raw_qbic = {s_fac: (np.zeros_like(f_qbic), np.zeros_like(f_qbic)) for s_fac, _ in qbic_specs}
    raw_c2b = {k: (np.zeros_like(f_c2b), np.zeros_like(f_c2b)) for k, _, _, _ in c2b_specs}
    raw_s2b = {k: (np.zeros_like(f_s2b), np.zeros_like(f_s2b)) for k, _, _, _ in c2b_specs}

    print(f"Launching {len(tasks)} torcwa chunks across {max_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for done_idx, res in enumerate(pool.map(_worker_rcwa_task, tasks), 1):
            if res[0] == "qbic":
                _, s_fac, i0, ta, tn = res
                raw_qbic[s_fac][0][i0 : i0 + len(ta)] = ta
                raw_qbic[s_fac][1][i0 : i0 + len(tn)] = tn
            elif res[0] == "c2b":
                _, key, i0, ts, a_s = res
                raw_c2b[key][0][i0 : i0 + len(ts)] = ts
                raw_c2b[key][1][i0 : i0 + len(a_s)] = a_s
            else:
                _, key, i0, rs, a_s = res
                raw_s2b[key][0][i0 : i0 + len(rs)] = rs
                raw_s2b[key][1][i0 : i0 + len(a_s)] = a_s
            if done_idx % 8 == 0 or done_idx == len(tasks):
                print(f"  torcwa progress: {done_idx}/{len(tasks)} chunks ({time.perf_counter()-t0:.1f}s)", flush=True)

    qbic_results = {}
    for s_fac, lbl in qbic_specs:
        T_air, T_ana = raw_qbic[s_fac]
        fr, fw, qv = estimate_q(f_qbic, T_air, is_dip=True)
        fr_a = float(f_qbic[int(np.argmin(T_ana))])
        qbic_results[lbl] = {
            "f_air": fr,
            "f_n145": fr_a,
            "fwhm": fw,
            "Q": qv,
            "T_min": round(float(np.min(T_air)), 4),
            "sens_ghz_per_riu": round((fr - fr_a) / 0.45 * 1000.0, 1),
            "T_air": T_air,
        }

    c_curves = {}
    for key, _, _, _ in c2b_specs:
        Ts, As = raw_c2b[key]
        k0 = int(np.argmin(Ts))
        c_curves[key] = {
            "f_dip": parabolic_dip(f_c2b, Ts),
            "T_min": round(float(np.min(Ts)), 4),
            "A_at_dip": round(float(As[k0]), 4),
            "T": Ts,
        }

    s_curves = {}
    for key, _, _, _ in c2b_specs:
        Rs, As = raw_s2b[key]
        k0 = int(np.argmin(Rs))
        s_curves[key] = {
            "f_dip": parabolic_dip(f_s2b, Rs),
            "R_min": round(float(np.min(Rs)), 4),
            "A_at_dip": round(float(As[k0]), 4),
            "R": Rs,
        }

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), constrained_layout=True)
    ax_qb, ax_cr, ax_bio_c, ax_bio_s = axes.ravel()

    for lbl, col in (("Symmetric (1.00)", "#1B4F72"), ("Asymmetric (0.85)", "#117864"), ("Asymmetric (0.75)", "#D35400")):
        d = qbic_results[lbl]
        ax_qb.plot(f_qbic, d["T_air"], lw=2.0, color=col, label=f"{lbl}: f={d['f_air']} THz, Q={d['Q']}, S={d['sens_ghz_per_riu']} GHz/RIU")
    ax_qb.set_title("Asymmetric Quasi-BIC Sensitivity Study (C-Folded, torcwa)", fontweight="bold")
    ax_qb.set_xlabel("Frequency (THz)")
    ax_qb.set_ylabel(r"Transmittance $T_{00}$")
    ax_qb.grid(True, alpha=0.25)
    ax_qb.legend(fontsize=8.2)

    ax_cr.plot(
        f_c2b, c_curves["noCr_air"]["T"], "-", lw=2.0, color="#1B4F72",
        label=f"200 nm Au (No Cr): f={c_curves['noCr_air']['f_dip']:.3f} THz, Tmin={c_curves['noCr_air']['T_min']}, A={c_curves['noCr_air']['A_at_dip']}",
    )
    ax_cr.plot(
        f_c2b, c_curves["with5nmCr_air"]["T"], "--", lw=2.0, color="#C0392B",
        label=f"5 nm Cr + 200 nm Au: f={c_curves['with5nmCr_air']['f_dip']:.3f} THz, Tmin={c_curves['with5nmCr_air']['T_min']}, A={c_curves['with5nmCr_air']['A_at_dip']}",
    )
    ax_cr.set_title("5 nm Cr Adhesion Layer Loss (C-Folded, torcwa)", fontweight="bold")
    ax_cr.set_xlabel("Frequency (THz)")
    ax_cr.set_ylabel(r"Transmittance $T_{00}$")
    ax_cr.grid(True, alpha=0.25)
    ax_cr.legend(fontsize=8.2)

    for k, col, ls, lbl in (
        ("with5nmCr_air", "#1B4F72", "-", "Air (n=1.0)"),
        ("with5nmCr_200nmBio", "#D35400", "--", "200 nm Biofilm (n=1.5)"),
        ("with5nmCr_13umBulk", "#117864", ":", "13 µm Bulk Analyte (n=1.5)"),
    ):
        ax_bio_c.plot(f_c2b, c_curves[k]["T"], ls=ls, lw=2.0, color=col, label=f"{lbl} ({c_curves[k]['f_dip']:.3f} THz)")
    ax_bio_c.set_title("C-Folded: 200 nm Biofilm vs. 13 µm Analyte (with 5 nm Cr)", fontweight="bold")
    ax_bio_c.set_xlabel("Frequency (THz)")
    ax_bio_c.set_ylabel(r"Transmittance $T_{00}$")
    ax_bio_c.grid(True, alpha=0.25)
    ax_bio_c.legend(fontsize=8.5)

    for k, col, ls, lbl in (
        ("noCr_air", "#7F8C8D", "-.", "Air, No Cr (n=1.0)"),
        ("with5nmCr_air", "#1B4F72", "-", "Air + 5 nm Cr (n=1.0)"),
        ("with5nmCr_200nmBio", "#D35400", "--", "200 nm Biofilm (n=1.5)"),
        ("with5nmCr_13umBulk", "#117864", ":", "13 µm Bulk Analyte (n=1.5)"),
    ):
        ax_bio_s.plot(f_s2b, s_curves[k]["R"], ls=ls, lw=2.0, color=col, label=f"{lbl} ({s_curves[k]['f_dip']:.3f} THz)")
    ax_bio_s.set_title("SIE 2025 (5 Fingers + 3 Holes): 5 nm Cr & 200 nm Biofilm", fontweight="bold")
    ax_bio_s.set_xlabel("Frequency (THz)")
    ax_bio_s.set_ylabel(r"Reflectance $R_{00}$")
    ax_bio_s.grid(True, alpha=0.25)
    ax_bio_s.legend(fontsize=8.2)

    fig.savefig(out_dir / "adhesion_5nm_cr_and_quasibic_study.png", dpi=220)
    plt.close(fig)

    return {
        "qbic_asymmetry": {k: {kk: vv for kk, vv in v.items() if kk != "T_air"} for k, v in qbic_results.items()},
        "cvfork_cr_and_biofilm": {k: {kk: vv for kk, vv in v.items() if kk != "T"} for k, v in c_curves.items()},
        "sie2025_cr_and_biofilm": {k: {kk: vv for kk, vv in v.items() if kk != "R"} for k, v in s_curves.items()},
        "cr_shift_cvfork_ghz": round((c_curves["with5nmCr_air"]["f_dip"] - c_curves["noCr_air"]["f_dip"]) * 1000.0, 2),
        "cr_shift_sie2025_ghz": round((s_curves["with5nmCr_air"]["f_dip"] - s_curves["noCr_air"]["f_dip"]) * 1000.0, 2),
        "rcwa_runtime_sec": round(time.perf_counter() - t0, 1),
    }


def generate_fig4_fabry_perot_time_gating(out_dir: Path) -> dict:
    """Figure 4: Analytical 500 um Fused Quartz Fabry-Perot etalon & 6.8 ps time-gating."""
    csv_path = REPO_ROOT / "03_exploratory_cfolded_vfork" / "results" / "cfolded_vfork_torcwa_artifact.csv"
    rcwa_data = np.genfromtxt(csv_path, delimiter=",", names=True)
    f_src = rcwa_data["freq_thz"]
    T_int_src = rcwa_data["T_air_Ex"]
    R_int_src = rcwa_data["R_air_Ex"]

    f_fine = np.arange(0.0, 3.01, 0.01)
    T_ant_i = np.interp(f_fine, f_src, T_int_src, left=T_int_src[0], right=T_int_src[-1])
    R_ant_i = np.interp(f_fine, f_src, R_int_src, left=R_int_src[0], right=R_int_src[-1])

    n_q = cvf.SUBSTRATE_N
    r_back = (n_q - 1.0) / (n_q + 1.0)
    t_back = 2.0 * n_q / (n_q + 1.0)
    t_ant_fwd = np.sqrt(np.maximum(1e-6, T_ant_i / n_q))
    r_ant_back = np.sqrt(np.maximum(0.0, R_ant_i)) * (-1.0)

    t01_q = 2.0 * 1.0 / (1.0 + n_q)
    r10_q = (n_q - 1.0) / (n_q + 1.0)

    L_m = 500.0e-6
    C0 = 299792458.0
    omega = 2.0 * np.pi * (f_fine * 1e12)
    prop = np.exp(-1j * omega * n_q * L_m / C0)

    t_ref_slab = (t01_q * t_back * prop) / (1.0 - r10_q * r_back * (prop ** 2))
    t_sam_slab = (t_ant_fwd * t_back * prop) / (1.0 - r_ant_back * r_back * (prop ** 2))

    pulse_env = np.exp(-0.5 * ((f_fine - 1.35) / 0.75) ** 2) * (f_fine >= 0.35) * (f_fine <= 3.0)
    e_ref_t = np.fft.irfft(t_ref_slab * pulse_env)
    e_sam_t = np.fft.irfft(t_sam_slab * pulse_env)
    t_ps = np.arange(len(e_ref_t)) * (1.0 / (2.0 * f_fine[-1]))

    dt_fp, fsr_ghz = fabry_perot_echo(500.0, n_q)
    f_g, T_gated_norm = window_and_fft_thz_tds(t_ps, e_ref_t, e_sam_t, cutoff_ps=6.8)

    T_raw_norm = np.abs(t_sam_slab / t_ref_slab) ** 2
    T_raw_abs = np.abs(t_sam_slab) ** 2
    m_f = (f_fine >= 0.50) & (f_fine <= 2.90)
    m_g = (f_g >= 0.50) & (f_g <= 2.85)

    t_main_ps = round(float(t_ps[int(np.argmax(np.abs(e_ref_t)))]), 2)
    t_echo_ps = round(t_main_ps + dt_fp, 2)

    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)
    ax_t.plot(t_ps, e_ref_t / np.max(np.abs(e_ref_t)), "-", lw=1.6, color="gray", alpha=0.8, label="Blank 500 µm Quartz")
    ax_t.plot(t_ps, e_sam_t / np.max(np.abs(e_ref_t)), "-", lw=1.7, color="#1B4F72", label="Antenna Chip (500 µm Quartz)")
    ax_t.axvline(6.8, color="#C0392B", ls="--", lw=1.7, label=f"Time-Gate Cutoff (6.8 ps; 1st Echo @ {t_echo_ps:.2f} ps)")
    ax_t.set_title(f"THz-TDS Time Traces: Main Pulse ({t_main_ps:.2f} ps) & FP Echo (+{dt_fp:.2f} ps)", fontweight="bold")
    ax_t.set_xlabel("Time (ps)")
    ax_t.set_ylabel("Normalized E(t)")
    ax_t.set_xlim(0, 22)
    ax_t.grid(True, alpha=0.25)
    ax_t.legend(fontsize=8.2)

    ax_f.plot(f_fine[m_f], T_raw_abs[m_f], "-", lw=1.1, alpha=0.6, color="#7F8C8D", label=f"Raw 500 µm Etalon T_abs (FSR = {fsr_ghz:.1f} GHz)")
    ax_f.plot(f_fine[m_f], T_raw_norm[m_f], "--", lw=1.1, alpha=0.7, color="#117864", label=r"Raw Ratio $T_{\mathrm{ant}} / T_{\mathrm{Quartz}}$")
    ax_f.plot(f_g[m_g], T_gated_norm[m_g], "-", lw=2.5, color="#D35400", label=r"Time-Gated Clean $T_{\mathrm{norm}}$ (Etalon Removed)")
    ax_f.plot(rcwa_data["freq_thz"], rcwa_data["T_norm_air_Ex"], "o", ms=3.5, color="#1B4F72", label=r"Semi-Infinite Theory $T_{\mathrm{norm}}$ (1.12 THz)")
    ax_f.set_title("Raw Etalon Fringes vs. Time-Gated Clean Spectrum", fontweight="bold")
    ax_f.set_xlabel("Frequency (THz)")
    ax_f.set_ylabel(r"Transmittance $T / T_{\mathrm{norm}}$")
    ax_f.set_ylim(0, 1.15)
    ax_f.grid(True, alpha=0.25)
    ax_f.legend(fontsize=8.0)

    fig.savefig(out_dir / "fabry_perot_500um_quartz_time_gating.png", dpi=220)
    plt.close(fig)

    dip_g = round(float(f_g[m_g][int(np.argmin(T_gated_norm[m_g]))]), 3)
    return {
        "fp_main_pulse_ps": t_main_ps,
        "fp_echo_ps": round(dt_fp, 3),
        "fp_first_echo_abs_ps": t_echo_ps,
        "fp_fsr_ghz": round(fsr_ghz, 2),
        "time_gate_cutoff_ps": 6.8,
        "gated_dip_thz": dip_g,
    }


def collect_cached_biofilm_ebl_fdtd() -> dict:
    """Postprocess cached E:\\openEMS\\run_s3_* biofilm & EBL tolerance FDTD runs (no FDTD re-run)."""
    c80_air = postprocess_cached_port(OPENEMS_DIR / "run_cvfork_lossy_n10", 0.5, 3.5, 301)
    c80_13u = postprocess_cached_port(OPENEMS_DIR / "run_cvfork_lossy_n15", 0.5, 3.5, 301)
    c80_bio = postprocess_cached_port(OPENEMS_DIR / "run_s3_c80_200nm", 0.5, 3.5, 301)
    c70_air = postprocess_cached_port(OPENEMS_DIR / "run_s3_c70_air", 0.5, 3.5, 301)
    c90_air = postprocess_cached_port(OPENEMS_DIR / "run_s3_c90_air", 0.5, 3.5, 301)
    c80_rnd = postprocess_cached_port(OPENEMS_DIR / "run_s3_c80_r30", 0.5, 3.5, 301)

    s60_air = postprocess_cached_port(OPENEMS_DIR / "run_sie2025_lossy_n10", 1.0, 3.0, 201)
    s60_13u = postprocess_cached_port(OPENEMS_DIR / "run_sie2025_lossy_n15", 1.0, 3.0, 201)
    s60_bio = postprocess_cached_port(OPENEMS_DIR / "run_s3_s60_200nm", 1.0, 3.0, 201)
    s80_air = postprocess_cached_port(OPENEMS_DIR / "run_s3_s80_air", 1.0, 3.0, 201)
    s60_rnd = postprocess_cached_port(OPENEMS_DIR / "run_s3_s60_r30", 1.0, 3.0, 201)

    def sie_fund(res: dict) -> float:
        m = (res["f_thz"] >= 1.2) & (res["f_thz"] <= 1.9)
        return round(float(res["f_thz"][m][int(np.argmin(res["s11_mag"][m]))]), 3)

    fc_air = round(c80_air["s11_dips"][0]["freq_thz"], 3)
    fc_13u = round(c80_13u["s11_dips"][0]["freq_thz"], 3)
    fc_bio = round(c80_bio["s11_dips"][0]["freq_thz"], 3)
    fs_air = sie_fund(s60_air)
    fs_13u = sie_fund(s60_13u)
    fs_bio = sie_fund(s60_bio)

    return {
        "cvfork_fdtd": {
            "air_80nm_thz": fc_air,
            "biofilm_200nm_thz": fc_bio,
            "bulk_13um_thz": fc_13u,
            "df_200nm_ghz": round((fc_bio - fc_air) * 1000.0, 1),
            "df_13um_ghz": round((fc_13u - fc_air) * 1000.0, 1),
            "biofilm_capture_fraction_pct": round(100.0 * abs(fc_bio - fc_air) / max(1e-6, abs(fc_13u - fc_air)), 1),
            "ebl_70nm_thz": round(c70_air["s11_dips"][0]["freq_thz"], 3),
            "ebl_90nm_thz": round(c90_air["s11_dips"][0]["freq_thz"], 3),
            "ebl_80nm_r30nm_thz": round(c80_rnd["s11_dips"][0]["freq_thz"], 3),
        },
        "sie2025_fdtd": {
            "air_60nm_thz": fs_air,
            "biofilm_200nm_thz": fs_bio,
            "bulk_13um_thz": fs_13u,
            "df_200nm_ghz": round((fs_bio - fs_air) * 1000.0, 1),
            "df_13um_ghz": round((fs_13u - fs_air) * 1000.0, 1),
            "biofilm_capture_fraction_pct": round(100.0 * abs(fs_bio - fs_air) / max(1e-6, abs(fs_13u - fs_air)), 1),
            "ebl_80nm_thz": sie_fund(s80_air),
            "ebl_60nm_r30nm_thz": sie_fund(s60_rnd),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    gap_summary = generate_fig1_nanogap_ablation(RESULTS_DIR)
    sub_summary = generate_fig2_substrate_ablation(RESULTS_DIR)
    fp_summary = generate_fig4_fabry_perot_time_gating(RESULTS_DIR)
    rcwa_summary = generate_fig3_cr_and_quasibic(RESULTS_DIR)
    bio_ebl_summary = collect_cached_biofilm_ebl_fdtd()

    summary = {
        "ablation_nanogap": gap_summary,
        "ablation_substrate": sub_summary,
        "adhesion_cr_quasibic_rcwa": rcwa_summary,
        "fabry_perot_time_gating": fp_summary,
        "biofilm_and_ebl_tolerances_fdtd": bio_ebl_summary,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    out_json = RESULTS_DIR / "improvements_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
