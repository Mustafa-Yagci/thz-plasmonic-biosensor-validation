"""Benchmark Validation: Marco Scalici / Prof. Livreri Hole V-Fork Nanoantenna.

Reconstructs the exact Hole V-Fork geometry and periodic array from
Tesi_Marco_Scalici_PhD_6.pdf (Section 1.2.3, Table 1.9, Fig. 1.12, Fig. 5.6, Section 6.2):
  - Length L = 62.86 um, Width W = 30.11 um, Flare angle theta = 58.67 deg
  - Gap = 60 nm, Hole diameter = 2.00 um, Gold thickness = 200 nm
  - Substrate: 3.0 um Si (eps_r = 11.9, sigma = 2.5e-4 S/m) on 50 nm Au backing layer
  - Array pitch from Fig. 5.6 (SEM) & Fig. 1.23: Px = 77.86 um, Py = 45.11 um (~15 um spacing)
  - Analyte overlay (Section 6.2): 13.0 um slab, n = 1.0 (air) vs n = 1.5 (dry protein)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.patches import Polygon as MplPolygon
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
import torch
import torcwa

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from thz_physics_tools import drude_gold_eps  # noqa: E402


# --- Exact Reference Constants (Scalici PhD Thesis, Table 1.9 & Fig. 5.6/1.23) ---
L_TOTAL_UM = 62.86
W_TOTAL_UM = 30.11
THETA_DEG = 58.67
GAP_UM = 0.060
HOLE_D_UM = 2.00
AU_TOP_UM = 0.200
SI_THICK_UM = 3.000
SI_EPS_R = 11.9
SI_SIGMA_S_M = 2.5e-4
AU_BACK_UM = 0.050

# Array pitch calibrated from SEM Fig. 5.6 (77.45 x 45.2 um) and Fig. 1.23 (L+15, W+15)
PX_UM = 77.86
PY_UM = 45.11

EPS0 = 8.854187817e-12


def si_permittivity(freq_thz: float) -> complex:
    """Lossy silicon permittivity at THz: eps_r + j * sigma / (omega * eps0) under exp(-j*w*t)."""
    omega = 2.0 * np.pi * freq_thz * 1e12
    eps_imag = SI_SIGMA_S_M / (omega * EPS0)
    return complex(SI_EPS_R, eps_imag)


def build_scalici_right_arm(gap_um: float = GAP_UM) -> Polygon:
    """Reconstruct right (+x) arm of Scalici Hole V-Fork matching Fig. 1.12 & SEM Fig. 5.6 cleanly."""
    x_tip = gap_um / 2.0
    half_angle = np.deg2rad(THETA_DEG / 2.0)  # 29.335 deg
    slope = np.tan(half_angle)                # 0.56197
    x_max = L_TOTAL_UM / 2.0                  # 31.43 um
    y_max = W_TOTAL_UM / 2.0                  # 15.055 um

    # Angled finger half-width r_ang = 1.90 um (total width 3.80 um matching Fig 1.12 & SEM)
    r_ang = 1.90
    y_cap = y_max - r_ang                     # 13.155 um -> top of rounded cap touches y = +15.055 exact
    # Outer straight V-edge passes through (x_tip, 0.06) and tangent to upper finger cap
    y0_tip = 0.06
    x_cap = (y_cap + r_ang / np.cos(half_angle) - y0_tip) / slope
    # Outer-most angled line y_outer(x) = y0_tip + slope * (x - x_tip)
    # Build main V-body + angled arms flush along the straight outer V-edge (zero steps/bumps!)
    # Upper/lower fingers start at x=12.0 (completely inside the V-wedge!) so no round cap bulges at the gap tip!
    upper_arm_center = LineString([
        (12.0, y0_tip + slope * (12.0 - x_tip) - r_ang / np.cos(half_angle)),
        (x_cap, y_cap),
    ])
    upper_finger = upper_arm_center.buffer(r_ang, cap_style="round")
    lower_finger = affinity.scale(upper_finger, yfact=-1.0, origin=(0.0, 0.0))

    # Middle horizontal finger: smooth rounded-bullet tip extending to exact x_max = 31.43 um
    r_mid = 2.00
    t_vals = np.linspace(-np.pi / 2.0, np.pi / 2.0, 41)
    x_bullet_start = 24.50
    bullet_x = x_bullet_start + (x_max - x_bullet_start) * np.cos(t_vals)
    bullet_y = r_mid * np.sin(t_vals)
    mid_coords = [(8.0, -r_mid)] + list(zip(bullet_x, bullet_y)) + [(8.0, r_mid)]
    mid_finger = Polygon(mid_coords)

    # Central V-wedge from 60 nm gap tip strictly bounded by straight outer V-edges up to x = 14.0 um
    # Subtract two rounded U-crotches instead of buffering the nose so the gap apex remains razor-sharp!
    x_wedge_end = 15.0
    y_wedge_end = y0_tip + slope * (x_wedge_end - x_tip)
    wedge_clean = Polygon([
        (x_tip, -y0_tip),
        (x_tip, y0_tip),
        (x_wedge_end, y_wedge_end),
        (x_wedge_end, -y_wedge_end),
    ])
    # Smoothly round ONLY the inner U-crotch corner (x >= 11.5) while keeping the gap tip (x < 11.5) razor-straight
    fingers_with_crotch = unary_union([
        wedge_clean,
        upper_finger,
        lower_finger,
        mid_finger,
    ])
    fillet_zone = fingers_with_crotch.buffer(0.90, join_style="round").buffer(-0.90, join_style="round")
    clip_right = Polygon([(11.5, -16.0), (33.0, -16.0), (33.0, 16.0), (11.5, 16.0)])
    solid = unary_union([wedge_clean, fillet_zone.intersection(clip_right)])

    # Central circular hole: SEM Fig. 5.6 measured x = +/- 9.00 um, d = 2.00 um
    hole = Point(9.00, 0.0).buffer(HOLE_D_UM / 2.0, resolution=32)
    perforated = solid.difference(hole)
    return shapely.set_precision(perforated, 1e-3)


def build_scalici_unit_cell(gap_um: float = GAP_UM) -> tuple[Polygon, Polygon, dict]:
    """Return symmetric (left, right) arms and verified geometric metrics."""
    right_arm = build_scalici_right_arm(gap_um=gap_um)
    left_arm = affinity.scale(right_arm, xfact=-1.0, origin=(0.0, 0.0))
    assert left_arm.is_valid and right_arm.is_valid
    assert left_arm.geom_type == "Polygon" and right_arm.geom_type == "Polygon"

    minx, miny, maxx, maxy = unary_union([left_arm, right_arm]).bounds
    gap_meas = left_arm.distance(right_arm)
    metrics = {
        "length_L_um": round(maxx - minx, 3),
        "width_W_um": round(maxy - miny, 3),
        "gap_um": round(gap_meas, 4),
        "hole_diam_um": HOLE_D_UM,
        "pitch_Px_um": PX_UM,
        "pitch_Py_um": PY_UM,
        "fill_factor_pct": round(100.0 * (left_arm.area + right_arm.area) / (PX_UM * PY_UM), 2),
        "rayleigh_wood_Si_thz": round(299.792458 / (np.sqrt(SI_EPS_R) * PX_UM), 3),
        "rayleigh_wood_air_thz": round(299.792458 / (1.0 * PX_UM), 3),
    }
    return left_arm, right_arm, metrics


def save_geometry_plot(left_arm: Polygon, right_arm: Polygon, metrics: dict, out_png: Path) -> None:
    """Plot reconstructed Scalici Hole V-Fork unit cell and 3x3 array."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.set_facecolor("#80FFFF")

    def draw_poly(ax, poly, lw=1.1):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), closed=True, facecolor="#F2E62C", edgecolor="#1A1A1A", linewidth=lw))
        for intr in poly.interiors:
            ax.add_patch(MplPolygon(np.asarray(intr.coords), closed=True, facecolor="#80FFFF", edgecolor="#1A1A1A", linewidth=lw))

    draw_poly(ax1, left_arm)
    draw_poly(ax1, right_arm)
    ax1.plot([-PX_UM/2, PX_UM/2, PX_UM/2, -PX_UM/2, -PX_UM/2], [-PY_UM/2, -PY_UM/2, PY_UM/2, PY_UM/2, -PY_UM/2], "k--", lw=1.0)
    ax1.set_xlim(-PX_UM / 2 - 3, PX_UM / 2 + 3)
    ax1.set_ylim(-PY_UM / 2 - 3, PY_UM / 2 + 3)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (µm)")
    ax1.set_ylabel("y (µm)")
    ax1.set_title(
        f"Scalici Hole V-Fork Referans Birim Hücresi\n"
        f"L={metrics['length_L_um']} µm, W={metrics['width_W_um']} µm, Gap={metrics['gap_um']*1000:.0f} nm, Delik={HOLE_D_UM} µm",
        fontweight="bold",
    )

    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for arm in (left_arm, right_arm):
                draw_poly(ax2, affinity.translate(arm, xoff=ix * PX_UM, yoff=iy * PY_UM), lw=0.7)
    ax2.set_xlim(-1.6 * PX_UM, 1.6 * PX_UM)
    ax2.set_ylim(-1.6 * PY_UM, 1.6 * PY_UM)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (µm)")
    ax2.set_ylabel("y (µm)")
    ax2.set_title(f"SEM Fig. 5.6 / Fig. 1.23 Dizilim Ölçüsü (Px={PX_UM} µm, Py={PY_UM} µm)", fontweight="bold")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def rasterize(left_arm: Polygon, right_arm: Polygon, nx: int, ny: int) -> np.ndarray:
    xs = np.linspace(-PX_UM / 2.0, PX_UM / 2.0, nx, endpoint=False) + (PX_UM / nx) * 0.5
    ys = np.linspace(-PY_UM / 2.0, PY_UM / 2.0, ny, endpoint=False) + (PY_UM / ny) * 0.5
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = shapely.points(X.ravel(), Y.ravel())
    u = unary_union([left_arm, right_arm])
    shapely.prepare(u)
    return shapely.contains(u, pts).reshape(nx, ny)


def cst_thesis_drude_gold_eps(freq_thz: float, fp_thz: float = 387.11, gamma_thz: float = 1.9205) -> complex:
    """Scalici PhD Thesis (Table 1.1 / p.30) CST 'Create Drude Material' fit at f_ref = 4.8 THz."""
    return complex(1.0 - (fp_thz**2) / (freq_thz * (freq_thz + 1j * gamma_thz)))


def solve_scalici_point(
    freq_thz: float,
    metal_mask_t: torch.Tensor,
    order: list[int],
    n_analyte: float = 1.0,
    analyte_thick_um: float = 13.0,
    use_cst_drude: bool = True,
) -> dict:
    """Solve periodic Scalici stack: Air | (Analyte 13um) | 200nm Au Hole V-Fork | 3um Si | 50nm Au | Air."""
    lam_um = 299.792458 / freq_thz
    eps_au = (
        cst_thesis_drude_gold_eps(freq_thz)
        if use_cst_drude
        else complex(drude_gold_eps(np.array([freq_thz]))[0])
    )
    eps_si = si_permittivity(freq_thz)
    eps_bg = complex(n_analyte**2)

    eps_layer = torch.where(
        metal_mask_t,
        torch.tensor(eps_au, dtype=torch.complex128),
        torch.tensor(eps_bg, dtype=torch.complex128),
    )

    sim = torcwa.rcwa(
        freq=1.0 / lam_um,
        order=order,
        L=[PX_UM, PY_UM],
        dtype=torch.complex128,
        device=torch.device("cpu"),
        stable_eig_grad=False,
        avoid_Pinv_instability=True,
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=1.0)
    sim.set_incident_angle(0.0, 0.0)

    if analyte_thick_um > 0.0 and n_analyte > 1.0:
        sim.add_layer(thickness=analyte_thick_um, eps=eps_bg)
    sim.add_layer(thickness=AU_TOP_UM, eps=eps_layer)
    sim.add_layer(thickness=SI_THICK_UM, eps=eps_si)
    sim.add_layer(thickness=AU_BACK_UM, eps=eps_au)
    sim.solve_global_smatrix()

    # Extract full zero-order Jones matrix -> compute Ex, Ey, and 45-deg polarized R and T
    r_xx = sim.S_parameters(orders=[0, 0], port="reflection", polarization="xx")
    r_yx = sim.S_parameters(orders=[0, 0], port="reflection", polarization="yx")
    r_xy = sim.S_parameters(orders=[0, 0], port="reflection", polarization="xy")
    r_yy = sim.S_parameters(orders=[0, 0], port="reflection", polarization="yy")
    t_xx = sim.S_parameters(orders=[0, 0], port="transmission", polarization="xx")
    t_yy = sim.S_parameters(orders=[0, 0], port="transmission", polarization="yy")

    R_ex = float(torch.abs(r_xx) ** 2 + torch.abs(r_yx) ** 2)
    R_ey = float(torch.abs(r_yy) ** 2 + torch.abs(r_xy) ** 2)
    # 45 deg linear polarization: E_in = [1, 1]/sqrt(2)
    R_45 = float(0.5 * (torch.abs(r_xx + r_xy) ** 2 + torch.abs(r_yx + r_yy) ** 2))
    T_ex = float(torch.abs(t_xx) ** 2)
    T_ey = float(torch.abs(t_yy) ** 2)
    return {"R_Ex": R_ex, "R_Ey": R_ey, "R_45": R_45, "T_Ex": T_ex, "T_Ey": T_ey}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scalici Hole V-Fork RCWA Validation Benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--geom-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Fast 10-point scan at order [7,7]")
    parser.add_argument("--order", type=int, default=9)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    left_arm, right_arm, metrics = build_scalici_unit_cell(GAP_UM)
    save_geometry_plot(left_arm, right_arm, metrics, out_dir / "scalici_hole_vfork_verified.png")

    # Pixel grid ~45 nm/px along x -> 1730 x 1002 so 60 nm gap has open air pixel(s)
    nx, ny = 1560, 904  # 49.9 nm x 49.9 nm pixel
    mask_np = rasterize(left_arm, right_arm, nx=nx, ny=ny)
    gap_open_px = int(np.sum(~mask_np[nx // 2 - 3 : nx // 2 + 3, ny // 2]))
    metrics["raster_grid"] = f"{nx}x{ny}"
    metrics["raster_pixel_nm"] = round(PX_UM * 1000.0 / nx, 1)
    metrics["raster_gap_open_px"] = gap_open_px
    print("SCALICI_METRICS:", json.dumps(metrics, indent=2))

    if args.geom_only:
        return

    mask_t = torch.tensor(mask_np, dtype=torch.bool)

    if args.quick:
        freqs = np.array([1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.2, 2.6, 3.2, 3.8, 4.5, 5.1])
        ord_run = [7, 7]
        rows = []
        t0 = time.perf_counter()
        for f in freqs:
            res = solve_scalici_point(float(f), mask_t, order=ord_run, n_analyte=1.0)
            print(f"f={f:4.2f} THz | R_Ex={res['R_Ex']:.4f}, R_45={res['R_45']:.4f}, R_Ey={res['R_Ey']:.4f}, T_Ex={res['T_Ex']:.4f}")
            rows.append({"freq_thz": float(f), **res})
        print(f"Quick scan finished in {time.perf_counter()-t0:.1f}s")
        return

    # Focused fundamental-mode benchmark sweep (1.00 - 2.25 THz matching Fig. 6.2)
    freqs = np.array([
        1.00, 1.15, 1.30, 1.40, 1.47, 1.53, 1.60, 1.65,
        1.70, 1.73, 1.75, 1.78, 1.80, 1.83, 1.86, 1.90, 2.00, 2.15
    ])
    ord_run = [args.order, args.order]

    rows = []
    t0 = time.perf_counter()
    print(f"\nRunning Scalici Hole V-Fork RCWA benchmark ({len(freqs)} freqs, order={ord_run}, CST Drude Au)...")
    for idx, f in enumerate(freqs):
        air = solve_scalici_point(float(f), mask_t, order=ord_run, n_analyte=1.0, analyte_thick_um=13.0, use_cst_drude=True)
        ana = solve_scalici_point(float(f), mask_t, order=ord_run, n_analyte=1.5, analyte_thick_um=13.0, use_cst_drude=True)
        rows.append({
            "freq_thz": float(f),
            "R_air_Ex": air["R_Ex"],
            "R_air_Ey": air["R_Ey"],
            "R_air_45": air["R_45"],
            "T_air_Ex": air["T_Ex"],
            "R_n15_Ex": ana["R_Ex"],
            "R_n15_45": ana["R_45"],
        })
        if (idx + 1) % 6 == 0 or idx == len(freqs) - 1:
            print(f"  [{idx+1}/{len(freqs)}] f={f:.2f} THz | R_air(Ex)={air['R_Ex']:.4f}, R_n15(Ex)={ana['R_Ex']:.4f}, R_air(45)={air['R_45']:.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    csv_path = out_dir / "scalici_benchmark_rcwa.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    r_air_ex = np.array([r["R_air_Ex"] for r in rows])
    r_n15_ex = np.array([r["R_n15_Ex"] for r in rows])
    r_air_45 = np.array([r["R_air_45"] for r in rows])
    r_air_ey = np.array([r["R_air_Ey"] for r in rows])

    # Extract fundamental dip in [1.0, 2.15] THz
    idx_fund_air = int(np.argmin(r_air_ex))
    idx_fund_n15 = int(np.argmin(r_n15_ex))
    f_fund_air = float(freqs[idx_fund_air])
    f_fund_n15 = float(freqs[idx_fund_n15])
    df_ghz = 1000.0 * (f_fund_n15 - f_fund_air)
    sens = abs(df_ghz) / 0.5

    # Compare 60 nm vs 80 nm gap sensitivity around fundamental air resonance
    left80, right80, _ = build_scalici_unit_cell(0.080)
    mask80_t = torch.tensor(rasterize(left80, right80, nx=nx, ny=ny), dtype=torch.bool)
    f80_scan = np.round(np.arange(max(1.0, f_fund_air - 0.08), f_fund_air + 0.16, 0.04), 3)
    r80_vals = [solve_scalici_point(float(f), mask80_t, order=ord_run, n_analyte=1.0, use_cst_drude=True)["R_Ex"] for f in f80_scan]
    f_fund_80 = float(f80_scan[int(np.argmin(r80_vals))])

    # Plot comparison figure
    fig, ax = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    ax.plot(freqs, r_air_ex, "o-", ms=4.2, lw=2.2, color="#1B4F72", label="torcwa RCWA: Çıplak (n=1.0, $E_x$)")
    ax.plot(freqs, r_n15_ex, "s--", ms=4.0, lw=2.1, color="#117864", label="torcwa RCWA: Analit (13 µm, n=1.5, $E_x$)")
    ax.plot(freqs, r_air_45, "^-.", ms=3.4, lw=1.6, color="#7D3C98", label="torcwa RCWA: Çıplak (n=1.0, 45° Pol)")
    ax.plot(freqs, r_air_ey, "d:", ms=3.2, lw=1.4, color="#935116", label="torcwa RCWA: Çapraz $E_y$ (n=1.0)")

    # Published CST reference markers from Scalici thesis Table 1.5 & Fig. 6.2
    ax.axvline(1.530, color="#C0392B", ls="--", lw=1.8, label="Tez Fig. 6.2 CST (n=1.0): 1.530 THz")
    ax.axvline(1.471, color="#E67E22", ls="--", lw=1.6, label="Tez Fig. 6.2 CST (n=1.5): 1.471 THz (Δf=59 GHz)")

    ax.annotate(
        f"RCWA Dip (n=1.0): {f_fund_air:.2f} THz (R={r_air_ex[idx_fund_air]:.3f})\n"
        f"RCWA Dip (n=1.5): {f_fund_n15:.2f} THz (Δf={df_ghz:.0f} GHz, S={sens:.0f} GHz/RIU)",
        xy=(f_fund_air, r_air_ex[idx_fund_air]),
        xytext=(1.04, 0.42),
        arrowprops=dict(arrowstyle="->", color="#1B4F72"),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1B4F72", alpha=0.92),
    )
    ax.set_xlabel("Frekans (THz)")
    ax.set_ylabel("Yansıma (Reflectance $R_{00}$)")
    ax.set_title(
        f"Livreri / Scalici Hole V-Fork Doğrulaması (3 µm Si + 50 nm Au, order={ord_run}, CST Drude): torcwa vs. Tez CST",
        fontsize=11.0,
        fontweight="bold",
    )
    ax.set_xlim(1.00, 2.15)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.6)
    fig.savefig(out_dir / "scalici_benchmark_rcwa.png", dpi=220)
    plt.close(fig)

    summary = {
        "metrics": metrics,
        "rcwa_order": ord_run,
        "f_fund_air_thz": f_fund_air,
        "R_min_air": round(float(r_air_ex[idx_fund_air]), 4),
        "f_fund_n15_thz": f_fund_n15,
        "R_min_n15": round(float(r_n15_ex[idx_fund_n15]), 4),
        "delta_f_n15_ghz": round(df_ghz, 1),
        "sensitivity_n15_ghz_per_riu": round(sens, 1),
        "f_fund_80nm_gap_thz": f_fund_80,
        "gap_60_to_80_shift_ghz": round(1000.0 * (f_fund_80 - f_fund_air), 1),
        "thesis_cst_ref": {
            "single_port_resonances_thz": [1.5, 2.6, 3.8, 5.1],
            "fig62_n10_thz": 1.530,
            "fig62_n15_thz": 1.471,
            "fig62_df_n15_ghz": -59.0,
            "fig62_sensitivity_ghz_per_riu": 130.0,
        },
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    with open(out_dir / "scalici_benchmark_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("\nBENCHMARK_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
