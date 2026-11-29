"""SIE 2025 Poster (Paper ID: 25) Multi-Hole V-Fork (5 Fingers + 3 Holes/Arm) Benchmark.

Reconstructs the exact Table 1 / Fig. 1 geometry from the uploaded SIE 2025 poster:
  - L = 65.66 um, W = 50.88 um, Theta = 105.19 deg, Gap = 60 nm, Hole = 2.00 um (3 holes/arm)
  - Substrate: 3.0 um Si (eps_r = 11.9, sigma = 2.5e-4 S/m) on 50 nm Au backing layer
  - Computes optical R00 (R_{1,1} equivalent), |S11_opt| (dB), and wave impedance Z_in (Ohm)
    for n = 1.0 (air) and n = 1.5 (13 um analyte) via torcwa RCWA.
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
import torch
import torcwa
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scalici_hole_vfork_benchmark as sc  # noqa: E402
import extract_z_s_r_params as zsr  # noqa: E402


# --- Exact Table 1 Parameters from Uploaded SIE 2025 Poster ---
L_POSTER_UM = 65.66
W_POSTER_UM = 50.88
THETA_POSTER_DEG = 105.19
GAP_POSTER_UM = 0.060
HOLE_POSTER_D_UM = 2.00
PX_POSTER_UM = 80.66   # L + 15 um margin (matching poster Fig. 3 patch)
PY_POSTER_UM = 65.88   # W + 15 um margin


def build_sie2025_right_arm(gap_um: float = GAP_POSTER_UM) -> Polygon:
    """Build symmetric 5-finger + 3-hole right arm matching SIE 2025 Poster Fig. 1 & Table 1."""
    x_tip = gap_um / 2.0
    half_angle = np.deg2rad(THETA_POSTER_DEG / 2.0)  # 52.595 deg
    slope = np.tan(half_angle)                       # 1.3077
    x_max = L_POSTER_UM / 2.0                        # 32.83 um
    y_max = W_POSTER_UM / 2.0                        # 25.44 um

    r_ang = 1.85   # finger half-width (~3.7 um fingers matching poster Fig. 1)
    y0_tip = 0.06

    # 1. Outer fingers (+/- 52.595 deg): top circle touches y = +25.44 um exact
    y_cap1 = y_max - r_ang
    x_cap1 = (y_cap1 + r_ang / np.cos(half_angle) - y0_tip) / slope
    f_outer_up = LineString([
        (8.0, y0_tip + slope * (8.0 - x_tip) - r_ang / np.cos(half_angle)),
        (x_cap1, y_cap1),
    ]).buffer(r_ang, cap_style="round")
    f_outer_dn = affinity.scale(f_outer_up, yfact=-1.0, origin=(0.0, 0.0))

    # 2. Intermediate fingers (+/- 26.3 deg bisecting outer & middle): extend to ~27.8 um
    ang_mid = np.deg2rad(26.3)
    f_inter_up = LineString([
        (10.0, 10.0 * np.tan(ang_mid)),
        (26.2, 26.2 * np.tan(ang_mid)),
    ]).buffer(r_ang, cap_style="round")
    f_inter_dn = affinity.scale(f_inter_up, yfact=-1.0, origin=(0.0, 0.0))

    # 3. Middle horizontal finger (0 deg): rounded-bullet tip reaching exact x_max = 32.83 um
    r_mid = 1.95
    t_vals = np.linspace(-np.pi / 2.0, np.pi / 2.0, 41)
    x_bullet_start = 26.5
    bx = x_bullet_start + (x_max - x_bullet_start) * np.cos(t_vals)
    by = r_mid * np.sin(t_vals)
    f_middle = Polygon([(8.0, -r_mid)] + list(zip(bx, by)) + [(8.0, r_mid)])

    # 4. Central sharp V-wedge strictly bounded by outer straight lines (theta = 105.19 deg)
    x_wedge_end = 15.2
    y_wedge_end = y0_tip + slope * (x_wedge_end - x_tip)
    wedge_clean = Polygon([
        (x_tip, -y0_tip),
        (x_tip, y0_tip),
        (x_wedge_end, y_wedge_end),
        (x_wedge_end, -y_wedge_end),
    ])

    # Fillet only the inner finger crotches (x >= 12.2) so the 60 nm gap nose stays razor-straight
    raw_union = unary_union([wedge_clean, f_outer_up, f_outer_dn, f_inter_up, f_inter_dn, f_middle])
    fillet_zone = raw_union.buffer(0.75, join_style="round").buffer(-0.75, join_style="round")
    clip_right = Polygon([(12.2, -26.5), (34.0, -26.5), (34.0, 26.5), (12.2, 26.5)])
    solid = unary_union([wedge_clean, fillet_zone.intersection(clip_right)])

    # 5. Three circular holes per arm (d = 2.00 um each) in curved arc inside palm
    #    Center hole at (9.5, 0.0); upper/lower holes aligned toward intermediate sector roots (10.5, +/-5.8)
    r_hole = HOLE_POSTER_D_UM / 2.0
    holes = unary_union([
        Point(9.2, 0.0).buffer(r_hole, resolution=32),
        Point(10.8, 6.2).buffer(r_hole, resolution=32),
        Point(10.8, -6.2).buffer(r_hole, resolution=32),
    ])
    perforated = solid.difference(holes)
    return shapely.set_precision(perforated, 1e-3)


def build_sie2025_unit_cell(gap_um: float = GAP_POSTER_UM) -> tuple[Polygon, Polygon, dict]:
    right_arm = build_sie2025_right_arm(gap_um=gap_um)
    left_arm = affinity.scale(right_arm, xfact=-1.0, origin=(0.0, 0.0))
    assert left_arm.is_valid and right_arm.is_valid
    assert left_arm.geom_type == "Polygon" and right_arm.geom_type == "Polygon"
    assert len(right_arm.interiors) == 3, f"Expected 3 holes per arm, got {len(right_arm.interiors)}"

    minx, miny, maxx, maxy = unary_union([left_arm, right_arm]).bounds
    metrics = {
        "length_L_um": round(maxx - minx, 3),
        "width_W_um": round(maxy - miny, 3),
        "gap_um": round(left_arm.distance(right_arm), 4),
        "theta_deg": THETA_POSTER_DEG,
        "holes_per_arm": len(right_arm.interiors),
        "total_holes": 2 * len(right_arm.interiors),
        "hole_diam_um": HOLE_POSTER_D_UM,
        "pitch_Px_um": PX_POSTER_UM,
        "pitch_Py_um": PY_POSTER_UM,
        "fill_factor_pct": round(100.0 * (left_arm.area + right_arm.area) / (PX_POSTER_UM * PY_POSTER_UM), 2),
        "rayleigh_wood_Si_thz": round(299.792458 / (np.sqrt(sc.SI_EPS_R) * PX_POSTER_UM), 3),
    }
    return left_arm, right_arm, metrics


def save_verification_plot(left_arm: Polygon, right_arm: Polygon, metrics: dict, out_dir: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    ax1.set_facecolor("#80FFFF")
    for arm in (left_arm, right_arm):
        ax1.add_patch(MplPolygon(np.asarray(arm.exterior.coords), closed=True, facecolor="#F2E62C", edgecolor="#1A1A1A", lw=1.1))
        for intr in arm.interiors:
            ax1.add_patch(MplPolygon(np.asarray(intr.coords), closed=True, facecolor="#80FFFF", edgecolor="#1A1A1A", lw=1.1))
    ax1.plot([-PX_POSTER_UM/2, PX_POSTER_UM/2, PX_POSTER_UM/2, -PX_POSTER_UM/2, -PX_POSTER_UM/2],
             [-PY_POSTER_UM/2, -PY_POSTER_UM/2, PY_POSTER_UM/2, PY_POSTER_UM/2, -PY_POSTER_UM/2], "k--", lw=1.0)
    ax1.set_xlim(-PX_POSTER_UM / 2 - 3, PX_POSTER_UM / 2 + 3)
    ax1.set_ylim(-PY_POSTER_UM / 2 - 3, PY_POSTER_UM / 2 + 3)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (µm)")
    ax1.set_ylabel("y (µm)")
    ax1.set_title(
        f"SIE 2025 Multi-Hole V-Fork (5 Fingers + 3 Holes/Arm)\n"
        f"L={metrics['length_L_um']} µm, W={metrics['width_W_um']} µm, theta={THETA_POSTER_DEG} deg, Gap=60 nm",
        fontweight="bold",
    )
    fig.savefig(out_dir / "sie2025_5finger_3hole_verified.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SIE 2025 Multi-Hole V-Fork RCWA Benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--geom-only", action="store_true")
    parser.add_argument("--order", type=int, default=9)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    left_arm, right_arm, metrics = build_sie2025_unit_cell(GAP_POSTER_UM)
    save_verification_plot(left_arm, right_arm, metrics, out_dir)

    nx, ny = 1614, 1318  # 50.0 nm x 50.0 nm pixel over 80.66 x 65.88 um
    xs = np.linspace(-PX_POSTER_UM / 2.0, PX_POSTER_UM / 2.0, nx, endpoint=False) + 0.5 * PX_POSTER_UM / nx
    ys = np.linspace(-PY_POSTER_UM / 2.0, PY_POSTER_UM / 2.0, ny, endpoint=False) + 0.5 * PY_POSTER_UM / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    u = unary_union([left_arm, right_arm])
    shapely.prepare(u)
    mask_np = shapely.contains(u, shapely.points(X.ravel(), Y.ravel())).reshape(nx, ny)
    gap_open_px = int(np.sum(~mask_np[nx // 2 - 3 : nx // 2 + 3, ny // 2]))
    metrics["raster_grid"] = f"{nx}x{ny}"
    metrics["raster_pixel_nm"] = round(PX_POSTER_UM * 1000.0 / nx, 1)
    metrics["raster_gap_open_px"] = gap_open_px
    print("SIE2025_METRICS:", json.dumps(metrics, indent=2))

    if args.geom_only:
        return

    mask_t = torch.tensor(mask_np, dtype=torch.bool)
    ord_run = [args.order, args.order]

    # Sweep 1.0 - 2.1 THz (matching Poster Fig. 4 wavelength range 1.5e5 - 3.0e5 nm -> 1.0 - 2.0 THz)
    # plus upper mode check at 2.8 and 4.0 THz
    freqs = np.array([1.00, 1.15, 1.30, 1.40, 1.48, 1.55, 1.60, 1.66, 1.72, 1.78, 1.85, 1.95, 2.10, 2.80, 4.00])
    rows_air, rows_n15 = [], []
    t0 = time.perf_counter()
    print(f"\nRunning SIE 2025 5-finger 3-hole torcwa RCWA ({len(freqs)} freqs, order={ord_run})...")
    for idx, f in enumerate(freqs):
        eau = sc.cst_thesis_drude_gold_eps(float(f))
        extra = [(sc.SI_THICK_UM, sc.si_permittivity(float(f))), (sc.AU_BACK_UM, eau)]
        r_air = zsr.solve_complex_s_z(float(f), mask_t, (PX_POSTER_UM, PY_POSTER_UM), ord_run, sc.AU_TOP_UM, eau, 1.0, extra, 1.0, 0.0)
        r_n15 = zsr.solve_complex_s_z(float(f), mask_t, (PX_POSTER_UM, PY_POSTER_UM), ord_run, sc.AU_TOP_UM, eau, 1.0, extra, 1.5, 13.0)
        rows_air.append(r_air)
        rows_n15.append(r_n15)
        if (idx + 1) % 5 == 0 or idx == len(freqs) - 1:
            print(f"  [{idx+1}/{len(freqs)}] f={f:.2f} THz | R_air={r_air['R00']:.4f}, R_n15={r_n15['R00']:.4f}, Re(Zin)={r_air['Re_Zin']:.1f} | {time.perf_counter()-t0:.1f}s")

    # Fundamental mode (< 2.2 THz) parabolic fit
    mask_f = freqs <= 2.15
    f_sub = freqs[mask_f]
    r_sub_air = np.array([r["R00"] for r in rows_air])[mask_f]
    r_sub_n15 = np.array([r["R00"] for r in rows_n15])[mask_f]
    f_res_air, r_min_air = zsr.parabolic_min(f_sub, r_sub_air)
    f_res_n15, r_min_n15 = zsr.parabolic_min(f_sub, r_sub_n15)
    df_ghz = 1000.0 * (f_res_n15 - f_res_air)

    csv_path = out_dir / "sie2025_benchmark_rcwa.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        fields = ["freq_thz", "R_air", "S11_dB_air", "Re_Zin_air", "Im_Zin_air", "R_n15", "S11_dB_n15"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for a, b in zip(rows_air, rows_n15):
            w.writerow({
                "freq_thz": a["freq_thz"],
                "R_air": a["R00"],
                "S11_dB_air": a["S11_dB"],
                "Re_Zin_air": a["Re_Zin"],
                "Im_Zin_air": a["Im_Zin"],
                "R_n15": b["R00"],
                "S11_dB_n15": b["S11_dB"],
            })

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.5, 9.2), sharex=True, constrained_layout=True)
    ax1.plot(freqs, [r["Re_Zin"] for r in rows_air], "o-", lw=2.0, color="#1B4F72", label="Re($Z_{\\text{in}}$) — Hava")
    ax1.plot(freqs, [r["Im_Zin"] for r in rows_air], "s--", lw=1.8, color="#C0392B", label="Im($Z_{\\text{in}}$) — Hava")
    ax1.axhline(0.0, color="black", ls=":", lw=1.0)
    ax1.set_ylabel("Dalga Empedansı $Z_{\\text{in}}$ (Ω)")
    ax1.set_title("SIE 2025 Posteri (5 Parmak + 3 Delik/Kol, L=65.66 µm, θ=105.19°): torcwa Z_in, |S11_opt|, R00", fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(freqs, [r["S11_dB"] for r in rows_air], "o-", lw=2.0, color="#1B4F72", label="$|S_{11,\\text{opt}}|$ (dB) — Hava ($n=1.0$)")
    ax2.plot(freqs, [r["S11_dB"] for r in rows_n15], "s--", lw=2.0, color="#117864", label="$|S_{11,\\text{opt}}|$ (dB) — Analit ($13\\ \\mu\\text{m}, n=1.5$)")
    for f_p in (1.6, 2.8, 4.0):
        ax2.axvline(f_p, color="#C0392B", ls=":", lw=1.3)
    ax2.set_ylabel("$|S_{11,\\text{opt}}|$ (dB)")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower left", fontsize=9)

    ax3.plot(freqs, [r["R00"] for r in rows_air], "o-", lw=2.0, color="#1B4F72", label=f"torcwa $R_{{00}}$ (Hava) — Temel min: {f_res_air:.3f} THz (R={r_min_air:.3f})")
    ax3.plot(freqs, [r["R00"] for r in rows_n15], "s--", lw=2.0, color="#117864", label=f"torcwa $R_{{00}}$ (n=1.5) — Temel min: {f_res_n15:.3f} THz (Δf={df_ghz:.1f} GHz)")
    ax3.axvline(1.55, color="#C0392B", ls="--", lw=1.5, label="Poster Fig. 2 & Fig. 4 CST (n=1.0): ~1.55–1.60 THz")
    ax3.axvline(2.80, color="gray", ls=":", lw=1.2, label="Poster CST üst modlar: 2.8 & 4.0 THz")
    ax3.axvline(4.00, color="gray", ls=":", lw=1.2)
    ax3.set_xlabel("Frekans (THz)")
    ax3.set_ylabel("Güç Yansıması $R_{00}$")
    ax3.set_ylim(0.20, 1.0)
    ax3.grid(True, alpha=0.25); ax3.legend(loc="lower left", fontsize=8.5)
    fig.savefig(out_dir / "sie2025_benchmark_rcwa.png", dpi=220)
    plt.close(fig)

    summary = {
        "metrics": metrics,
        "order": ord_run,
        "f_fund_air_thz": round(f_res_air, 4),
        "R_min_air": round(r_min_air, 4),
        "f_fund_n15_thz": round(f_res_n15, 4),
        "R_min_n15": round(r_min_n15, 4),
        "delta_f_n15_ghz": round(df_ghz, 1),
        "sensitivity_n15_ghz_per_riu": round(abs(df_ghz) / 0.5, 1),
        "upper_modes_R_air": {str(r["freq_thz"]): round(r["R00"], 4) for r in rows_air if r["freq_thz"] >= 2.0},
        "poster_cst_ref": {"resonances_thz": [1.6, 2.8, 4.0], "avg_sensitivity_ghz_per_riu": 260.0},
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    with open(out_dir / "sie2025_benchmark_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\nSIE2025_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
