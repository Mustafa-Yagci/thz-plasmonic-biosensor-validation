"""Full-band (1-7 THz) RCWA + Near-Field |E(x,y)| + n=1.0..1.9 Wavelength Shift Test
for the SIE 2025 Poster (5-finger + 3-hole/arm Multi-Hole V-Fork).

Produces:
  1. outputs/sie2025_fullband_1to7thz.png  (1-7 THz R00, R_total, Absorbance, |S11_opt|, Z_in)
  2. outputs/sie2025_efield_xy.png         (|E(x,y)| hotspot map via torcwa.field_xy at fundamental dip)
  3. outputs/sie2025_fig4_redshift_nm.png  (Wavelength 1.5e5 - 3.0e5 nm sweep for n = 1.0, 1.3, 1.5, 1.7, 1.9)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely.ops import unary_union
import torch
import torcwa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scalici_hole_vfork_benchmark as sc  # noqa: E402
import sie2025_5finger_3hole_benchmark as p25  # noqa: E402

ETA0_OHM = 376.730313668


def build_mask_tensor(nx: int = 1614, ny: int = 1318) -> torch.Tensor:
    left_arm, right_arm, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
    xs = np.linspace(-p25.PX_POSTER_UM / 2.0, p25.PX_POSTER_UM / 2.0, nx, endpoint=False) + 0.5 * p25.PX_POSTER_UM / nx
    ys = np.linspace(-p25.PY_POSTER_UM / 2.0, p25.PY_POSTER_UM / 2.0, ny, endpoint=False) + 0.5 * p25.PY_POSTER_UM / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    u = unary_union([left_arm, right_arm])
    shapely.prepare(u)
    m = shapely.contains(u, shapely.points(X.ravel(), Y.ravel())).reshape(nx, ny)
    return torch.tensor(m, dtype=torch.bool)


def solve_point_full(
    freq_thz: float,
    mask_t: torch.Tensor,
    order: list[int],
    n_analyte: float = 1.0,
    analyte_thick_um: float = 13.0,
    return_sim: bool = False,
) -> tuple[dict, torcwa.rcwa | None]:
    lam_um = 299.792458 / freq_thz
    eau = sc.cst_thesis_drude_gold_eps(freq_thz)
    esi = sc.si_permittivity(freq_thz)
    ebg = complex(n_analyte**2)
    eps_layer = torch.where(mask_t, torch.tensor(eau, dtype=torch.complex128), torch.tensor(ebg, dtype=torch.complex128))

    sim = torcwa.rcwa(
        freq=1.0 / lam_um,
        order=order,
        L=[p25.PX_POSTER_UM, p25.PY_POSTER_UM],
        dtype=torch.complex128,
        device=torch.device("cpu"),
        stable_eig_grad=False,
        avoid_Pinv_instability=True,
    )
    sim.add_input_layer(1.0)
    sim.add_output_layer(1.0)
    sim.set_incident_angle(0.0, 0.0)
    if analyte_thick_um > 0.0 and n_analyte > 1.0:
        sim.add_layer(analyte_thick_um, ebg)
    sim.add_layer(sc.AU_TOP_UM, eps_layer)
    sim.add_layer(sc.SI_THICK_UM, esi)
    sim.add_layer(sc.AU_BACK_UM, eau)
    sim.solve_global_smatrix()

    # Zero-order and total diffraction-order S-parameters
    all_orders = [[ox, oy] for ox in range(-order[0], order[0] + 1) for oy in range(-order[1], order[1] + 1)]
    r_xx_all = sim.S_parameters(orders=all_orders, direction="forward", port="reflection", polarization="xx")
    r_yx_all = sim.S_parameters(orders=all_orders, direction="forward", port="reflection", polarization="yx")
    t_xx_all = sim.S_parameters(orders=all_orders, direction="forward", port="transmission", polarization="xx")
    t_yx_all = sim.S_parameters(orders=all_orders, direction="forward", port="transmission", polarization="yx")

    r00_c = complex(sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization="xx").item())
    R00 = float(abs(r00_c) ** 2)
    R_tot = float(torch.sum(torch.abs(r_xx_all) ** 2 + torch.abs(r_yx_all) ** 2))
    T_tot = float(torch.sum(torch.abs(t_xx_all) ** 2 + torch.abs(t_yx_all) ** 2))
    A_tot = max(0.0, 1.0 - R_tot - T_tot)

    z_in = ETA0_OHM * (1.0 + r00_c) / (1.0 - r00_c + 1e-12)
    s11_db = float(20.0 * np.log10(max(1e-6, abs(r00_c))))

    # Also 45-deg excitation total reflection / absorption
    r_xy_all = sim.S_parameters(orders=all_orders, direction="forward", port="reflection", polarization="xy")
    r_yy_all = sim.S_parameters(orders=all_orders, direction="forward", port="reflection", polarization="yy")
    R_tot_45 = float(0.5 * torch.sum(torch.abs(r_xx_all + r_xy_all) ** 2 + torch.abs(r_yx_all + r_yy_all) ** 2))

    res = {
        "freq_thz": float(freq_thz),
        "R00": R00,
        "R_tot_Ex": R_tot,
        "R_tot_45": R_tot_45,
        "A_tot_Ex": A_tot,
        "S11_dB": s11_db,
        "Re_Zin": float(np.real(z_in)),
        "Im_Zin": float(np.imag(z_in)),
    }
    if return_sim:
        sim.source_planewave(amplitude=[1.0, 0.0], direction="forward")
        return res, sim
    return res, None


def main() -> None:
    out_dir = Path("outputs")
    t0 = time.perf_counter()
    mask_t = build_mask_tensor()
    ord_fast = [7, 7]

    # --- 1. Full 1.0 -> 7.0 THz Sweep (step 0.10 THz = 61 freqs) ---
    freqs_1_7 = np.round(np.arange(1.00, 7.01, 0.10), 2)
    fb_rows = []
    print(f"Running 1.0 - 7.0 THz fullband RCWA sweep ({len(freqs_1_7)} points, order={ord_fast})...")
    for i, f in enumerate(freqs_1_7):
        res, _ = solve_point_full(float(f), mask_t, ord_fast, n_analyte=1.0, analyte_thick_um=0.0)
        fb_rows.append(res)
        if (i + 1) % 15 == 0 or i == len(freqs_1_7) - 1:
            print(f"  [{i+1}/{len(freqs_1_7)}] f={f:.2f} THz | R00={res['R00']:.3f}, R_tot={res['R_tot_Ex']:.3f}, A_tot={res['A_tot_Ex']:.3f} | {time.perf_counter()-t0:.1f}s")

    # Find local minima in R_tot_Ex AND R_tot_45 (45-deg excitation matching CST setup!)
    r_tot_arr = np.array([r["R_tot_Ex"] for r in fb_rows])
    r_tot_45_arr = np.array([r["R_tot_45"] for r in fb_rows])
    r00_arr = np.array([r["R00"] for r in fb_rows])
    a_tot_arr = np.array([r["A_tot_Ex"] for r in fb_rows])
    minima_rtot = [
        {"freq_thz": float(freqs_1_7[k]), "R_tot": round(float(r_tot_arr[k]), 4), "A_tot": round(float(a_tot_arr[k]), 4)}
        for k in range(1, len(freqs_1_7) - 1)
        if r_tot_arr[k] < r_tot_arr[k - 1] and r_tot_arr[k] < r_tot_arr[k + 1] and r_tot_arr[k] < 0.90
    ]
    minima_r45 = [
        {"freq_thz": float(freqs_1_7[k]), "R_tot_45": round(float(r_tot_45_arr[k]), 4)}
        for k in range(1, len(freqs_1_7) - 1)
        if r_tot_45_arr[k] < r_tot_45_arr[k - 1] and r_tot_45_arr[k] < r_tot_45_arr[k + 1] and r_tot_45_arr[k] < 0.90
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11.0, 9.4), sharex=True, constrained_layout=True)
    ax1.plot(freqs_1_7, [r["Re_Zin"] for r in fb_rows], "o-", ms=3.0, lw=1.8, color="#1B4F72", label="Re($Z_{\\text{in}}$) [Düzlem Dalga]")
    ax1.plot(freqs_1_7, [r["Im_Zin"] for r in fb_rows], "s--", ms=2.8, lw=1.6, color="#C0392B", label="Im($Z_{\\text{in}}$) [Düzlem Dalga]")
    ax1.axhline(0, color="k", ls=":", lw=0.9)
    for fp in (1.6, 2.8, 4.0, 5.2, 6.4):
        ax1.axvline(fp, color="gray", ls=":", lw=1.0)
    ax1.set_ylabel("$Z_{\\text{in}}$ (Ω)")
    ax1.set_title("SIE 2025 (5 Parmak + 3 Delik): 1–7 THz Tam Bant RCWA (order=[7,7]) vs. Poster CST Modları", fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower left", fontsize=8.8)

    ax2.plot(freqs_1_7, [r["S11_dB"] for r in fb_rows], "o-", ms=3.0, lw=1.8, color="#1B4F72", label="$|S_{11,\\text{opt}}|$ (0. derece yansıma dB)")
    for fp in (1.6, 2.8, 4.0, 5.2, 6.4):
        ax2.axvline(fp, color="#C0392B", ls=":", lw=1.1)
    ax2.set_ylabel("$|S_{11,\\text{opt}}|$ (dB)")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower left", fontsize=8.8)

    ax3.plot(freqs_1_7, r00_arr, "o-", ms=3.0, lw=1.8, color="#1B4F72", label="Speküler Yansıma $R_{00}$")
    ax3.plot(freqs_1_7, r_tot_arr, "s-", ms=3.0, lw=2.0, color="#117864", label="Toplam Yansıma $R_{\\text{tot}}$ (tüm kırınım modları)")
    ax3.plot(freqs_1_7, [r["R_tot_45"] for r in fb_rows], "^--", ms=2.8, lw=1.5, color="#7D3C98", label="$R_{\\text{tot}}$ (45° Polarizasyon)")
    ax3.plot(freqs_1_7, a_tot_arr, "d:", ms=2.8, lw=1.6, color="#D35400", label="Toplam Soğurma $A = 1 - R_{\\text{tot}}$")
    ax3.axvline(3.717, color="black", ls="--", lw=1.2, label="Hava Difraksiyon Sınırı $f_{\\text{Wood,air}} = 3.72$ THz")
    for m in minima_rtot:
        ax3.annotate(f"{m['freq_thz']:.1f} THz", xy=(m["freq_thz"], m["R_tot"]), xytext=(m["freq_thz"], m["R_tot"] - 0.14),
                     ha="center", fontsize=8.3, fontweight="bold", color="#117864", arrowprops=dict(arrowstyle="->", color="#117864"))
    ax3.set_xlabel("Frekans (THz)")
    ax3.set_ylabel("Yansıma / Soğurma")
    ax3.set_xlim(1.0, 7.0); ax3.set_ylim(0.0, 1.02)
    ax3.grid(True, alpha=0.25); ax3.legend(loc="center left", fontsize=8.2)
    fig.savefig(out_dir / "sie2025_fullband_1to7thz.png", dpi=220)
    plt.close(fig)

    # --- 2. Near-Field |E(x,y)| Map via torcwa.field_xy at Fundamental Dip ---
    f_efield = minima_rtot[0]["freq_thz"] if minima_rtot else 1.60
    print(f"\nComputing 2D |E(x,y)| hotspot map at f={f_efield:.2f} THz...")
    _, sim_ef = solve_point_full(f_efield, mask_t, [9, 9], n_analyte=1.0, analyte_thick_um=0.0, return_sim=True)
    x_ax = torch.linspace(-p25.PX_POSTER_UM / 2.0, p25.PX_POSTER_UM / 2.0, 201, dtype=torch.float64)
    y_ax = torch.linspace(-p25.PY_POSTER_UM / 2.0, p25.PY_POSTER_UM / 2.0, 165, dtype=torch.float64)
    # layer_num = 0 is the 200 nm Au antenna layer, z_prop = 0.100 (mid-thickness)
    [Ex, Ey, Ez], _ = sim_ef.field_xy(0, x_ax, y_ax, z_prop=0.100)
    E_mag = torch.sqrt(torch.abs(Ex) ** 2 + torch.abs(Ey) ** 2 + torch.abs(Ez) ** 2).detach().cpu().numpy()

    fig, ax_l = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    extent = [-p25.PX_POSTER_UM / 2.0, p25.PX_POSTER_UM / 2.0, -p25.PY_POSTER_UM / 2.0, p25.PY_POSTER_UM / 2.0]
    im = ax_l.imshow(np.log10(E_mag.T + 1e-3), origin="lower", extent=extent, cmap="turbo", aspect="equal")
    l_arm, r_arm, _ = p25.build_sie2025_unit_cell(p25.GAP_POSTER_UM)
    for arm in (l_arm, r_arm):
        ext = np.asarray(arm.exterior.coords)
        ax_l.plot(ext[:, 0], ext[:, 1], "w-", lw=0.9, alpha=0.8)
    cbar = fig.colorbar(im, ax=ax_l, shrink=0.88)
    cbar.set_label(r"$\log_{10}(|E| / |E_0|)$")
    ax_l.set_xlabel("x (µm)"); ax_l.set_ylabel("y (µm)")
    ax_l.set_title(f"torcwa RCWA |E(x,y)| Near-Field Map (f={f_efield:.2f} THz, z=100 nm)", fontweight="bold")
    fig.savefig(out_dir / "sie2025_efield_xy.png", dpi=220)
    plt.close(fig)

    # --- 3. Poster Fig. 4 Wavelength Sweep (1.5e5 - 3.0e5 nm -> 1.0 - 2.0 THz) for n = [1.0, 1.3, 1.5, 1.7, 1.9] ---
    lam_nm = np.linspace(1.5e5, 3.0e5, 13)  # 13 wavelengths across 1.0 - 2.0 THz
    freqs_fig4 = 299792458.0 / lam_nm / 1e3  # THz: lam(nm)=c(nm*GHz?): 2.9979e17 / lam_nm / 1e12 = 299792.458 / lam_nm
    freqs_fig4 = 299792.458 / lam_nm
    n_list = [1.0, 1.3, 1.5, 1.7, 1.9]
    fig4_curves = {}
    fig4_dips = {}
    print("\nRunning Fig. 4 wavelength redshift sweep for n = [1.0, 1.3, 1.5, 1.7, 1.9]...")
    for n_val in n_list:
        r_vals = []
        for f in freqs_fig4:
            res, _ = solve_point_full(float(f), mask_t, ord_fast, n_analyte=n_val, analyte_thick_um=13.0)
            r_vals.append(res["R00"])
        fig4_curves[n_val] = r_vals
        # Parabolic minimum on frequency axis
        idx_m = int(np.argmin(r_vals))
        if 0 < idx_m < len(freqs_fig4) - 1:
            coef = np.polyfit(freqs_fig4[idx_m - 1 : idx_m + 2], r_vals[idx_m - 1 : idx_m + 2], 2)
            f_dip = float(-coef[1] / (2.0 * coef[0])) if coef[0] > 0 else float(freqs_fig4[idx_m])
        else:
            f_dip = float(freqs_fig4[idx_m])
        fig4_dips[str(n_val)] = round(f_dip, 4)
        print(f"  n={n_val}: f_dip={f_dip:.3f} THz (lam={299792.458/f_dip:.0f} nm), R_min={min(r_vals):.3f} | {time.perf_counter()-t0:.1f}s")

    # Fit linear slope df/dn across n = 1.0 .. 1.9
    n_arr = np.array(n_list)
    f_arr = np.array([fig4_dips[str(nv)] for nv in n_list])
    slope_thz_per_riu = float(np.polyfit(n_arr, f_arr, 1)[0])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
    colors = ["#C0392B", "#2980B9", "#117864", "#D4AC0D", "#8E44AD"]
    for nv, col in zip(n_list, colors):
        ax_a.plot(lam_nm, fig4_curves[nv], "o-", ms=3.8, lw=2.0, color=col, label=f"n = {nv} (dip {fig4_dips[str(nv)]:.2f} THz)")
    ax_a.set_xlabel("Dalga Boyu / nm ($1.5\\times 10^5 - 3.0\\times 10^5\\text{ nm}$)")
    ax_a.set_ylabel("Güç Yansıması $R_{00}$")
    ax_a.set_title(f"(a) Analit (13 µm) Kırmızıya Kayması (torcwa order={ord_fast})", fontweight="bold")
    ax_a.grid(True, alpha=0.25); ax_a.legend(loc="lower right", fontsize=8.8)

    ax_b.plot(n_arr, f_arr, "o", ms=7, color="#1B4F72", label="torcwa dip frekansları")
    ax_b.plot(n_arr, np.polyval(np.polyfit(n_arr, f_arr, 1), n_arr), "--", color="#C0392B",
              label=f"Lineer Fit: |df/dn| = {abs(slope_thz_per_riu)*1000:.1f} GHz/RIU")
    ax_b.set_xlabel("Analit Kırılma İndisi $n$")
    ax_b.set_ylabel("Rezonans Frekansı $f_{\\text{res}}$ (THz)")
    ax_b.set_title("(b) Kırılma İndisi Duyarlılık Eğrisi ($n = 1.0 - 1.9$)", fontweight="bold")
    ax_b.grid(True, alpha=0.25); ax_b.legend(loc="upper right", fontsize=9)
    fig.savefig(out_dir / "sie2025_fig4_redshift_nm.png", dpi=220)
    plt.close(fig)

    summary = {
        "order": ord_fast,
        "fullband_minima_R_tot_Ex": minima_rtot,
        "fullband_minima_R_tot_45deg": minima_r45,
        "efield_freq_thz": f_efield,
        "efield_max_ratio": round(float(E_mag.max()), 2),
        "fig4_dips_thz": fig4_dips,
        "fig4_slope_ghz_per_riu": round(abs(slope_thz_per_riu) * 1000.0, 1),
        "poster_ref_slope_ghz_per_riu": 260.0,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    with open(out_dir / "sie2025_fullband_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\nFULLBAND_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
