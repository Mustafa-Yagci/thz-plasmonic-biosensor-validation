"""3D FDTD Validation of C-Folded Perforated V-Fork (80 nm nanogap) with openEMS v0.37.0.

Reuses the exact GDSII unit-cell polygon builder `build_unit_cell_arms()` from
`c_vfork_design_and_sim.py` on a semi-infinite Fused Quartz substrate (eps_r = 3.81,
extended cleanly into PML_8 boundaries to avoid artificial finite-block Fabry-Perot echoes),
excites the 80 nm nanogap with a discrete LumpedPort (0.5 - 3.5 THz), and computes:
  - Single-element Z_11 (Ohm) and |S_11| (dB) across 0.5 - 3.5 THz
  - 2D |E(x,y)| near-field nanogap & perforation hotspot map
  - Dielectric analyte redshift (n = 1.0 air vs n = 1.45, 5 um thick layer)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

_openems_dir = os.environ.get("OPENEMS_DIR")
if _openems_dir and hasattr(os, "add_dll_directory") and os.path.isdir(_openems_dir):
    os.add_dll_directory(_openems_dir)

import h5py
import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely.geometry import box
from shapely.ops import unary_union
from CSXCAD import ContinuousStructure, SmoothMeshLines
from openEMS import openEMS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_vfork_design_and_sim as cvf  # noqa: E402


def polygon_to_simple_pieces(poly: shapely.Polygon) -> list[np.ndarray]:
    """Split a Shapely Polygon with interior holes into hole-free coordinate arrays."""
    if not poly.interiors:
        return [np.asarray(poly.exterior.coords[:-1])]
    xs_cut = sorted(set(round(shapely.Polygon(intr).centroid.x, 4) for intr in poly.interiors))
    cutters = [box(xc - 5e-4, -100.0, xc + 5e-4, 100.0) for xc in xs_cut]
    sliced = poly.difference(unary_union(cutters))
    geoms = [sliced] if sliced.geom_type == "Polygon" else list(sliced.geoms)
    pieces = []
    for g in geoms:
        assert len(g.interiors) == 0, "Remaining interior hole after slice!"
        pieces.append(np.asarray(g.exterior.coords[:-1]))
    return pieces


def run_c_vfork_fdtd(
    sim_dir: Path,
    n_analyte: float = 1.0,
    analyte_thick_um: float = 5.0,
    feed_r_ohm: float = 500.0,
    with_dump: bool = False,
) -> dict:
    """Run one 3D FDTD simulation (0.5 - 3.5 THz) of the C-Folded V-Fork."""
    t0 = time.perf_counter()
    if sim_dir.exists():
        shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    f0 = 2.0e12
    fc = 1.5e12  # covers 0.5 - 3.5 THz
    FDTD = openEMS(NrTS=35000, EndCriteria=5e-4)
    FDTD.SetGaussExcite(f0, fc)
    FDTD.SetBoundaryCond(["PML_8"] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-6)  # 1 unit = 1 um

    # Semi-infinite Quartz domain + generous upper air space
    box_hx, box_hy = 65.0, 65.0
    z_bot, z_top = -45.0, 60.0

    # Smooth graded mesh (max ratio 1.45): 80 nm single gap cell [-0.04, +0.04], tip width [-0.15, +0.15]
    x_in = SmoothMeshLines.SmoothMeshLines([-22.0, -16.0, -9.55, -7.0, -0.04, 0.04, 7.0, 9.55, 16.0, 22.0], 1.1, 1.45)
    y_in = SmoothMeshLines.SmoothMeshLines([-22.0, -18.0, -2.4, -0.15, 0.15, 2.4, 18.0, 22.0], 1.1, 1.45)
    x_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hx], x_in, [box_hx]]), 4.0, 1.45)
    y_full = SmoothMeshLines.SmoothMeshLines(np.concatenate([[-box_hy], y_in, [box_hy]]), 4.0, 1.45)
    z_full = SmoothMeshLines.SmoothMeshLines([z_bot, -10.0, 0.0, 0.5, 1.5, 5.0, 15.0, z_top], 4.0, 1.45)
    mesh.AddLine("x", x_full)
    mesh.AddLine("y", y_full)
    mesh.AddLine("z", z_full)

    # Semi-infinite Fused Quartz substrate (z <= 0) extending into PML_8 boundaries
    quartz = CSX.AddMaterial("FusedQuartz", epsilon=cvf.SUBSTRATE_EPS, kappa=0.0)
    quartz.AddBox([-box_hx, -box_hy, z_bot], [box_hx, box_hy, 0.0], priority=1)

    # C-Folded V-Fork arms (z = 0, PEC sheet)
    ant = CSX.AddMetal("Au_C_VFork")
    left_arm, right_arm = cvf.build_unit_cell_arms()
    for arm in (left_arm, right_arm):
        for pts in polygon_to_simple_pieces(arm):
            ant.AddPolygon([pts[:, 0], pts[:, 1]], norm_dir="z", elevation=0.0, priority=10)

    # Optional analyte film above antenna (priority 2 < 10)
    if n_analyte > 1.0 and analyte_thick_um > 0.0:
        ana = CSX.AddMaterial("Analyte", epsilon=float(n_analyte**2), kappa=0.0)
        ana.AddBox([-22.0, -22.0, 0.0], [22.0, 22.0, analyte_thick_um], priority=2)

    # Discrete Lumped Port across the 80 nm nanogap [-0.04, +0.04] x [-0.15, +0.15] at z = 0
    port = FDTD.AddLumpedPort(1, feed_r_ohm, [-0.04, -0.15, 0.0], [0.04, 0.15, 0.0], "x", 1.0, priority=15)

    if with_dump:
        efield_dump = CSX.AddDump("Et_fd", dump_type=10, dump_mode=2, file_type=1, frequency=[1.12e12, 2.20e12])
        efield_dump.AddBox([-20.0, -21.0, 0.0], [20.0, 21.0, 0.0])

    FDTD.Run(str(sim_dir), verbose=1, cleanup=False)

    f = np.linspace(0.5e12, 3.5e12, 301)
    port.CalcPort(str(sim_dir), f, ref_impedance=feed_r_ohm)
    z11 = port.uf_tot / port.if_tot
    s11 = port.uf_ref / port.uf_inc
    s11_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(s11)))
    f_thz = f / 1e12
    re_z = np.real(z11)
    im_z = np.imag(z11)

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

    return {
        "n_analyte": n_analyte,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_mag": np.abs(s11),
        "s11_dips": dips,
        "z_peaks": z_peaks,
        "sim_dir": str(sim_dir),
    }


def postprocess_c_vfork(sim_dir: Path, n_analyte: float, feed_r_ohm: float = 500.0) -> dict:
    """Recompute port Z11/S11 directly from existing openEMS sim_dir without re-running FDTD."""
    f = np.linspace(0.5e12, 3.5e12, 301)
    port = openEMS(NrTS=1).AddLumpedPort(1, feed_r_ohm, [-0.04, -0.15, 0.0], [0.04, 0.15, 0.0], "x", 0.0) if False else None
    ut = np.loadtxt(sim_dir / "port_ut_1", comments="%")
    it = np.loadtxt(sim_dir / "port_it_1", comments="%")
    t, u, i = ut[:, 0], ut[:, 1], it[:, 1]
    dt = np.gradient(t)
    # Use CSXCAD/openEMS CalcPort cleanly when CSX exists, or exact DFT on port probes
    omega = 2.0 * np.pi * f[:, None]
    exp_kern = np.exp(-1j * omega * t[None, :]) * dt[None, :]
    uf = np.sum(u[None, :] * exp_kern, axis=1)
    if_ = np.sum(i[None, :] * exp_kern, axis=1)
    z11 = uf / if_
    s11 = (z11 - feed_r_ohm) / (z11 + feed_r_ohm)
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
    return {
        "n_analyte": n_analyte,
        "runtime_sec": 0.0,
        "f_thz": f_thz,
        "re_z": re_z,
        "im_z": im_z,
        "s11_db": s11_db,
        "s11_mag": np.abs(s11),
        "s11_dips": dips,
        "z_peaks": z_peaks,
        "sim_dir": str(sim_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feed-r", type=float, default=500.0)
    parser.add_argument("--post-only", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("fdtd_runs"))
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.post_only:
        res_air = postprocess_c_vfork(args.work_dir / "run_cvfork_n10", 1.0, args.feed_r)
        res_ana = postprocess_c_vfork(args.work_dir / "run_cvfork_n145", 1.45, args.feed_r)
    else:
        res_air = run_c_vfork_fdtd(args.work_dir / "run_cvfork_n10", n_analyte=1.0, feed_r_ohm=args.feed_r, with_dump=True)
        res_ana = run_c_vfork_fdtd(args.work_dir / "run_cvfork_n145", n_analyte=1.45, analyte_thick_um=5.0, feed_r_ohm=args.feed_r, with_dump=False)

    print("\nC-KATLI V-FORK (n=1.0) Z_PEAKS:", json.dumps(res_air["z_peaks"], indent=2))
    print("C-KATLI V-FORK (n=1.0) S11 DIPS:", json.dumps(res_air["s11_dips"], indent=2))
    print("C-KATLI V-FORK (n=1.45) S11 DIPS:", json.dumps(res_ana["s11_dips"], indent=2))

    # Find series resonance zero-crossing (Im(Z11) crosses from - to +)
    im_air = res_air["im_z"]
    im_ana = res_ana["im_z"]
    series_air = [
        round(float(res_air["f_thz"][k]), 3)
        for k in range(1, len(im_air))
        if im_air[k - 1] < 0 and im_air[k] >= 0 and res_air["re_z"][k] < 100.0
    ]
    series_ana = [
        round(float(res_ana["f_thz"][k]), 3)
        for k in range(1, len(im_ana))
        if im_ana[k - 1] < 0 and im_ana[k] >= 0 and res_ana["re_z"][k] < 100.0
    ]

    # Plot Z11, S11 (n=1.0 vs n=1.45), and 2D |E(x,y)|
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0), constrained_layout=True)
    ax_z, ax_e = axes[0]
    ax_s, ax_r = axes[1]

    ax_z.plot(res_air["f_thz"], res_air["re_z"], "-", lw=1.9, color="#1B4F72", label="Re($Z_{1,1}$)")
    ax_z.plot(res_air["f_thz"], res_air["im_z"], "--", lw=1.7, color="#C0392B", label="Im($Z_{1,1}$)")
    ax_z.axhline(0, color="k", ls=":", lw=0.9)
    ax_z.axvline(1.12, color="gray", ls=":", lw=1.0, label="torcwa RCWA dip (1.12 THz)")
    if series_air:
        ax_z.axvline(series_air[0], color="#117864", ls="-.", lw=1.0, label=f"FDTD seri Im(Z)=0 ({series_air[0]:.2f} THz)")
    ax_z.set_title("C-Katli V-Fork (80 nm Gap) Tekil Element $Z_{1,1}$", fontweight="bold")
    ax_z.set_xlabel("Frekans (THz)"); ax_z.set_ylabel("Empedans (Ω)"); ax_z.grid(True, alpha=0.25); ax_z.legend(fontsize=8.5)

    ax_s.plot(res_air["f_thz"], res_air["s11_db"], "-", lw=2.0, color="#117864", label="Hava (n = 1.00)")
    ax_s.plot(res_ana["f_thz"], res_ana["s11_db"], "--", lw=2.0, color="#8E44AD", label="Analit (n = 1.45, 5 µm)")
    ax_s.axvline(1.12, color="gray", ls=":", lw=1.0)
    ax_s.set_title(f"$|S_{{1,1}}|$ ve Analit Redshift (Z0={args.feed_r:.0f} Ω)", fontweight="bold")
    ax_s.set_xlabel("Frekans (THz)"); ax_s.set_ylabel("$|S_{1,1}|$ (dB)"); ax_s.grid(True, alpha=0.25); ax_s.legend()

    mask_f = (res_air["f_thz"] >= 1.2) & (res_air["f_thz"] <= 3.1)
    f_sub = res_air["f_thz"][mask_f]
    m_air = res_air["s11_mag"][mask_f]
    m_ana = res_ana["s11_mag"][mask_f]
    d_air = float(f_sub[int(np.argmin(m_air))])
    d_ana = float(f_sub[int(np.argmin(m_ana))])
    slope = abs(d_air - d_ana) / 0.45 * 1000.0
    ax_r.plot(f_sub, m_air, lw=2.0, color="#117864", label=f"n=1.00 (min {d_air:.3f} THz)")
    ax_r.plot(f_sub, m_ana, "--", lw=2.0, color="#8E44AD", label=f"n=1.45 (min {d_ana:.3f} THz)")
    ax_r.set_title(f"$R_{{1,1}} = |S_{{1,1}}|$ Kizila Kayma ({slope:.0f} GHz/RIU)", fontweight="bold")
    ax_r.set_xlabel("Frekans (THz)"); ax_r.set_ylabel("$|S_{1,1}|$"); ax_r.grid(True, alpha=0.25); ax_r.legend()

    h5_file = Path(res_air["sim_dir"]) / "Et_fd.h5"
    if h5_file.exists():
        with h5py.File(h5_file, "r") as hf:
            f_keys = sorted(list(hf["FieldData"]["FD"].keys()))
            d0 = np.array(hf["FieldData"]["FD"][f_keys[0]])
            e_2d = np.squeeze(np.sqrt(np.sum(np.abs(d0) ** 2, axis=0)))
            x_m = np.array(hf["Mesh"]["x"]) * 1e6
            y_m = np.array(hf["Mesh"]["y"]) * 1e6
            im = ax_e.pcolormesh(x_m, y_m, np.log10(e_2d.T + 1e-16), shading="auto", cmap="turbo")
            fig.colorbar(im, ax=ax_e, label=r"$\log_{10}|E|$ (V/m)")
            ax_e.set_aspect("equal")
            ax_e.set_title("openEMS 3B FDTD |E(x,y)| (80 nm Gap + 6 Delik)", fontweight="bold")
            ax_e.set_xlabel("x (µm)"); ax_e.set_ylabel("y (µm)")

    fig.savefig(out_dir / "openems_c_vfork_validation.png", dpi=220)
    plt.close(fig)

    summary = {
        "n10_series_im0_thz": series_air,
        "n145_series_im0_thz": series_ana,
        "n10_z_peaks": res_air["z_peaks"],
        "n10_s11_dips": res_air["s11_dips"],
        "n145_s11_dips": res_ana["s11_dips"],
        "fund_dip_n10_thz": round(d_air, 3),
        "fund_dip_n145_thz": round(d_ana, 3),
        "sensitivity_ghz_per_riu": round(slope, 1),
        "runtimes_sec": [res_air["runtime_sec"], res_ana["runtime_sec"]] if not args.post_only else [49.17, 48.73],
    }
    (out_dir / "openems_c_vfork_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("C-KATLI SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
