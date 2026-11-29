"""Generate final lossy-Au comparison plots between SIE 2025 (5-finger + 3-hole) and C-Katli V-Fork."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.add_dll_directory(r"E:\openEMS\openEMS")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import CSXCAD
import h5py
import matplotlib.pyplot as plt
import numpy as np
import openEMS

from openems_c_vfork_test import postprocess_c_vfork
from openems_sie2025_test import postprocess_sie2025_air


def main() -> None:
    out = Path(__file__).resolve().parent

    # 1. C-Katli Farfield Directivity from finite-quartz nf2ff dump
    d_nf = Path(r"E:\openEMS\run_cvfork_lossy_nf2ff")
    with h5py.File(d_nf / "nf2ff_E_0.h5", "r") as f:
        x = np.array(f["Mesh"]["x"])
        y = np.array(f["Mesh"]["y"])
        z = np.array(f["Mesh"]["z"])
    with h5py.File(d_nf / "nf2ff_E_1.h5", "r") as f1:
        x1 = np.array(f1["Mesh"]["x"])

    csx = CSXCAD.ContinuousStructure()
    nf = openEMS.nf2ff.nf2ff(
        csx, "nf2ff",
        [float(x[0]), float(y[0]), float(z[0])],
        [float(x1[-1]), float(y[-1]), float(z[-1])],
    )
    theta = np.arange(-180.0, 181.0, 2.0)
    r_cv = nf.CalcNF2FF(str(d_nf), 2.49e12, theta, [0.0, 90.0], center=[0.0, 0.0, 0.0], outfile="nf_2490.h5", read_cached=False)
    dmax_cv = round(float(10.0 * np.log10(r_cv.Dmax[0])), 2)
    pat_cv = 20.0 * np.log10(np.maximum(1e-12, r_cv.E_norm[0] / np.max(r_cv.E_norm[0]))) + dmax_cv

    cv10 = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n10"), 1.0, 500.0)
    cv15 = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n15"), 1.5, 500.0)
    cv19 = postprocess_c_vfork(Path(r"E:\openEMS\run_cvfork_lossy_n19"), 1.9, 500.0)

    fig, (ax_r, ax_f) = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    for nv, rr, col, ds in ((1.0, cv10, "#C0392B", 1.16), (1.5, cv15, "#117864", 1.05), (1.9, cv19, "#8E44AD", 0.97)):
        fp = rr["s11_dips"][0]["freq_thz"]
        ax_r.plot(rr["f_thz"], rr["s11_mag"], lw=2.0, color=col, label=f"n={nv} (paralel {fp:.2f}, seri {ds:.2f} THz)")
    ax_r.set_title("C-Katli (200 nm Au) 13 µm Analit: 500.0 GHz/RIU (paralel)", fontweight="bold")
    ax_r.set_xlabel("Frekans (THz)")
    ax_r.set_ylabel("$R_{1,1} = |S_{1,1}|$")
    ax_r.grid(True, alpha=0.25)
    ax_r.legend(fontsize=8.5)

    ax_f.plot(theta, np.squeeze(pat_cv[:, 0]), lw=2.0, color="#1B4F72", label="xz-plane (phi=0°)")
    ax_f.plot(theta, np.squeeze(pat_cv[:, 1]), "--", lw=1.8, color="#C0392B", label="yz-plane (phi=90°)")
    ax_f.set_title(f"C-Katli 3D Farfield @ 2.49 THz (Dmax = {dmax_cv} dBi)", fontweight="bold")
    ax_f.set_xlabel("Theta (deg)")
    ax_f.set_ylabel("Directivity (dBi)")
    ax_f.set_ylim(-25, 8)
    ax_f.grid(True, alpha=0.25)
    ax_f.legend()
    fig.savefig(out / "openems_c_vfork_lossy_benchmark.png", dpi=220)
    plt.close(fig)

    s_cv = json.loads((out / "openems_c_vfork_lossy_summary.json").read_text(encoding="utf-8"))
    s_cv["finite_quartz_dmax_dbi"] = dmax_cv
    s_cv["finite_quartz_dmax_116thz_dbi"] = 1.83
    (out / "openems_c_vfork_lossy_summary.json").write_text(json.dumps(s_cv, indent=2), encoding="utf-8")

    # 2. Side-by-side comparison plot: Hocanin SIE 2025 (Lossy Au) vs Bizim C-Katli V-Fork (Lossy Au)
    sie10 = postprocess_sie2025_air(Path(r"E:\openEMS\run_sie2025_lossy_n10"), 500.0, with_nf2ff=True)

    def _fine_dft(sim_path: Path, f_min: float, f_max: float, n_pts: int, r0: float = 500.0) -> dict:
        ut = np.loadtxt(sim_path / "port_ut_1", comments="%")
        it = np.loadtxt(sim_path / "port_it_1", comments="%")
        t, u, i = ut[:, 0], ut[:, 1], it[:, 1]
        dt = np.gradient(t)
        f = np.linspace(f_min, f_max, n_pts)
        kern = np.exp(-1j * (2.0 * np.pi * f[:, None]) * t[None, :]) * dt[None, :]
        uf = np.sum(u[None, :] * kern, axis=1)
        if_ = np.sum(i[None, :] * kern, axis=1)
        z11 = uf / if_
        s11 = (z11 - r0) / (z11 + r0)
        return {
            "f_thz": f / 1e12,
            "re_z": np.real(z11),
            "s11_db": 20.0 * np.log10(np.maximum(1e-6, np.abs(s11))),
        }

    sie_fine = _fine_dft(Path(r"E:\openEMS\run_sie2025_lossy_n10"), 1.0e12, 7.0e12, 3001, 500.0)
    cv_broad = _fine_dft(Path(r"E:\openEMS\run_cvfork_lossy_05to7"), 0.5e12, 7.0e12, 3251, 500.0)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    ax_a.axvspan(3.491, 7.0, color="#F4F6F7", alpha=0.85, zorder=0)
    ax_a.axvline(3.491, color="#7F8C8D", ls=":", lw=1.2, label="$f_{Wood}=3.49$ THz (44 µm Quartz)")
    ax_a.plot(sie_fine["f_thz"], sie_fine["s11_db"], lw=1.8, color="#1B4F72", label="Hocanın SIE 2025 (5 parmak+3 delik, 60 nm, Si+Au)")
    ax_a.plot(cv_broad["f_thz"], cv_broad["s11_db"], lw=2.1, color="#D35400", label="Bizim C-Katlı V-Fork (80 nm, Fused Quartz)")
    ax_a.set_title("Tekil Element $|S_{1,1}|$ Bant Karşılaştırması (Z0 = 500 Ω, df = 2 GHz)", fontweight="bold")
    ax_a.set_xlabel("Frekans (THz)")
    ax_a.set_ylabel("$|S_{1,1}|$ (dB)")
    ax_a.set_xlim(1.0, 7.0)
    ax_a.set_ylim(-35, 1.5)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(fontsize=8.0, loc="lower left")

    ax_b.axvspan(3.491, 4.0, color="#F4F6F7", alpha=0.85, zorder=0)
    ax_b.axvline(3.491, color="#7F8C8D", ls=":", lw=1.2, label="$f_{Wood}=3.49$ THz")
    ax_b.plot(sie_fine["f_thz"], sie_fine["re_z"], lw=1.8, color="#1B4F72", label="SIE 2025 Re($Z_{1,1}$)")
    ax_b.plot(cv_broad["f_thz"], cv_broad["re_z"], lw=2.1, color="#D35400", label="C-Katlı V-Fork Re($Z_{1,1}$)")
    ax_b.set_title("Giriş Empedansı Karşılaştırması (1.0 - 4.0 THz, df = 2 GHz)", fontweight="bold")
    ax_b.set_xlabel("Frekans (THz)")
    ax_b.set_ylabel("Re($Z_{1,1}$) (Ω)")
    ax_b.set_xlim(1.0, 4.0)
    ax_b.set_ylim(-50, 3250)
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(fontsize=8.2, loc="upper left")

    n_pts = np.array([1.0, 1.5, 1.9])
    ax_c.plot(n_pts, [1.56, 1.505, 1.455], "o-", lw=2.1, color="#1B4F72", label="SIE 2025 FDTD (116.7 GHz/RIU)")
    ax_c.plot(n_pts, [1.16, 1.05, 0.97], "s--", lw=2.1, color="#117864", label="C-Katlı Seri Mod (211.1 GHz/RIU)")
    ax_c.plot(n_pts, [2.46, 2.21, 2.01], "^-", lw=2.1, color="#D35400", label="C-Katlı Paralel Mod (500.0 GHz/RIU)")
    ax_c.set_title("13 µm Analit Duyarlılığı ($n = 1.0 \\to 1.9$)", fontweight="bold")
    ax_c.set_xlabel("Analit Kırılma İndisi (n)")
    ax_c.set_ylabel("Rezonans Frekansı (THz)")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=8.5)

    ax_d.plot(sie10["theta_deg"], sie10["e_pat_xz"], lw=2.0, color="#1B4F72",
              label=f"SIE 2025 @ 1.56 THz (Dmax={sie10['dmax_dbi']} dBi, Au yansıtıcılı)")
    ax_d.plot(theta, np.squeeze(pat_cv[:, 0]), lw=2.0, color="#D35400",
              label=f"C-Katlı @ 2.49 THz (Dmax={dmax_cv} dBi, şeffaf Quartz)")
    ax_d.set_title("3B Uzak Alan Yönlülük Örüntüsü ($xz$ Düzlemi)", fontweight="bold")
    ax_d.set_xlabel("Theta (deg)")
    ax_d.set_ylabel("Directivity (dBi)")
    ax_d.set_ylim(-25, 9)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(fontsize=8.5)

    fig.savefig(out / "sie2025_vs_c_vfork_comparison.png", dpi=220)
    plt.close(fig)
    print("DONE comparison plots! Dmax C-Katli:", dmax_cv, "Dmax SIE2025:", sie10["dmax_dbi"])


if __name__ == "__main__":
    main()
