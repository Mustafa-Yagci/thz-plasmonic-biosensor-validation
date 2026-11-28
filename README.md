# THz Perforated C-Folded V-Fork Nanoantenna: Computational EM & GDSII Pipeline

Automated computational electromagnetics (`torcwa` RCWA + `openEMS` 3D FDTD), parametric Shapely geometry verification, and EBL GDSII mask synthesis (`gdstk`) for perforated terahertz (THz) V-fork plasmonic nanoantenna arrays developed during M.Sc. research at the University of Palermo (UniPa).

## Highlights

- **Parametric Geometry & Clean-Room GDSII Mask Synthesis (`scripts/c_vfork_design_and_sim.py`):**
  - C-folded 3-hole V-fork unit cell (`P = 44.0 µm`, `g = 80 nm` nanogap, `200 nm` Drude Au on Fused Quartz `ε_r = 3.81`).
  - Boolean-verified Shapely construction + full EBL GDSII layout (`results/c_vfork_44um_polifab_3x3mm.gds`, `68 × 68 = 4,624` antennas over `2992 µm × 2992 µm` with Vernier alignment marks and blank quartz reference keepout).
- **Cross-Solver Computational EM Verification (`torcwa` RCWA + `openEMS` 3D FDTD):**
  - **Periodic Array (`torcwa` `[9,9]` Fourier orders, `880 × 880` grid = `50 nm/px`):** Fundamental air transmission dip at `1.12 THz` (`Q_est ≈ 4.1`), shifting to `1.10 THz` (`Δf = -20 GHz`) under `1.0 µm` dielectric analyte (`n = 1.45`).
  - **Isolated Single-Element 3D FDTD (`openEMS` graded mesh resolving `80 nm` / `60 nm` nanogap):** Resolves discrete gap-port `Z11` / `|S11|` and 3D farfield directivity (`Dmax = 6.02 dBi` on SIE-2025 5-finger benchmark; `f_dip = 2.47 -> 2.27 THz`, `444.4 GHz/RIU` under `5 µm` analyte `n = 1.45` on isolated C-V-fork).
- **Published Reference Benchmarks (`scripts/scalici_hole_vfork_benchmark.py`, `scripts/sie2025_*`, `scripts/openems_sie2025_test.py`):**
  - Reproduces periodic and single-antenna THz spectral shifts (`1–7 THz` broadband impedance `Z11`/`Z_in` and refractive-index redshift slopes) against reference UniPa hole-V-fork designs (`L = 62.86 µm` and `65.66 µm` on `3 µm Si / 50 nm Au`).

## Repository Structure

```text
├── scripts/
│   ├── thz_physics_tools.py               # Drude Au permittivity, Rayleigh-Wood & Fabry-Pérot helpers
│   ├── c_vfork_design_and_sim.py          # Parametric C-V-fork geometry, GDSII export & torcwa RCWA sweep
│   ├── openems_c_vfork_test.py            # 3D FDTD lumped-gap port validation for C-V-fork (openEMS)
│   ├── scalici_hole_vfork_benchmark.py    # Reference hole-V-fork RCWA benchmark (n=1.0 vs n=1.5)
│   ├── sie2025_5finger_3hole_benchmark.py # 5-finger 3-hole V-fork periodic RCWA benchmark
│   ├── sie2025_fullband_and_efield.py     # 1-7 THz full-band diffraction, near-field |E(x,y)| & redshift
│   ├── extract_z_s_r_params.py            # Optical S11/S21 & surface impedance Z_in extraction
│   └── openems_sie2025_test.py            # 3D FDTD lumped-port Z11, |E|, farfield & redshift validation
├── results/                               # Verified GDSII mask, CSV spectra, JSON summaries & PNG figures
├── requirements.txt
└── LICENSE
```

## Quick Start

Verify analytical THz dispersion and geometry/GDSII generation locally (no GPU required):

```bash
pip install -r requirements.txt
python scripts/thz_physics_tools.py
python scripts/c_vfork_design_and_sim.py --gds-only --out-dir results
```

For full 3D FDTD scripts (`openems_*.py`), install [openEMS](https://docs.openems.de/) (Python bindings `CSXCAD` / `openEMS`) and set `OPENEMS_DIR` if DLLs are outside `PATH`:

```bash
OPENEMS_DIR=/path/to/openEMS python scripts/openems_c_vfork_test.py --work-dir ./fdtd_runs
```

## License

MIT License — see [LICENSE](LICENSE).
