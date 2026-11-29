# Exploratory C-Folded Perforated V-Fork (Quartz / EBL Methodology Testbench)

> **Status & Scope:** Exploratory prototype documented **strictly as a Fused Quartz / Electron-Beam Lithography (EBL) and multi-solver validation testbench** — **not** a candidate for `1.6 THz` high-precision clinical biosensing.

## Overview

This directory contains the geometry synthesis, `3 × 3 mm` EBL GDSII chip layout, cached FDTD post-processing, and solver-artifact analysis for an exploratory **C-folded 3-hole V-fork** nanoantenna (`44 × 44 µm` unit cell, `80 nm` nanogap, `200 nm` Au on `500 µm` Fused Quartz, `ε_r = 3.81`).

While the automated `Shapely` → `gdstk` → `openEMS` pipeline cleanly validates EBL mask synthesis and portless TEM FDTD chip-referenced calibration, full-wave gap-resolved FDTD reveals three critical physical and numerical limitations that disqualify this geometry from clinical `1.6 THz` sensing:

1. **Missed `1.6 THz` Target (`2.46–2.58 THz` True Resonance):** Lower substrate permittivity (`ε_r = 3.81` on Fused Quartz vs. `ε_r = 11.68` on Silicon) combined with a compact C-folded current path (`33.86 µm`) shifts the true fundamental resonance to `2.46 THz` (`2D ConductingSheet`), `2.50 THz` (`3D 200 nm Au_Bulk` face port), and `2.58 THz` (`WaveguidePort TEM` periodic array) — `0.86–0.98 THz` above the `1.6 THz` target.
2. **Low Quality Factor (`Q ≈ 3.06`, `FWHM = 804 GHz`):** Radiation and ohmic damping yield a broad single-element linewidth (`FWHM = 804.0 GHz`, `Q = 3.06` in `2D ConductingSheet`; `FWHM = 750.0 GHz`, `Q = 3.33` in `3D 200 nm Au`). Even with `520.0 GHz/RIU` (`13 µm` `n = 1.5` analyte) sensitivity, the Figure of Merit is `FoM = 0.69 RIU⁻¹` (`< 1.0`), making small clinical refractive-index shifts (`Δn ~ 10⁻³–10⁻² RIU`) difficult to resolve reliably, especially alongside `500 µm` Quartz Fabry–Pérot etalons (`FSR = 153.59 GHz`, round-trip echo `6.511 ps`).
3. **`torcwa` RCWA Fourier Gap-Bridging Artifact (`1.12 THz`):** At Fourier truncation order `[9, 9]` over a `44 µm` period, spatial harmonic resolution (`~4.9 µm`) is `~61×` coarser than the `80 nm` nanogap. Fourier truncation smears gold permittivity across the gap, producing an unphysical bridged-gap transmission dip at `1.12 THz` (`results/cfolded_vfork_torcwa_artifact.csv`) that vanishes once the `80 nm` gap is meshed in `openEMS` FDTD.

---

## Verified Geometry & EBL GDSII Layout

![C-Folded V-Fork Unit Cell Layout](results/cfolded_vfork_unit_cell_layout.png)

| Parameter | Verified Value | Source |
| :--- | :--- | :--- |
| Unit-cell period (`P_x × P_y`) | `44.0 × 44.0 µm` | `scripts/cfolded_vfork_geometry_and_gds.py` |
| Antenna footprint (`W × H`) | `31.0 × 35.2 µm` | `results/cfolded_vfork_summary.json` |
| Central nanogap / tip width | `80 nm` (`0.080 µm`) / `0.30 µm` | `results/cfolded_vfork_summary.json` |
| C-arm width (top / diagonal perp.) | `2.20 µm` / `2.2005 µm` | `results/cfolded_vfork_summary.json` |
| Perforations & hole-to-hole bridge | `6` holes (`3` per arm), `1.8518 µm` bridge | `results/cfolded_vfork_summary.json` |
| Metal fill factor & C-path length | `17.62%` / `33.86 µm` | `results/cfolded_vfork_summary.json` |
| Substrate & metal stack | `500 µm` Fused Quartz (`ε_r = 3.81`), `200 nm` Au | `scripts/cfolded_vfork_geometry_and_gds.py` |
| Substrate Rayleigh–Wood cutoff | `3.491 THz` | `results/cfolded_vfork_summary.json` |
| Quartz Fabry–Pérot echo / FSR | `6.511 ps` / `153.59 GHz` | `results/cfolded_vfork_summary.json` |
| EBL GDSII die (`68 × 68` array) | `4,624` antennas (`2992 × 2992 µm`) + blank Quartz reference at `+5000 µm` | `results/cfolded_vfork_44um_polifab_3x3mm.gds` |

---

## Electromagnetic Verification Results

### 1. 2D ConductingSheet vs. 3D `200 nm` Au_Bulk FDTD (`df = 2 GHz`, `1501` pts)

![2D ConductingSheet vs 3D 200 nm Au FDTD](results/cfolded_vfork_2d_vs_3d_200nm_au.png)

- **2D ConductingSheet (`n = 1.0`, cached `E:\openEMS\run_cvfork_lossy_n10`):** `|S_1,1|` dip at **`2.46 THz`** (`2.462 THz`, `-8.24 dB`), input resistance peak `Re(Z_1,1) = 1166.6 Ω` at `2.504 THz`, absorbed-power **`FWHM = 804.0 GHz`**, **`Q ≈ 3.06`**.
- **3D `200 nm` Au_Bulk + 3D Face Port (`n = 1.0`, cached `E:\openEMS\run_s1_c3d_n10`):** `|S_1,1|` dip shifts slightly upward to **`2.50 THz`** (`2.498 THz`, **`-10.44 dB`**), `Re(Z_1,1) = 956.8 Ω` at `2.538 THz`, `FWHM = 750.0 GHz`, `Q = 3.33`.
- **3D `200 nm` Au_Bulk + `13 µm` Analyte (`n = 1.5`, cached `E:\openEMS\run_s1_c3d_n15`):** `|S_1,1|` dip redshifts to **`2.24 THz`** (`2.244 THz`, `-10.76 dB`), yielding **`520.0 GHz/RIU`** from rounded resonances (`508.0 GHz/RIU` unrounded) and `FoM = 0.693 RIU⁻¹`.

### 2. Periodic WaveguidePort TEM Calibration vs. `torcwa` Artifact

![Portless TEM Calibration and torcwa Artifact](results/portless_tem_calibration_and_rcwa_artifact.png)

- **Blank Quartz Reference Check (`E:\openEMS\run_wg_qref`):** Mean `T = 0.901` (`0.9014`), `R = 0.104`, matching analytical Fresnel transmission (`T_theory = 0.896`).
- **C-Folded Chip-Calibrated `T_ant / T_Quartz` (`E:\openEMS\run_wg_c10`, `run_wg_c15`):** Fundamental transmission dip at **`2.58 THz`** (`T_norm,min = 0.1229`) for `n = 1.0`, redshifting to **`2.28 THz`** (`T_norm,min = 0.1136`) for `n = 1.5` (`13 µm` analyte) — **`600.0 GHz/RIU`**.
- **`torcwa` RCWA Artifact (`results/cfolded_vfork_torcwa_artifact.csv`):** Order `[9, 9]` produces an artificial dip at **`1.12 THz`** (`T_norm = 0.1089`) due to Fourier truncation bridging the `80 nm` nanogap.
- **SIE 2025 Reference Check (`E:\openEMS\run_wg_siref`, `run_wg_s10`):** With the `60 nm` gap resolved on semi-infinite Silicon (`Blank Si Ref: T = 0.708, R = 0.300`), `T_ant / T_Si` dips at `1.34 THz` (`T_norm,min = 0.1786`) and `R_abs` peaks at `1.28 THz` (`0.7070`).

---

## Files & Reproducibility

- `scripts/cfolded_vfork_geometry_and_gds.py` — Parametric Shapely geometry builder, rule checker, GDSII exporter, and `torcwa` RCWA sweep.
- `scripts/cfolded_vfork_pec_fdtd.py` — Isolated single-element PEC lumped-port FDTD script.
- `scripts/cfolded_vfork_lossy_fdtd.py` — 2D `ConductingSheet` (`200 nm` Au) lumped-port & NF2FF FDTD script.
- `scripts/portless_tem_calibration.py` — Periodic `PEC/PMC` `WaveguidePort` TEM FDTD calibration script.
- `scripts/generate_english_figures.py` — Fast post-processing script that regenerates the 3 English PNG figures and `results/cfolded_vfork_summary.json` from cached `E:\openEMS` runs without re-running FDTD or overwriting the GDSII mask.
- `results/cfolded_vfork_44um_polifab_3x3mm.gds` — EBL-ready `3 × 3 mm` GDSII die (`68 × 68` array + alignment marks + blank Quartz window).
- `results/cfolded_vfork_torcwa_artifact.csv` — Archived `torcwa` order `[9, 9]` spectrum demonstrating the `1.12 THz` gap-bridging artifact.
- `results/cfolded_vfork_summary.json` — Machine-readable summary of all verified geometric, FDTD, TEM, and artifact metrics.

To regenerate all three figures and the summary JSON from cached `E:\openEMS` data:

```bash
python scripts/generate_english_figures.py
```


---

## References

1. M. Scalici, *"Silicon-Integrated Sensing Devices Based on Plasmonic Nanoantennas and Two-Dimensional Field-Effect Transistors,"* Ph.D. Thesis, XXXVIII Ciclo, Università degli Studi di Palermo (2025/2026), [IRIS UniPA: 10447/720943](https://iris.unipa.it/handle/10447/720943).
2. T. Liebig, *openEMS (`v0.37.0`) — Free and Open Electromagnetic Field Solver*, [https://docs.openems.de/](https://docs.openems.de/).
3. *torcwa — PyTorch Rigorous Coupled-Wave Analysis (RCWA) Electromagnetic Solver* (periodic Drude-gold Fourier truncation diagnostics).
