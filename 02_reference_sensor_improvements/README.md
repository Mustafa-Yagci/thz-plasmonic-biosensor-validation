# Reference SIE 2025 / Thesis Sensor: Controlled Ablations & Fabrication Improvements

This directory contains controlled electromagnetic ablations, realistic fabrication/adhesion modeling, and THz-TDS signal-processing improvements applied to the reference UniPa Hole V-Fork terahertz biosensor family (**Scalici PhD 3-finger + 1-hole** and **SIE 2025 5-finger + 3-hole** designs on `3 µm Si + 50 nm Au`, benchmarked against a low-permittivity **Fused Quartz** migration path).

All FDTD curves are post-processed directly from cached `openEMS` time-domain runs in `E:\openEMS` via [scripts/generate_english_figures.py](scripts/generate_english_figures.py), paired with `torcwa` Drude-Au RCWA sweeps and an analytical Airy-slab time-gating pipeline. Full numerical metrics are stored in [results/improvements_summary.json](results/improvements_summary.json).

---

## 1. Nanogap Width Sensitivity Ablation (`60 nm` Nominal vs. `80 nm` SEM)

Controlled one-variable-at-a-time 3D FDTD ablation (`openEMS`, ConductingSheet Au, `1.0–5.5 THz`, `13 µm` analyte `n = 1.0` vs. `1.5`) on the reference 3-finger + 1-hole V-fork (`3 µm Si + 50 nm Au`):

| Gap Variant | $f_{\text{fund}}$ (`n=1.0`) | $f_{\text{fund}}$ (`n=1.5`) | Sensitivity (`10 GHz` DFT / `5 GHz` DFT) | Peak Gap $|E|$ Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **`60 nm` (Thesis Nominal)** | `1.580 THz` | `1.430 THz` | **`300.0 GHz/RIU`** / `300.0 GHz/RIU` | `1.207×` |
| **`80 nm` (Measured SEM)** | `1.600 THz` | `1.550 THz` (`1.545` at `5 GHz`) | **`100.0 GHz/RIU`** / `110.0 GHz/RIU` | `1.000×` |

- **Takeaway:** Broadening the nanogap from `60 nm` to the SEM-measured `80 nm` reduces peak gap electric-field enhancement (`1.207×` higher at `60 nm`) and cuts fundamental-mode refractive-index sensitivity by nearly **3×** (`300.0 → 100.0–110.0 GHz/RIU`).

![Nanogap 60 nm vs 80 nm Ablation](results/ablation_nanogap_60nm_vs_80nm.png)

---

## 2. Substrate Ablation: `6.25×` Sensitivity Upside on Fused Quartz

To isolate substrate dielectric loading from antenna geometry, the exact same `80 nm` perforated C-Folded V-fork (`200 nm` lossy Au) was simulated in 3D FDTD across three substrates (`0.5–3.5 THz`, `13 µm` analyte):

| Substrate Stack | Air Dip ($n=1.0$) | Analyte Dip ($n=1.5$) | Sensitivity (`10 GHz` DFT / `5 GHz` DFT) | Upside vs. `S3` |
| :--- | :---: | :---: | :---: | :---: |
| **`S1`: Fused Quartz ($\varepsilon_r = 3.81$)** | `2.460 THz` | `2.210 THz` | **`500.0 GHz/RIU`** / `500.0 GHz/RIU` | **`6.25×`** (`5.0×` at `5 GHz`) |
| **`S2`: Bulk Silicon ($\varepsilon_r = 11.9$)** | `1.510 THz` | `1.450 THz` | **`120.0 GHz/RIU`** / `120.0 GHz/RIU` | `1.50×` |
| **`S3`: Thesis Stack (`3 µm Si + 50 nm Au`)** | `1.470 THz` (`1.475`) | `1.430 THz` (`1.425`) | **`80.0 GHz/RIU`** / `100.0 GHz/RIU` | `1.00×` |

- **Takeaway:** Replacing the high-permittivity `3 µm Si + 50 nm Au` stack (`S3`) with low-permittivity Fused Quartz (`S1`) eliminates capacitive field trapping inside silicon and increases `13 µm` analyte sensitivity by **`6.25×`** (`80.0 → 500.0 GHz/RIU` on the `10 GHz` baseline grid; `100.0 → 500.0 GHz/RIU`, i.e., `5.0×` on the `5 GHz` grid).

![Substrate Ablation Quartz vs Silicon](results/ablation_substrate_quartz_vs_silicon.png)

---

## 3. `5 nm` Cr Adhesion Layer Loss & Quasi-BIC Asymmetry (`torcwa` RCWA)

Periodic Drude-Au RCWA sweeps (`torcwa`, `[7,7]` Fourier orders) quantify clean-room chromium adhesion loss (`5 nm Cr`, $\sigma_{\text{Cr}} = 7.74 \times 10^6\text{ S/m}$) and arm-asymmetry Quasi-BIC tuning:

- **Negligible `5 nm Cr` Penalty:**
  - **Reference SIE 2025 (`5` fingers + `3` holes):** `1.7389 → 1.7381 THz` (**`-0.8 GHz`** shift; $R_{\min} = 0.7636 \rightarrow 0.7631$; absorption $A = 0.2364 \rightarrow 0.2369$).
  - **C-Folded on Fused Quartz:** `1.0932 → 1.0932 THz` (**`0.0 GHz`** shift; $T_{\min} = 0.0930$; $A = 0.2847$).
  - Standard `5 nm` Cr adhesion metallization is electromagnetically benign in the `1–2 THz` band.
- **Quasi-BIC Right-Arm Scaling (`1.00 → 0.85 → 0.75`):**
  - Resonance shifts `1.10 → 1.15 → 1.25 THz`, while modulation depth weakens (`T_min = 0.0924 → 0.1711 → 0.2303`, `Q = 2.00 → 1.92 → 1.67`) without improving periodic sensitivity (`222.2 GHz/RIU` across all three variants). Symmetric arms maximize modulation contrast.

![5 nm Cr Adhesion and Quasi-BIC Study](results/adhesion_5nm_cr_and_quasibic_study.png)

---

## 4. `200 nm` Biofilm Capture & EBL Fabrication Risk Map

Cached 3D lossy FDTD (`openEMS`) and periodic RCWA (`torcwa`) runs evaluate realistic `200 nm` protein biofilm (`n = 1.5`) capture relative to `13 µm` bulk loading alongside electron-beam lithography (EBL) tolerances:

### `200 nm` Biofilm vs. `13 µm` Bulk Analyte (3D FDTD)
| Sensor | Air Baseline | `200 nm` Biofilm ($n=1.5$) | `13 µm` Bulk ($n=1.5$) | Biofilm Capture Fraction |
| :--- | :---: | :---: | :---: | :---: |
| **SIE 2025 (`60 nm` gap)** | `1.560 THz` | `1.530 THz` (`-30.0 GHz`) | `1.500 THz` (`-60.0 GHz`) | **`50.0%`** |
| **C-Folded Quartz (`80 nm` gap)** | `2.460 THz` | `2.370 THz` (`-90.0 GHz`) | `2.210 THz` (`-250.0 GHz`) | **`36.0%`** |

### EBL Fabrication Tolerance Risk Map (3D FDTD Air Baseline)
| Fabrication Perturbation | SIE 2025 (`60 nm` Nominal) | C-Folded Quartz (`80 nm` Nominal) | Risk Assessment |
| :--- | :---: | :---: | :--- |
| **Gap Width Variation** | `60 → 80 nm`: `1.560 → 1.540 THz` (`-20 GHz`) | `70 / 80 / 90 nm`: `2.450 / 2.460 / 2.470 THz` (`±10 GHz`) | **Moderate–High on `60 nm` gap**; C-Folded `±10 nm` stays `±10 GHz` vs `-90 GHz` biofilm shift |
| **EBL Proximity Corner Rounding (`r = 30 nm`)** | `1.560 → 1.530 THz` (`-30 GHz`) | `2.460 → 2.450 THz` (`-10 GHz`) | **High on SIE 2025** (`-30 GHz` equals the `200 nm` biofilm shift); **Low on C-Folded** (`11%` of biofilm shift) |

- **Engineering Mitigation:** Always pair active antenna arrays with an **on-chip blank reference window** and perform **pre-functionalization bare-chip THz-TDS baseline calibration** so static gap/corner-rounding offsets are subtracted before analyte binding.

---

## 5. `500 µm` Fused Quartz Fabry–Pérot Etalon & `6.8 ps` Time-Gating

Migrating to a standard `500 µm` Fused Quartz wafer ($n = 1.952$) introduces coherent internal reflections:
- **Analytical Etalon Signature:** Round-trip echo delay $\Delta t_{\text{FP}} = \frac{2 n L}{c} = \mathbf{6.511\text{ ps}}$, corresponding to free spectral range $\text{FSR} = \mathbf{153.59\text{ GHz}}$.
- **Time-Domain Separation:** With the main transmitted pulse arriving at `3.33 ps`, the first Fabry–Pérot echo arrives at `9.84 ps`.
- **Clean Recovery (`6.8 ps` Gate):** Applying a cosine-tapered time-gate cutoff at **`6.8 ps`** eliminates all etalon fringes and recovers the semi-infinite spectrum (`gated dip = 1.13 THz` vs. `1.12 THz` semi-infinite `torcwa` theory).

![500 um Fused Quartz Fabry-Perot Time-Gating](results/fabry_perot_500um_quartz_time_gating.png)

---

## Reproducing Figures & Summary

```bash
python scripts/generate_english_figures.py
```

Outputs are written to `results/`:
- [results/ablation_nanogap_60nm_vs_80nm.png](results/ablation_nanogap_60nm_vs_80nm.png)
- [results/ablation_substrate_quartz_vs_silicon.png](results/ablation_substrate_quartz_vs_silicon.png)
- [results/adhesion_5nm_cr_and_quasibic_study.png](results/adhesion_5nm_cr_and_quasibic_study.png)
- [results/fabry_perot_500um_quartz_time_gating.png](results/fabry_perot_500um_quartz_time_gating.png)
- [results/improvements_summary.json](results/improvements_summary.json)


---

## References

1. M. Scalici, *"Silicon-Integrated Sensing Devices Based on Plasmonic Nanoantennas and Two-Dimensional Field-Effect Transistors,"* Ph.D. Thesis, XXXVIII Ciclo, Università degli Studi di Palermo (2025/2026), [IRIS UniPA: 10447/720943](https://iris.unipa.it/handle/10447/720943).
2. M. Scalici, S. Scarpulla, and P. Livreri, *"Plasmonic Nanoantennas for Cancer Detection (Paper ID: 25),"* *SIE 2025 LVI Annual Meeting*, Naples, June 23–27, 2025 (Poster).
3. T. Liebig, *openEMS (`v0.37.0`) — Free and Open Electromagnetic Field Solver*, [https://docs.openems.de/](https://docs.openems.de/).
4. *torcwa — PyTorch Rigorous Coupled-Wave Analysis (RCWA) Electromagnetic Solver* (Drude-metal periodic dispersion modeling).
