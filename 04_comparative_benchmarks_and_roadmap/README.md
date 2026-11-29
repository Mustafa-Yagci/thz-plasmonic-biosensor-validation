# Comparative Benchmarks & Forward Engineering Roadmap

This module consolidates the head-to-head full-wave 3D FDTD (`openEMS`) and periodic RCWA (`torcwa`) benchmarks comparing the **SIE 2025 Reference** perforated V-fork antenna (`5 fingers + 3 holes/arm`, `60 nm` gap, `3 µm Si + 50 nm Au` back reflector) against the **Exploratory C-Folded V-Fork** (`3 holes/arm`, `80 nm` gap, `P = 44 µm`, Fused Quartz `ε_r = 3.81`), and establishes the engineering roadmap for next-generation THz biosensors.

---

## 1. Head-to-Head Full-Wave Comparison (Lossy Au, 3D FDTD)

All single-element 3D FDTD results below use lossy Au (`σ = 4.1 × 10⁷ S/m`) with a `500 Ω` discrete gap port and fine DFT post-processing (`df = 2 GHz` broadband, `df = 10 GHz` biofilm/tolerance sweeps).

| Metric | SIE 2025 Reference (`60 nm`, Si + Au) | Exploratory C-Folded V-Fork (`80 nm`, Quartz) | Physical Interpretation |
| :--- | :--- | :--- | :--- |
| **Fundamental Dip (`n = 1.0`)** | `1.560 THz` (`|S_1,1| = -19.83 dB`) | `2.464 THz` parallel (`-8.34 dB`), `1.160 THz` series (`Im(Z_1,1) = 0`) | Au-backed Si provides strong impedance match (`Re(Z_1,1) = 570.2 Ω`) vs. under-matched Quartz (`1007.2 Ω`). |
| **-3 dB Bandwidth & Loaded $Q_{\text{3dB}}$** | `BW = 0.110 THz`, **$Q_{\text{3dB}} = 14.18$** | `BW = 0.650 THz`, $Q_{\text{3dB}} = 3.79$ (`Q_RCWA = 1.77`) | SIE 2025 exhibits ~3.7× sharper single-element resonance; C-Folded is radiation-damped on transparent Quartz. |
| **Multi-Band Spectrum (`1–7 THz`)** | 5 distinct dips: `1.56, 2.67, 3.79, 4.98, 6.08 THz` | Single dominant parallel dip below `f_Wood = 3.491 THz` | Higher-order finger/hole modes on Si+Au enable multi-frequency fingerprinting. |
| **3D Far-Field Directivity (`xz`-plane)** | **`Dmax = 5.94 dBi`** @ `1.56 THz` | `Dmax = 2.15 dBi` @ `2.49 THz` (`1.83 dBi` @ `1.16 THz`) | Backside Au ground plane directs radiation upward; bare Quartz radiates bidirectionally. |
| **13 µm Bulk Sensitivity (`n = 1.0 → 1.9`)** | `1.560 → 1.505 → 1.455 THz` (`116.7 GHz/RIU`) | `2.46 → 2.21 → 2.01 THz` (`500.0 GHz/RIU` parallel; `211.1 GHz/RIU` series) | Driven primarily by low-index Quartz (`ε_r = 3.81` vs. Si `ε_r = 11.9`); see ablation below. |
| **200 nm Biofilm (`n = 1.50`) Shift** | `1.560 → 1.530 THz` (`Δf = -30.0 GHz`) | `2.460 → 2.370 THz` (`Δf = -90.0 GHz`) | C-Folded gives 3× larger raw shift, but across a 5.9× wider `-3 dB` linewidth. |
| **200 nm Biofilm Capture Fraction** | **`54.5%`** of `13 µm` bulk shift (`-30 / -55 GHz`) | `36.0%` of `13 µm` bulk shift (`-90 / -250 GHz`) | Narrower `60 nm` gap and Si/Au ground confine the near field closer to the metal surface. |
| **30 kV EBL Tolerance (`Gap` & `r = 30 nm`)** | `60 → 80 nm`: `-20 GHz` (`-14.00 dB`); `r = 30 nm`: `-30 GHz` (`-12.88 dB`) | `70–90 nm`: `2.45–2.47 THz`; `r = 30 nm`: `-10 GHz` (`-8.12 dB`) | `70–80 nm` gap spacing shows minimal frequency drift under `±10 nm` exposure variation and corner rounding. |

### Broadband, Impedance, Sensitivity & Far-Field Comparison

![Broadband, impedance, sensitivity, and far-field comparison](results/sie2025_vs_cfolded_broadband_comparison.png)

### Thin-Film (200 nm) Biofilm vs. Bulk & 30 kV EBL Fabrication Tolerances

![200 nm biofilm vs. 13 um bulk and 30 kV EBL tolerances](results/biofilm_200nm_and_ebl_tolerance_comparison.png)

---

## 2. Controlled Ablation & Cross-Solver Findings

1. **Substrate vs. Geometry Attribution (C-Folded `80 nm` Gap Ablation):**
   - On semi-infinite **Fused Quartz** (`ε_r = 3.81`): `2.46 → 2.21 THz` (**`500.0 GHz/RIU`**).
   - On semi-infinite **Silicon** (`ε_r = 11.9`): `1.51 → 1.45 THz` (**`120.0 GHz/RIU`**, `|S_1,1| = -17.56 dB`).
   - On **`3 µm Si + 50 nm Au`**: `1.47 → 1.43 THz` (**`80.0 GHz/RIU`**, `|S_1,1| = -9.18 dB`).
   - *Takeaway:* Over `4×` of the `GHz/RIU` sensitivity difference stems from replacing high-index Si (`ε_r = 11.9`) with low-index Fused Quartz (`ε_r = 3.81`), because fewer electric-field lines are trapped inside the substrate.
2. **Nanogap Scaling (`60 nm` vs. `80 nm` on 3-Finger + 1-Hole Si/Au):**
   - Tightening the gap from `80 nm` to `60 nm` increases peak gap `|E|_max` by **`+20.7%`** (`1.207×`) and boosts `13 µm` bulk sensitivity from `100.0` to `300.0 GHz/RIU`, while increasing sensitivity to 30 kV EBL proximity rounding.
3. **Volumetric `200 nm` Au & Portless TEM Cross-Checks:**
   - Replacing `ConductingSheet` with finite-thickness `200 nm` volumetric `Au_Bulk` (`AddLinPoly`, `dz = 100 nm`) preserves the resonance structure (`C-Folded`: `2.50 → 2.24 THz`, `520.0 GHz/RIU`; `SIE 2025` dips at `1.52, 2.75, 4.22, 5.07, 5.61, 6.20, 6.81 THz`).
   - Portless periodic TEM (`PEC/PMC`) unit-cell openEMS yields `T_norm` dips at `2.58 → 2.28 THz` (`600.0 GHz/RIU`) for C-Folded and `1.34 THz` for SIE 2025.
4. **Fabrication Stack & THz-TDS Measurement Readiness:**
   - A `5 nm` Cr adhesion layer (`σ_Cr = 7.74 × 10⁶ S/m`) produces negligible RCWA detuning (`C-Folded`: `1.0932 → 1.0932 THz`; `SIE 2025`: `1.7389 → 1.7381 THz`).
   - On a `500 µm` Fused Quartz wafer, the coherent Fabry-Pérot echo arrives at `6.511 ps` (`FSR = 153.59 GHz`) and is cleanly removed by temporal windowing (`cutoff = 5.5 ps`), recovering the intrinsic resonance (`1.13 THz`).

---

## 3. Forward Engineering Roadmap

To maximize thin-film biosensing Figure-of-Merit (`FoM = S / FWHM`) without sacrificing clean-room fabrication yield:

1. **Adapt the SIE 2025 Resonator Core to Low-Index Fused Quartz (`ε_r = 3.81`):**
   - Retain the SIE 2025 5-finger + 3-hole resonator topology for its sharper loaded resonance (`Q_3dB = 14.18` vs. `3.79`) and superior `200 nm` near-surface field confinement (`54.5%`), while migrating the dielectric stack from `ε_r = 11.9` Silicon to `ε_r = 3.81` Fused Quartz to unlock the `>4×` substrate sensitivity gain.
2. **Standardize on a `70–80 nm` EBL Nanogap Window:**
   - `70–80 nm` nanogaps preserve strong hotspot overlap while maintaining `< 20 GHz` resonance drift under `±10 nm` gap variation and `r = 30 nm` 30 kV EBL proximity rounding.
3. **Transition to Coupled Dark-Mode / Fano / SRR High-$Q$ Unit Cells ($Q > 10$):**
   - Single radiative dipole-like elements on transparent Quartz suffer heavy radiation damping (`Q_RCWA ≈ 1.77`, `Q_3dB ≈ 3.79`), which limits linewidth-normalized `FoM` for `≤ 200 nm` biofilms. Next-generation arrays should employ symmetry-broken coupled dark-mode Fano or split-ring resonator (SRR) cells engineered for `Q > 10` in periodic arrays.
4. **Enforce Strict 3D FDTD Verification Before Mask Tape-Out:**
   - All candidate high-$Q$ geometries, finite `200 nm` metal thicknesses, `r = 30 nm` EBL corner-rounding tolerances, and `200 nm` biofilm shifts must be verified directly in full-wave 3D FDTD (`openEMS`), using periodic RCWA only as a fast initial pre-screen.

---

## 4. Reproducing Figures & Summary Data

Generate both English-only PNG figures directly from cached `E:\openEMS` FDTD runs (no FDTD re-execution required):

```bash
python scripts/generate_english_figures.py --runs-dir E:\openEMS --out-dir results
```

Outputs in `results/`:
- [`sie2025_vs_cfolded_broadband_comparison.png`](results/sie2025_vs_cfolded_broadband_comparison.png)
- [`biofilm_200nm_and_ebl_tolerance_comparison.png`](results/biofilm_200nm_and_ebl_tolerance_comparison.png)
- [`comparative_benchmark_summary.json`](results/comparative_benchmark_summary.json)


---

## References

1. M. Scalici, *"Silicon-Integrated Sensing Devices Based on Plasmonic Nanoantennas and Two-Dimensional Field-Effect Transistors,"* Ph.D. Thesis, XXXVIII Ciclo, Università degli Studi di Palermo (2025/2026), [IRIS UniPA: 10447/720943](https://iris.unipa.it/handle/10447/720943).
2. M. Scalici, S. Scarpulla, and P. Livreri, *"A Novel Plasmonic Nanoantenna-Based Sensor With Graphene Tuning for Cancer Biomarker Detection,"* *IEEE Sensors Journal*, vol. 25, no. 16, pp. 30622–30632, Aug. 2025, DOI: [`10.1109/JSEN.2025.3586814`](https://doi.org/10.1109/JSEN.2025.3586814).
3. S. Scarpulla, M. Scalici, and P. Livreri, *"A Novel Plasmonic Nanoantenna for Cancer Sensor Applications,"* *2025 18th IEEE UCMMT*, pp. 1–3, DOI: [`10.1109/UCMMT67044.2025.11287261`](https://doi.org/10.1109/UCMMT67044.2025.11287261).
4. M. Scalici, S. Scarpulla, and P. Livreri, *"Plasmonic Nanoantennas for Cancer Detection (Paper ID: 25),"* *SIE 2025 LVI Annual Meeting*, Naples, June 23–27, 2025 (Poster).
5. T. Liebig, *openEMS (`v0.37.0`) — Free and Open Electromagnetic Field Solver*, [https://docs.openems.de/](https://docs.openems.de/).
6. *torcwa — PyTorch Rigorous Coupled-Wave Analysis (RCWA) Electromagnetic Solver* (Drude-metal periodic dispersion modeling).
