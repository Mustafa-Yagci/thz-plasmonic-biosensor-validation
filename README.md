# Terahertz (THz) Plasmonic V-Fork Biosensors: Full-Wave Validation, Improvements & GDSII Layout

**Independent 3D FDTD (`openEMS`) & Drude RCWA (`torcwa`) Validation, Substrate Optimization, and 30 kV EBL Fabrication Assessment**

- **Full IEEE Paper (4-Page PDF):** [`docs/Full_Wave_Validation__Substrate_Optimization__and_Fabrication_Assessment_of_THz_Plasmonic_V_Fork_Biosensors.pdf`](docs/Full_Wave_Validation__Substrate_Optimization__and_Fabrication_Assessment_of_THz_Plasmonic_V_Fork_Biosensors.pdf)
- **Author:** Mustafa Yağcı — Department of Engineering, Università degli Studi di Palermo (UNIPA)

---

## What Is This Project About? (Plain-Language Overview)

Many cancer-related biomolecules—like sialic acid (~1.6 THz), glutamic acid (~2.8 THz), and cholesterol (~4.0 THz)—have natural absorption fingerprints in the terahertz (THz) band. The physics problem is simple: **a single biomolecule (1–2 nm) is roughly 100,000× smaller than a 1.5 THz wave (~200 µm)**, so light passes right over it without noticing.

**Plasmonic V-fork nanoantennas** solve this mismatch like a resonant funnel: two opposing gold arms separated by a tiny **60–80 nm nanogap** concentrate the THz electric field into an intense hot spot. When a biological layer lands in that gap, the antenna's resonant frequency shifts downward—allowing label-free detection without chemical dyes.

In this repository, we independently verify the published **SIE 2025 Multi-Hole V-Fork biosensor** (`5 fingers + 3 holes/arm`, `60 nm` gap on `3 µm Si + 50 nm Au`), run controlled single-variable ablations to see what actually drives performance, test real cleanroom fabrication limits (`5 nm Cr` adhesion, `30 kV` EBL corner rounding, `200 nm` thin biofilm, `500 µm` Quartz Fabry–Pérot echoes), and honestly evaluate an exploratory **C-Folded V-Fork (`80 nm`, Quartz)** prototype.

**The Bottom Line:**
- **Reference SIE 2025 Sensor (`60 nm`, Si+Au):** Locks cleanly onto **1.56 THz** (`Q ≈ 13.93`, `-19.83 dB`, `D_max = 5.94 dBi`) and keeps **54.5%** of its bulk shift under a realistic `200 nm` biofilm (`-30 GHz`), with `116.7 GHz/RIU` bulk sensitivity.
- **Biggest Real Upgrade (`6.25×` Sensitivity Boost):** Switching the substrate from high-index Silicon ($\varepsilon_r = 11.9$) to low-index Fused Quartz ($\varepsilon_r = 3.81$) expels the electric field out of the substrate into the analyte—boosting sensitivity from **80 → 500 GHz/RIU** (`6.25×`).
- **Cleanroom Reality Checks:** A `5 nm Cr` adhesion layer costs almost nothing (**−0.8 GHz** shift), whereas `30 kV` EBL corner rounding (`r = 30 nm`) shifts a `60 nm` gap by **−30 GHz**—so pre-tuning the gap to `70–80 nm` before writing is essential.
- **Why the Exploratory C-Folded Prototype Falls Short:** An apparent `1.12 THz` dip in `torcwa` turned out to be a Fourier-series gap-bridging artifact. In full 3D FDTD, the true mode sits at **2.50–2.58 THz** with a broad `Q ≈ 3.06` (`FWHM = 804 GHz`), missing the `1.6 THz` target—proving that migrating the **5-finger SIE 2025 core onto Fused Quartz** is the right path forward.

---

## Visual Walkthrough of the Key Results

### 1. Verified Reference Geometry & 60 nm Hot-Spot Gap
![SIE 2025 Verified Geometry](01_reference_sie2025_sensor/results/sie2025_geometry_verified.png)

> **What is happening here?**  
> On the left is the exact reconstructed SIE 2025 unit cell (`5` radiating fingers + `3` micro-holes per arm, `65.66 × 50.88 µm`). On the right is a zoom into the central **60 nm capacitive nanogap** where the THz electric field focuses to sense biomolecules.

---

### 2. Broadband Resonance (`1–7 THz`): 2D Sheet vs. 3D Extruded 200 nm Gold
![2D vs 3D 200nm Au Resonance](01_reference_sie2025_sensor/results/sie2025_lossy_2d_vs_3d_200nm_au.png)

> **What is happening here?**  
> Comparing a zero-thickness 2D gold sheet (blue) against a realistic 3D `200 nm` thick gold model (orange) confirms the fundamental resonance locks right near **1.56 THz** (`1.516 THz` in 3D due to sidewall capacitance), right inside the `1.6 THz` sialic-acid window, with clean higher-order modes up to `7 THz`.

---

### 3. Near-Field Hot Spot & 3D Far-Field Radiation Pattern
![Near-Field and Far-Field Directivity](01_reference_sie2025_sensor/results/sie2025_efield_and_farfield_directivity.png)

> **What is happening here?**  
> At `1.60 THz`, the electric field (left) concentrates intensely inside the `60 nm` center gap and along the finger tips. Because of the `50 nm` gold reflector under the `3 µm` silicon spacer, the antenna beams cleanly upward into the top hemisphere with **5.94 dBi** peak directivity (right).

---

### 4. The `6.25×` Breakthrough: Fused Quartz vs. Silicon Substrate
![Substrate Ablation Quartz vs Silicon](02_reference_sensor_improvements/results/ablation_substrate_quartz_vs_silicon.png)

> **What is happening here?**  
> Keeping the exact same `80 nm` metal geometry and changing *only* the substrate reveals why sensitivity was capped on silicon: silicon's high permittivity ($\varepsilon_r = 11.9$) traps the electric field underneath the antenna (`80 GHz/RIU`). Switching to low-index Fused Quartz ($\varepsilon_r = 3.81$) pushes the field upward into the analyte, jumping sensitivity by **`6.25×`** to **500 GHz/RIU**.

---

### 5. Cleanroom Check: `5 nm Cr` Adhesion Layer & Realistic `200 nm` Biofilm
![5nm Cr Adhesion and Quasi-BIC Study](02_reference_sensor_improvements/results/adhesion_5nm_cr_and_quasibic_study.png)

> **What is happening here?**  
> Real gold lift-off on quartz requires a thin chrome adhesion layer. Adding `5 nm Cr` shifts the resonance by only **−0.8 GHz** with negligible loss—so fabrication is safe. Meanwhile, testing a realistic `200 nm` biofilm instead of a thick `13 µm` bulk slab shows the `60 nm` SIE 2025 sensor retains **54.5%** of its bulk shift (`-30 GHz`), and `30 kV` EBL corner rounding (`r = 30 nm`) adds a `-30 GHz` offset that must be pre-compensated before writing.

---

### 6. Removing Wafer Echoes: `500 µm` Quartz Fabry–Pérot Time-Gating (`6.8 ps`)
![Fabry-Perot 500um Quartz Time-Gating](02_reference_sensor_improvements/results/fabry_perot_500um_quartz_time_gating.png)

> **What is happening here?**  
> In a real `500 µm` transparent quartz wafer, internal reflections bounce back every **6.51 ps**, creating ugly `153.6 GHz` ripples across the spectrum. Slicing out the echo in the time domain with a **6.8 ps** time-gate cleanly removes the ripples and recovers the true antenna resonance for THz-TDS lab measurements.

---

### 7. Catching a Solver Trap: `torcwa` RCWA Artifact vs. True 3D FDTD Mode
![Portless TEM Calibration and RCWA Artifact](03_exploratory_cfolded_vfork/results/portless_tem_calibration_and_rcwa_artifact.png)

> **What is happening here?**  
> When we tested the exploratory C-Folded prototype (`80 nm` gap on Quartz), `torcwa` RCWA showed an exciting `1.12 THz` dip—but our gap-shorting check proved it was a numerical Fourier-series artifact that artificially shorted gaps narrower than `2 µm`! Portless 3D FDTD revealed the honest truth: the real resonance is at **2.50–2.58 THz** with a wide `Q ≈ 3.06`.

---

### 8. Head-to-Head Comparison: SIE 2025 Reference vs. C-Folded Prototype (`1–7 THz`)
![Broadband Comparison SIE 2025 vs C-Folded](04_comparative_benchmarks_and_roadmap/results/sie2025_vs_cfolded_broadband_comparison.png)

> **What is happening here?**  
> Putting both designs side by side makes the engineering takeaway unmistakable: the **SIE 2025 reference** delivers a sharp, deep `1.56 THz` resonance (`Q ≈ 13.93`, `-19.83 dB`), whereas the **C-Folded Quartz** prototype gains raw bulk sensitivity (`500–520 GHz/RIU`) purely from the Quartz substrate while sacrificing sharpness (`Q ≈ 3.06`). The optimal next-generation chip combines the **5-finger SIE 2025 resonator** with a **Fused Quartz substrate**, `70–80 nm` EBL-safe gap, `5 nm Cr` adhesion, and `6.8 ps` time-gating.

---

## Key Verified Numbers at a Glance

| Metric | SIE 2025 Reference (`60 nm`, Si+Au) | Exploratory C-Folded (`80 nm`, Quartz) |
| :--- | :---: | :---: |
| **Fundamental Air Resonance & Q-Factor** | **`1.56 THz` (`Q ≈ 13.93`, `FWHM = 112 GHz`)** | `2.46–2.58 THz` (`Q ≈ 3.06`, `FWHM = 804 GHz`) |
| **Single-Element Return Loss (`Z0 = 500 Ω`)** | **`-19.83 dB` (`1.56 THz`), `-31.92 dB` (`5.0 THz`)** | `-8.24 dB` (2D) / `-10.44 dB` (3D) |
| **3D Far-Field Directivity (`D_max`)** | **`5.94 dBi`** (Au back mirror, reflection) | `2.15 dBi` (transparent Quartz, bidirectional) |
| **Bulk `13 µm` Analyte Sensitivity** | `116.7 GHz/RIU` (Si-confined) | **`500.0 GHz/RIU`** (2D) / **`520.0 GHz/RIU`** (3D) |
| **Realistic `200 nm` Biofilm Shift (`n = 1.5`)** | `-30.0 GHz` (**`54.5%`** of bulk shift) | **`-90.0 GHz`** (`36.0%` of bulk shift; `~11%` of FWHM) |
| **`30 kV` EBL Tolerance (`60/80 nm`, `r = 30 nm`)** | `-20 GHz` (`80 nm`), `-30 GHz` (`r = 30 nm`) | **`±10 GHz` (`±0.4%`, `2.45–2.47 THz`)** |

---

## Repository Structure

| Folder / File | What's Inside |
| :--- | :--- |
| [`docs/Full_Wave_Validation__...pdf`](docs/Full_Wave_Validation__Substrate_Optimization__and_Fabrication_Assessment_of_THz_Plasmonic_V_Fork_Biosensors.pdf) | **4-Page IEEE Paper:** Complete full-wave validation, substrate ablation, and EBL fabrication assessment |
| [`01_reference_sie2025_sensor/`](01_reference_sie2025_sensor/README.md) | Baseline SIE 2025 V-Fork reconstruction, 2D/3D FDTD, near-field/far-field, and bulk sensitivity |
| [`02_reference_sensor_improvements/`](02_reference_sensor_improvements/README.md) | Quartz vs. Silicon ablation (`6.25×`), `5 nm Cr` adhesion, `200 nm` biofilm, and `6.8 ps` time-gating |
| [`03_exploratory_cfolded_vfork/`](03_exploratory_cfolded_vfork/README.md) | Exploratory `44 × 44 µm` C-Folded Quartz testbench, `3 × 3 mm` PoliFAB GDSII mask, and `torcwa` artifact proof |
| [`04_comparative_benchmarks_and_roadmap/`](04_comparative_benchmarks_and_roadmap/README.md) | `1–7 THz` head-to-head benchmarks, EBL tolerance comparison, and next-gen Quartz roadmap |
| [`common/thz_physics_tools.py`](common/thz_physics_tools.py) | Drude Au dispersion, Rayleigh–Wood diffraction limits, Fabry–Pérot echo/FSR, and time-gating utilities |
| [`REFERENCES.md`](REFERENCES.md) | Full bibliographic references and DOIs |

---

## Quick Start

```bash
pip install -r requirements.txt
python common/thz_physics_tools.py --period-um 44.0 --n-sub 1.952 --thickness-um 500.0
python 03_exploratory_cfolded_vfork/scripts/cfolded_vfork_geometry_and_gds.py --gds-only --out-dir 03_exploratory_cfolded_vfork/results
```

For full 3D FDTD runs (`openEMS v0.37.0`), install [openEMS](https://docs.openems.de/) and set `OPENEMS_DIR` if binaries reside outside `PATH`.

## License

MIT License — see [LICENSE](LICENSE).
