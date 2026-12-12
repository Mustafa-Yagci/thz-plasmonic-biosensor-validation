# Terahertz (THz) Plasmonic V-Fork Biosensors: Full-Wave Validation, Design Improvements & GDSII Layout

Computational electromagnetics (`openEMS v0.37.0` 3D FDTD + `torcwa` Drude RCWA), parametric `Shapely` geometry verification, and cleanroom `30 kV` EBL GDSII synthesis (`gdstk`) for perforated terahertz (THz) plasmonic V-fork nanoantenna biosensors (University of Palermo / PoliFAB collaboration).

This repository is organized sequentially so a first-time reader can follow the engineering progression without confusion:
1. **Baseline Reference Sensor (`01_reference_sie2025_sensor/`)** — Independent full-wave validation of the published SIE 2025 Multi-Hole V-Fork (`5 fingers + 3 holes/arm`, `60 nm` gap on `3 µm Si + 50 nm Au`).
2. **Improvements Applied to the Reference Sensor (`02_reference_sensor_improvements/`)** — Controlled ablations, `5 nm Cr` adhesion-layer checks, realistic `200 nm` biofilm response, `30 kV` EBL corner-rounding tolerances, and `500 µm` Fused Quartz Fabry–Pérot `6.8 ps` time-gating.
3. **Exploratory C-Folded Prototype (`03_exploratory_cfolded_vfork/`)** — Compact `44 × 44 µm` (`80 nm` gap) Fused Quartz antenna (`cfolded_vfork_44um_polifab_3x3mm.gds`), volumetric `200 nm Au` & portless TEM validation, diagnosis of the `torcwa` `1.12 THz` Fourier gap-bridging artifact, and transparent technical assessment of why its low quality factor (`Q ≈ 3.06`) and missed `1.6 THz` target limit clinical biomarker use.
4. **Head-to-Head Comparison & Forward Roadmap (`04_comparative_benchmarks_and_roadmap/`)** — Direct `df = 2 GHz` broadband (`1–7 THz`), `200 nm` biofilm, and `30 kV` EBL tolerance comparisons alongside the next-generation design path.

---

## Repository Navigation (Read in Order 01 → 04)

| Step | Folder | Focus & Key Verified Findings |
| :---: | :--- | :--- |
| **01** | [`01_reference_sie2025_sensor/`](01_reference_sie2025_sensor/README.md) | **Reference Multi-Hole V-Fork (`60 nm`, `3 µm Si + 50 nm Au`):** Independent 3D FDTD confirms sharp lock at **`1.56 THz`** (`-19.83 dB`, `FWHM = 112 GHz`, **`Q ≈ 13.93`**), directional broadside gain (`D_max = 5.94 dBi`), and `116.7 GHz/RIU` (`13 µm` bulk analyte) matching the `~1.6 THz` sialic-acid biomarker band. |
| **02** | [`02_reference_sensor_improvements/`](02_reference_sensor_improvements/README.md) | **Reference Sensor Upgrades & Pre-Fab Characterization:** Proves substrate permittivity drives a **`6.25×` sensitivity gain** (`80 → 500 GHz/RIU` on Fused Quartz) vs. a `3.0×` penalty from `60 → 80 nm` gap relaxation; verifies negligible `5 nm Cr` loss (`-0.8 GHz`), `200 nm` biofilm capture (`54.5%`, `-30.0 GHz`), `r = 30 nm` EBL drift (`-30 GHz`), and `6.8 ps` Fabry–Pérot time-gating (`Δt = 6.511 ps`, `FSR = 153.59 GHz`). |
| **03** | [`03_exploratory_cfolded_vfork/`](03_exploratory_cfolded_vfork/README.md) | **Exploratory C-Folded V-Fork (`80 nm`, `500 µm` Fused Quartz):** `44 × 44 µm` unit cell (`f_Wood = 3.491 THz`) and `4,624`-element GDSII testbench. Proves `torcwa` `1.12 THz` is a Fourier gap-bridging artifact; true `80 nm` resonance sits at **`2.50–2.58 THz`** with broad **`Q ≈ 3.06`** (`FWHM = 804 GHz`), explaining why it is a methodology testbench rather than the final sensor. |
| **04** | [`04_comparative_benchmarks_and_roadmap/`](04_comparative_benchmarks_and_roadmap/README.md) | **Head-to-Head Comparison & Updates:** Side-by-side `1–7 THz` (`df = 2 GHz`) and `200 nm` biofilm / EBL tolerance comparisons, concluding with next-step recommendations: migrate the high-$Q$ SIE 2025 resonator core to low-index Quartz (`70–80 nm` re-tuned gap) and evaluate coupled dark-mode Fano/SRR high-$Q$ (`>10`) cells strictly in 3D FDTD. |
| **Report** | [`docs/THz_VFork_Technical_Report_EN.pdf`](docs/THz_VFork_Technical_Report_EN.pdf) | **Complete 11-Page English Technical Report (PDF):** Consolidates sections `01`–`04` with all `12` verified English plots, quantitative tables, fabrication guardrails, and references for offline reading. |
| **Overview PDF** | [`docs/Full_Wave_Validation__Substrate_Optimization__and_Fabrication_Assessment_of_THz_Plasmonic_V_Fork_Biosensors.pdf`](docs/Full_Wave_Validation__Substrate_Optimization__and_Fabrication_Assessment_of_THz_Plasmonic_V_Fork_Biosensors.pdf) | **Visual Summary & Presentation Deck (PDF):** Concise visual synthesis covering full-wave validation, substrate optimization (`Si` vs. `Fused Quartz`), and `30 kV` EBL fabrication assessment. |
| — | [`common/`](common/thz_physics_tools.py) | Analytical Drude Au dispersion, Rayleigh–Wood diffraction limits, Fabry–Pérot echo/FSR helpers, and THz-TDS time-gating FFT utilities. |

---

## Key Verified Numbers at a Glance

| Metric | SIE 2025 Reference (`60 nm`, Si+Au) | Exploratory C-Folded (`80 nm`, Quartz) |
| :--- | :---: | :---: |
| **Fundamental Air Resonance & Quality Factor** | **`1.56 THz` (`Q ≈ 13.93`, `FWHM = 112 GHz`)** | `2.46–2.58 THz` (`Q ≈ 3.06`, `FWHM = 804 GHz`) |
| **Single-Element Return Loss (`Z0 = 500 Ω`)** | **`-19.83 dB` (`1.56 THz`), `-31.92 dB` (`5.0 THz`)** | `-8.24 dB` (2D) / `-10.44 dB` (3D) |
| **3D Far-Field Directivity (`D_max`)** | **`5.94 dBi`** (Au back mirror, reflection) | `2.15 dBi` (transparent Quartz, bidirectional) |
| **Bulk `13 µm` Analyte Sensitivity** | `116.7 GHz/RIU` (Si-confined) | **`500.0 GHz/RIU`** (2D) / **`520.0 GHz/RIU`** (3D) |
| **Realistic `200 nm` Biofilm Shift (`n = 1.5`)** | `-30.0 GHz` (**`54.5%`** of bulk shift) | **`-90.0 GHz`** (`36.0%` of bulk shift; `~11%` of FWHM) |
| **`30 kV` EBL Sensitivity (`60/80 nm`, `r = 30 nm`)** | `-20 GHz` (`80 nm`), `-30 GHz` (`r = 30 nm`) | **`±10 GHz` (`±0.4%`, `2.45–2.47 THz`)** |

---

## Reproducing the Plots & Analytical Checks

All English figures in `01`–`04` can be regenerated directly from the included scripts (`openEMS` cached runs or fresh FDTD runs) and analytical checks run standalone with Python:

```bash
pip install -r requirements.txt
python common/thz_physics_tools.py --period-um 44.0 --n-sub 1.952 --thickness-um 500.0
python 03_exploratory_cfolded_vfork/scripts/cfolded_vfork_geometry_and_gds.py --gds-only --out-dir 03_exploratory_cfolded_vfork/results
```

For full 3D FDTD runs (`openEMS v0.37.0`), install [openEMS](https://docs.openems.de/) and set `OPENEMS_DIR` if binaries reside outside `PATH`. Each folder (`01`–`04`) contains a self-contained `scripts/generate_english_figures.py` script that rebuilds its English PNGs and JSON summary.

## References

Full citation records and links are also cataloged in [`REFERENCES.md`](REFERENCES.md):

1. M. Scalici, *"Silicon-Integrated Sensing Devices Based on Plasmonic Nanoantennas and Two-Dimensional Field-Effect Transistors,"* Ph.D. Thesis, XXXVIII Ciclo, Università degli Studi di Palermo (2025/2026), [IRIS UniPA: 10447/720943](https://iris.unipa.it/handle/10447/720943).
2. M. Scalici, S. Scarpulla, and P. Livreri, *"A Novel Plasmonic Nanoantenna-Based Sensor With Graphene Tuning for Cancer Biomarker Detection,"* *IEEE Sensors Journal*, vol. 25, no. 16, pp. 30622–30632, Aug. 2025, DOI: [`10.1109/JSEN.2025.3586814`](https://doi.org/10.1109/JSEN.2025.3586814).
3. S. Scarpulla, M. Scalici, and P. Livreri, *"A Novel Plasmonic Nanoantenna for Cancer Sensor Applications,"* *2025 18th IEEE UCMMT*, pp. 1–3, DOI: [`10.1109/UCMMT67044.2025.11287261`](https://doi.org/10.1109/UCMMT67044.2025.11287261).
4. M. Scalici, S. Scarpulla, and P. Livreri, *"Plasmonic Nanoantennas for Cancer Detection (Paper ID: 25),"* *SIE 2025 LVI Annual Meeting*, Naples, June 23–27, 2025 (Poster).
5. T. Liebig, *openEMS (`v0.37.0`) — Free and Open Electromagnetic Field Solver*, [https://docs.openems.de/](https://docs.openems.de/).
6. *torcwa — PyTorch Rigorous Coupled-Wave Analysis (RCWA) Electromagnetic Solver* (Drude-metal periodic dispersion modeling).

## License

MIT License — see [LICENSE](LICENSE).
