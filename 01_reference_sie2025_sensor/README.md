# SIE 2025 Reference Multi-Hole V-Fork THz Sensor

This folder documents the geometry reconstruction, full-wave electromagnetic validation (`openEMS` 3D FDTD and `torcwa` RCWA), and sensing performance of the **SIE 2025 reference multi-hole V-fork nanoantenna** (`5 fingers + 3 holes/arm`, `60 nm` central nanogap).

---

## 1. Antenna Geometry & Material Stack

The sensor consists of two symmetric gold dipole arms arranged in a V-fork geometry with a sub-100 nm capacitive feed gap on a thin high-index silicon-on-gold reflector stack:

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Topology** | 5 fingers + 3 holes/arm | Symmetric bow-tie / V-fork arms (`6` circular perforations total) |
| **Total Length ($L$)** | `65.66 µm` (`65.658 µm` exact) | Tip-to-tip extent along $x$ |
| **Total Width ($W$)** | `50.88 µm` (`50.878 µm` exact) | Outer finger span along $y$ |
| **V-Fork Opening Angle ($\theta$)** | `105.19°` | Half-angle `52.595°` |
| **Central Nanogap ($g$)** | `60 nm` (`0.060 µm`) | Capacitive hot-spot gap with `0.12 µm` tip height |
| **Hole Diameter ($d_{\text{hole}}$)** | `2.00 µm` | Three holes per arm inside the palm region |
| **Array Pitch ($P_x \times P_y$)** | `80.66 µm × 65.88 µm` | Periodic unit cell (`20.05%` metal fill factor) |
| **Substrate & Backing** | `3.0 µm Si + 50 nm Au` | Silicon ($\varepsilon_r = 11.9$, $\sigma = 2.5 \times 10^{-4}\text{ S/m}$) over an Au ground plane |
| **Top Metallization** | Lossy Au ($\sigma = 4.1 \times 10^7\text{ S/m}$) | Evaluated as 2D `ConductingSheet` and 3D `200 nm` `Au_Bulk` |

![SIE 2025 Geometry Verification](results/sie2025_geometry_verified.png)

---

## 2. Broadband Impedance & Return Loss (`1–7 THz`)

Full-wave 3D FDTD simulations with a discrete `500 Ω` lumped port across the `60 nm` gap resolve the broadband multi-band resonance spectrum from `1.0` to `7.0 THz` (`df = 2 GHz`, `3001` frequency points via exact DFT on cached time-domain port waveforms):

- **2D Lossy `ConductingSheet` (single-antenna FDTD, `n = 1.0` air):**
  - **Fundamental Resonance:** `f_0 = 1.56 THz` (`|S_{1,1}| = -19.83 dB`, `Re(Z_{1,1}) = 570.2 Ω`)
  - **Linewidth & Quality Factor:** `FWHM = 112 GHz` (`111.44 GHz` linearly interpolated `-3 dB` bandwidth), corresponding to **`Q ≈ 13.93`**
  - **Higher-Order Modes (`3001`-pt DFT):** `2.670 THz` (`-9.00 dB`), `3.794 THz` (`-9.39 dB`), `4.984 THz` (`-31.92 dB`), and `6.080 THz` (`-19.22 dB`)
- **3D Extruded `200 nm Au_Bulk` + 3D Face Port (`n = 1.0` air):**
  - Accounting for finite `200 nm` metal sidewall capacitance and face-port parasitics shifts the fundamental dip slightly downward to `1.516 THz` (`-8.01 dB`, `Re(Z_{1,1}) = 236.8 Ω`), with upper modes at `2.750 THz` (`-11.22 dB`), `4.222 THz` (`-13.32 dB`), `5.074 THz` (`-9.82 dB`), `5.614 THz` (`-7.91 dB`), `6.196 THz` (`-6.39 dB`), and `6.814 THz` (`-6.92 dB`).

![2D ConductingSheet vs. 3D 200 nm Au_Bulk Comparison](results/sie2025_lossy_2d_vs_3d_200nm_au.png)

---

## 3. Near-Field Confinement & Far-Field Directivity

At the fundamental `1.60 THz` field monitor, the electric field concentrates strongly within the `60 nm` central nanogap and along the finger tips, while the `50 nm` Au ground plane underneath the `3 µm` Si spacer directs radiation into the upper hemisphere:

- **Peak Far-Field Directivity:** `D_max = 5.94 dBi` at broadside ($\theta = 0^\circ$) across both the E-plane ($xz$, $\phi = 0^\circ$) and H-plane ($yz$, $\phi = 90^\circ$).

![Near-Field |E(x,y)| and 3D Far-Field Directivity](results/sie2025_efield_and_farfield_directivity.png)

---

## 4. Bulk Analyte Refractive-Index Sensitivity (`13 µm` Overlayer)

Loading the sensor with a `13 µm` dielectric analyte slab (`n = 1.0, 1.5, 1.9`) produces a monotonic redshift of the fundamental `|S_{1,1}|` dip in 3D FDTD (`openEMS` lossy Au):

| Analyte Refractive Index ($n$) | Fundamental Resonance (`THz`) | Shift $\Delta f$ from Air (`GHz`) |
| :---: | :---: | :---: |
| `1.0` (Air) | `1.560` | `0` |
| `1.5` | `1.505` | `-55` |
| `1.9` | `1.455` | `-105` |

- **Bulk Sensitivity:** **`116.7 GHz/RIU`** across `n = 1.0 → 1.9` in a `13 µm` analyte overlayer.

---

## 5. Folder Contents & Reproduction

### Results
- [`results/sie2025_geometry_verified.png`](results/sie2025_geometry_verified.png) — Unit cell geometry and `60 nm` nanogap zoom (`Tip = 0.12 µm`)
- [`results/sie2025_lossy_2d_vs_3d_200nm_au.png`](results/sie2025_lossy_2d_vs_3d_200nm_au.png) — `1–7 THz` `Re(Z_{1,1})` and `|S_{1,1}|` comparing 2D sheet vs. 3D `200 nm` Au
- [`results/sie2025_efield_and_farfield_directivity.png`](results/sie2025_efield_and_farfield_directivity.png) — `1.60 THz` near-field `log10|E(x,y)|` and far-field directivity (`D_max = 5.94 dBi`)
- [`results/sie2025_summary.json`](results/sie2025_summary.json) — Machine-readable geometry, impedance, `Q`/`FWHM`, directivity, and redshift metrics

### Scripts
- [`scripts/generate_english_figures.py`](scripts/generate_english_figures.py) — Fast post-processor that loads cached local `openEMS` FDTD runs (`run_sie2025_lossy_n10` and `run_s1_sie3d_n10`) and generates all 3 English figures plus `results/sie2025_summary.json`
- [`scripts/sie2025_geometry_and_rcwa.py`](scripts/sie2025_geometry_and_rcwa.py) — Exact Shapely polygon builder (`build_sie2025_unit_cell`) and periodic `torcwa` RCWA benchmark
- [`scripts/sie2025_fullband_and_efield.py`](scripts/sie2025_fullband_and_efield.py) — `1–7 THz` periodic RCWA diffraction, near-field `|E(x,y)|`, and analyte sweep
- [`scripts/sie2025_3d_fdtd.py`](scripts/sie2025_3d_fdtd.py) — `openEMS` 3D FDTD full-wave simulation setup (single-element lumped port + `nf2ff`)
- [`scripts/thesis_3finger_geometry_and_rcwa.py`](scripts/thesis_3finger_geometry_and_rcwa.py) — Baseline 3-finger perforated V-fork comparison geometry and RCWA sweep

To regenerate all figures and `results/sie2025_summary.json` from the cached `openEMS` directories without re-running FDTD:

```bash
python 01_reference_sie2025_sensor/scripts/generate_english_figures.py
```


---

## References

1. M. Scalici, *"Silicon-Integrated Sensing Devices Based on Plasmonic Nanoantennas and Two-Dimensional Field-Effect Transistors,"* Ph.D. Thesis, XXXVIII Ciclo, Università degli Studi di Palermo (2025/2026), [IRIS UniPA: 10447/720943](https://iris.unipa.it/handle/10447/720943).
2. M. Scalici, S. Scarpulla, and P. Livreri, *"A Novel Plasmonic Nanoantenna-Based Sensor With Graphene Tuning for Cancer Biomarker Detection,"* *IEEE Sensors Journal*, vol. 25, no. 16, pp. 30622–30632, Aug. 2025, DOI: [`10.1109/JSEN.2025.3586814`](https://doi.org/10.1109/JSEN.2025.3586814).
3. M. Scalici, S. Scarpulla, and P. Livreri, *"Plasmonic Nanoantennas for Cancer Detection (Paper ID: 25),"* *SIE 2025 LVI Annual Meeting*, Naples, June 23–27, 2025 (Poster).
4. T. Liebig, *openEMS (`v0.37.0`) — Free and Open Electromagnetic Field Solver*, [https://docs.openems.de/](https://docs.openems.de/).
