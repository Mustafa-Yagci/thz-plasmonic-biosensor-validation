"""Verified analytical EM physics, geometry check, and THz-TDS utilities."""

import argparse
import numpy as np

C0 = 299792458.0  # m/s
EPS0 = 8.8541878128e-12  # F/m
E_CHARGE = 1.602176634e-19  # C
HBAR = 1.054571817e-34  # J*s
KB = 1.380649e-23  # J/K


def rayleigh_wood_thz(period_um: float, n_sub: float) -> float:
    """Return lowest-order substrate Rayleigh-Wood diffraction cutoff in THz."""
    period_m = period_um * 1e-6
    return (C0 / (n_sub * period_m)) * 1e-12


def fabry_perot_echo(thickness_um: float, n_sub: float) -> tuple[float, float]:
    """Return (round-trip echo delay in ps, FSR in GHz)."""
    h_m = thickness_um * 1e-6
    dt_ps = (2.0 * n_sub * h_m / C0) * 1e12
    fsr_ghz = 1e3 / dt_ps
    return dt_ps, fsr_ghz


def drude_gold_eps(freq_thz: np.ndarray, fp_thz: float = 2175.0, gamma_thz: float = 6.5) -> np.ndarray:
    """Compute Drude complex relative permittivity for Au at THz frequencies."""
    f = np.asarray(freq_thz, dtype=float)
    return 1.0 - (fp_thz ** 2) / (f * (f + 1j * gamma_thz))


def graphene_kubo_sigma(freq_thz: np.ndarray, mu_ev: float = 0.2, tau_ps: float = 0.5, temp_k: float = 300.0) -> np.ndarray:
    """Compute intraband Kubo surface conductivity (S) of monolayer graphene in THz."""
    omega = 2.0 * np.pi * np.asarray(freq_thz, dtype=float) * 1e12
    gamma = 1.0 / (tau_ps * 1e-12)
    mu_j = mu_ev * E_CHARGE
    pref = (E_CHARGE ** 2) * KB * temp_k / (np.pi * (HBAR ** 2))
    term = (mu_j / (KB * temp_k)) + 2.0 * np.log(np.exp(-mu_j / (KB * temp_k)) + 1.0)
    return 1j * pref * term / (omega + 1j * gamma)


def window_and_fft_thz_tds(t_ps: np.ndarray, e_ref: np.ndarray, e_sam: np.ndarray, cutoff_ps: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply smooth time-domain window before Fabry-Perot echo and return (freq_thz, T_power)."""
    t = np.asarray(t_ps, dtype=float)
    mask = t <= cutoff_ps
    dt_s = np.mean(np.diff(t)) * 1e-12
    w = np.ones_like(t)
    taper = (t > cutoff_ps - 1.0) & (t <= cutoff_ps)
    if np.any(taper):
        w[taper] = 0.5 * (1.0 + np.cos(np.pi * (t[taper] - (cutoff_ps - 1.0))))
    w[~mask] = 0.0
    spec_ref = np.fft.rfft(e_ref * w)
    spec_sam = np.fft.rfft(e_sam * w)
    freq_thz = np.fft.rfftfreq(len(t), d=dt_s) * 1e-12
    t_pow = np.abs(spec_sam / np.where(np.abs(spec_ref) > 1e-15, spec_ref, 1e-15)) ** 2
    return freq_thz, t_pow


def main():
    parser = argparse.ArgumentParser(description="THz Plasmonic Antenna Physics Checker")
    parser.add_argument("--period-um", type=float, default=44.0)
    parser.add_argument("--n-sub", type=float, default=1.952)
    parser.add_argument("--thickness-um", type=float, default=500.0)
    args = parser.parse_args()

    fw = rayleigh_wood_thz(args.period_um, args.n_sub)
    dt_ps, fsr_ghz = fabry_perot_echo(args.thickness_um, args.n_sub)
    eps_15 = drude_gold_eps(np.array([1.5]))[0]
    sig_g = graphene_kubo_sigma(np.array([1.5]), mu_ev=0.4)[0]
    print(f"Rayleigh-Wood Cutoff (P={args.period_um} um, n={args.n_sub}): {fw:.2f} THz")
    print(f"Fabry-Perot Echo (h={args.thickness_um} um): dt={dt_ps:.2f} ps, FSR={fsr_ghz:.1f} GHz")
    print(f"Drude Au @ 1.5 THz: eps = {eps_15.real:.1f} + j{eps_15.imag:.1f}")
    print(f"Kubo Graphene (mu=0.4 eV) @ 1.5 THz: sigma = {sig_g.real*1e3:.3f} + j{sig_g.imag*1e3:.3f} mS")


if __name__ == "__main__":
    main()
