"""Physical constants and dimensionless parameters — original notebook scaling.

Non-dimensionalisation uses:
  length scale : capillary_length = sqrt(sigma / (rho * g))
  time scale   : Ts = 2*pi / omega_s   (bath-shaking period)
  mass scale   : M0 = rho * capillary_length^3

This is the scaling used in the original GPU notebook and matches the
equations in solver.py exactly.  Do not mix with the lambda_F/T_F
scaling used in pde_walker (CPU).

Usage
-----
    from pde_walker_gpu.parameters import make_parameters
    p = make_parameters()
    p = make_parameters(gamma_ratio=0.92, flux=-0.001)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class WalkerParameters:
    """All physical and dimensionless parameters (capillary-length scaling)."""

    # -- SI --
    viscosity: float
    surf_tension: float
    density: float
    gravity: float
    dynamic_visc_air: float
    omega_s: float
    phase_vel: float
    droplet_radius: float
    droplet_mass: float
    depth_max: float
    depth_min: float
    depth_diff: float

    # -- Non-dimensionalisation scales --
    capillary_length: float   # sqrt(sigma / rho g)  [m]
    M0: float                 # rho * l_cap^3         [kg]
    Ts: float                 # 2*pi / omega_s        [s]

    # -- Dimensionless groups --
    Bo: float       # Bond number
    eps: float      # 1/Re
    G: float        # dimensionless gravity
    Rho: float      # dimensionless density  (= 1)
    Sigma: float    # dimensionless surface tension
    Mu: float       # dimensionless air viscosity
    FLUX: float     # dimensionless flux
    cphase: float   # dimensionless phase velocity
    Omega0: float   # dimensionless shaking frequency  (= 2*pi)
    M: float        # dimensionless droplet mass
    R0: float       # dimensionless droplet radius
    d0: float       # dimensionless max bath depth
    A: float        # dimensionless depth amplitude
    C_air: float    # air drag coefficient
    alpha: float    # lubrication constant
    beta: float     # lubrication constant
    c1: float
    c2: float
    c3: float
    c4: float

    # -- Derived --
    T_F: float      # dimensionless Faraday period = 4*pi / Omega0
    k_F: float      # Faraday wavenumber (dimensional, rad/m)
    Gamma_F: float  # Faraday threshold (dimensionless, Gamma/g)
    Gammag: float   # actual driving amplitude = gamma_ratio * Gamma_F
    gamma_ratio: float
    N_max: float

    def to_dict(self) -> dict:
        return asdict(self)


def make_parameters(
    *,
    viscosity: float = 20e-6,
    surf_tension: float = 0.0206,
    density: float = 949.0,
    gravity: float = 9.81,
    dynamic_visc_air: float = 1.84e-5,
    omega_s: float = 80 * 2 * np.pi,
    phase_vel: float = 0.19,
    droplet_radius: float = 0.3e-3,
    depth_max: float = 10e-3,
    depth_min: float = 3e-3,
    depth_amplitude: float = 0.0,
    flux: float = 0.0,
    gamma_ratio: float = 0.95,
    c1: float = 0.7,
    c2: float = 8.0,
    c3: float = 0.7,
    c4: float = 0.13,
) -> WalkerParameters:
    """Build parameters using capillary-length / shaking-period scaling."""

    # ---- scales ----
    capillary_length = np.sqrt(surf_tension / (density * gravity))
    M0 = density * capillary_length ** 3
    Ts = 2 * np.pi / omega_s

    # ---- dimensionless groups (original notebook) ----
    Bo     = (surf_tension * Ts ** 2) / M0
    eps    = (viscosity    * Ts) / capillary_length ** 2
    G      = (gravity      * Ts ** 2) / capillary_length
    Rho    = (density      * capillary_length ** 3) / M0
    Sigma  = (surf_tension * Ts ** 2) / M0
    Mu     = (dynamic_visc_air * capillary_length * Ts) / M0
    FLUX   = flux / (Ts / capillary_length ** 2) if flux != 0 else 0.0
    cphase = (phase_vel * Ts) / capillary_length
    Omega0 = omega_s * Ts                          # = 2*pi

    droplet_mass = (4 / 3) * np.pi * droplet_radius ** 3 * density
    M    = droplet_mass / M0
    R0   = droplet_radius / capillary_length
    d0   = depth_max / capillary_length
    A_nd = depth_amplitude / capillary_length

    C_air = 6 * np.pi * R0 * Mu
    alpha = np.pi * eps * Rho * R0 * c2
    beta  = 2 * np.pi * Sigma
    T_F   = 4 * np.pi / Omega0
    N_max = 100 * M * G

    # ---- Faraday wavenumber (exact) and threshold (Mathieu sweep) ----
    k_F, Gamma_F = _compute_faraday_threshold(
        depth_max, gravity, surf_tension, density, viscosity, omega_s
    )
    Gammag = gamma_ratio * Gamma_F

    return WalkerParameters(
        viscosity=viscosity, surf_tension=surf_tension, density=density,
        gravity=gravity, dynamic_visc_air=dynamic_visc_air, omega_s=omega_s,
        phase_vel=phase_vel, droplet_radius=droplet_radius,
        droplet_mass=droplet_mass, depth_max=depth_max, depth_min=depth_min,
        depth_diff=depth_max - depth_min,
        capillary_length=capillary_length, M0=M0, Ts=Ts,
        Bo=Bo, eps=eps, G=G, Rho=Rho, Sigma=Sigma, Mu=Mu,
        FLUX=FLUX, cphase=cphase, Omega0=Omega0,
        M=M, R0=R0, d0=d0, A=A_nd,
        C_air=C_air, alpha=alpha, beta=beta,
        c1=c1, c2=c2, c3=c3, c4=c4,
        T_F=T_F, k_F=k_F, Gamma_F=Gamma_F, Gammag=Gammag,
        gamma_ratio=gamma_ratio, N_max=N_max,
    )


def _compute_faraday_threshold(
    depth_max, gravity, surf_tension, density, viscosity, omega_s,
    k_min=100.0, k_max=2000.0, n_points=4000,
):
    """Return (k_F, Gamma_F).

    k_F   — exact root of omega(k) = omega_s/2  (rad/m, dimensional).
    Gamma_F — minimum of Mathieu stability boundary = peak accel / g
              (dimensionless).  Occurs at a slightly different critical
              wavenumber than k_F, as seen experimentally.
    """

    def omega_k_si(k):
        return np.sqrt(
            abs(k) * np.tanh(abs(k) * depth_max)
            * (gravity + surf_tension / density * k ** 2)
        )

    # Exact k_F
    k_F = brentq(lambda k: omega_k_si(k) - omega_s / 2, k_min, k_max)

    # Mathieu sweep for Gamma_F  (no /gravity — result is Gamma/g)
    def gamma_f(k):
        omega   = omega_k_si(k)
        omega_g = np.sqrt(abs(k) * gravity)
        xi      = 2 * viscosity * k ** 2
        return (2 / omega_g ** 2) * np.sqrt(
            (omega ** 2 + xi ** 2 - 0.25 * omega_s ** 2) ** 2
            + omega_s ** 2 * xi ** 2
        )

    ks = np.concatenate([
        np.linspace(-k_max, -k_min, n_points),
        np.linspace( k_min,  k_max, n_points),
    ])
    Gamma_F = float(np.min([gamma_f(k) for k in ks]))

    return float(k_F), float(Gamma_F)


def print_parameters(p: WalkerParameters) -> None:
    """Print a human-readable summary."""
    print("=" * 58)
    print("  Walker Parameters  (capillary-length / Ts scaling)")
    print("=" * 58)
    print(f"  Capillary length         = {p.capillary_length*1e3:.4f} mm")
    print(f"  Shaking period Ts        = {p.Ts*1e3:.4f} ms")
    print(f"  Faraday period T_F       = {p.T_F:.4f} (dimless)")
    print(f"  k_F (SI)                 = {p.k_F:.2f} rad/m")
    print(f"  Faraday threshold Gam_F  = {p.Gamma_F:.4f}")
    print(f"  Driving ratio            = {p.gamma_ratio:.3f}  "
          f"(Gammag = {p.Gammag:.4f})")
    print(f"  eps (1/Re)               = {p.eps:.5f}")
    print(f"  Bo                       = {p.Bo:.5f}")
    print(f"  G                        = {p.G:.5f}")
    print(f"  Omega0 (= 2*pi)          = {p.Omega0:.5f}")
    print(f"  cphase                   = {p.cphase:.5f}")
    print(f"  R0                       = {p.R0:.5f}")
    print(f"  d0                       = {p.d0:.5f}")
    print(f"  C_air                    = {p.C_air:.5f}")
    print(f"  FLUX                     = {p.FLUX:.5f}")
    print("=" * 58)
