"""Physical constants and dimensionless parameters — generalised scaling.

Non-dimensionalisation uses three reference scales:
    L    — length scale   (default: lambda_F, the Faraday wavelength)
    tau  — time scale      (default: T_F, the Faraday period)

To switch non-dimensionalisation, change only ``L`` and ``tau`` in
``make_parameters`` (see the SCALING block).  Every dimensionless group
below is written purely in terms of L, tau — nothing else — so the
rest of the code is unaffected by the choice of scaling.

This file implements the Model 2.0 droplet dynamics:
  - vertical/horizontal dynamics use the non-resonant spring-damper
    contact force F_N (Heaviside-gated), not the old lubrication model
  - Dv, Cv, Dh are the dimensionless damping/spring constants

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
    """All physical and dimensionless parameters (generalised scaling)."""

    # -- SI --
    viscosity: float
    surf_tension: float
    density: float
    gravity: float
    dynamic_visc_air: float
    omega_s: float
    omega_F: float
    flux: float
    phase_vel: float
    droplet_radius: float
    droplet_mass: float
    depth_max: float
    depth_min: float
    depth_amplitude: float
    omega_D: float            # SI droplet natural frequency sqrt(sigma/(rho R^3))

    # -- Non-dimensionalisation scales --
    L: float                  # length scale  [m]   (default lambda_F)
    tau: float                # time scale    [s]   (default T_F)

    # convenience aliases
    lambda_F: float           # Faraday wavelength [m]
    T_F: float                # Faraday period [s]
    Ts: float                 # bath-shaking period [s]

    # -- Dimensionless groups --
    G: float        # dimensionless gravity
    Omega0: float   # dimensionless shaking frequency
    We: float       # Weber number
    Re: float       # Reynolds number
    FLUX: float     # dimensionless flux
    cphase: float   # dimensionless phase velocity
    M: float        # dimensionless droplet mass
    R0: float       # dimensionless droplet radius
    d0: float       # dimensionless max bath depth
    A: float        # dimensionless depth amplitude
    C_air: float    # air drag coefficient 
    Dv: float       # vertical damping constant  
    Cv: float       # vertical spring constant   
    Dh: float       # horizontal damping constant

    # -- Derived --
    k_F: float      # Faraday wavenumber (dimensional, rad/m)
    Gamma_F: float  # Faraday threshold (dimensionless, Gamma/g)
    Gammag: float   # actual driving amplitude = gamma_ratio * Gamma_F
    gamma_ratio: float
    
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
    omega_F: float = 80 * np.pi,
    phase_vel: float = 0.19,
    droplet_radius: float = 0.3e-3,
    depth_max: float = 10e-3,
    depth_min: float = 3e-3,
    depth_amplitude: float = 0.0,
    flux: float = 0.0,
    gamma_ratio: float = 0.95,
    # Bauyrzhan's equation constants
    Dv: float = 0.48,
    Cv: float = 0.59,
    Dh: float = 0.17,
) -> WalkerParameters:
    """Build parameters using the generalised L / tau scaling.

    To change non-dimensionalisation, edit only the SCALING block below.
    """

    # ---- Faraday wavenumber / threshold (always computed in SI) ----
    k_F, Gamma_F = _compute_faraday_threshold(
        depth_max, gravity, surf_tension, density, viscosity, omega_s
    )
    lambda_F = 2 * np.pi / k_F
    T_F      = 2 * np.pi / omega_F
    Ts       = 2 * np.pi / omega_s

    # =====================================================================
    # SCALING BLOCK — change only these two lines to switch scaling.
    # =====================================================================
    L   = lambda_F
    tau = T_F
    # =====================================================================

    # ---- Equation constants ----
    omega_D         = np.sqrt(surf_tension / (density * droplet_radius**3))
    C_air           = 9.0 * dynamic_visc_air / (2.0 * density * droplet_radius**2) 
    droplet_mass    = (4.0 / 3.0) * np.pi * droplet_radius**3 * density
    
    # ---- Rescaled parameters ----
    R0      = droplet_radius / L
    M       = droplet_mass / (density * L**3)
    d0      = depth_max / L
    A_nd    = depth_amplitude / L
    FLUX    = flux * (tau / L**2)
    cphase  = phase_vel * (tau / L)
    
    # ---- Dimensionless groups ----
    G       = gravity * (tau**2 / L)
    Omega0  = omega_s * tau
    We      = (density / surf_tension) * (L**3 / tau**2)
    Re      = (L**2 / tau) / viscosity
    
    # ---- Rescaled constants ----
    Dv_scaled = Dv * omega_D * tau
    Cv_scaled = Cv * omega_D**2 * tau**2
    C_air = C_air * tau

    # ---- Dimensionless parameters ----
    Gammag = gamma_ratio * Gamma_F

    return WalkerParameters(
        viscosity=viscosity, surf_tension=surf_tension, density=density,
        gravity=gravity, dynamic_visc_air=dynamic_visc_air, omega_s=omega_s,
        omega_F=omega_F, flux=flux, phase_vel=phase_vel,
        droplet_radius=droplet_radius, droplet_mass=droplet_mass,
        depth_max=depth_max, depth_min=depth_min, depth_amplitude=depth_amplitude, 
        omega_D=omega_D, L=L, tau=tau, lambda_F=lambda_F, T_F=T_F,
        Ts=Ts, We=We, Re=Re, G=G, FLUX=FLUX, cphase=cphase, Omega0=Omega0,
        M=M, R0=R0, d0=d0, A=A_nd,
        C_air=C_air, Dv=Dv_scaled, Cv=Cv_scaled, Dh=Dh,
        k_F=k_F, Gamma_F=Gamma_F, Gammag=Gammag,
        gamma_ratio=gamma_ratio,
    )


def _compute_faraday_threshold(
    depth_max, gravity, surf_tension, density, viscosity, omega_s,
    k_min=100.0, k_max=2000.0, n_points=4000,
):
    """Return (k_F, Gamma_F).

    k_F   — exact root of omega(k) = omega_s/2  (rad/m, dimensional).
    Gamma_F — minimum of Mathieu stability boundary = peak accel / g.
    """

    def omega_k_si(k):
        return np.sqrt(
            abs(k) * np.tanh(abs(k) * depth_max)
            * (gravity + surf_tension / density * k ** 2)
        )

    k_F = brentq(lambda k: omega_k_si(k) - omega_s / 2, k_min, k_max)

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
    print("  Walker Parameters  ")
    print("=" * 58)
    print(f"  Length scale L           = {p.L*1e3:.4f} mm")
    print(f"  Time scale tau           = {p.tau*1e3:.4f} ms")
    print(f"  Faraday wavelength lam_F = {p.lambda_F*1e3:.4f} mm")
    print(f"  Faraday period T_F       = {p.T_F*1e3:.4f} ms")
    print(f"  k_F (SI)                 = {p.k_F:.2f} rad/m")
    print(f"  Natural freq omega_D     = {p.omega_D:.2f} rad/s")
    print(f"  Faraday threshold Gam_F  = {p.Gamma_F:.4f}")
    print(f"  Driving ratio            = {p.gamma_ratio:.3f}  "
          f"(Gammag = {p.Gammag:.4f})")
    print(f"  Re                       = {p.Re:.5f}")
    print(f"  We                       = {p.We:.5f}")
    print(f"  G                        = {p.G:.5f}")
    print(f"  Omega0 (n.d.)            = {p.Omega0:.5f}")
    print(f"  cphase (n.d.)            = {p.cphase:.5f}")
    print(f"  R0 (n.d.)                = {p.R0:.5f}")
    print(f"  d0 (n.d.)                = {p.d0:.5f}")
    print(f"  C_air (n.d.)             = {p.C_air:.6f}")
    print(f"  Dv, Cv, Dh (scaled)      = {p.Dv:.4f}, {p.Cv:.4f}, {p.Dh:.4f}")
    print(f"  FLUX (n.d.)              = {p.FLUX:.5f}")
    print("=" * 58)
