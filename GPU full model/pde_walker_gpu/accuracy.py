"""Numerical accuracy / resolution planning for the PDE walker simulation.

Given a WalkerParameters instance and a target domain size (in units of
Faraday wavelengths), this module computes:

    Nx        — grid resolution (rounded up to a power of 2 for FFT speed)
    dt        — time step satisfying all CFL constraints AND dividing T_F
                cleanly into an integer number of steps

The selection logic is:

  1. dx is bounded above by the typical contact disc radius
         R_contact_typ = sqrt(2 * PEN_FRAC * R0^2)
     so the pressure footprint always spans at least one grid cell.

  2. dt is bounded above by the strictest of:
       (a) viscous diffusion CFL: dt < dx^2 / (4 * eps * pi^2)
       (b) contact-spring resolution: dt < T_spring / 20
            where T_spring = 2*pi / sqrt(Cv * Omega_D^2)

  3. dt is then rounded so that T_F (in dimensionless units = T_F / tau)
     divides exactly into N integer steps — guarantees clean stroboscopic
     snapshots at the Faraday period.

Usage
-----
    from pde_walker_gpu.parameters import make_parameters
    from pde_walker_gpu.accuracy   import make_plan, print_plan
    p    = make_parameters()
    plan = make_plan(p, Lx_in_lambda_F=8.0)   # 8 wavelengths
    print_plan(plan)
    # then build the grid and run:
    grid = make_grid(p, Nx=plan.Nx, Ny=plan.Nx, Lx=plan.Lx, Ly=plan.Lx)
    result = run_simulation(p, grid, nsteps=..., dt=plan.dt, ...)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Characteristic penetration as a fraction of R0.
# A typical walker contact lands with pen ~ 0.05 * R0; with PEN_FRAC = 0.05
# the contact disc has radius sqrt(2*0.05*R0^2) ~ R0/3, so dx must be smaller.
# Decrease PEN_FRAC to be more conservative (smaller dx, slower runs).
# Increase PEN_FRAC to be less conservative (larger dx, faster but coarser).
PEN_FRAC: float = 0.4

# Safety factor applied to the strictest CFL bound (0 < SAFETY < 1).
# 0.5 means the final dt is half the largest stable value — gives margin for
# nonlinear transients without ringing.
DT_SAFETY: float = 1

# Minimum integer steps per contact-spring oscillation.
STEPS_PER_SPRING: int = 20


@dataclass(frozen=True)
class ResolutionPlan:
    """Auto-computed grid and time-step plan.

    Attributes
    ----------
    Nx, Ny : int
        Grid resolution (always a power of 2).
    Lx, Ly : float
        Domain size in dimensionless length units.
    dx, dy : float
        Grid spacing in dimensionless length units.
    dt : float
        Time step in dimensionless time units.
    steps_per_T_F : int
        Number of integration steps that cover one Faraday period.
    R_contact_typical : float
        Typical contact disc radius — the resolution target.
    cells_per_R_contact : float
        How many grid cells span one R_contact_typical (>1 is well resolved).
    dt_visc, dt_spring : float
        The individual CFL bounds (for diagnostics).
    binding_constraint : str
        Which constraint set dt: 'viscous' or 'spring'.
    """
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    dx: float
    dy: float
    dt: float
    steps_per_T_F: int
    R_contact_typical: float
    cells_per_R_contact: float
    dt_visc: float
    dt_spring: float
    binding_constraint: str


def make_plan(
    params,
    *,
    Lx_in_lambda_F: float = 16.0,
    Ly_in_lambda_F: float | None = None,
    Nx_max: int = 4096,
) -> ResolutionPlan:
    """Compute Nx and dt for a given domain size.

    Parameters
    ----------
    params : WalkerParameters
    Lx_in_lambda_F : float
        Domain length in units of the Faraday wavelength.  For the
        lambda_F/T_F scaling the dimensionless lambda_F = 1, so this is
        also the dimensionless Lx.  For other scalings it is rescaled
        automatically.
    Ly_in_lambda_F : float or None
        Same for y.  Defaults to Lx_in_lambda_F.
    Nx_max : int
        Hard cap on grid resolution (prevents accidentally requesting
        16k x 16k grids).
    """
    if Ly_in_lambda_F is None:
        Ly_in_lambda_F = Lx_in_lambda_F

    # Domain size in dimensionless length units (lambda_F is the natural unit)
    # In the current scaling, dimensionless lambda_F = lambda_F / L.
    lambda_F_nd = params.lambda_F / params.L
    Lx = Lx_in_lambda_F * lambda_F_nd
    Ly = Ly_in_lambda_F * lambda_F_nd

    # Smallest physical scale to resolve: typical contact disc radius
    R_contact_typical = np.sqrt(2.0 * PEN_FRAC * params.R0**2)

    # Pick Nx: smallest power of 2 such that dx <= R_contact_typical.
    Nx_raw = int(np.ceil(Lx / R_contact_typical))
    Nx = 1 << int(np.ceil(np.log2(max(Nx_raw, 1))))
    Nx = min(Nx, Nx_max)
    Ny = 1 << int(np.ceil(np.log2(max(int(np.ceil(Ly / R_contact_typical)), 1))))
    Ny = min(Ny, Nx_max)

    dx = Lx / Nx
    dy = Ly / Ny

    cells_per_R_contact = R_contact_typical / dx

    # --- dt constraints ---
    # (a) Viscous CFL (RK4 + spectral diffusion).  Conservative form.
    dt_visc = dx**2 / (4.0 * (1/params.Re) * np.pi**2)

    # (b) Contact-spring period — need ~STEPS_PER_SPRING per oscillation
    spring_freq_sq = params.Cv
    T_spring = 2 * np.pi / np.sqrt(spring_freq_sq)
    dt_spring = T_spring / STEPS_PER_SPRING

    # Apply safety factor and pick the strictest bound
    dt_visc_safe   = DT_SAFETY * dt_visc
    dt_spring_safe = DT_SAFETY * dt_spring
    dt_max = min(dt_visc_safe, dt_spring_safe)
    binding = "viscous" if dt_visc_safe <= dt_spring_safe else "spring"

    # Round so T_F divides into an integer number of steps
    T_F_nd = params.T_F / params.tau   # = 1 in lambda_F/T_F scaling
    steps_per_T_F = int(np.ceil(T_F_nd / dt_max))
    dt = T_F_nd / steps_per_T_F

    return ResolutionPlan(
        Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly,
        dx=dx, dy=dy, dt=dt,
        steps_per_T_F=steps_per_T_F,
        R_contact_typical=R_contact_typical,
        cells_per_R_contact=cells_per_R_contact,
        dt_visc=dt_visc, dt_spring=dt_spring,
        binding_constraint=binding,
    )


def print_plan(plan: ResolutionPlan, params=None) -> None:
    """Print a human-readable summary of the resolution plan."""
    print("=" * 58)
    print("  Numerical Resolution Plan")
    print("=" * 58)
    print(f"  Grid                    : {plan.Nx} x {plan.Ny}")
    print(f"  Domain (n.d.)           : Lx = {plan.Lx:.3f}, Ly = {plan.Ly:.3f}")
    if params is not None:
        Lx_mm = plan.Lx * params.L * 1000
        print(f"  Domain (mm)             : {Lx_mm:.2f} x {Lx_mm:.2f}")
        print(f"  Domain (lambda_F)       : {plan.Lx / (params.lambda_F/params.L):.2f}"
              f" x {plan.Ly / (params.lambda_F/params.L):.2f}")
    print(f"  dx                      : {plan.dx:.5f}")
    print(f"  R_contact typical       : {plan.R_contact_typical:.5f}")
    print(f"  cells / R_contact       : {plan.cells_per_R_contact:.2f}")
    print(f"  dt                      : {plan.dt:.5f}")
    print(f"  steps per T_F           : {plan.steps_per_T_F}")
    print(f"  CFL viscous limit       : dt < {plan.dt_visc:.5f}  "
          f"(using {plan.dt/plan.dt_visc:.1%})")
    print(f"  CFL spring  limit       : dt < {plan.dt_spring:.5f}  "
          f"(using {plan.dt/plan.dt_spring:.1%})")
    print(f"  Binding constraint      : {plan.binding_constraint}")
    if plan.cells_per_R_contact < 1.0:
        print()
        print("  WARNING: contact disc spans less than one grid cell.")
        print("  Consider increasing Lx_in_lambda_F is not the issue —")
        print("  this is a fundamental physical resolution problem.")
    print("=" * 58)
