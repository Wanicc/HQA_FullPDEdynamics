"""Derived parameter construction for the non-resonant model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config, apply_controls


@dataclass
class Params:
    D: float
    C: float
    Bo: float
    Omega: float
    Gamma: float
    Ch: float
    Oha: float
    Me: float
    tauf: float
    kf: float
    xi: float
    beta1: float
    epsilon: float
    alpha: float
    Ohe: float
    kc: float
    taud: float
    lambda_: float
    Nbounces: int
    xplotlist: np.ndarray
    wave_spatial_damping: bool
    rho_o: float
    sigma: float
    g: float
    freq: float
    Gammaf: float
    gamma_ratio: float
    Omega_control: float
    R: float
    omega_d: float
    tpvec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    xpvec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    zpvec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    A: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def lambda_value(self) -> float:
        """Alias for callers that prefer a non-keyword-style name."""

        return self.lambda_


def build_params(cfg: Config) -> Params:
    """Build derived parameters from a configuration."""

    cfg = apply_controls(cfg, cfg.controls)

    rho_o = cfg.physics.rho_o
    sigma = cfg.physics.sigma
    g = cfg.physics.g
    mu_a = cfg.physics.mu_a
    mu_o = cfg.physics.mu_o

    freq = cfg.forcing.freq
    Gammaf = cfg.forcing.Gammaf
    gamma_ratio = cfg.controls.gamma_ratio
    Omega_control = cfg.controls.Omega
    alpha = cfg.controls.alpha

    if freq <= 0 or not np.isfinite(freq):
        raise ValueError("cfg.forcing.freq must be a positive finite scalar.")
    if Gammaf <= 0 or not np.isfinite(Gammaf):
        raise ValueError("cfg.forcing.Gammaf must be a positive finite scalar.")

    R = (Omega_control / 2 / np.pi / freq * np.sqrt(sigma / rho_o)) ** (2 / 3)
    omega_d = np.sqrt(sigma / (rho_o * R**3))
    Omega = 2 * np.pi * freq / omega_d

    Oha = mu_a / np.sqrt(sigma * rho_o * R)
    Oh = mu_o / np.sqrt(sigma * rho_o * R)
    Bo = rho_o * g * R**2 / sigma

    kf = dispersion_relation(Bo, Omega)
    a = a_calculator(Oh, kf, Bo)
    m = effective_viscosity_multiplier(a)
    Ohe = Oh * m

    kc = kf * (1 - (Ohe * Omega * kf / (3 * kf**2 + Bo)) ** 2)
    taud = 1 / (Ohe * kc**2)
    tauf = 4 * np.pi / Omega
    lambda_ = 2 * np.pi / kf

    Gamma = gamma_ratio * Gammaf
    Me = taud / (tauf * (1 - Gamma / Gammaf))
    epsilon = (kf * Omega * Ohe) / (3 * kf**2 + Bo)
    xi = np.sqrt(2 * epsilon**2 / (kf**2 * Ohe * tauf * Me * (1 + 2 * epsilon**2)))
    beta1 = Ohe / (2 * epsilon**2) * (1 + 2 * epsilon**2)

    Nbounces = int(max(1, cfg.model.nbounces_multiplier * np.round(Me)))
    xplotlist = np.linspace(
        cfg.wave.xplot_range_lambda[0] * lambda_,
        cfg.wave.xplot_range_lambda[1] * lambda_,
        cfg.wave.xplot_points,
    )

    return Params(
        D=cfg.model.D,
        C=cfg.model.C,
        Bo=float(Bo),
        Omega=float(Omega),
        Gamma=float(Gamma),
        Ch=cfg.model.Ch,
        Oha=float(Oha),
        Me=float(Me),
        tauf=float(tauf),
        kf=float(kf),
        xi=float(xi),
        beta1=float(beta1),
        epsilon=float(epsilon),
        alpha=float(alpha),
        Ohe=float(Ohe),
        kc=float(kc),
        taud=float(taud),
        lambda_=float(lambda_),
        Nbounces=Nbounces,
        xplotlist=xplotlist,
        wave_spatial_damping=bool(cfg.wave.spatial_damping),
        rho_o=float(rho_o),
        sigma=float(sigma),
        g=float(g),
        freq=float(freq),
        Gammaf=float(Gammaf),
        gamma_ratio=float(gamma_ratio),
        Omega_control=float(Omega_control),
        R=float(R),
        omega_d=float(omega_d),
    )


def dispersion_relation(Bo: float, Omega: float) -> float:
    """Dispersion relation helper translated from ``nr_funct_dispersion``."""

    return 0.5 * (
        -(
            (2.7734450974025386 * Bo)
            / (9 * Omega**2 + 1.7320508075688772 * np.sqrt(64 * Bo**3 + 27 * Omega**4))
            ** (1 / 3)
        )
        + 0.4807498567691361
        * (9 * Omega**2 + 1.7320508075688772 * np.sqrt(64 * Bo**3 + 27 * Omega**4))
        ** (1 / 3)
    )


def a_calculator(Oh: float, kf: float, Bo: float) -> float:
    """Return ``a`` as defined in MolacekBush2013b (A21)."""

    return Oh * kf ** (3 / 2) / (Bo + kf**2) ** (1 / 2)


def effective_viscosity_multiplier(a: float) -> float:
    """Effective Ohnesorge multiplier translated from MATLAB roots logic."""

    p = np.array([1, 8 * a, 2 + 24 * a**2, 8 * a + 16 * a**3, 1 + 8 * a**2], dtype=float)
    roots = np.roots(p)
    ordered = roots[np.argsort(roots.real)[::-1]]
    two_largest = ordered[:2]
    m = -(1 / two_largest[0] + 1 / two_largest[1]) / (2 * a)
    return float(np.real_if_close(m))
