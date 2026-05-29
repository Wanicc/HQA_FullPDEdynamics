"""Configuration objects for the non-resonant model."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np


@dataclass
class PhysicsConfig:
    rho_o: float = 949.0
    rho_a: float = 1.2
    sigma: float = 20.6e-3
    g: float = 9.81
    mu_a: float = 1.84e-5
    mu_o: float = 0.019


@dataclass
class ForcingConfig:
    freq: float = 80.0
    Gammaf: float = 4.228


@dataclass
class ModelConfig:
    D: float = 0.48
    C: float = 0.59
    Ch: float = 0.17
    nbounces_multiplier: int = 3


@dataclass
class Controls:
    gamma_ratio: float = 0.99
    Omega: float = 0.95
    alpha: float = 0.0


@dataclass
class TimeConfig:
    tmax: float = 1000.0
    dt_over_tauf: float = 0.005


@dataclass
class SolverConfig:
    rel_tol: float = 1e-10
    abs_tol: float = 1e-8
    max_segments: int = 200000


@dataclass
class WaveConfig:
    compute_h: bool = False
    spatial_damping: bool = False
    xplot_range_lambda: tuple[float, float] = (-4.0, 4.0)
    xplot_points: int = 101


@dataclass
class InitialConfig:
    randomize: bool = True
    x0_range_lambda: tuple[float, float] = (-0.5, 0.5)
    u0_range: tuple[float, float] = (-5e-3, 5e-3)
    fixed_x0: float = 0.0
    fixed_u0: float = 0.0
    fixed_z0: float = 1.0
    fixed_w0: float = 0.0
    fixed_t0: float = 0.0


@dataclass
class OutputConfig:
    run_root: str = "runs"
    save_full_traces: bool = True


@dataclass
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    forcing: ForcingConfig = field(default_factory=ForcingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    controls: Controls = field(default_factory=Controls)
    time: TimeConfig = field(default_factory=TimeConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    wave: WaveConfig = field(default_factory=WaveConfig)
    initial: InitialConfig = field(default_factory=InitialConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def default_config() -> Config:
    """Return a new default configuration."""

    return Config()


def apply_controls(cfg: Config, controls: Controls | Mapping[str, float] | None = None) -> Config:
    """Return a copy of ``cfg`` with validated control overrides applied."""

    cfg_local = deepcopy(cfg)
    if controls is None:
        _validate_controls(cfg_local.controls)
        return cfg_local

    if isinstance(controls, Controls):
        updates = {
            "gamma_ratio": controls.gamma_ratio,
            "Omega": controls.Omega,
            "alpha": controls.alpha,
        }
    else:
        updates = dict(controls)

    current = cfg_local.controls
    cfg_local.controls = replace(
        current,
        gamma_ratio=_select_control(updates, "gamma_ratio", current.gamma_ratio),
        Omega=_select_control(updates, "Omega", current.Omega),
        alpha=_select_control(updates, "alpha", current.alpha),
    )
    _validate_controls(cfg_local.controls)
    return cfg_local


def _select_control(updates: Mapping[str, float], name: str, default: float) -> float:
    value = updates.get(name, default)
    if value is None:
        return default
    return float(value)


def _validate_controls(controls: Controls) -> None:
    if not np.isfinite(controls.gamma_ratio):
        raise ValueError("controls.gamma_ratio must be a finite scalar.")
    if controls.gamma_ratio <= 0 or controls.gamma_ratio >= 1:
        raise ValueError("controls.gamma_ratio must satisfy 0 < gamma_ratio < 1.")

    if not np.isfinite(controls.Omega) or controls.Omega <= 0:
        raise ValueError("controls.Omega must be a positive finite scalar.")

    if not np.isfinite(controls.alpha):
        raise ValueError("controls.alpha must be a finite scalar.")
