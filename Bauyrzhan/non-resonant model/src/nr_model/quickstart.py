"""Convenience helpers for running common non-resonant model simulations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from .config import Config, Controls, default_config
from .simulation import RunResult, run_single


@dataclass(frozen=True)
class SimulationPreset:
    """Named set of user-facing simulation inputs."""

    label: str
    title: str
    frequency_hz: float
    omega: float
    gamma_ratio: float
    alpha: float = 0.0
    seed: int = 1
    tmax: float = 600.0
    description: str = ""

    @property
    def controls(self) -> Controls:
        return Controls(gamma_ratio=self.gamma_ratio, Omega=self.omega, alpha=self.alpha)


PAPER_CASES: dict[str, SimulationPreset] = {
    "A": SimulationPreset(
        label="A",
        title="Near-onset resonant walker",
        frequency_hz=70.0,
        omega=0.8,
        gamma_ratio=0.98,
        seed=1,
        tmax=500.0,
        description="Fig. 4 parameter point: swaying start-up followed by walking-state selection.",
    ),
    "B": SimulationPreset(
        label="B",
        title="Mixed-state walker",
        frequency_hz=70.0,
        omega=0.7,
        gamma_ratio=0.99,
        seed=1,
        tmax=700.0,
        description="Fig. 5 parameter point: periodic speed and phase modulation.",
    ),
    "C": SimulationPreset(
        label="C",
        title="Intermittent walker",
        frequency_hz=80.0,
        omega=0.95,
        gamma_ratio=0.99,
        seed=7,
        tmax=800.0,
        description="Figs. 6-7 simulation point: chaotic vertical motion and near-zero mean speed.",
    ),
    "D": SimulationPreset(
        label="D",
        title="Chaotic walker with drift",
        frequency_hz=80.0,
        omega=0.6,
        gamma_ratio=0.99,
        seed=1,
        tmax=900.0,
        description="Fig. 8 parameter point: chaotic walking with nonzero drift.",
    ),
}


def make_config(
    *,
    frequency_hz: float = 80.0,
    tmax: float = 1000.0,
    dt_over_tauf: float | None = None,
    compute_h: bool = False,
    spatial_damping: bool = False,
    base: Config | None = None,
) -> Config:
    """Create a model config with the most commonly changed inputs exposed.

    This helper does not change the model equations. It only fills the same
    configuration fields that can be edited manually on ``default_config()``.
    """

    cfg = default_config() if base is None else deepcopy(base)
    cfg.forcing.freq = float(frequency_hz)
    cfg.time.tmax = float(tmax)
    if dt_over_tauf is not None:
        cfg.time.dt_over_tauf = float(dt_over_tauf)
    cfg.wave.compute_h = bool(compute_h)
    cfg.wave.spatial_damping = bool(spatial_damping)
    return cfg


def run_simulation(
    *,
    frequency_hz: float = 80.0,
    omega: float = 0.95,
    gamma_ratio: float = 0.99,
    alpha: float = 0.0,
    seed: int | None = 1,
    tmax: float = 800.0,
    dt_over_tauf: float | None = None,
    compute_h: bool = False,
    spatial_damping: bool = False,
) -> RunResult:
    """Run one simulation from the physical controls users usually vary."""

    cfg = make_config(
        frequency_hz=frequency_hz,
        tmax=tmax,
        dt_over_tauf=dt_over_tauf,
        compute_h=compute_h,
        spatial_damping=spatial_damping,
    )
    controls = Controls(gamma_ratio=gamma_ratio, Omega=omega, alpha=alpha)
    return run_single(cfg, controls, seed=seed)


def get_paper_case(label: str) -> SimulationPreset:
    """Return one of the built-in A-D paper-inspired simulation presets."""

    key = label.upper()
    if key not in PAPER_CASES:
        raise KeyError(f"Unknown paper case {label!r}. Expected one of {sorted(PAPER_CASES)}.")
    return PAPER_CASES[key]


def run_paper_case(label: str, *, seed: int | None = None, tmax: float | None = None) -> RunResult:
    """Run one of the A-D paper-inspired presets."""

    preset = get_paper_case(label)
    return run_simulation(
        frequency_hz=preset.frequency_hz,
        omega=preset.omega,
        gamma_ratio=preset.gamma_ratio,
        alpha=preset.alpha,
        seed=preset.seed if seed is None else seed,
        tmax=preset.tmax if tmax is None else tmax,
    )
