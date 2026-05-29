# Full PDE Walker — GPU Version

GPU-accelerated (CuPy) simulation of a bouncing droplet walker.
Faithful translation of the original CuPy notebook into the modular
package structure, with an HTML report output.

## Key differences from the CPU version (`pde_walker/`)

| | GPU version | CPU version |
|---|---|---|
| Array backend | CuPy (CUDA) | NumPy |
| Non-dimensionalisation | capillary length + Ts | lambda_F + T_F |
| Default grid | 1024×1024 | 1024×1024 |
| Entry point | `run_simulation_gpu.py` | `run_simulation.py` |
| Output folder | `simulation_results_gpu/` | `simulation_results/` |

The physics (equations, contact model, sponge) is identical to the
original notebook.  The non-dimensionalisation matches the notebook exactly
so results are directly comparable.

## Project layout

```
pde_walker_gpu/
├── pde_walker_gpu/
│   ├── __init__.py
│   ├── parameters.py   Capillary-length / Ts scaling (original notebook)
│   ├── grid.py         GPU grid — all arrays on CUDA via CuPy
│   ├── solver.py       GPU RHS, RK4, contact model, main loop
│   ├── plotting.py     Diagnostic figures (same as CPU version)
│   ├── animation.py    MP4 builder (same as CPU version)
│   └── report.py       HTML report generator (same as CPU version)
└── run_simulation_gpu.py   Entry point
```

## Requirements

- Python ≥ 3.10
- CuPy (matching your CUDA version — see https://cupy.dev)
- NumPy, SciPy, Matplotlib, ffmpeg

Install CuPy (example for CUDA 12):
```bash
pip install cupy-cuda12x
```

## Quick start

```bash
# Full run — 1024×1024, 150 000 steps
python run_simulation_gpu.py

# Fast preview — smaller grid
python run_simulation_gpu.py --nx 512 --ny 512 --nsteps 50000

# Skip animation (faster)
python run_simulation_gpu.py --skip-animation

# All options
python run_simulation_gpu.py --help
```

## Viewing the HTML report on a remote server

The report is fully self-contained.  Three options:

1. **VSCode Remote SSH** — open the `.html` file and use the
   *Live Preview* extension (Ctrl+Shift+P → "Live Preview: Open File").
2. **Copy locally** — `scp` or `rsync` the output folder to your laptop
   and open `simulation_report.html` in any browser.
3. **JupyterLab** — if the server has JupyterLab running, open the HTML
   file directly in its file browser tab.

## Outputs

All files land in `simulation_results_gpu/` (or `--output-dir`):

| File | Contents |
|---|---|
| `simulation_report.html` | Self-contained HTML report |
| `contact_timeseries.png` | Contact flag vs time |
| `velocity_timeseries.png` | ux, uy, speed |
| `gradient_timeseries.png` | Wave gradient at droplet |
| `phase_plot.png` | z/R0 and u/c_phi vs time |
| `depth_heatmap.png` | Bath depth field |
| `flow_profile.png` | Background flow 1-D slice |
| `faraday_threshold.png` | Γ(k) stability curve |
| `wavefield.mp4` | Stroboscopic wavefield animation |
| `eta_snapshots.npy` | Raw snapshots (float32) |
| `trajectory_xy.csv` | Stroboscopic droplet positions |
| `trajectory_xy_full.csv` | Full trajectory |
