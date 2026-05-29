"""Run the GPU-accelerated full PDE walker simulation.

Mirrors run_simulation.py (CPU) exactly — same CLI flags, same outputs,
same HTML report.  The physics and parameters use the original notebook's
capillary-length / shaking-period non-dimensionalisation.

Quick start (on a machine with a CUDA GPU and CuPy installed)
-------------------------------------------------------------
    python run_simulation_gpu.py

Fast preview (still uses GPU, but smaller grid):
    python run_simulation_gpu.py --nx 512 --ny 512 --nsteps 50000

Open the report when done:
    python run_simulation_gpu.py --open

Skip the animation:
    python run_simulation_gpu.py --skip-animation
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np

from pde_walker_gpu.parameters import make_parameters, print_parameters
from pde_walker_gpu.grid import make_grid, find_event_horizon
from pde_walker_gpu.solver import run_simulation, save_results
from pde_walker_gpu.plotting import save_all
from pde_walker_gpu.animation import save_wavefield_animation
from pde_walker_gpu.report import write_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--output-dir", default="simulation_results_gpu")
    p.add_argument("--open", dest="open_report", action="store_true")

    # physics
    p.add_argument("--gamma-ratio",      type=float, default=0.95)
    p.add_argument("--flux",             type=float, default=0.0)
    p.add_argument("--depth-max-mm",     type=float, default=10.0)
    p.add_argument("--depth-min-mm",     type=float, default=3.0)
    p.add_argument("--depth-amplitude",  type=float, default=0.0)

    # grid
    p.add_argument("--nx", type=int,   default=1024)
    p.add_argument("--ny", type=int,   default=1024)
    p.add_argument("--lx", type=float, default=None,
                   help="Domain size x (default: Nx*0.125)")
    p.add_argument("--ly", type=float, default=None,
                   help="Domain size y (default: Ny*0.125)")

    # time stepping
    p.add_argument("--nsteps",          type=int,   default=150_000)
    p.add_argument("--dt",              type=float, default=0.003)
    p.add_argument("--n-stable-frames", type=int,   default=200)
    p.add_argument("--stable-start-s",  type=float, default=0.0)

    # droplet start
    p.add_argument("--x0-frac", type=float, default=4.0/20.0)
    p.add_argument("--y0-frac", type=float, default=0.5)

    # output
    p.add_argument("--skip-animation",  action="store_true")
    p.add_argument("--animation-fps",   type=int,   default=20)
    p.add_argument("--progress-every",  type=int,   default=500)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    out  = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. Parameters ----
    print("\n=== Parameters ===")
    params = make_parameters(
        gamma_ratio=args.gamma_ratio,
        flux=args.flux,
        depth_max=args.depth_max_mm * 1e-3,
        depth_min=args.depth_min_mm * 1e-3,
        depth_amplitude=args.depth_amplitude,
    )
    print_parameters(params)

    # ---- 2. Grid ----
    print("\n=== Building grid ===")
    grid = make_grid(
        params,
        Nx=args.nx, Ny=args.ny,
        Lx=args.lx, Ly=args.ly,
    )
    print(f"  {grid.Nx}×{grid.Ny}  Lx={grid.Lx}  dx={grid.dx:.4f}")

    event_horizon = find_event_horizon(grid, params)
    if event_horizon["x_EH"] is not None:
        print(f"  Event horizons at x = {event_horizon['x_EH']*1e3:.2f} mm "
              f"and {event_horizon['x_EH_2']*1e3:.2f} mm")
    else:
        print("  No event horizon.")

    # ---- 3. Run ----
    q0 = np.array([grid.Lx * args.x0_frac, grid.Ly * args.y0_frac])
    u0 = np.array([0.0, 0.0])

    print(f"\n=== Running simulation ({args.nsteps:,} steps) ===")
    result = run_simulation(
        params, grid,
        nsteps=args.nsteps,
        dt=args.dt,
        n_stable_frames=args.n_stable_frames,
        stable_start_real_s=args.stable_start_s,
        q0=q0, u0=u0,
        progress_every=args.progress_every,
    )
    print(f"\n  Final speed : {result.speed_series[-1]:.4f} mm/s")
    print(f"  Snapshots   : {len(result.snapshots)}")

    # ---- 4. Save data ----
    print("\n=== Saving data ===")
    save_results(result, out, grid, params)
    if event_horizon["i_EH"] is not None:
        np.save(out / "event_horizon_x.npy",
                np.array([event_horizon["i_EH"],
                          event_horizon["i_EH_2"]], dtype=np.int32))

    # ---- 5. Figures ----
    print("\n=== Saving figures ===")
    figure_paths = save_all(result, params, grid, out,
                            event_horizon=event_horizon)

    # ---- 6. Animation ----
    animation_path = None
    if not args.skip_animation and result.snapshots:
        print("\n=== Building animation ===")
        animation_path = out / "wavefield.mp4"
        save_wavefield_animation(result, params, grid,
                                 path=animation_path,
                                 fps=args.animation_fps,
                                 event_horizon=event_horizon)
    elif args.skip_animation:
        print("\n  (animation skipped)")

    # ---- 7. HTML report ----
    print("\n=== Writing HTML report ===")
    report_path = write_report(
        out,
        params=params,
        grid=grid,
        figure_paths=figure_paths,
        animation_path=animation_path,
        nsteps=args.nsteps,
        dt=args.dt,
        result=result,
    )

    print(f"\n{'='*55}")
    print(f"  Done.  Report: file:///{report_path.resolve().as_posix()}")
    print(f"{'='*55}\n")

    if args.open_report:
        webbrowser.open(report_path.resolve().as_uri())


if __name__ == "__main__":
    main()
