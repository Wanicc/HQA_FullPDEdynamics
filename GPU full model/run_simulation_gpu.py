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
from pde_walker_gpu.accuracy   import make_plan, print_plan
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

    # grid / time-step are auto-computed by accuracy.make_plan().
    # Pass --lx-in-lambda-f to set the domain size in units of Faraday wavelengths;
    # everything else (Nx, dt) is derived from the physics + CFL constraints.
    p.add_argument("--lx-in-lambda-f", type=float, default=16.0,
                   help="Domain size as a multiple of lambda_F (default: 16)")
    p.add_argument("--ly-in-lambda-f", type=float, default=None,
                   help="Same for y (default: matches Lx)")
    p.add_argument("--nx-max", type=int, default=4096,
                   help="Hard cap on grid resolution (default: 4096)")

    # manual override (escape hatch — skips accuracy.make_plan)
    p.add_argument("--nx", type=int, default=None,
                   help="Manual Nx override (skips auto-resolution)")
    p.add_argument("--ny", type=int, default=None)
    p.add_argument("--lx", type=float, default=None,
                   help="Manual Lx override (n.d. units)")
    p.add_argument("--ly", type=float, default=None)
    p.add_argument("--dt", type=float, default=None,
                   help="Manual dt override (skips auto-resolution)")

    # time stepping
    p.add_argument("--nsteps",          type=int,   default=150_000)
    p.add_argument("--n-stable-frames", type=int,   default=200)
    p.add_argument("--stable-start-s",  type=float, default=0.0)

    # droplet start
    p.add_argument("--x0-frac", type=float, default=4/20)
    p.add_argument("--y0-frac", type=float, default=0.5)

    # output
    p.add_argument("--skip-animation",  action="store_true")
    p.add_argument("--animation-fps",   type=int,   default=None)
    p.add_argument("--progress-every",  type=int,   default=1_000)

    # physics mode
    p.add_argument("--actual-wave-only", action="store_true",
                   help="Use live wave field for contact force and gradient "
                        "(no frozen bar field).  Mirrors colleague's self_wave_control mode.")
    p.add_argument("--primkulov-force",  action="store_true",
                   help="Allow negative contact force during contact (no max(0) clamp). "
                        "Diagnostic: tests whether the nonneg clamp suppresses walking.")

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
        depth_amplitude=args.depth_amplitude,
    )
    print_parameters(params)

    # ---- 2. Resolution plan (auto Nx, dt) ----
    print("\n=== Resolution plan ===")
    plan = make_plan(
        params,
        Lx_in_lambda_F=args.lx_in_lambda_f,
        Ly_in_lambda_F=args.ly_in_lambda_f,
        Nx_max=args.nx_max,
    )
    print_plan(plan, params)

    # manual overrides (escape hatch — useful for testing)
    Nx = args.nx if args.nx is not None else plan.Nx
    Ny = args.ny if args.ny is not None else plan.Ny
    Lx = args.lx if args.lx is not None else plan.Lx
    Ly = args.ly if args.ly is not None else plan.Ly
    dt = args.dt if args.dt is not None else plan.dt
    if any(v is not None for v in (args.nx, args.ny, args.lx, args.ly, args.dt)):
        print("  (manual override active for at least one of Nx/Ny/Lx/Ly/dt)")

    # ---- 3. Grid ----
    print("\n=== Building grid ===")
    grid = make_grid(
        params,
        Nx=Nx, Ny=Ny,
        Lx=Lx, Ly=Ly,
    )
    print(f"  {grid.Nx}×{grid.Ny}  Lx={grid.Lx}  dx={grid.dx:.4f}  dt={dt:.5f}")

    event_horizon = find_event_horizon(grid, params)
    if event_horizon["x_EH"] is not None:
        print(f"  Event horizons at x = {event_horizon['x_EH']*1e3:.2f} mm "
              f"and {event_horizon['x_EH_2']*1e3:.2f} mm")
    else:
        print("  No event horizon.")

    # ---- 4. Run ----
    q0 = np.array([grid.Lx * args.x0_frac, grid.Ly * args.y0_frac])
    u0 = np.array([0.0, 0.0])

    print(f"\n=== Running simulation ({args.nsteps:,} steps) ===")
    result = run_simulation(
        params, grid,
        nsteps=args.nsteps,
        dt=dt,
        n_stable_frames=args.n_stable_frames,
        stable_start_real_s=args.stable_start_s,
        q0=q0, u0=u0,
        progress_every=args.progress_every,
        actual_wave_only=args.actual_wave_only,
        primkulov_force=args.primkulov_force,
    )
    print(f"\n  Final speed : {result.speed_series[-1]:.4f} mm/s")
    print(f"  Snapshots   : {len(result.snapshots)}")

    # ---- 5. Save data ----
    print("\n=== Saving data ===")
    save_results(result, out, grid, params)
    if event_horizon["i_EH"] is not None:
        np.save(out / "event_horizon_x.npy",
                np.array([event_horizon["i_EH"],
                          event_horizon["i_EH_2"]], dtype=np.int32))

    # ---- 6. Figures ----
    print("\n=== Saving figures ===")
    figure_paths = save_all(result, params, grid, out,
                            event_horizon=event_horizon)

    # ---- 7. Animation ----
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
        dt=dt,
        result=result,
    )

    print(f"\n{'='*55}")
    print(f"  Done.  Report: file:///{report_path.resolve().as_posix()}")
    print(f"{'='*55}\n")

    if args.open_report:
        webbrowser.open(report_path.resolve().as_uri())


if __name__ == "__main__":
    main()
