"""pde_walker_gpu — GPU-accelerated (CuPy) full PDE walker simulation.

Structure mirrors pde_walker (CPU) exactly.  The only differences are:
  - parameters.py  uses capillary-length / shaking-period scaling
                   (original notebook scaling, not lambda_F/T_F)
  - grid.py        allocates arrays on the GPU via CuPy
  - solver.py      all field operations use CuPy / cupy.fft
  - plotting.py    converts GPU arrays to NumPy before plotting
  - animation.py   same as CPU version (reads .npy files)
  - report.py      identical to CPU version

Run via:
    python run_simulation_gpu.py --nx 1024 --ny 1024 --nsteps 150000
"""
