# Non-Resonant Model Python Port

Core Python translation of the non-resonant walker model. This copy is intended
for running new simulations directly in Python.

From this folder, install the package in editable mode once:

```powershell
python -m pip install -e .
```

```python
from nr_model import run_simulation

run = run_simulation(
    frequency_hz=80,
    omega=0.95,
    gamma_ratio=0.99,
    seed=7,
    tmax=800,
)

print(run.summary)
```

You can also use the lower-level API when you need direct access to all config
fields:

```python
from nr_model import Controls, default_config, run_single

cfg = default_config()
cfg.forcing.freq = 70
cfg.time.tmax = 500

controls = Controls(gamma_ratio=0.98, Omega=0.8, alpha=0.0)
run = run_single(cfg, controls, seed=1)
```

Generate the included A-D example report:

```powershell
python -m pip install -e .
python examples\generate_example_results.py
```

The report is written to `examples\results\index.html`.
