"""HTML report generator for the full PDE walker simulation.

Produces a self-contained, single-file HTML report with:
  - A sticky table-of-contents sidebar
  - Physical parameter table
  - Simulation settings table
  - Inline figures (linked to full-resolution PNGs)
  - Embedded MP4 animation
  - Downloadable data files

Usage
-----
    from pde_walker.report import write_report
    write_report(
        output_dir="simulation_results",
        params=params,
        grid=grid,
        figure_paths=figure_paths,   # dict from plotting.save_all()
        animation_path="simulation_results/wavefield.mp4",  # or None
        nsteps=150_000,
        dt=0.003,
    )
"""

from __future__ import annotations

import html
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# CSS / JS
# ---------------------------------------------------------------------------

REPORT_CSS = """
:root {
  --bg: #f3efe5;
  --card: #fffdf8;
  --ink: #182128;
  --muted: #61707c;
  --line: #d7cfc1;
  --accent: #1f6f68;
  --accent-soft: #e7f1ee;
  --warn: #b65f3a;
  --shadow: 0 18px 48px rgba(24,33,40,0.08);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: linear-gradient(135deg, #ebe2d0, #f8f6f0 42%, #eef4f1);
  color: var(--ink);
  font-family: "Aptos", "Segoe UI", Tahoma, sans-serif;
  line-height: 1.5;
}
.layout { display: grid; grid-template-columns: 220px minmax(0,1fr); gap: 24px;
          width: min(1380px, calc(100vw - 32px)); margin: 0 auto;
          padding: 24px 0 64px; }
nav.toc { position: sticky; top: 16px; align-self: start;
          background: var(--card); border: 1px solid var(--line);
          border-radius: 16px; box-shadow: var(--shadow);
          padding: 16px 16px 12px; max-height: calc(100vh - 32px); overflow-y: auto; }
nav.toc h2 { margin: 0 0 8px; font-size: 0.95rem; color: var(--muted);
             text-transform: uppercase; letter-spacing: 0.06em; }
nav.toc ul { list-style: none; padding: 0; margin: 0; }
nav.toc li { margin: 0; }
nav.toc a { display: block; padding: 6px 8px; border-radius: 8px;
            color: var(--ink); text-decoration: none; font-size: 0.92rem; }
nav.toc a:hover { background: var(--accent-soft); color: var(--accent); }
nav.toc .toc-section { margin-top: 12px; padding-top: 8px;
                        border-top: 1px solid var(--line); }
main { min-width: 0; }
header, section { background: var(--card); border: 1px solid var(--line);
                  border-radius: 18px; box-shadow: var(--shadow); }
header { padding: 28px 30px; margin-bottom: 22px; }
section { padding: 24px 26px; margin-top: 22px; scroll-margin-top: 18px; }
h1 { margin: 0 0 8px; color: var(--accent);
     font-size: clamp(1.8rem, 3.5vw, 2.8rem); }
h2 { margin: 0 0 14px; font-size: 1.45rem; }
h3 { margin: 0 0 8px; font-size: 1.1rem; }
p { margin: 0 0 12px; color: var(--muted); }
.lead { color: var(--ink); font-size: 1.02rem; max-width: 70ch; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: 9px 12px; border-bottom: 1px solid var(--line);
         text-align: left; vertical-align: top; }
th { color: var(--muted); font-size: 0.86rem; background: #f4efe6;
     font-weight: 600; }
td.num, td.mono { font-family: "Cascadia Mono", Consolas, monospace;
                  font-size: 0.92rem; }
td.desc { font-size: 0.9rem; color: var(--ink); max-width: 46ch; }
.grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr));
        gap: 14px; }
.asset { border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
         background: white; display: flex; flex-direction: column; }
.asset img, .asset video { width: 100%; display: block; background: #eee8dd; }
.asset .caption { padding: 10px 12px; }
.asset .caption h4 { margin-bottom: 4px; color: var(--accent); }
.asset .caption p { margin: 0; font-size: 0.9rem; color: var(--muted); }
.asset a.zoom { padding: 6px 12px 10px; font-size: 0.85rem;
                color: var(--accent); text-decoration: none; }
.asset a.zoom:hover { text-decoration: underline; }
.downloads ul { list-style: none; padding: 0; margin: 0;
                display: flex; flex-wrap: wrap; gap: 8px; }
.downloads li { margin: 0; }
.downloads a { display: inline-block; padding: 6px 10px; border-radius: 8px;
               border: 1px solid var(--line); background: #fff;
               color: var(--accent); text-decoration: none; font-size: 0.88rem;
               font-family: "Cascadia Mono", Consolas, monospace; }
.downloads a:hover { background: var(--accent-soft); }
code { font-family: "Cascadia Mono", Consolas, monospace; }
@media (max-width: 960px) {
  .layout { grid-template-columns: 1fr; }
  nav.toc { position: static; max-height: none; }
  section { padding: 18px 18px; }
  .grid { grid-template-columns: 1fr; }
}
"""

REPORT_JS = """
/* nothing interactive needed yet */
"""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def write_report(
    output_dir: str | Path,
    *,
    params,
    grid,
    figure_paths: dict[str, Path],
    animation_path: str | Path | None = None,
    nsteps: int,
    dt: float,
    result=None,
) -> Path:
    """Write a self-contained HTML report.

    Parameters
    ----------
    output_dir : str or Path
        Directory where the HTML file is written (must already contain
        the figure PNGs and MP4 referenced by ``figure_paths`` and
        ``animation_path``).
    params : WalkerParameters
    grid : WalkerGrid
    figure_paths : dict
        Dict mapping figure name → Path, as returned by ``plotting.save_all()``.
    animation_path : str or Path or None
        Path to the wavefield MP4.
    nsteps : int
        Total number of simulation steps.
    dt : float
        Time step (dimensionless).
    result : SimulationResult or None
        If supplied, final velocity is shown in the header.
    """
    out_dir = Path(output_dir)
    report_path = out_dir / "simulation_report.html"

    # relative paths for links inside the HTML
    def rel(p: Path | None) -> str:
        if p is None:
            return ""
        return Path(p).name  # all assets live in the same folder

    # summary values
    final_speed_mm_s = ""
    if result is not None:
        final_speed_mm_s = f"{float(result.speed_series[-1]):.4f} mm/s"

    toc_links = [
        ("overview",    "Overview"),
        ("parameters",  "Physical parameters"),
        ("simulation",  "Simulation settings"),
        ("figures",     "Figures"),
        ("animation",   "Animation"),
        ("downloads",   "Downloads"),
    ]

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Full PDE Walker Simulation Report</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<div class="layout">
{_toc_html(toc_links)}
<main>

<header>
  <h1>Full PDE Walker — Simulation Report</h1>
  <p class="lead">
    Coupled phi/eta PDE simulation of a bouncing droplet walker on a vibrating bath.
    {f'Final droplet speed: <strong>{html.escape(final_speed_mm_s)}</strong>.' if final_speed_mm_s else ''}
  </p>
</header>

<section id="overview">
  <h2>Overview</h2>
  <p>
    This report summarises a single simulation run of the full hydrodynamic
    model. The wave field is resolved on a {grid.Nx}&times;{grid.Ny} spectral
    grid. The droplet dynamics (vertical lubrication + horizontal wave-gradient
    propulsion) are coupled to the wave field through a top-hat pressure source.
  </p>
  <p>
    Total steps: <code>{nsteps:,}</code> &nbsp;|&nbsp;
    Time step dt: <code>{dt}</code> (dimensionless) &nbsp;|&nbsp;
    Total time: <code>{nsteps * dt:.1f}</code> dimensionless units
    = <code>{nsteps * dt * params.tau:.2f} s</code>.
  </p>
</section>

<section id="parameters">
  <h2>Physical parameters</h2>
  {_parameter_table_html(params)}
</section>

<section id="simulation">
  <h2>Simulation settings</h2>
  {_simulation_table_html(params, grid, nsteps, dt)}
</section>

<section id="figures">
  <h2>Figures</h2>
  <div class="grid">
    {_figure_grid_html(figure_paths)}
  </div>
</section>

<section id="animation">
  <h2>Wavefield animation</h2>
  {_animation_html(rel(animation_path) if animation_path else None)}
</section>

<section id="downloads" class="downloads">
  <h2>Downloads</h2>
  <p>Data files produced by this run.</p>
  {_downloads_html(figure_paths, animation_path)}
</section>

</main>
</div>
<script>{REPORT_JS}</script>
</body>
</html>
"""
    report_path.write_text(doc, encoding="utf-8")
    print(f"HTML report written to {report_path.resolve()}")
    return report_path


# ---------------------------------------------------------------------------
# HTML fragment builders
# ---------------------------------------------------------------------------

def _toc_html(links: list[tuple[str, str]]) -> str:
    items = "".join(
        f'<li><a href="#{html.escape(anchor, quote=True)}">'
        f'{html.escape(label)}</a></li>'
        for anchor, label in links
    )
    return f'<nav class="toc"><h2>Contents</h2><ul>{items}</ul></nav>'


_PARAM_ROWS = [
    ("viscosity",        "m²/s",   "Kinematic viscosity of silicone oil"),
    ("surf_tension",     "N/m",    "Surface tension"),
    ("density",          "kg/m³",  "Fluid density"),
    ("gravity",          "m/s²",   "Gravitational acceleration"),
    ("L",                "m",      "Length scale (lambda_F)"),
    ("tau",              "s",      "Time scale (T_F)"),
    ("lambda_F",         "m",      "Faraday wavelength"),
    ("T_F",              "s",      "Faraday period"),
    ("omega_s",          "rad/s",  "Angular driving frequency"),
    ("omega_D",          "rad/s",  "Droplet natural frequency"),
    ("droplet_radius",   "m",      "Droplet radius"),
    ("depth_max",        "m",      "Maximum bath depth"),
    ("eps",              "—",      "Reciprocal Reynolds number 1/Re"),
    ("Bo",               "—",      "Gravity-capillary coefficient (= Sigma)"),
    ("G",                "—",      "Dimensionless gravity"),
    ("Omega0",           "—",      "Dimensionless shaking frequency"),
    ("Omega_D",          "—",      "Dimensionless droplet natural frequency"),
    ("cphase",           "—",      "Dimensionless phase velocity"),
    ("R0",               "—",      "Dimensionless droplet radius"),
    ("C_air",            "—",      "Dimensionless air-drag coefficient"),
    ("Dv",               "—",      "Vertical damping constant (scaled)"),
    ("Cv",               "—",      "Vertical spring constant (scaled)"),
    ("Dh",               "—",      "Horizontal damping constant"),
    ("k_F",              "rad/m",  "Faraday wavenumber"),
    ("Gamma_F",          "—",      "Faraday threshold amplitude"),
    ("gamma_ratio",      "—",      "Driving ratio Γ/Γ_F"),
    ("Gammag",           "—",      "Actual driving amplitude"),
]


def _parameter_table_html(params) -> str:
    head = "<tr><th>Symbol</th><th>Value</th><th>Units</th><th>Description</th></tr>"
    rows = []
    for attr, units, desc in _PARAM_ROWS:
        val = getattr(params, attr, "—")
        rows.append(
            "<tr>"
            f'<td class="mono">{html.escape(attr)}</td>'
            f'<td class="num">{html.escape(_fmt(val))}</td>'
            f'<td class="mono">{html.escape(units)}</td>'
            f'<td class="desc">{html.escape(desc)}</td>'
            "</tr>"
        )
    return f"<table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


def _simulation_table_html(params, grid, nsteps: int, dt: float) -> str:
    rows = [
        ("Grid resolution",     f"{grid.Nx} × {grid.Ny}", "grid points"),
        ("Domain Lx",           f"{grid.Lx:.1f}",         "dimensionless"),
        ("Domain Ly",           f"{grid.Ly:.1f}",         "dimensionless"),
        ("Time step dt",        f"{dt}",                   "dimensionless"),
        ("Total steps",         f"{nsteps:,}",             "—"),
        ("Total time",          f"{nsteps * dt:.2f}",      "dimensionless"),
        ("Total time (real)",   f"{nsteps * dt * params.tau:.3f}", "s"),
        ("Faraday period T_F",   f"{params.T_F / params.tau:.4f}",  "dimensionless"),
        ("Steps per T_F",        f"{(params.T_F / params.tau) / dt:.1f}",  "—"),
    ]
    head = "<tr><th>Item</th><th>Value</th><th>Units</th></tr>"
    body = "".join(
        f'<tr><td class="desc">{html.escape(str(r))}</td>'
        f'<td class="num">{html.escape(str(v))}</td>'
        f'<td class="mono">{html.escape(str(u))}</td></tr>'
        for r, v, u in rows
    )
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


_FIGURE_CAPTIONS = {
    "velocity_position":   ("Velocity phase portraits", "vx vs (x-x0) and vy vs (y-y0), coloured by t/T_F, with background flow banner."),
    "gradient_timeseries": ("Wave-field gradient", "∂x η_mem and ∂y η_mem at the droplet, with contact overlay."),
    "phase_plot":          ("Phase plot", "Zp/λ_F (grey) and u/c_φ (colour) vs t/T_F."),
    "depth_heatmap":       ("Bath depth", "Depth field with droplet start position."),
    "flow_profile":        ("Background flow", "1-D slice of |vB_x(x)|."),
    "faraday_threshold":   ("Faraday threshold", "Γ(k) curve showing k_F and the driving level."),
}


def _figure_grid_html(figure_paths: dict[str, Path]) -> str:
    parts = []
    for key, path in figure_paths.items():
        fname = html.escape(Path(path).name, quote=True)
        title, caption = _FIGURE_CAPTIONS.get(key, (key, ""))
        parts.append(f"""
    <article class="asset">
      <a href="{fname}" target="_blank" rel="noopener">
        <img loading="lazy" src="{fname}" alt="{html.escape(title)}">
      </a>
      <div class="caption">
        <h4>{html.escape(title)}</h4>
        <p>{html.escape(caption)}</p>
      </div>
      <a class="zoom" href="{fname}" target="_blank" rel="noopener">Open full size ↗</a>
    </article>""")
    return "\n".join(parts)


def _animation_html(animation_name: str | None) -> str:
    if not animation_name:
        return "<p>No animation was generated for this run.</p>"
    a = html.escape(animation_name, quote=True)
    return f"""
    <article class="asset">
      <a href="{a}" target="_blank" rel="noopener">
        <video controls preload="metadata">
          <source src="{a}" type="video/mp4">
        </video>
      </a>
      <div class="caption">
        <h4>Wavefield animation (MP4)</h4>
        <p>Stroboscopic frames of η at the Faraday period, with droplet tracker.</p>
      </div>
      <a class="zoom" href="{a}" target="_blank" rel="noopener">Open MP4 in new tab ↗</a>
    </article>"""


def _downloads_html(figure_paths: dict[str, Path], animation_path) -> str:
    files: list[str] = []
    for p in figure_paths.values():
        files.append(Path(p).name)
    if animation_path:
        files.append(Path(animation_path).name)
    # standard data files (written by solver.save_results)
    for fname in ("eta_snapshots.npy", "trajectory_xy.csv",
                  "trajectory_xy_full.csv"):
        files.append(fname)
    items = "".join(
        f'<li><a href="{html.escape(f, quote=True)}">{html.escape(f)}</a></li>'
        for f in files
    )
    return f"<ul>{items}</ul>"


def _fmt(val) -> str:
    if isinstance(val, float):
        abs_v = abs(val)
        if abs_v != 0.0 and (abs_v >= 1e4 or abs_v < 1e-3):
            return f"{val:.6e}"
        return f"{val:.8g}"
    return str(val)
