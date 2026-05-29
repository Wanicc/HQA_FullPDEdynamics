"""Generate a small HTML report for the A-D non-resonant model examples."""

from __future__ import annotations

import html
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nr_model import PAPER_CASES, get_paper_case, run_paper_case


def main() -> None:
    out_dir = ROOT / "examples" / "results"
    asset_dir = out_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    for label in ["A", "B", "C", "D"]:
        preset = get_paper_case(label)
        print(f"Running case {label}: f={preset.frequency_hz:g} Hz, Omega={preset.omega:g}, gamma/GammaF={preset.gamma_ratio:g}")
        run = run_paper_case(label)
        image_path = asset_dir / f"case_{label.lower()}.png"
        plot_case(run, preset, image_path)
        cases.append({"preset": preset, "run": run, "image": image_path.relative_to(out_dir)})

    summary = {case["preset"].label: summarize_for_json(case["run"], case["preset"]) for case in cases}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "index.html").write_text(render_html(cases), encoding="utf-8")
    print(f"Wrote {out_dir / 'index.html'}")


def plot_case(run, preset, image_path: Path) -> None:
    traj = run.traj
    params = run.params
    t_tau = traj.tcont / params.tauf if traj.tcont.size else np.zeros(0)
    x_lambda = traj.xcont / params.lambda_ if traj.xcont.size else np.zeros(0)
    bounce_tau = traj.t_vec / params.tauf if traj.t_vec.size else np.zeros(0)

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=False)
    fig.suptitle(
        f"Case {preset.label}: f={preset.frequency_hz:g} Hz, "
        f"Omega={preset.omega:g}, Gamma/GammaF={preset.gamma_ratio:g}",
        fontsize=13,
    )

    axes[0].plot(t_tau, x_lambda, lw=1.1, color="#1f6f8b")
    axes[0].set_ylabel("x / lambda_F")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(t_tau, traj.ucont, lw=1.0, color="#8b3a1f")
    axes[1].axhline(0, color="black", lw=0.8, alpha=0.55)
    axes[1].set_ylabel("horizontal speed u")
    axes[1].grid(True, alpha=0.25)

    if traj.Phi_vec.size:
        axes[2].scatter(bounce_tau, traj.Phi_vec / np.pi, s=12, color="#4b6f2a", alpha=0.85)
    axes[2].axhline(1, color="black", lw=0.8, alpha=0.45)
    axes[2].set_xlabel("time / tau_F")
    axes[2].set_ylabel("impact phase / pi")
    axes[2].set_ylim(-0.05, 2.05)
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(image_path, dpi=160)
    plt.close(fig)


def render_html(cases: list[dict]) -> str:
    rows = "\n".join(render_case(case) for case in cases)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Non-Resonant Model Examples A-D</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.45;
      color: #1f2528;
      background: #f7f7f4;
    }}
    header {{
      background: #24424a;
      color: white;
      padding: 28px 36px;
    }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 28px 24px 48px;
    }}
    section {{
      margin: 0 0 34px;
      padding: 24px;
      background: white;
      border: 1px solid #deded8;
      border-radius: 8px;
    }}
    h1, h2, h3 {{
      margin-top: 0;
      line-height: 1.15;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      margin: 14px 0;
      font-size: 14px;
    }}
    th, td {{
      border-bottom: 1px solid #e4e1da;
      padding: 8px 9px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #f1eee6;
      font-weight: 700;
    }}
    code, pre {{
      font-family: Consolas, Monaco, monospace;
      font-size: 13px;
    }}
    pre {{
      overflow-x: auto;
      background: #f3f5f5;
      border: 1px solid #d8dddd;
      border-radius: 6px;
      padding: 12px;
    }}
    img {{
      display: block;
      max-width: 100%;
      height: auto;
      border: 1px solid #d7d7d1;
      border-radius: 6px;
      background: white;
    }}
    .meta {{
      color: #576066;
      margin-bottom: 14px;
    }}
  </style>
</head>
<body>
  <header>
    <h1>Non-Resonant Model Examples A-D</h1>
    <p>Representative Python simulations at the four black-hexagon parameter points described in the prompt.</p>
  </header>
  <main>
    <section>
      <h2>How to Run and Generalize</h2>
      <p>From this folder, install the package in editable mode once:</p>
      <pre>python -m pip install -e .</pre>
      <p>Then run the report generator with:</p>
      <pre>python examples\\generate_example_results.py</pre>
      <p>For a built-in paper case:</p>
      <pre>from nr_model import run_paper_case

run = run_paper_case("C")
print(run.summary)</pre>
      <p>For any other simulation, change the same physical controls:</p>
      <pre>from nr_model import run_simulation

run = run_simulation(
    frequency_hz=80,
    omega=0.95,
    gamma_ratio=0.99,
    alpha=0.0,
    seed=7,
    tmax=800,
)</pre>
      <p>The copied model keeps the original computation intact. The helper functions only make the main controls easier to set.</p>
    </section>
    {rows}
  </main>
</body>
</html>
"""


def render_case(case: dict) -> str:
    preset = case["preset"]
    run = case["run"]
    params = run.params
    summary = run.summary
    image = html.escape(str(case["image"]).replace("\\", "/"))
    code = f"""from nr_model import run_paper_case

run = run_paper_case("{preset.label}")

# Equivalent explicit form:
from nr_model import run_simulation
run = run_simulation(
    frequency_hz={preset.frequency_hz:g},
    omega={preset.omega:g},
    gamma_ratio={preset.gamma_ratio:g},
    alpha={preset.alpha:g},
    seed={preset.seed},
    tmax={preset.tmax:g},
)"""
    metrics = [
        ("Memory parameter Me", fmt(params.Me)),
        ("Faraday period tau_F", fmt(params.tauf)),
        ("Wavelength lambda_F", fmt(params.lambda_)),
        ("contacts", str(summary.n_contacts)),
        ("mean |u|", fmt(summary.mean_abs_u)),
        ("mean signed u", fmt(float(np.mean(run.traj.ucont)) if run.traj.ucont.size else math.nan)),
        ("net displacement / lambda_F", fmt((summary.final_x - run.ic.x0) / params.lambda_)),
        ("contact fraction", fmt(summary.contact_fraction)),
        ("mode estimate (m,n)", f"({fmt(summary.mode_m)}, {fmt(summary.mode_n)})"),
    ]
    metric_rows = "\n".join(f"<tr><th>{html.escape(name)}</th><td>{html.escape(value)}</td></tr>" for name, value in metrics)
    return f"""<section>
  <h2>Case {preset.label}: {html.escape(preset.title)}</h2>
  <p class="meta">{html.escape(preset.description)}</p>
  <table>
    <tr><th>Frequency</th><td>{preset.frequency_hz:g} Hz</td><th>Omega</th><td>{preset.omega:g}</td><th>Gamma/GammaF</th><td>{preset.gamma_ratio:g}</td></tr>
  </table>
  <img src="{image}" alt="Case {preset.label} simulation traces">
  <h3>Selected Results</h3>
  <table>{metric_rows}</table>
  <h3>Recreate This Case</h3>
  <pre>{html.escape(code)}</pre>
</section>"""


def summarize_for_json(run, preset) -> dict:
    return {
        "preset": asdict(preset),
        "params": {
            "Me": run.params.Me,
            "tauf": run.params.tauf,
            "lambda": run.params.lambda_,
            "R": run.params.R,
            "Gamma": run.params.Gamma,
            "Gammaf": run.params.Gammaf,
        },
        "summary": asdict(run.summary),
    }


def fmt(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NaN"
    return f"{value:.6g}"


if __name__ == "__main__":
    main()
