"""Run the public Fig. 2 analysis pipeline.

Run from the repository root:
    python -m src.fig2.run_fig2_public_pipeline --project-root .

The scripts are executed in the order required by the final Fig. 2 panels.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .fig2_public_utils import default_project_root


STEPS = {
    "abc": "fig2abc_marker_expression_pc_distance.py",
    "d": "fig2d_t_subtype_op_shift.py",
    "eg": "fig2eg_area_adjusted_tfh_distance.py",
    "h": "fig2h_border_icos_cd4t_fraction.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run public Fig. 2 analysis scripts.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS))
    args = parser.parse_args()

    for step in args.steps:
        module = f"src.fig2.{Path(STEPS[step]).stem}"
        cmd = [sys.executable, "-m", module, "--project-root", str(args.project_root.resolve())]
        print(f"[Fig2] Running {step}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

