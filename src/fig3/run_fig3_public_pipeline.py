"""Run the public Fig. 3 analysis pipeline.

Run from the repository root:
    python -m src.fig3.run_fig3_public_pipeline --project-root .
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .fig3_public_utils import default_project_root


STEPS = {
    "b": "fig3b_delaunay_sumpool_xgboost.py",
    "c": "fig3c_presence_log2fc_by_hop.py",
    "efgh": "fig3efgh_nk_distance_correlations.py",
    "i": "fig3i_exclusion_score.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run public Fig. 3 analysis scripts.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS))
    args = parser.parse_args()

    for step in args.steps:
        module = f"src.fig3.{Path(STEPS[step]).stem}"
        cmd = [sys.executable, "-m", module, "--project-root", str(args.project_root.resolve())]
        print(f"[Fig3] Running {step}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

