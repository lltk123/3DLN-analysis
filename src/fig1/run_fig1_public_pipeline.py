"""Run the self-contained public Fig. 1f analysis.

Fig. 1c and Fig. 1h require explicit input paths; invoke them directly as
documented in README_Fig1_public_code.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .fig1_public_utils import default_project_dir, ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the self-contained public Fig. 1f analysis.")
    parser.add_argument("--project-dir", type=Path, default=default_project_dir())
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = ensure_dir(args.output_dir or args.project_dir / "result" / "fig1")
    module = "src.fig1.fig1f_ki67_tcell_positive_fraction"
    subprocess.run([sys.executable, "-m", module, "--project-dir", str(args.project_dir), "--output-dir", str(output_dir)], check=True)


if __name__ == "__main__":
    main()
