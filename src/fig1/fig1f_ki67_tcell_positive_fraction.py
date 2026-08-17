from __future__ import annotations

"""
Fig. 1f: Ki-67-positive T-cell fraction.

Purpose
-------
This script identifies Ki-67-positive T cells in each z-plane using a
two-component Gaussian mixture model (GMM) fitted to T-cell Ki-67 intensity,
then compares the Ki-67-positive T-cell fraction between young and old LNs.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad
    Required obs columns: z, label. The Ki-67/Ki67 marker must be available in
    adata.X/var_names or obs.

Outputs
-------
result/fig1/fig1f_ki67_positive_tcell_fraction_by_z.csv
result/fig1/fig1f_ki67_positive_tcell_fraction_tests.csv
result/fig1/plots/fig1f_ki67_positive_tcell_fraction.svg/png

Prerequisites
-------------
No Fig. 1 public script is required beforehand. The h5ad files must already
contain cell-type labels in obs['label'].
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .fig1_public_utils import box_strip_by_age, default_project_dir, ensure_dir, read_marker_values, welch_p


SAMPLE_FILES = {"young": "young.h5ad", "old": "old.h5ad"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Fig. 1f Ki-67-positive T-cell fraction.")
    parser.add_argument("--project-dir", type=Path, default=default_project_dir())
    parser.add_argument("--adata-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--t-cell-label", default="T cell")
    parser.add_argument("--z-column", default="z")
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--min-sample-size", type=int, default=30000)
    parser.add_argument("--large-sample-frac", type=float, default=0.3)
    return parser.parse_args()


def gmm_positive_mask(
    values: pd.Series,
    random_state: int,
    min_sample_size: int,
    large_sample_frac: float,
) -> tuple[pd.Series, float]:
    """Replicate <PROJECT_ROOT> get_index().

    The notebook fits a two-component GMM to Ki67, takes the mean of the higher
    GMM component mean(s) as the threshold, and marks cells above that threshold
    as Ki67 positive. For very large inputs it fits the GMM on a deterministic
    30% subsample, matching the notebook's random_state=0 sampling intent.
    """
    vals = pd.to_numeric(values, errors="coerce")
    out = pd.Series(False, index=vals.index)
    clean = vals.dropna()
    if len(clean) < 10 or clean.nunique() < 2:
        return out, np.nan
    fit_values = clean
    if len(fit_values) > min_sample_size:
        fit_values = fit_values.sample(frac=large_sample_frac, random_state=random_state)
    model = GaussianMixture(n_components=2, covariance_type="full", random_state=random_state)
    model.fit(fit_values.to_numpy(float).reshape(-1, 1))
    means = model.means_.ravel()
    threshold = float(np.mean(means[means > np.median(means)]))
    out.loc[vals.gt(threshold)] = True
    return out, threshold


def calculate_fraction_by_z(adata_dir: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    rows: list[dict[str, object]] = []
    marker_used = ""
    for age_group, filename in SAMPLE_FILES.items():
        obs, marker = read_marker_values(adata_dir / filename, ["Ki67", "Ki-67"])
        marker_used = marker
        for col in [args.label_column, args.z_column, "marker_expression"]:
            if col not in obs.columns:
                raise KeyError(f"{filename} is missing required column {col}")
        obs = obs.loc[obs[args.label_column].astype(str).eq(args.t_cell_label)].copy()
        obs[args.z_column] = pd.to_numeric(obs[args.z_column], errors="coerce")
        obs = obs.dropna(subset=[args.z_column, "marker_expression"])
        for z_value in sorted(obs[args.z_column].dropna().unique()):
            sub = obs.loc[obs[args.z_column].eq(z_value)].copy()
            positive, threshold = gmm_positive_mask(
                sub["marker_expression"],
                args.random_state,
                args.min_sample_size,
                args.large_sample_frac,
            )
            rows.append(
                {
                    "age_group": age_group,
                    "sample_id": age_group,
                    "z": z_value,
                    "marker": marker,
                    "n_t_cells": int(len(sub)),
                    "ki67_gmm_threshold": threshold,
                    "ki67_positive_t_cells": int(positive.sum()),
                    "ki67_positive_t_cell_fraction": float(positive.mean()) if len(sub) else np.nan,
                    "ki67_positive_t_cell_percent": float(positive.mean() * 100.0) if len(sub) else np.nan,
                }
            )
    return pd.DataFrame(rows), marker_used


def main() -> None:
    args = parse_args()
    adata_dir = args.adata_dir or args.project_dir / "data" / "Adata"
    output_dir = ensure_dir(args.output_dir or args.project_dir / "result" / "fig1")
    plot_dir = ensure_dir(output_dir / "plots")

    by_z, marker = calculate_fraction_by_z(adata_dir, args)
    p = welch_p(
        by_z.loc[by_z["age_group"].eq("young"), "ki67_positive_t_cell_percent"],
        by_z.loc[by_z["age_group"].eq("old"), "ki67_positive_t_cell_percent"],
    )
    tests = pd.DataFrame(
        [
            {
                "comparison": "old_vs_young",
                "marker_used": marker,
                "test": "two-sided Welch t-test",
                "young_mean_percent": by_z.loc[by_z["age_group"].eq("young"), "ki67_positive_t_cell_percent"].mean(),
                "old_mean_percent": by_z.loc[by_z["age_group"].eq("old"), "ki67_positive_t_cell_percent"].mean(),
                "p_value": p,
            }
        ]
    )
    by_z.to_csv(output_dir / "fig1f_ki67_positive_tcell_fraction_by_z.csv", index=False)
    tests.to_csv(output_dir / "fig1f_ki67_positive_tcell_fraction_tests.csv", index=False)
    box_strip_by_age(
        by_z,
        y="ki67_positive_t_cell_percent",
        output_prefix=plot_dir / "fig1f_ki67_positive_tcell_fraction",
        ylabel="Ki-67+ T cells (%)",
        p_value=p,
    )
    print(f"[saved] {output_dir}")


if __name__ == "__main__":
    main()
