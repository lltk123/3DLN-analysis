from __future__ import annotations

"""
Extended Data Fig. 2b: mean nearest-neighbour distance between cell types.

Purpose
-------
This script reproduces the nearest-neighbour distance matrix from
<PROJECT_ROOT>/results/... For each central cell type,
the mean 3D distance to the nearest cell of each target neighbour type is
computed. For within-type distances, k=2 is used to exclude the cell itself.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad
    Required obs columns: x, y, z, label.

Outputs
-------
result/fig1/ext2b_nn_distance_young.csv
result/fig1/ext2b_nn_distance_old.csv
result/fig1/ext2b_nn_distance_long.csv
result/fig1/ext2b_nn_distance.xlsx
result/fig1/plots/ext2b_nn_distance.svg/png

Prerequisites
-------------
No Fig. 1 public script is required beforehand.
"""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial import cKDTree

from src.fig1.fig1_public_utils import default_project_dir, ensure_dir, set_figure_style


SAMPLE_FILES = {"Young": "young.h5ad", "Old": "old.h5ad"}
CELL_ORDER = ["Stromal cell", "B cell", "DC", "Macrophages", "Blood vessel", "T cell", "NK"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Extended Data Fig. 2b nearest-neighbour distance matrix.")
    parser.add_argument("--project-dir", type=Path, default=default_project_dir())
    parser.add_argument("--adata-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_obs(path: Path) -> pd.DataFrame:
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs[["x", "y", "z", "label"]].copy()
    a.file.close()
    for col in ["x", "y", "z"]:
        obs[col] = pd.to_numeric(obs[col], errors="coerce")
    return obs.dropna(subset=["x", "y", "z", "label"]).copy()


def calc_nn_dist_matrix(obs: pd.DataFrame, cell_types: list[str]) -> pd.DataFrame:
    coords = obs[["x", "y", "z"]].to_numpy(float)
    labels = obs["label"].astype(str).to_numpy()
    dist_mat = pd.DataFrame(index=cell_types, columns=cell_types, dtype=float)

    trees: dict[str, cKDTree] = {}
    type_coords: dict[str, np.ndarray] = {}
    for cell_type in cell_types:
        mask = labels == cell_type
        if np.sum(mask) > 0:
            type_coords[cell_type] = coords[mask]
            trees[cell_type] = cKDTree(type_coords[cell_type])

    for center_type in cell_types:
        if center_type not in trees:
            continue
        center_points = type_coords[center_type]
        for neighbour_type in cell_types:
            if neighbour_type not in trees:
                continue
            tree = trees[neighbour_type]
            if center_type == neighbour_type:
                if len(center_points) < 2:
                    mean_dist = np.nan
                else:
                    distances, _ = tree.query(center_points, k=2)
                    mean_dist = float(np.mean(distances[:, 1]))
            else:
                distances, _ = tree.query(center_points, k=1)
                mean_dist = float(np.mean(distances))
            dist_mat.loc[center_type, neighbour_type] = mean_dist
    return dist_mat


def calculate(adata_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matrices: dict[str, pd.DataFrame] = {}
    long_rows: list[pd.DataFrame] = []
    for group, filename in SAMPLE_FILES.items():
        obs = read_obs(adata_dir / filename)
        mat = calc_nn_dist_matrix(obs, CELL_ORDER)
        matrices[group] = mat
        long = mat.reset_index(names="central_cell").melt(
            id_vars="central_cell",
            var_name="nearest_neighbor_cell",
            value_name="mean_nearest_neighbor_distance_um",
        )
        long["Age_group"] = group
        long_rows.append(long)
    return matrices["Young"], matrices["Old"], pd.concat(long_rows, ignore_index=True)


def plot_distance_heatmap(young: pd.DataFrame, old: pd.DataFrame, output_dir: Path) -> None:
    set_figure_style()
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.8), sharey=True)
    vmax = np.nanmax([young.to_numpy(float), old.to_numpy(float)])
    vmin = np.nanmin([young.to_numpy(float), old.to_numpy(float)])
    for ax, mat, title in [(axes[0], young, "Young"), (axes[1], old, "Old")]:
        sns.heatmap(
            mat,
            cmap="Spectral_r",
            vmin=vmin,
            vmax=vmax,
            linewidths=0.2,
            linecolor="white",
            cbar=ax is axes[1],
            cbar_kws={"label": "Average distance (um)"},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Central cell" if ax is axes[0] else "")
        ax.tick_params(axis="x", labelrotation=90)
        ax.tick_params(axis="y", labelrotation=0)
    fig.tight_layout()
    plot_dir = ensure_dir(output_dir / "plots")
    fig.savefig(plot_dir / "ext2b_nn_distance.svg", dpi=300, bbox_inches="tight")
    fig.savefig(plot_dir / "ext2b_nn_distance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    adata_dir = args.adata_dir or args.project_dir / "data" / "Adata"
    output_dir = ensure_dir(args.output_dir or args.project_dir / "result" / "fig1")
    young, old, long_df = calculate(adata_dir)
    young.to_csv(output_dir / "ext2b_nn_distance_young.csv")
    old.to_csv(output_dir / "ext2b_nn_distance_old.csv")
    long_df.to_csv(output_dir / "ext2b_nn_distance_long.csv", index=False)
    with pd.ExcelWriter(output_dir / "ext2b_nn_distance.xlsx") as writer:
        young.to_excel(writer, sheet_name="Young")
        old.to_excel(writer, sheet_name="Old")
        long_df.to_excel(writer, sheet_name="long", index=False)
    plot_distance_heatmap(young, old, output_dir)
    print(f"[saved] {output_dir}")


if __name__ == "__main__":
    main()
