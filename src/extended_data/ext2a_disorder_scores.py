from __future__ import annotations

"""
Extended Data Fig. 2a: cell-type mixing and boundary entropy scores.

Purpose
-------
This script reproduces the calculation in
<PROJECT_ROOT> It calculates, for each non-Other
cell, the composition of its 10 nearest neighbours in 3D coordinate space.

For each cell:
    mixing score = fraction of the 10 neighbours with a different cell label
    entropy score = -sum(p_i * log(p_i + 1e-10)) across neighbour cell labels

Scores are averaged by cell type and age group. The implementation intentionally
keeps the same calculation order and numerical conventions as the source
notebook/script to preserve exact source-data reproducibility.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad
    AnnData files with obs columns: x, y, z, label.

Outputs
-------
result/fig1/ext2a_mean_mixing_scores.csv
result/fig1/ext2a_mean_entropy_scores.csv
result/fig1/ext2a_disorder_scores_long.csv
result/fig1/ext2a_disorder_scores.xlsx
result/fig1/plots/ext2a_disorder_scores_heatmap.svg
result/fig1/plots/ext2a_disorder_scores_heatmap.png

Prerequisites
-------------
No upstream Fig. 1 public script is required. Run this script after the labelled
AnnData files have been generated.
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from sklearn.neighbors import NearestNeighbors

from src.fig1.fig1_public_utils import default_project_dir, ensure_dir, set_figure_style


SAMPLE_FILES = {"Young": "young.h5ad", "Old": "old.h5ad"}
CELL_ORDER = ["B cell", "Blood vessel", "DC", "Macrophages", "NK", "Stromal cell", "T cell"]


class SpatialAnalyzer:
    """Nearest-neighbour spatial mixing analysis matching Ext2a_entropy.py."""

    def __init__(self, points: pd.DataFrame, k: int = 10) -> None:
        self.k = k
        self.nbrs = NearestNeighbors(n_neighbors=k + 1).fit(points)
        self.points = points

    def mixing_index(self, labels: pd.Series) -> tuple[float, np.ndarray]:
        labels_arr = np.array(labels)
        _, indices = self.nbrs.kneighbors()
        indices = indices[:, 1:]

        neighbor_labels = labels_arr[indices]
        own_labels = labels_arr[:, np.newaxis]
        diff_counts = np.sum(neighbor_labels != own_labels, axis=1)
        mix_scores = diff_counts / self.k

        return float(np.mean(mix_scores)), mix_scores

    def boundary_entropy(self, labels: pd.Series, eps: float = 1e-10) -> tuple[float, list[float]]:
        labels_arr = np.array(labels)
        unique_labels = np.unique(labels_arr)
        _, indices = self.nbrs.kneighbors()
        indices = indices[:, 1:]

        entropies: list[float] = []
        for neighbors in indices:
            neighbor_labels = labels_arr[neighbors]
            counts = Counter(neighbor_labels)
            probs = np.array([counts.get(lbl, 0) / self.k for lbl in unique_labels])
            entropy = -np.sum(probs * np.log(probs + eps))
            entropies.append(float(entropy))

        return float(np.mean(entropies)), entropies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Extended Data Fig. 2a disorder scores.")
    parser.add_argument("--project-dir", type=Path, default=default_project_dir())
    parser.add_argument("--adata-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--write-cell-scores",
        action="store_true",
        help="Also write per-cell mixing and entropy scores for audit purposes.",
    )
    return parser.parse_args()


def read_sample(adata_dir: Path, filename: str) -> tuple[pd.DataFrame, pd.Series]:
    adata = sc.read_h5ad(adata_dir / filename)
    selected = adata[adata.obs["label"] != "Other"]
    points = selected.obs[["x", "y", "z"]]
    labels = selected.obs["label"]
    return points, labels


def calculate(
    adata_dir: Path,
    k: int = 10,
    write_cell_scores: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    sample_outputs: dict[str, dict[str, object]] = {}
    cell_score_frames: list[pd.DataFrame] = []

    for group, filename in SAMPLE_FILES.items():
        points, labels = read_sample(adata_dir, filename)
        analyzer = SpatialAnalyzer(points, k=k)
        _, mix_scores = analyzer.mixing_index(labels)
        _, entropy_scores = analyzer.boundary_entropy(labels)

        sample_outputs[group] = {
            "labels": labels,
            "mixing_scores": mix_scores,
            "entropy_scores": entropy_scores,
        }

        if write_cell_scores:
            cell_score_frames.append(
                pd.DataFrame(
                    {
                        "score_mixing": mix_scores,
                        "score_entropy": entropy_scores,
                        "cell_type": labels,
                        "group": group,
                    }
                ).reset_index(names="cell_id")
            )

    df_mix_combined = pd.concat(
        [
            pd.DataFrame(
                {
                    "score": sample_outputs[group]["mixing_scores"],
                    "cell_type": sample_outputs[group]["labels"],
                    "group": group,
                }
            )
            for group in SAMPLE_FILES
        ]
    )
    mean_mix_scores = df_mix_combined.groupby(["cell_type", "group"])["score"].mean().unstack(fill_value=0)

    df_entropy_combined = pd.concat(
        [
            pd.DataFrame(
                {
                    "score": sample_outputs[group]["entropy_scores"],
                    "cell_type": sample_outputs[group]["labels"],
                    "group": group,
                }
            )
            for group in SAMPLE_FILES
        ]
    )
    mean_entropy_scores = df_entropy_combined.groupby(["cell_type", "group"])["score"].mean().unstack(fill_value=0)

    long_rows = []
    for metric, matrix in [("mixing_score", mean_mix_scores), ("entropy_score", mean_entropy_scores)]:
        long = matrix.reset_index().melt(id_vars="cell_type", var_name="Age_group", value_name="mean_score")
        long["metric"] = metric
        long_rows.append(long)
    long_df = pd.concat(long_rows, ignore_index=True)

    # Reindex only after calculation so the numerical operation remains identical
    # to Ext2a_entropy.py; this only stabilizes table/plot row order.
    mean_mix_scores = mean_mix_scores.reindex(CELL_ORDER)
    mean_entropy_scores = mean_entropy_scores.reindex(CELL_ORDER)
    cell_scores = pd.concat(cell_score_frames, ignore_index=True) if cell_score_frames else None
    return long_df, mean_mix_scores, mean_entropy_scores, cell_scores


def plot_heatmap(mixing: pd.DataFrame, entropy: pd.DataFrame, output_dir: Path) -> None:
    set_figure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.2, 3.2))

    sns.heatmap(
        mixing,
        annot=False,
        cmap="Reds",
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "Mixing Scores"},
        ax=ax1,
    )
    ax1.set_title("Mixing Scores")
    ax1.set_ylabel("")
    ax1.set_xlabel("")

    sns.heatmap(
        entropy,
        annot=False,
        cmap="Reds",
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "Entropy Scores"},
        ax=ax2,
    )
    ax2.set_title("Entropy Scores")
    ax2.set_ylabel("")
    ax2.set_xlabel("")
    ax2.set_yticklabels([])

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelrotation=0)
        ax.tick_params(axis="y", labelrotation=0)

    fig.tight_layout()
    plot_dir = ensure_dir(output_dir / "plots")
    fig.savefig(plot_dir / "ext2a_disorder_scores_heatmap.svg", dpi=300, bbox_inches="tight")
    fig.savefig(plot_dir / "ext2a_disorder_scores_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    adata_dir = args.adata_dir or args.project_dir / "data" / "Adata"
    output_dir = ensure_dir(args.output_dir or args.project_dir / "result" / "fig1")

    long_df, mixing, entropy, cell_scores = calculate(
        adata_dir=adata_dir,
        k=args.k,
        write_cell_scores=args.write_cell_scores,
    )

    long_df.to_csv(output_dir / "ext2a_disorder_scores_long.csv", index=False)
    mixing.to_csv(output_dir / "ext2a_mean_mixing_scores.csv")
    entropy.to_csv(output_dir / "ext2a_mean_entropy_scores.csv")
    if cell_scores is not None:
        cell_scores.to_csv(output_dir / "ext2a_cell_level_disorder_scores.csv", index=False)

    with pd.ExcelWriter(output_dir / "ext2a_disorder_scores.xlsx") as writer:
        long_df.to_excel(writer, sheet_name="long_summary", index=False)
        mixing.to_excel(writer, sheet_name="mean_mixing")
        entropy.to_excel(writer, sheet_name="mean_entropy")
        if cell_scores is not None:
            cell_scores.to_excel(writer, sheet_name="cell_level", index=False)

    plot_heatmap(mixing, entropy, output_dir)
    print(f"[saved] {output_dir}")


if __name__ == "__main__":
    main()
