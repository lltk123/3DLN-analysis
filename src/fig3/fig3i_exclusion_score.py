"""Fig. 3i: ICOS+ CD4+ T cell and paracortical NK exclusion score.

The exclusion score is calculated per z-panel from cells located inside the
paracortex (negative distance to PC boundary):

    exclusion_score = mean_TFH_distance_from_boundary * NK_density / TFH_density

where mean_TFH_distance_from_boundary is `-mean(T_subtypes_dis)` among
paracortical ICOS+ CD4+ T cells.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad

Outputs
-------
codex_result/fig3/exclusion_score/
    icos_cd4t_distance_cells.csv
    nk_cells.csv
    icos_cd4t_pc_nk_exclusion_scores.csv
codex_result/fig3/plots/
    fig3i_icos_cd4t_pc_nk_exclusion_score.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull

from .fig3_public_utils import default_project_root, ensure_dir, read_adata, require_columns, save_figure, set_editable_svg_fonts


TARGET_ALIASES = ["Tfh cells ICOS+", "Tfh cells", "ICOS+ CD4+ T cell"]


def tfh_frame(adata, sample: str) -> pd.DataFrame:
    obs = adata.obs
    require_columns(obs, ["x", "y", "z", "T_subtypes", "T_subtypes_dis"], "AnnData obs")
    frame = obs.loc[obs["T_subtypes"].isin(TARGET_ALIASES), ["x", "y", "z", "T_subtypes_dis"]].copy()
    frame = frame.rename(columns={"z": "replicate_id", "T_subtypes_dis": "dist_border"})
    frame["group"] = sample
    return frame.dropna()


def nk_frame(adata, sample: str) -> pd.DataFrame:
    obs = adata.obs
    require_columns(obs, ["x", "y", "z", "label"], "AnnData obs")
    frame = obs.loc[obs["label"] == "NK", ["x", "y", "z"]].copy()
    frame = frame.rename(columns={"z": "replicate_id"})
    frame["group"] = sample
    return frame.dropna()


def paracortex_area(points: pd.DataFrame) -> float:
    if len(points) >= 3:
        try:
            return float(ConvexHull(points[["x", "y"]].values).volume)
        except Exception:
            pass
    return float((points["x"].max() - points["x"].min()) * (points["y"].max() - points["y"].min()) * 0.8)


def interpolate_nk_distance(tfh: pd.DataFrame, nk: pd.DataFrame) -> pd.DataFrame:
    nk = nk.copy()
    nk["dist_border"] = griddata(
        points=tfh[["x", "y"]].values,
        values=tfh["dist_border"].values,
        xi=nk[["x", "y"]].values,
        method="linear",
    )
    return nk


def exclusion_scores(tfh: pd.DataFrame, nk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rep in sorted(tfh["replicate_id"].dropna().unique()):
        t_sub = tfh[tfh["replicate_id"] == rep].copy()
        n_sub = nk[nk["replicate_id"] == rep].copy()
        if len(t_sub) < 10 or len(n_sub) == 0:
            continue
        n_sub = interpolate_nk_distance(t_sub, n_sub)
        pc_tfh = t_sub[t_sub["dist_border"] < 0].copy()
        pc_nk = n_sub[n_sub["dist_border"] < 0].dropna(subset=["dist_border"]).copy()
        if len(pc_tfh) < 5:
            continue
        area = paracortex_area(pc_tfh)
        nk_density = len(pc_nk) / area if area > 0 else np.nan
        tfh_density = len(pc_tfh) / area if area > 0 else np.nan
        mean_tfh_distance = -pc_tfh["dist_border"].mean()
        score = mean_tfh_distance * nk_density / tfh_density if nk_density > 0 and tfh_density > 0 else np.nan
        rows.append(
            {
                "replicate_id": rep,
                "group": t_sub["group"].iloc[0],
                "tfh_distance": mean_tfh_distance,
                "nk_density": nk_density,
                "tfh_paracortex_density": tfh_density,
                "paracortex_area": area,
                "n_tfh_paracortex": len(pc_tfh),
                "n_nk_paracortex": len(pc_nk),
                "exclusion_score": score,
            }
        )
    return pd.DataFrame(rows)


def p_text(p: float) -> str:
    return "P < 0.0001" if p < 1e-4 else f"P = {p:.4g}"


def plot_score(scores: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    colors = {"young": "#4e79a7", "old": "#e15759"}
    data = [
        scores[scores["group"].str.lower() == "young"]["exclusion_score"].dropna().values,
        scores[scores["group"].str.lower() == "old"]["exclusion_score"].dropna().values,
    ]
    fig, ax = plt.subplots(figsize=(2.4, 3.3))
    bp = ax.boxplot(data, positions=[0, 1], widths=0.5, patch_artist=False, showfliers=False)
    for idx, color in enumerate([colors["young"], colors["old"]]):
        bp["boxes"][idx].set_color(color)
        bp["medians"][idx].set_color(color)
        bp["whiskers"][idx * 2].set_color(color)
        bp["whiskers"][idx * 2 + 1].set_color(color)
        bp["caps"][idx * 2].set_color(color)
        bp["caps"][idx * 2 + 1].set_color(color)
        x = np.random.default_rng(1).normal(idx, 0.04, size=len(data[idx]))
        ax.scatter(x, data[idx], color=color, edgecolors="none", s=25, zorder=3)
    if len(data[0]) > 1 and len(data[1]) > 1:
        pvalue = stats.ttest_ind(data[0], data[1], nan_policy="omit").pvalue
        ymax = max(np.nanmax(data[0]), np.nanmax(data[1]))
        ax.plot([0, 1], [ymax * 1.08, ymax * 1.08], color="black", linewidth=0.8)
        ax.text(0.5, ymax * 1.12, p_text(pvalue), ha="center", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Young", "Old"])
    ax.set_ylabel("Exclusion Score\nICOS+ CD4+ T cell & PC_NK")
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    out_dir = ensure_dir(project_root / "codex_result" / "fig3" / "exclusion_score")
    plot_dir = ensure_dir(project_root / "codex_result" / "fig3" / "plots")
    young = read_adata(project_root / "data" / "Adata" / "young.h5ad")
    old = read_adata(project_root / "data" / "Adata" / "old.h5ad")
    tfh = pd.concat([tfh_frame(young, "young"), tfh_frame(old, "old")], ignore_index=True)
    nk = pd.concat([nk_frame(young, "young"), nk_frame(old, "old")], ignore_index=True)
    scores = exclusion_scores(tfh, nk)
    tfh.to_csv(out_dir / "icos_cd4t_distance_cells.csv", index=False)
    nk.to_csv(out_dir / "nk_cells.csv", index=False)
    scores.to_csv(out_dir / "icos_cd4t_pc_nk_exclusion_scores.csv", index=False)
    plot_score(scores, plot_dir / "fig3i_icos_cd4t_pc_nk_exclusion_score")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 3i ICOS+ CD4+ T cell and PC_NK exclusion score.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

