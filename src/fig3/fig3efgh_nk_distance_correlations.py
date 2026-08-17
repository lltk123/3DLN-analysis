"""Fig. 3e-h: NK-cell abundance versus ICOS+ CD4+ T-cell boundary distance.

The script calculates z-panel-level relationships between the mean distance of
ICOS+ CD4+ T cells to the paracortical boundary and either total LN NK fraction
or paracortical NK fraction among total NK cells.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad

Outputs
-------
codex_result/fig3/nk_distance/
    nk_of_ln_vs_icos_distance.csv
    pc_nk_of_total_nk_vs_icos_distance.csv
codex_result/fig3/plots/
    fig3ef_nk_of_ln_vs_icos_distance_young/old.svg/.png
    fig3gh_pc_nk_of_total_nk_vs_icos_distance_young/old.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import linregress

from .fig3_public_utils import default_project_root, ensure_dir, read_adata, require_columns, save_figure, set_editable_svg_fonts


TARGET_ALIASES = ["Tfh cells ICOS+", "Tfh cells", "ICOS+ CD4+ T cell"]


def tfh_distance_by_z(obs: pd.DataFrame) -> pd.Series:
    require_columns(obs, ["T_subtypes", "T_subtypes_dis", "z"], "AnnData obs")
    frame = obs.loc[obs["T_subtypes"].isin(TARGET_ALIASES), ["z", "T_subtypes_dis"]].copy()
    frame["T_subtypes_dis"] = pd.to_numeric(frame["T_subtypes_dis"], errors="coerce")
    return frame.dropna().groupby("z", observed=True)["T_subtypes_dis"].mean()


def label_count_by_z(obs: pd.DataFrame, zone: str | None = None) -> pd.DataFrame:
    require_columns(obs, ["z", "label"], "AnnData obs")
    work = obs
    if zone is not None:
        require_columns(obs, ["zone"], "AnnData obs")
        work = obs[obs["zone"] == zone]
    return work.groupby(["z", "label"], observed=True).size().unstack(fill_value=0)


def ratio_frame(adata, sample: str, mode: str) -> pd.DataFrame:
    obs = adata.obs
    distance = tfh_distance_by_z(obs)
    all_counts = label_count_by_z(obs)
    nk = all_counts.get("NK", pd.Series(index=all_counts.index, dtype=float)).replace(0, pd.NA)
    if mode == "nk_of_ln":
        ratio = nk / all_counts.sum(axis=1)
        x_name = "NK_LN"
    elif mode == "pc_nk_of_total_nk":
        pc_counts = label_count_by_z(obs, zone="paracortical")
        ratio = pc_counts.get("NK", pd.Series(index=all_counts.index, dtype=float)) / nk
        x_name = "PC_NK"
    else:
        raise ValueError(mode)
    result = pd.concat([ratio.rename(x_name), distance.rename("Distance")], axis=1).dropna()
    result["sample"] = sample
    if len(result) > 1:
        slope, intercept, r_value, p_value, stderr = linregress(result[x_name], result["Distance"])
        result["r_value"] = r_value
        result["p_value"] = p_value
        result["slope"] = slope
    return result.reset_index().rename(columns={"z": "z"})


def p_text(p: float) -> str:
    return "P < 0.0001" if p < 1e-4 else f"P = {p:.3g}"


def plot_regression(df: pd.DataFrame, x_col: str, xlabel: str, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    colors = {"young": "#4e79a7", "old": "#e15759"}
    for sample in ["young", "old"]:
        sub = df[df["sample"] == sample].dropna(subset=[x_col, "Distance"])
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        sns.regplot(
            data=sub,
            x=x_col,
            y="Distance",
            color=colors[sample],
            scatter_kws={"s": 25, "alpha": 0.9},
            line_kws={"linewidth": 1.0},
            ax=ax,
        )
        if len(sub) > 1:
            _, _, r_value, p_value, _ = linregress(sub[x_col], sub["Distance"])
            ax.text(0.62, 0.92, p_text(p_value), transform=ax.transAxes, fontsize=9)
            ax.text(0.62, 0.84, f"R = {r_value:.2f}", transform=ax.transAxes, fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Distance of ICOS+ CD4+ T cells\nto PC boundary (um)")
        ax.set_title(sample.capitalize())
        save_figure(fig, out_base.with_name(f"{out_base.name}_{sample}"))
        plt.close(fig)


def run(project_root: Path) -> None:
    out_dir = ensure_dir(project_root / "codex_result" / "fig3" / "nk_distance")
    plot_dir = ensure_dir(project_root / "codex_result" / "fig3" / "plots")
    young = read_adata(project_root / "data" / "Adata" / "young.h5ad")
    old = read_adata(project_root / "data" / "Adata" / "old.h5ad")
    for mode, x_col, xlabel, plot_name in [
        ("nk_of_ln", "NK_LN", "NK cells\n(% of total LN cells)", "fig3ef_nk_of_ln_vs_icos_distance"),
        ("pc_nk_of_total_nk", "PC_NK", "Paracortical NK cells\n(% of total NK cells)", "fig3gh_pc_nk_of_total_nk_vs_icos_distance"),
    ]:
        df = pd.concat([ratio_frame(young, "young", mode), ratio_frame(old, "old", mode)], ignore_index=True)
        df.to_csv(out_dir / f"{mode}_vs_icos_distance.csv", index=False)
        plot_regression(df, x_col, xlabel, plot_dir / plot_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 3e-h NK-distance correlations.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

