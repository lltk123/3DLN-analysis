"""Fig. 2a-c: paracortical distance bins and marker expression.

This script extracts the core calculation from
<PROJECT_ROOT>

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad

Required AnnData fields
-----------------------
obs['label'], obs['T_subtypes_dis'], obs['z']; var_names include TARGET_MARKERS.

Outputs
-------
codex_result/fig2/marker_expression/
    t_cell_distance_qcut_source.csv
    t_cell_distance_qcut_cutpoints.csv
    young_marker_mean_by_z_distance_group.csv
    old_marker_mean_by_z_distance_group.csv
    marker_expression_by_distance_group.csv
    marker_expression_by_distance_group_display.csv
    heatmap_old_minus_young_by_group.csv
    heatmap_pvalues_by_group.csv
codex_result/fig2/
    2b_heatmap_diff.xlsx
    2b_heatmap_pvalues.xlsx
    2c_icos_expression.xlsx
codex_result/fig2/plots/
    fig2b_marker_expression_heatmap.svg/.png
    fig2c_icos_expression_by_distance_group.svg/.png
    fig2a_t_cell_distance_density.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .fig2_public_utils import (
    GROUP_DISPLAY,
    GROUP_LABELS,
    default_project_root,
    ensure_dir,
    get_expression_frame,
    p_to_stars,
    read_adata,
    save_figure,
    set_editable_svg_fonts,
    welch_ttest,
)


TARGET_MARKERS = [
    "ICOS",
    "CD45RO",
    "Granzyme B",
    "IFNG",
    "HLA-DR",
    "Ki67",
    "PD-1",
    "LAG3",
    "PD-L1",
    "Bcl-2",
    "TFAM",
    "HIF1A",
]


def prepare_t_cells(adata, sample_name: str, markers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = adata.obs.loc[:, ["label", "T_subtypes_dis", "z"]].copy()
    obs["T_subtypes_dis"] = pd.to_numeric(obs["T_subtypes_dis"], errors="coerce")
    obs = obs[(obs["label"] == "T cell") & obs["T_subtypes_dis"].notna()]
    obs = obs[obs["T_subtypes_dis"] < -20].copy()
    obs["dis_group"] = pd.qcut(obs["T_subtypes_dis"], q=3, labels=GROUP_LABELS)
    obs["sample"] = sample_name

    expr = get_expression_frame(adata[obs.index, :], markers)
    expr.index = obs.index
    return obs, expr


def cutpoint_table(obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, sub in obs.groupby("sample", observed=True):
        for group, group_df in sub.groupby("dis_group", observed=True):
            rows.append(
                {
                    "sample": sample,
                    "dis_group": group,
                    "display_group": GROUP_DISPLAY[str(group)],
                    "min_distance_um": group_df["T_subtypes_dis"].min(),
                    "max_distance_um": group_df["T_subtypes_dis"].max(),
                    "n_t_cells": len(group_df),
                }
            )
    return pd.DataFrame(rows)


def mean_expression_by_z_group(obs: pd.DataFrame, expr: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    work = pd.concat([obs[["z", "dis_group"]], expr], axis=1)
    mean_df = work.groupby(["z", "dis_group"], observed=True)[TARGET_MARKERS].mean().reset_index()
    mean_df.insert(0, "sample", sample_name)
    mean_df["display_group"] = mean_df["dis_group"].astype(str).map(GROUP_DISPLAY)
    return mean_df


def long_expression(mean_df: pd.DataFrame) -> pd.DataFrame:
    return mean_df.melt(
        id_vars=["sample", "z", "dis_group", "display_group"],
        value_vars=TARGET_MARKERS,
        var_name="marker",
        value_name="expression",
    )


def marker_heatmap_stats(long_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    diff_mat = pd.DataFrame(index=TARGET_MARKERS, columns=["DP", "IP", "OP"], dtype=float)
    pval_mat = pd.DataFrame(index=TARGET_MARKERS, columns=["DP", "IP", "OP"], dtype=float)

    for marker in TARGET_MARKERS:
        for display_group in ["DP", "IP", "OP"]:
            sub = long_df[(long_df["marker"] == marker) & (long_df["display_group"] == display_group)]
            young_vals = sub[sub["sample"] == "young"]["expression"]
            old_vals = sub[sub["sample"] == "old"]["expression"]
            diff_mat.loc[marker, display_group] = old_vals.mean() - young_vals.mean()
            pval_mat.loc[marker, display_group] = welch_ttest(old_vals, young_vals)
    return diff_mat, pval_mat


def plot_marker_heatmap(diff_mat: pd.DataFrame, pval_mat: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="white")
    annot = pval_mat.applymap(lambda p: "" if p_to_stars(p) == "ns" else p_to_stars(p))
    vmax = max(float(np.nanmax(np.abs(diff_mat.to_numpy()))), 1e-6)
    fig, ax = plt.subplots(figsize=(3.2, 4.0))
    sns.heatmap(
        diff_mat,
        cmap="vlag",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=annot,
        fmt="",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Delta MFI (Old versus Young)"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    save_figure(fig, out_base)
    plt.close(fig)


def plot_icos_expression(long_df: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    df = long_df[long_df["marker"] == "ICOS"].copy()
    df["display_group"] = pd.Categorical(df["display_group"], categories=["DP", "IP", "OP"], ordered=True)
    fig, ax = plt.subplots(figsize=(3.7, 3.2))
    sns.boxplot(
        data=df,
        x="display_group",
        y="expression",
        hue="sample",
        hue_order=["young", "old"],
        palette={"young": "#4e79a7", "old": "#e15759"},
        width=0.65,
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="display_group",
        y="expression",
        hue="sample",
        hue_order=["young", "old"],
        dodge=True,
        palette={"young": "#4e79a7", "old": "#e15759"},
        size=2,
        alpha=0.8,
        ax=ax,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], ["Young", "Old"], frameon=False, loc="upper right")
    ax.set_xlabel("")
    ax.set_ylabel("MFI of ICOS")
    sns.despine(ax=ax)
    save_figure(fig, out_base)
    plt.close(fig)


def plot_distance_density(obs: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    fig, axes = plt.subplots(2, 1, figsize=(4.0, 3.4), sharex=False, sharey=True)
    for ax, sample in zip(axes, ["young", "old"]):
        sub = obs[obs["sample"] == sample]
        sns.kdeplot(data=sub, x="T_subtypes_dis", fill=True, color="#4e79a7", alpha=0.35, ax=ax)
        for _, row in cutpoint_table(sub).iterrows():
            ax.axvspan(row["min_distance_um"], row["max_distance_um"], alpha=0.18)
        ax.set_ylabel("Relative density")
        ax.set_title(sample.capitalize())
        sns.despine(ax=ax)
    axes[-1].set_xlabel("Distance to PC Boundary (um)")
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    young = read_adata(project_root / "data" / "Adata" / "young.h5ad")
    old = read_adata(project_root / "data" / "Adata" / "old.h5ad")

    young_obs, young_expr = prepare_t_cells(young, "young", TARGET_MARKERS)
    old_obs, old_expr = prepare_t_cells(old, "old", TARGET_MARKERS)
    all_obs = pd.concat([young_obs, old_obs], axis=0)

    out_dir = ensure_dir(project_root / "codex_result" / "fig2" / "marker_expression")
    plot_dir = ensure_dir(project_root / "codex_result" / "fig2" / "plots")

    all_obs.reset_index(names="cell_id").to_csv(out_dir / "t_cell_distance_qcut_source.csv", index=False)
    cutpoint_table(all_obs).to_csv(out_dir / "t_cell_distance_qcut_cutpoints.csv", index=False)

    young_mean = mean_expression_by_z_group(young_obs, young_expr, "young")
    old_mean = mean_expression_by_z_group(old_obs, old_expr, "old")
    young_mean.to_csv(out_dir / "young_marker_mean_by_z_distance_group.csv", index=False)
    old_mean.to_csv(out_dir / "old_marker_mean_by_z_distance_group.csv", index=False)

    long_df = pd.concat([long_expression(young_mean), long_expression(old_mean)], ignore_index=True)
    long_df.to_csv(out_dir / "marker_expression_by_distance_group.csv", index=False)
    display_df = long_df.copy()
    display_df["group"] = display_df["display_group"]
    display_df["age_group"] = display_df["sample"]
    display_df.to_csv(out_dir / "marker_expression_by_distance_group_display.csv", index=False)

    diff_mat, pval_mat = marker_heatmap_stats(long_df)
    diff_mat.to_csv(out_dir / "heatmap_old_minus_young_by_group.csv")
    pval_mat.to_csv(out_dir / "heatmap_pvalues_by_group.csv")

    root_out = ensure_dir(project_root / "codex_result" / "fig2")
    diff_mat.to_excel(root_out / "2b_heatmap_diff.xlsx")
    pval_mat.to_excel(root_out / "2b_heatmap_pvalues.xlsx")
    long_df[long_df["marker"] == "ICOS"].to_excel(root_out / "2c_icos_expression.xlsx", index=False)
    long_df.to_excel(root_out / "Ext4_fgh_loc_exp.xlsx", index=False)

    plot_marker_heatmap(diff_mat, pval_mat, plot_dir / "fig2b_marker_expression_heatmap")
    plot_icos_expression(long_df, plot_dir / "fig2c_icos_expression_by_distance_group")
    plot_distance_density(all_obs, plot_dir / "fig2a_t_cell_distance_density")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 2a-c distance-binned marker expression.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

