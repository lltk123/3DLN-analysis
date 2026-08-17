"""Fig. 2d: T-cell subtype redistribution across paracortical distance bins.

This script keeps the key calculations from
<PROJECT_ROOT>
and the final marker-expression context used for Fig. 2d.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad

Required AnnData fields
-----------------------
obs['label'], obs['T_subtypes'], obs['T_subtypes_dis'], obs['z'].

Outputs
-------
codex_result/fig2/subtype_qcut_distribution/
    selected_t_subtypes_with_groupwise_qcut_dis_group.csv
    groupwise_qcut_distance_cutpoint_summary.csv
    T_subtype_groupwise_qcut_fraction_log2fc.csv
    T_subtype_OP_occupancy_by_zpanel.csv
    T_subtype_OP_occupancy_OR_zpanel.csv
codex_result/fig2/plots/
    T_subtype_groupwise_qcut_log2fc_heatmap.svg/.png
    T_subtype_OP_occupancy_OR_zpanel_forest.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import fisher_exact

from .fig2_public_utils import (
    GROUP_DISPLAY,
    GROUP_LABELS,
    benjamini_hochberg,
    default_project_root,
    ensure_dir,
    p_to_stars,
    read_adata,
    save_figure,
    set_editable_svg_fonts,
)


DISPLAY_MAP = {
    "Tfh cells": "ICOS+ CD4+ T cell",
    "Tfh cells ICOS+": "ICOS+ CD4+ T cell",
    "PDL1+ CD4+ T cell": "PDL1+ CD4+ T cell",
    "CD45RO+ CD4+ T cell": "CD45RO+ CD4+ T cell",
    "TFAMmid CD4+ T cell": "TFAMmid CD4+ T cell",
    "TFAMdim CD4+ T cell": "TFAMdim CD4+ T cell",
    "Bcl-2+ TFAMbright CD4+ T cell": "Bcl-2+ TFAMbright CD4+ T cell",
    "ICOS+ Treg": "ICOS+ Treg",
    "T cells CD4+ Mixed": "Mixed CD4+ T cell",
    "Mixed CD4+ T cell": "Mixed CD4+ T cell",
    "CD45RO+ PD-1+ CD8+ T cell": "CD45RO+ PD-1+ CD8+ T cell",
    "T cells CD8+ Mixed": "Mixed CD8+ T cell",
    "Mixed CD8+ T cell": "Mixed CD8+ T cell",
}

DEFAULT_ORDER = [
    "ICOS+ CD4+ T cell",
    "PDL1+ CD4+ T cell",
    "CD45RO+ CD4+ T cell",
    "TFAMmid CD4+ T cell",
    "TFAMdim CD4+ T cell",
    "Bcl-2+ TFAMbright CD4+ T cell",
    "ICOS+ Treg",
    "Mixed CD4+ T cell",
    "CD45RO+ PD-1+ CD8+ T cell",
    "Mixed CD8+ T cell",
]


def read_t_subtypes(adata_path: Path, sample: str) -> pd.DataFrame:
    adata = read_adata(adata_path)
    obs = adata.obs.loc[:, ["label", "T_subtypes", "T_subtypes_dis", "z"]].copy()
    obs["T_subtypes_dis"] = pd.to_numeric(obs["T_subtypes_dis"], errors="coerce")
    obs = obs[(obs["label"] == "T cell") & obs["T_subtypes_dis"].notna()]
    obs = obs[obs["T_subtypes_dis"] < -20].copy()
    obs["dis_group"] = pd.qcut(obs["T_subtypes_dis"], q=3, labels=GROUP_LABELS)
    obs["sample"] = sample
    obs["display_subtype"] = obs["T_subtypes"].map(DISPLAY_MAP).fillna(obs["T_subtypes"].astype(str))
    obs = obs[~obs["display_subtype"].isin(["Other", "nan", "None"])]
    return obs.reset_index(names="cell_id")


def cutpoint_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, sample_df in df.groupby("sample", observed=True):
        for group, group_df in sample_df.groupby("dis_group", observed=True):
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


def subtype_fraction_log2fc(df: pd.DataFrame, subtype_order: list[str]) -> pd.DataFrame:
    rows = []
    eps = 0.5
    for subtype in subtype_order:
        for group in GROUP_LABELS:
            group_df = df[df["dis_group"] == group]
            old_total = int((group_df["sample"] == "old").sum())
            young_total = int((group_df["sample"] == "young").sum())
            old_count = int(((group_df["sample"] == "old") & (group_df["display_subtype"] == subtype)).sum())
            young_count = int(((group_df["sample"] == "young") & (group_df["display_subtype"] == subtype)).sum())
            old_fraction = old_count / old_total if old_total else np.nan
            young_fraction = young_count / young_total if young_total else np.nan
            log2fc = np.log2((old_count + eps) / (old_total + eps) / ((young_count + eps) / (young_total + eps)))
            _, pvalue = fisher_exact([[old_count, old_total - old_count], [young_count, young_total - young_count]])
            rows.append(
                {
                    "display_subtype": subtype,
                    "dis_group": group,
                    "display_group": GROUP_DISPLAY[group],
                    "old_count": old_count,
                    "old_total": old_total,
                    "old_fraction": old_fraction,
                    "young_count": young_count,
                    "young_total": young_total,
                    "young_fraction": young_fraction,
                    "log2fc_fraction_old_vs_young": log2fc,
                    "pvalue": pvalue,
                }
            )
    out = pd.DataFrame(rows)
    out["qvalue"] = benjamini_hochberg(out["pvalue"])
    return out


def op_occupancy_by_z(df: pd.DataFrame, subtype_order: list[str]) -> pd.DataFrame:
    rows = []
    for (sample, z, subtype), sub in df.groupby(["sample", "z", "display_subtype"], observed=True):
        if subtype not in subtype_order:
            continue
        op_count = int((sub["dis_group"] == "high").sum())
        total_count = int(len(sub))
        rows.append(
            {
                "sample": sample,
                "z": z,
                "display_subtype": subtype,
                "op_count": op_count,
                "total_count": total_count,
                "op_fraction": op_count / total_count if total_count else np.nan,
            }
        )
    return pd.DataFrame(rows)


def op_occupancy_or_by_z(z_df: pd.DataFrame, subtype_order: list[str]) -> pd.DataFrame:
    rows = []
    eps = 0.5
    for subtype in subtype_order:
        sub = z_df[z_df["display_subtype"] == subtype].copy()
        sub["logit_op"] = np.log((sub["op_count"] + eps) / (sub["total_count"] - sub["op_count"] + eps))
        young = sub[sub["sample"] == "young"]["logit_op"].dropna()
        old = sub[sub["sample"] == "old"]["logit_op"].dropna()
        if len(young) < 2 or len(old) < 2:
            diff = pvalue = ci_low = ci_high = np.nan
        else:
            diff = old.mean() - young.mean()
            pvalue = stats.ttest_ind(old, young, equal_var=False, nan_policy="omit").pvalue
            se = np.sqrt(old.var(ddof=1) / len(old) + young.var(ddof=1) / len(young))
            df_num = (old.var(ddof=1) / len(old) + young.var(ddof=1) / len(young)) ** 2
            df_den = (old.var(ddof=1) / len(old)) ** 2 / (len(old) - 1) + (young.var(ddof=1) / len(young)) ** 2 / (len(young) - 1)
            dof = df_num / df_den if df_den > 0 else np.nan
            tcrit = stats.t.ppf(0.975, dof) if np.isfinite(dof) else np.nan
            ci_low = diff - tcrit * se
            ci_high = diff + tcrit * se
        rows.append(
            {
                "display_subtype": subtype,
                "log_odds_ratio_old_vs_young": diff,
                "odds_ratio": np.exp(diff) if np.isfinite(diff) else np.nan,
                "or_ci_low": np.exp(ci_low) if np.isfinite(ci_low) else np.nan,
                "or_ci_high": np.exp(ci_high) if np.isfinite(ci_high) else np.nan,
                "pvalue": pvalue,
                "n_young_z": len(young),
                "n_old_z": len(old),
            }
        )
    out = pd.DataFrame(rows)
    out["qvalue"] = benjamini_hochberg(out["pvalue"])
    out["stars"] = out["qvalue"].map(p_to_stars)
    return out


def ordered_subtypes(or_df: pd.DataFrame) -> list[str]:
    order = or_df.sort_values("odds_ratio", ascending=True)["display_subtype"].tolist()
    return [x for x in order if x in DEFAULT_ORDER] + [x for x in DEFAULT_ORDER if x not in order]


def plot_log2fc_heatmap(frac_df: pd.DataFrame, row_order: list[str], out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="white")
    mat = frac_df.pivot(index="display_subtype", columns="display_group", values="log2fc_fraction_old_vs_young")
    mat = mat.reindex(index=row_order, columns=["DP", "IP", "OP"])
    vmax = max(float(np.nanmax(np.abs(mat.to_numpy()))), 1e-6)
    fig, ax = plt.subplots(figsize=(3.0, 4.0))
    sns.heatmap(
        mat,
        cmap="vlag",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "log2FC fraction (Old / Young)"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    save_figure(fig, out_base)
    plt.close(fig)


def plot_op_forest(or_df: pd.DataFrame, row_order: list[str], out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    plot_df = or_df.set_index("display_subtype").reindex(row_order).reset_index()
    fig, ax = plt.subplots(figsize=(3.7, 4.0))
    y = np.arange(len(plot_df))
    ax.errorbar(
        plot_df["odds_ratio"],
        y,
        xerr=[plot_df["odds_ratio"] - plot_df["or_ci_low"], plot_df["or_ci_high"] - plot_df["odds_ratio"]],
        fmt="o",
        color="#8f8f8f",
        ecolor="#8f8f8f",
        mec="black",
        mfc="#bdbdbd",
        ms=5,
        capsize=0,
    )
    for i, row in plot_df.iterrows():
        star = row["stars"]
        if star != "ns" and np.isfinite(row["or_ci_high"]):
            ax.text(row["or_ci_high"] * 1.15, i, star, va="center", ha="left", fontsize=8)
    ax.axvline(1, linestyle="--", color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["display_subtype"])
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio for OP occupancy\n(Old versus Young)")
    sns.despine(ax=ax)
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    young = read_t_subtypes(project_root / "data" / "Adata" / "young.h5ad", "young")
    old = read_t_subtypes(project_root / "data" / "Adata" / "old.h5ad", "old")
    df = pd.concat([young, old], ignore_index=True)
    subtype_order = [s for s in DEFAULT_ORDER if s in set(df["display_subtype"])]

    out_dir = ensure_dir(project_root / "codex_result" / "fig2" / "subtype_qcut_distribution")
    plot_dir = ensure_dir(project_root / "codex_result" / "fig2" / "plots")

    df[df["display_subtype"].isin(subtype_order)].to_csv(out_dir / "selected_t_subtypes_with_groupwise_qcut_dis_group.csv", index=False)
    cutpoint_table(df).to_csv(out_dir / "groupwise_qcut_distance_cutpoint_summary.csv", index=False)

    frac_df = subtype_fraction_log2fc(df, subtype_order)
    frac_df.to_csv(out_dir / "T_subtype_groupwise_qcut_fraction_log2fc.csv", index=False)

    z_df = op_occupancy_by_z(df, subtype_order)
    z_df.to_csv(out_dir / "T_subtype_OP_occupancy_by_zpanel.csv", index=False)
    or_df = op_occupancy_or_by_z(z_df, subtype_order)
    or_df.to_csv(out_dir / "T_subtype_OP_occupancy_OR_zpanel.csv", index=False)

    row_order = ordered_subtypes(or_df)
    plot_log2fc_heatmap(frac_df, row_order, plot_dir / "T_subtype_groupwise_qcut_log2fc_heatmap")
    plot_op_forest(or_df, row_order, plot_dir / "T_subtype_OP_occupancy_OR_zpanel_forest")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 2d T-cell subtype OP redistribution.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

