"""Fig. 2h: border ICOS+ CD4+ T-cell fraction.

This script extracts the border ICOS+ CD4+ T-cell calculation from
<PROJECT_ROOT>

Definition
----------
ICOS+ CD4+ T cells correspond to obs['T_subtypes'] == 'Tfh cells'. The border
fraction is calculated per z-panel as the fraction of these cells with
obs['T_subtypes_dis'] > -20.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad

Outputs
-------
codex_result/fig2/border_icos/
    border_icos_cd4t_proportion_by_z.csv
    border_icos_cd4t_statistics.csv
codex_result/fig2/
    2h_border_icoscd4t_proportion.xlsx
codex_result/fig2/plots/
    fig2h_border_icos_cd4t_fraction.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats

from .fig2_public_utils import default_project_root, ensure_dir, read_adata, save_figure, set_editable_svg_fonts


TFH_LABELS = {"Tfh cells", "Tfh cells ICOS+", "ICOS+ CD4+ T cell"}


def border_fraction_by_z(adata_path: Path, sample: str) -> pd.DataFrame:
    adata = read_adata(adata_path)
    cols = ["label", "T_subtypes", "T_subtypes_dis", "z"]
    missing = [col for col in cols if col not in adata.obs.columns]
    if missing:
        raise KeyError(f"Missing required obs columns: {missing}")
    obs = adata.obs.loc[:, cols].copy()
    obs["T_subtypes_dis"] = pd.to_numeric(obs["T_subtypes_dis"], errors="coerce")
    obs = obs[(obs["label"] == "T cell") & obs["T_subtypes"].astype(str).isin(TFH_LABELS)]
    obs = obs.dropna(subset=["T_subtypes_dis", "z"])

    rows = []
    for z, sub in obs.groupby("z", observed=True):
        rows.append(
            {
                "sample": sample,
                "z": z,
                "n_icos_cd4t": len(sub),
                "n_border_icos_cd4t": int((sub["T_subtypes_dis"] > -20).sum()),
                "border_icos_cd4t_fraction": float((sub["T_subtypes_dis"] > -20).mean()),
                "border_icos_cd4t_percent": float((sub["T_subtypes_dis"] > -20).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def statistics_table(df: pd.DataFrame) -> pd.DataFrame:
    young = df[df["sample"] == "young"]["border_icos_cd4t_percent"].dropna()
    old = df[df["sample"] == "old"]["border_icos_cd4t_percent"].dropna()
    # The original Fig2.ipynb used scipy.stats.ttest_ind without equal_var=False.
    pvalue = stats.ttest_ind(young, old, nan_policy="omit").pvalue
    return pd.DataFrame(
        [
            {
                "test": "two-sided Student t-test",
                "young_mean_percent": young.mean(),
                "old_mean_percent": old.mean(),
                "old_minus_young_percent": old.mean() - young.mean(),
                "pvalue": pvalue,
                "n_young_z": len(young),
                "n_old_z": len(old),
            }
        ]
    )


def plot_border_fraction(df: pd.DataFrame, stats_df: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    fig, ax = plt.subplots(figsize=(2.2, 3.2))
    sns.boxplot(
        data=df,
        x="sample",
        y="border_icos_cd4t_percent",
        order=["young", "old"],
        palette={"young": "#4e79a7", "old": "#e15759"},
        width=0.55,
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="sample",
        y="border_icos_cd4t_percent",
        order=["young", "old"],
        palette={"young": "#4e79a7", "old": "#e15759"},
        size=3,
        alpha=0.85,
        ax=ax,
    )
    ymax = df["border_icos_cd4t_percent"].max()
    pvalue = float(stats_df["pvalue"].iloc[0])
    label = "P < 0.0001" if pvalue < 1e-4 else f"P = {pvalue:.3g}"
    ax.plot([0, 1], [ymax + 3, ymax + 3], color="black", linewidth=0.8)
    ax.text(0.5, ymax + 4.5, label, ha="center")
    ax.set_xlabel("")
    ax.set_xticklabels(["Young", "Old"])
    ax.set_ylabel("Border\nICOS+ CD4+ T cell (%)")
    sns.despine(ax=ax)
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    out_dir = ensure_dir(project_root / "codex_result" / "fig2" / "border_icos")
    plot_dir = ensure_dir(project_root / "codex_result" / "fig2" / "plots")
    df = pd.concat(
        [
            border_fraction_by_z(project_root / "data" / "Adata" / "young.h5ad", "young"),
            border_fraction_by_z(project_root / "data" / "Adata" / "old.h5ad", "old"),
        ],
        ignore_index=True,
    )
    stats_df = statistics_table(df)
    df.to_csv(out_dir / "border_icos_cd4t_proportion_by_z.csv", index=False)
    stats_df.to_csv(out_dir / "border_icos_cd4t_statistics.csv", index=False)
    df.to_excel(project_root / "codex_result" / "fig2" / "2h_border_icoscd4t_proportion.xlsx", index=False)
    plot_border_fraction(df, stats_df, plot_dir / "fig2h_border_icos_cd4t_fraction")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 2h border ICOS+ CD4+ T-cell fraction.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

