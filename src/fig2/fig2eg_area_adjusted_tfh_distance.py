"""Fig. 2e,g: area-standardized distance of T-cell subtypes to the PC boundary.

This script is the public-code version of
<PROJECT_ROOT>

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad
codex_result/fig1/shape_area_mixing_corrected/fig1c_area_mixing_corrected_results.xlsx

Required fields
---------------
AnnData obs['T_subtypes'], obs['T_subtypes_dis'], obs['z'].
The Fig. 1c area workbook must contain the corrected paracortical area by z-panel.

Outputs
-------
codex_result/fig2/area_adjusted_tfh_distance/
    current_adata_obs_T_subtypes_distance_by_z_with_area_correction.csv
    current_adata_all_subtypes_mean_and_area_standardized_distance_summary.csv
    current_adata_Tfh_cells_area_standardized_distance_by_z.csv
    corrected_paracortex_area_used_for_distance_standardization.csv
    distance_area_standardization_metadata.csv
codex_result/fig2/area_adjusted_tfh_distance/plots_current_adata_obs_T_subtypes_dis/
    area_standardized_subtype_distance_old_minus_young.svg/.png
    tfh_area_standardized_distance_box.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .fig2_public_utils import (
    benjamini_hochberg,
    default_project_root,
    ensure_dir,
    p_to_stars,
    read_adata,
    save_figure,
    set_editable_svg_fonts,
    welch_ttest,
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


def subtype_distance_by_z(adata_path: Path, sample: str) -> pd.DataFrame:
    adata = read_adata(adata_path)
    obs = adata.obs.loc[:, ["T_subtypes", "T_subtypes_dis", "z"]].copy()
    obs["T_subtypes_dis"] = pd.to_numeric(obs["T_subtypes_dis"], errors="coerce")
    obs = obs.dropna(subset=["T_subtypes", "T_subtypes_dis", "z"])
    obs = obs[~obs["T_subtypes"].astype(str).isin(["Other", "nan", "None"])]
    grouped = (
        obs.groupby(["T_subtypes", "z"], observed=True)["T_subtypes_dis"]
        .agg(distance_um="mean", n_cells="size")
        .reset_index()
    )
    grouped["sample"] = sample
    grouped["display_subtype"] = grouped["T_subtypes"].map(DISPLAY_MAP).fillna(grouped["T_subtypes"].astype(str))
    return grouped


def _find_col(columns: list[str], candidates: list[str]) -> str:
    lower = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    for col in columns:
        low = col.lower()
        if any(candidate.lower() in low for candidate in candidates):
            return col
    raise KeyError(f"Could not find any column matching {candidates}")


def read_corrected_paracortex_area(area_xlsx: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(area_xlsx)
    sheet = "corrected_values" if "corrected_values" in xls.sheet_names else xls.sheet_names[0]
    area = pd.read_excel(area_xlsx, sheet_name=sheet)
    area.columns = [str(c).strip() for c in area.columns]

    zone_col = _find_col(list(area.columns), ["zone"])
    z_col = _find_col(list(area.columns), ["z"])
    age_col = _find_col(list(area.columns), ["age_group", "sample", "group"])
    corrected_pct_col = _find_col(list(area.columns), ["corrected_area_pct_total", "corrected area", "area_pct"])
    all_area_col = _find_col(list(area.columns), ["all_area", "total_area"])

    out = area.copy()
    out = out[out[zone_col].astype(str).str.lower().str.contains("paracort", na=False)].copy()
    out["sample"] = out[age_col].astype(str).str.lower().map({"young": "young", "old": "old"})
    out["z"] = out[z_col]
    out["corrected_area_pct_total"] = pd.to_numeric(out[corrected_pct_col], errors="coerce")
    out["all_area"] = pd.to_numeric(out[all_area_col], errors="coerce")
    out["corrected_paracortex_area"] = out["corrected_area_pct_total"] / 100.0 * out["all_area"]
    out = out.dropna(subset=["sample", "z", "corrected_paracortex_area"])
    return out[["sample", "z", "corrected_area_pct_total", "all_area", "corrected_paracortex_area"]]


def apply_area_standardization(distance_df: pd.DataFrame, area_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    merged = distance_df.merge(area_df, on=["sample", "z"], how="left")
    reference_area = float(merged["corrected_paracortex_area"].dropna().mean())
    merged["reference_area"] = reference_area
    merged["area_linear_scale"] = np.sqrt(merged["corrected_paracortex_area"])
    merged["reference_linear_scale"] = np.sqrt(reference_area)
    merged["area_standardized_distance_um"] = (
        merged["distance_um"] / merged["area_linear_scale"] * merged["reference_linear_scale"]
    )
    return merged, reference_area


def summarize_by_subtype(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subtype, sub in merged.groupby("display_subtype", observed=True):
        young = sub[sub["sample"] == "young"]
        old = sub[sub["sample"] == "old"]
        raw_p = welch_ttest(old["distance_um"], young["distance_um"])
        std_p = welch_ttest(old["area_standardized_distance_um"], young["area_standardized_distance_um"])
        rows.append(
            {
                "display_subtype": subtype,
                "raw_young_mean_um": young["distance_um"].mean(),
                "raw_old_mean_um": old["distance_um"].mean(),
                "raw_old_minus_young_um": old["distance_um"].mean() - young["distance_um"].mean(),
                "raw_pvalue": raw_p,
                "area_std_young_mean_um": young["area_standardized_distance_um"].mean(),
                "area_std_old_mean_um": old["area_standardized_distance_um"].mean(),
                "area_std_old_minus_young_um": old["area_standardized_distance_um"].mean()
                - young["area_standardized_distance_um"].mean(),
                "area_std_pvalue": std_p,
                "n_young_z": young["z"].nunique(),
                "n_old_z": old["z"].nunique(),
            }
        )
    out = pd.DataFrame(rows)
    out["area_std_qvalue"] = benjamini_hochberg(out["area_std_pvalue"])
    out["minus_log10_area_std_qvalue"] = -np.log10(out["area_std_qvalue"].clip(lower=1e-300))
    return out.sort_values("area_std_old_minus_young_um")


def linear_model_area_control(merged: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.formula.api as smf

    rows = []
    for subtype, sub in merged.dropna(subset=["distance_um", "corrected_paracortex_area"]).groupby(
        "display_subtype", observed=True
    ):
        if sub["sample"].nunique() < 2 or len(sub) < 5:
            continue
        work = sub.copy()
        work["is_old"] = (work["sample"] == "old").astype(int)
        model = smf.ols("distance_um ~ is_old + corrected_paracortex_area", data=work).fit()
        rows.append(
            {
                "display_subtype": subtype,
                "old_effect_um_controlled_for_area": model.params.get("is_old", np.nan),
                "pvalue": model.pvalues.get("is_old", np.nan),
                "area_effect_um_per_area_unit": model.params.get("corrected_paracortex_area", np.nan),
                "n_z_panels": len(work),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["qvalue"] = benjamini_hochberg(out["pvalue"])
    return out


def plot_subtype_bar(summary: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    plot_df = summary.copy()
    fig, ax = plt.subplots(figsize=(4.2, max(3.5, 0.28 * len(plot_df))))
    norm = plt.Normalize(0, max(1.0, float(plot_df["minus_log10_area_std_qvalue"].max())))
    cmap = plt.get_cmap("Reds")
    colors = [cmap(norm(v)) for v in plot_df["minus_log10_area_std_qvalue"]]
    y = np.arange(len(plot_df))
    ax.barh(y, plot_df["area_std_old_minus_young_um"], color=colors, edgecolor="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["display_subtype"])
    ax.set_xlabel("Standardized distance to PC Boundary (um)\nOld - Young")
    sns.despine(ax=ax)
    save_figure(fig, out_base)
    plt.close(fig)


def plot_tfh_box(merged: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set(style="ticks")
    tfh = merged[merged["display_subtype"] == "ICOS+ CD4+ T cell"].dropna(
        subset=["area_standardized_distance_um"]
    )
    fig, ax = plt.subplots(figsize=(2.2, 3.2))
    sns.boxplot(
        data=tfh,
        x="sample",
        y="area_standardized_distance_um",
        order=["young", "old"],
        palette={"young": "#4e79a7", "old": "#e15759"},
        width=0.55,
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=tfh,
        x="sample",
        y="area_standardized_distance_um",
        order=["young", "old"],
        palette={"young": "#4e79a7", "old": "#e15759"},
        size=3,
        alpha=0.85,
        ax=ax,
    )
    pvalue = stats.ttest_ind(
        tfh[tfh["sample"] == "young"]["area_standardized_distance_um"],
        tfh[tfh["sample"] == "old"]["area_standardized_distance_um"],
        equal_var=False,
        nan_policy="omit",
    ).pvalue
    ymax = tfh["area_standardized_distance_um"].max()
    ax.plot([0, 1], [ymax + 10, ymax + 10], color="black", linewidth=0.8)
    ax.text(0.5, ymax + 15, "P < 0.0001" if pvalue < 1e-4 else f"P = {pvalue:.3g}", ha="center")
    ax.set_xlabel("")
    ax.set_xticklabels(["Young", "Old"])
    ax.set_ylabel("Standardized distance\nto PC Boundary (um)")
    sns.despine(ax=ax)
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    result_dir = ensure_dir(project_root / "codex_result" / "fig2" / "area_adjusted_tfh_distance")
    plot_dir = ensure_dir(result_dir / "plots_current_adata_obs_T_subtypes_dis")
    area_xlsx = project_root / "codex_result" / "fig1" / "shape_area_mixing_corrected" / "fig1c_area_mixing_corrected_results.xlsx"

    distance_df = pd.concat(
        [
            subtype_distance_by_z(project_root / "data" / "Adata" / "young.h5ad", "young"),
            subtype_distance_by_z(project_root / "data" / "Adata" / "old.h5ad", "old"),
        ],
        ignore_index=True,
    )
    area_df = read_corrected_paracortex_area(area_xlsx)
    merged, reference_area = apply_area_standardization(distance_df, area_df)
    summary = summarize_by_subtype(merged)
    lm_summary = linear_model_area_control(merged)

    merged.to_csv(result_dir / "current_adata_obs_T_subtypes_distance_by_z_with_area_correction.csv", index=False)
    summary.to_csv(result_dir / "current_adata_all_subtypes_mean_and_area_standardized_distance_summary.csv", index=False)
    lm_summary.to_csv(result_dir / "current_adata_linear_model_area_control_summary.csv", index=False)
    area_df.to_csv(result_dir / "corrected_paracortex_area_used_for_distance_standardization.csv", index=False)
    pd.DataFrame(
        [
            {
                "reference_area": reference_area,
                "formula": "area_standardized_distance_um = distance_um / sqrt(corrected_paracortex_area) * sqrt(reference_area)",
            }
        ]
    ).to_csv(result_dir / "distance_area_standardization_metadata.csv", index=False)
    merged[merged["display_subtype"] == "ICOS+ CD4+ T cell"].to_csv(
        result_dir / "current_adata_Tfh_cells_area_standardized_distance_by_z.csv", index=False
    )

    plot_subtype_bar(summary, plot_dir / "area_standardized_subtype_distance_old_minus_young")
    plot_tfh_box(merged, plot_dir / "tfh_area_standardized_distance_box")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 2e,g area-standardized T-subtype distances.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

