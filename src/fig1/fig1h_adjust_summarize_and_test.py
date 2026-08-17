"""Residual-adjust curated dispersion values and calculate group statistics.

The correction exactly follows the existing area-density-distance residualisation:
raw diffuse fraction is regressed on seven standardized z-slice covariates;
the adjusted value is residual plus the global raw mean. Sample values are the
equal-weight means across retained z-slices. Welch's two-sided t-test and a
two-sided Mann-Whitney U test are reported separately at sample and z levels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats


COVARIATES = [
    "log10_grid_area_um2", "log10_total_cells", "log10_t_cells",
    "total_cell_density_per_10000um2", "t_cell_density_per_10000um2",
    "mean_nn_all_um", "mean_nn_t_um",
]
PALETTE = {"young": "#4E79A7", "old": "#E15759"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calc-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def residual_adjust(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = data.copy()
    out["log10_grid_area_um2"] = np.log10(out.grid_area_um2.replace(0, np.nan))
    out["log10_total_cells"] = np.log10(out.total_cells.replace(0, np.nan))
    out["log10_t_cells"] = np.log10(out.t_cells.replace(0, np.nan))
    out["adjusted_area_density_distance"] = np.nan
    fit = out.dropna(subset=["diffuse_fraction", *COVARIATES]).copy()
    if fit.shape[0] <= len(COVARIATES) + 2:
        raise ValueError("Insufficient valid z slices for residual adjustment.")
    y = fit.diffuse_fraction.to_numpy(float)
    design = [np.ones(fit.shape[0])]
    metadata = [{"term": "Intercept", "center": 0.0, "scale": 1.0}]
    for column in COVARIATES:
        values = fit[column].to_numpy(float)
        center, scale = float(values.mean()), float(values.std())
        design.append((values - center) / (scale + 1e-12))
        metadata.append({"term": column, "center": center, "scale": scale})
    design_matrix = np.column_stack(design)
    coefficients, *_ = np.linalg.lstsq(design_matrix, y, rcond=None)
    out.loc[fit.index, "adjusted_area_density_distance"] = y - design_matrix @ coefficients + y.mean()
    model = pd.DataFrame(metadata)
    model["coefficient"] = coefficients
    model["n_z_panels"] = fit.shape[0]
    model["response_mean"] = y.mean()
    return out, model


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, part in data.groupby("sample", sort=True):
        weights = part.t_cells.to_numpy(float)
        rows.append({
            "sample": sample, "pID": str(part.pID.iloc[0]), "age_group": str(part.age_group.iloc[0]),
            "n_z": int(part.z.nunique()), "component_size_threshold": int(part.component_size_threshold.iloc[0]),
            "mean_raw_diffuse_fraction": float(part.diffuse_fraction.mean()),
            "mean_adjusted_diffuse_fraction": float(part.adjusted_area_density_distance.mean()),
            "cell_weighted_raw_diffuse_fraction": float(np.average(part.diffuse_fraction, weights=weights)),
            "cell_weighted_adjusted_diffuse_fraction": float(np.average(part.adjusted_area_density_distance, weights=weights)),
        })
    return pd.DataFrame(rows)


def group_tests(frame: pd.DataFrame, value: str, level: str) -> dict[str, object]:
    young = frame.loc[frame.age_group.eq("young"), value].dropna().to_numpy(float)
    old = frame.loc[frame.age_group.eq("old"), value].dropna().to_numpy(float)
    welch = stats.ttest_ind(old, young, equal_var=False)
    mann = stats.mannwhitneyu(old, young, alternative="two-sided")
    return {
        "level": level, "metric": value, "n_young": young.size, "n_old": old.size,
        "young_mean": young.mean(), "old_mean": old.mean(), "old_minus_young": old.mean() - young.mean(),
        "welch_t": welch.statistic, "welch_two_sided_p": welch.pvalue,
        "mann_whitney_u": mann.statistic, "mann_whitney_two_sided_p": mann.pvalue,
    }


def plot_sample_means(summary: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_rows = []
    for column, ylabel in [
        ("mean_raw_diffuse_fraction", "Diffuse T cells (%)"),
        ("mean_adjusted_diffuse_fraction", "Adjusted Diffuse T cells (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(2.45, 2.75))
        values = []
        for group_index, group in enumerate(("young", "old"), start=1):
            part = summary.loc[summary.age_group.eq(group), ["pID", column]].copy()
            value = part[column].to_numpy(float) * 100
            values.append(value)
            color = PALETTE[group]
            ax.boxplot(
                [value], positions=[group_index], widths=0.42,
                patch_artist=False, showfliers=False, whis=1.5,
                boxprops={"color": color, "linewidth": 1.7},
                whiskerprops={"color": color, "linewidth": 1.5},
                capprops={"color": color, "linewidth": 1.5},
                medianprops={"color": color, "linewidth": 2.2},
            )
            offsets = np.linspace(-0.055, 0.055, value.size)
            ax.scatter(
                group_index + offsets, value, s=30, color=color,
                edgecolor="white", linewidth=0.55, zorder=3,
            )
            for pid, y_value in zip(part["pID"].astype(str), value):
                plot_rows.append({
                    "metric": column, "age_group": group,
                    "pID": pid, "value_percent": y_value,
                })

        p = float(stats.ttest_ind(values[1], values[0], equal_var=False).pvalue)
        combined = np.concatenate(values)
        data_span = max(float(np.ptp(combined)), 1.0)
        bracket_y = float(combined.max() + data_span * 0.18)
        label_gap = data_span * 0.035
        ax.plot([1.05, 1.95], [bracket_y, bracket_y], color="black", lw=0.75, clip_on=False)
        p_text = r"$P < 0.0001$" if p < 0.0001 else rf"$P = {p:.2g}$"
        ax.text(1.5, bracket_y + label_gap, p_text, ha="center", va="bottom", fontsize=8.5)

        lower = float(combined.min() - data_span * 0.13)
        upper = float(bracket_y + data_span * 0.20)
        ax.set_ylim(lower, upper)
        ax.set_xlim(0.68, 2.32)
        ax.set_xticks([1, 2], ["Young", "Old"])
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", labelsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout(pad=0.7)
        stem = out_dir / column
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
        fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(plot_rows).to_csv(out_dir / "sample_level_plot_source_data.csv", index=False)
    (out_dir / "figure_notes.txt").write_text(
        "Each point is one biological sample (n=6 per group).\n"
        "Boxes show the interquartile range; center line is the median; whiskers use 1.5x IQR.\n"
        "P values are from two-sided Welch t-tests on sample-level means.\n"
        "SVG is the primary editable vector export; PDF, 600-dpi PNG and TIFF are also provided.\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.calc_dir / "edge15um_fixed128_raw_by_z.csv", dtype={"pID": str})
    raw["age_group"] = raw.age_group.astype(str).str.lower()
    adjusted, correction = residual_adjust(raw)
    summary = summarize(adjusted)
    tests = pd.DataFrame([
        group_tests(adjusted, "diffuse_fraction", "z_panel_descriptive_raw"),
        group_tests(adjusted, "adjusted_area_density_distance", "z_panel_descriptive_adjusted"),
        group_tests(summary, "mean_raw_diffuse_fraction", "sample_mean_primary_raw"),
        group_tests(summary, "mean_adjusted_diffuse_fraction", "sample_mean_sensitivity_adjusted"),
    ])
    adjusted.to_csv(args.out_dir / "edge15um_fixed128_area_density_distance_adjusted_by_z.csv", index=False)
    summary.to_csv(args.out_dir / "edge15um_fixed128_sample_summary.csv", index=False)
    tests.to_csv(args.out_dir / "edge15um_fixed128_young_old_statistics.csv", index=False)
    correction.to_csv(args.out_dir / "area_density_distance_correction_model.csv", index=False)
    with pd.ExcelWriter(args.out_dir / "fixed15um_128_dispersion_results.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="sample_summary", index=False)
        tests.to_excel(writer, sheet_name="young_old_statistics", index=False)
        adjusted.to_excel(writer, sheet_name="by_z_adjusted", index=False)
        correction.to_excel(writer, sheet_name="correction_model", index=False)
    plot_sample_means(summary, args.out_dir / "plots")
    print("[DONE]", args.out_dir / "fixed15um_128_dispersion_results.xlsx")


if __name__ == "__main__":
    main()
