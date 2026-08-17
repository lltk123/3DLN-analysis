import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests


ZONES = ["cortical", "medullary cord", "medullary sinus", "paracortical"]
ZONE_LABELS = {
    "cortical": "Cortex",
    "medullary cord": "Medullary cord",
    "medullary sinus": "Medullary sinus",
    "paracortical": "Paracortex",
}
AGE_LABELS = {"young": "Young", "old": "Old"}
COLORS = {"young": "#4E79A7", "old": "#E15759"}


def p_label(p):
    if pd.isna(p):
        return "n/a"
    if p < 1e-4:
        return "P < 0.0001"
    if p >= 0.05:
        return "ns"
    return f"P = {p:.3g}"


def load_area_and_mixing(shape_path: Path, mixing_path: Path):
    shape = pd.read_csv(shape_path)
    mixing = pd.read_csv(mixing_path)

    shape["sample_id"] = shape["sample_id"].astype(str).str.lower()
    shape["zone"] = shape["zone"].astype(str).str.lower()

    all_area = (
        shape[shape["zone"].eq("all")]
        .loc[:, ["sample_id", "z", "area"]]
        .rename(columns={"area": "all_area"})
    )

    zone_area = shape[shape["zone"].isin(ZONES)].copy()
    zone_area = zone_area.merge(all_area, on=["sample_id", "z"], how="left", validate="many_to_one")
    zone_area["raw_area_pct_total"] = zone_area["area"] / zone_area["all_area"] * 100.0

    mixing["sample_id"] = mixing["sample_id"].astype(str).str.lower()
    mixing["zone"] = mixing["zone"].astype(str).str.lower()
    mix_cols = [
        "sample_id",
        "z",
        "zone",
        "mixed_fraction_of_zone_present_grids",
        "zone_present_grid_count",
        "mixed_grid_count_with_zone",
        "mean_zone_fraction_in_zone_present_grids",
    ]
    zone_area = zone_area.merge(mixing[mix_cols], on=["sample_id", "z", "zone"], how="left")
    zone_area["mixing_degree"] = zone_area["mixed_fraction_of_zone_present_grids"].fillna(0.0)
    return zone_area


def apply_mixing_weighted_correction(zone_area):
    corrected_groups = []
    for (sample_id, z), group in zone_area.groupby(["sample_id", "z"], sort=False):
        group = group.copy()
        raw_sum = group["raw_area_pct_total"].sum()
        gap_to_100 = 100.0 - raw_sum

        weights = group["mixing_degree"].to_numpy(dtype=float)
        if np.isfinite(weights).sum() == 0 or np.nansum(weights) <= 0:
            weights = np.ones(len(group), dtype=float)
        else:
            weights = np.nan_to_num(weights, nan=0.0)
            weights = weights + 1e-9
        weight_fraction = weights / weights.sum()

        group["raw_sum_area_pct_total_by_z"] = raw_sum
        group["gap_to_100_by_z"] = gap_to_100
        group["mixing_weight_fraction"] = weight_fraction
        group["mixing_weighted_correction_pct"] = gap_to_100 * weight_fraction
        group["corrected_area_pct_total"] = (
            group["raw_area_pct_total"] + group["mixing_weighted_correction_pct"]
        )
        corrected_groups.append(group)

    corrected = pd.concat(corrected_groups, ignore_index=True)
    corrected["zone_label"] = corrected["zone"].map(ZONE_LABELS)
    corrected["age_group"] = corrected["sample_id"].map(AGE_LABELS)
    return corrected


def summarize_and_test(corrected):
    stat_rows = []
    for zone in ZONES:
        sub = corrected[corrected["zone"].eq(zone)]
        young = sub[sub["sample_id"].eq("young")]["corrected_area_pct_total"].dropna()
        old = sub[sub["sample_id"].eq("old")]["corrected_area_pct_total"].dropna()
        young_raw = sub[sub["sample_id"].eq("young")]["raw_area_pct_total"].dropna()
        old_raw = sub[sub["sample_id"].eq("old")]["raw_area_pct_total"].dropna()

        if len(young) > 0 and len(old) > 0:
            _, p_corr = stats.mannwhitneyu(young, old, alternative="two-sided")
            _, p_raw = stats.mannwhitneyu(young_raw, old_raw, alternative="two-sided")
        else:
            p_corr = np.nan
            p_raw = np.nan

        stat_rows.append(
            {
                "zone": zone,
                "zone_label": ZONE_LABELS[zone],
                "young_n_z": len(young),
                "old_n_z": len(old),
                "young_raw_mean_pct_total": young_raw.mean(),
                "old_raw_mean_pct_total": old_raw.mean(),
                "raw_old_minus_young": old_raw.mean() - young_raw.mean(),
                "raw_p_mannwhitney": p_raw,
                "young_corrected_mean_pct_total": young.mean(),
                "old_corrected_mean_pct_total": old.mean(),
                "corrected_old_minus_young": old.mean() - young.mean(),
                "corrected_p_mannwhitney": p_corr,
                "young_mean_mixing_degree": sub[sub["sample_id"].eq("young")]["mixing_degree"].mean(),
                "old_mean_mixing_degree": sub[sub["sample_id"].eq("old")]["mixing_degree"].mean(),
            }
        )

    stats_df = pd.DataFrame(stat_rows)
    q_col_map = {
        "raw_p_mannwhitney": "raw_q_bh_mannwhitney",
        "corrected_p_mannwhitney": "corrected_q_bh_mannwhitney",
    }
    for p_col, q_col in q_col_map.items():
        valid = stats_df[p_col].notna()
        q = np.full(len(stats_df), np.nan)
        if valid.any():
            q[valid.to_numpy()] = multipletests(stats_df.loc[valid, p_col], method="fdr_bh")[1]
        stats_df[q_col] = q

    sum_check = (
        corrected.groupby(["sample_id", "z"], as_index=False)
        .agg(
            raw_sum_area_pct_total=("raw_area_pct_total", "sum"),
            corrected_sum_area_pct_total=("corrected_area_pct_total", "sum"),
            total_correction_pct=("mixing_weighted_correction_pct", "sum"),
            max_abs_correction_pct=("mixing_weighted_correction_pct", lambda x: np.abs(x).max()),
        )
    )
    return stats_df, sum_check


def plot_area_comparison(corrected, stats_df, output_dir: Path):
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "Arial"

    metrics = [
        ("raw_area_pct_total", "Raw area (% of total tissue area)", "raw_q_bh_mannwhitney"),
        (
            "corrected_area_pct_total",
            "Mixing-corrected area (% of total tissue area)",
            "corrected_q_bh_mannwhitney",
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    positions = np.arange(len(ZONES))
    width = 0.32
    rng = np.random.default_rng(7)

    for ax, (value_col, ylabel, q_col) in zip(axes, metrics):
        for i, zone in enumerate(ZONES):
            sub = corrected[corrected["zone"].eq(zone)]
            for offset, sample_id in [(-width / 2, "young"), (width / 2, "old")]:
                vals = sub[sub["sample_id"].eq(sample_id)][value_col].dropna().to_numpy()
                pos = i + offset
                ax.boxplot(
                    vals,
                    positions=[pos],
                    widths=width * 0.85,
                    patch_artist=False,
                    showfliers=False,
                    boxprops=dict(linewidth=1.2, color=COLORS[sample_id]),
                    whiskerprops=dict(linewidth=1.0, color=COLORS[sample_id]),
                    capprops=dict(linewidth=1.0, color=COLORS[sample_id]),
                    medianprops=dict(linewidth=1.4, color=COLORS[sample_id]),
                )
                jitter = rng.normal(pos, 0.035, size=len(vals))
                ax.scatter(
                    jitter,
                    vals,
                    s=12,
                    color=COLORS[sample_id],
                    alpha=0.72,
                    edgecolors="none",
                    zorder=3,
                )

            q_val = stats_df.loc[stats_df["zone"].eq(zone), q_col].iloc[0]
            vals_all = sub[value_col].dropna()
            if len(vals_all) > 0:
                y = vals_all.max() + max(1.0, vals_all.max() - vals_all.min()) * 0.08
                ax.plot([i - width / 2, i + width / 2], [y, y], color="black", lw=0.8)
                ax.text(i, y, p_label(q_val), ha="center", va="bottom", fontsize=9, fontstyle="italic")

        ax.set_xticks(positions)
        ax.set_xticklabels([ZONE_LABELS[z] for z in ZONES], rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", direction="out", length=3, width=0.8)

    handles = [
        plt.Line2D([0], [0], color=COLORS["young"], lw=2, label="Young"),
        plt.Line2D([0], [0], color=COLORS["old"], lw=2, label="Old"),
    ]
    axes[1].legend(handles=handles, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ["svg", "png", "pdf"]:
        fig.savefig(output_dir / f"fig1c_area_mixing_corrected_comparison.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply Fig. 1c zone-mixing-weighted area correction.")
    parser.add_argument("--shape-path", type=Path, required=True, help="CSV containing per-z shape metrics.")
    parser.add_argument("--mixing-path", type=Path, required=True, help="CSV containing per-z zone-mixing metrics.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for corrected tables and plots.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    corrected = apply_mixing_weighted_correction(load_area_and_mixing(args.shape_path, args.mixing_path))
    stats_df, sum_check = summarize_and_test(corrected)

    corrected.to_csv(output_dir / "fig1c_area_mixing_corrected_values.csv", index=False)
    stats_df.to_csv(output_dir / "fig1c_area_mixing_corrected_statistics.csv", index=False)
    sum_check.to_csv(output_dir / "fig1c_area_mixing_corrected_sum_check.csv", index=False)

    with pd.ExcelWriter(output_dir / "fig1c_area_mixing_corrected_results.xlsx") as writer:
        corrected.to_excel(writer, sheet_name="corrected_values", index=False)
        stats_df.to_excel(writer, sheet_name="statistics", index=False)
        sum_check.to_excel(writer, sheet_name="sum_check", index=False)

    plot_area_comparison(corrected, stats_df, output_dir)

    print(f"Saved outputs to: {output_dir}")
    print("\nCorrected area statistics:")
    show_cols = [
        "zone_label",
        "young_corrected_mean_pct_total",
        "old_corrected_mean_pct_total",
        "corrected_old_minus_young",
        "corrected_q_bh_mannwhitney",
    ]
    print(stats_df[show_cols].to_string(index=False))
    print("\nCorrected sum check:")
    print(sum_check["corrected_sum_area_pct_total"].describe().to_string())


if __name__ == "__main__":
    main()
