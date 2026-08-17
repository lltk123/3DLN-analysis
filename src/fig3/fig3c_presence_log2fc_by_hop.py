"""Fig. 3c: centre-cell-level presence fraction by Delaunay hop.

For each external ICOS+ CD4+ T/Tfh centre cell, a cell type is considered
present in a hop when the corresponding sum-pooled count is greater than zero.
Presence fractions are compared between young and old samples using Fisher's
exact test, followed by Benjamini-Hochberg correction across cell type-by-hop
comparisons.

Prerequisite
------------
Run fig3b_delaunay_sumpool_xgboost.py first to generate sum-pooled features.

Outputs
-------
codex_result/fig3/nk_enrichment_exploration/presence_log2fc_by_hop/
    presence_fraction_log2fc_by_celltype_hop.csv
    presence_fraction_log2fc_by_celltype_hop.xlsx
    immune_only_presence_fraction_log2fc_by_celltype_hop.csv
    immune_only_presence_log2fc_by_hop_lineplot.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .fig3_public_utils import benjamini_hochberg, default_project_root, ensure_dir, save_figure, set_editable_svg_fonts


TARGET_LABEL = "Tfh cells ICOS+"
IMMUNE_CELL_TYPES = ["NK", "B cell", "Macrophages", "DC"]
EPS = 1e-9


def hop_col(label: str, hop: int) -> str:
    return label if hop == 1 else f"{label}.{hop - 1}"


def presence_summary(young_pool: pd.DataFrame, old_pool: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    rows = []
    for label in labels:
        for hop in [1, 2, 3]:
            col = hop_col(label, hop)
            if col not in young_pool.columns or col not in old_pool.columns:
                continue
            y_present = young_pool[col].fillna(0).to_numpy() > 0
            o_present = old_pool[col].fillna(0).to_numpy() > 0
            y_pos = int(y_present.sum())
            y_neg = int(len(y_present) - y_pos)
            o_pos = int(o_present.sum())
            o_neg = int(len(o_present) - o_pos)
            table = np.array([[y_pos, y_neg], [o_pos, o_neg]])
            odds_ratio, fisher_p = stats.fisher_exact(table)
            y_frac = y_pos / len(y_present)
            o_frac = o_pos / len(o_present)
            rows.append(
                {
                    "label": label,
                    "hop": hop,
                    "young_positive": y_pos,
                    "young_total": len(y_present),
                    "old_positive": o_pos,
                    "old_total": len(o_present),
                    "young_presence_fraction": y_frac,
                    "old_presence_fraction": o_frac,
                    "fraction_delta_old_minus_young": o_frac - y_frac,
                    "log2fc_old_vs_young": np.log2((o_frac + EPS) / (y_frac + EPS)),
                    "odds_ratio_old_vs_young": odds_ratio,
                    "fisher_p": fisher_p,
                }
            )
    out = pd.DataFrame(rows)
    out["fisher_p_adj_BH"] = benjamini_hochberg(out["fisher_p"])
    out["neg_log10_fisher_p_adj_BH"] = -np.log10(np.clip(out["fisher_p_adj_BH"], 1e-300, 1.0))
    return out.sort_values(["label", "hop"]).reset_index(drop=True)


def q_text(q: float) -> str:
    if not np.isfinite(q):
        return "ns"
    if q < 1e-4:
        return "q < 0.0001"
    if q < 0.05:
        return f"q = {q:.2g}"
    return "ns"


def plot_immune_line(summary: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    sns.set_theme(style="ticks", rc={"font.family": "Arial"})
    plot_df = summary[summary["label"].isin(IMMUNE_CELL_TYPES)].copy()
    palette = {"NK": "#2F55E7", "B cell": "#E64B35", "Macrophages": "#5BC0D6", "DC": "#8491BD"}
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    for label in IMMUNE_CELL_TYPES:
        sub = plot_df[plot_df["label"] == label].sort_values("hop")
        ax.plot(sub["hop"], sub["log2fc_old_vs_young"], color=palette[label], marker="o", linewidth=1.5, label=label)
        first = sub[sub["hop"] == 1]
        if not first.empty:
            row = first.iloc[0]
            ax.text(1.04, row["log2fc_old_vs_young"], q_text(row["fisher_p_adj_BH"]), fontsize=7, va="center")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.6)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["hop-1", "hop-2", "hop-3"])
    ax.set_xlabel("Delaunay neighbourhood hop")
    ax.set_ylabel("log2FC in ICOS+CD4+ T cell\nneighbourhood presence (Old versus Young)")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32), handlelength=0.8)
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    neighborhood_dir = project_root / "codex_result" / "fig3" / "neighborhood"
    out_dir = ensure_dir(project_root / "codex_result" / "fig3" / "nk_enrichment_exploration" / "presence_log2fc_by_hop")
    young_pool = pd.read_csv(neighborhood_dir / "young_3hop_sum_pool.csv")
    old_pool = pd.read_csv(neighborhood_dir / "old_3hop_sum_pool.csv")
    labels = pd.read_csv(neighborhood_dir / "label_encoder_classes.csv")["label"].astype(str).tolist()
    labels = [label for label in labels if label != TARGET_LABEL]
    summary = presence_summary(young_pool, old_pool, labels)
    summary.to_csv(out_dir / "presence_fraction_log2fc_by_celltype_hop.csv", index=False)
    with pd.ExcelWriter(out_dir / "presence_fraction_log2fc_by_celltype_hop.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="presence_log2fc", index=False)
    immune = summary[summary["label"].isin(IMMUNE_CELL_TYPES)].copy()
    immune.to_csv(out_dir / "immune_only_presence_fraction_log2fc_by_celltype_hop.csv", index=False)
    plot_immune_line(immune, out_dir / "immune_only_presence_log2fc_by_hop_lineplot")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 3c presence-fraction log2FC by hop.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

