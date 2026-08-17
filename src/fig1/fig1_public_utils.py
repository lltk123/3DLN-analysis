from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


def default_project_dir() -> Path:
    """Return the project root when this file is located in PROJECT/code."""
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_obs(h5ad_path: str | Path, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Read obs metadata from an h5ad file without loading the expression matrix."""
    a = ad.read_h5ad(h5ad_path, backed="r")
    obs = a.obs.copy()
    a.file.close()
    if columns is not None:
        missing = [c for c in columns if c not in obs.columns]
        if missing:
            raise KeyError(f"{h5ad_path} is missing obs columns: {missing}")
        obs = obs[list(columns)].copy()
    return obs


def read_marker_values(h5ad_path: str | Path, marker_aliases: list[str]) -> tuple[pd.DataFrame, str]:
    """Return obs plus one marker expression column from h5ad.X or obs.

    Marker aliases are matched case-insensitively after removing spaces, hyphens
    and underscores, which handles Ki67/Ki-67 and CD3/CD3e naming variants.
    """
    a = ad.read_h5ad(h5ad_path)
    obs = a.obs.copy()

    def norm(value: str) -> str:
        return str(value).lower().replace("-", "").replace("_", "").replace(" ", "")

    alias_norm = {norm(x) for x in marker_aliases}
    obs_match = next((c for c in obs.columns if norm(c) in alias_norm), None)
    if obs_match is not None:
        obs["marker_expression"] = pd.to_numeric(obs[obs_match], errors="coerce")
        return obs, obs_match

    var_match = next((v for v in a.var_names if norm(v) in alias_norm), None)
    if var_match is None:
        raise KeyError(f"Could not find marker {marker_aliases} in obs columns or var_names of {h5ad_path}")
    matrix = a[:, [var_match]].X
    if hasattr(matrix, "toarray"):
        values = matrix.toarray().ravel()
    else:
        values = np.asarray(matrix).ravel()
    obs["marker_expression"] = pd.to_numeric(values, errors="coerce")
    return obs, var_match


def bh_adjust(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    ok = np.isfinite(values)
    out = np.full(values.shape, np.nan, dtype=float)
    if ok.any():
        out[ok] = multipletests(values[ok], method="fdr_bh")[1]
    return out


def format_p(p: float) -> str:
    if pd.isna(p):
        return "P = NA"
    if p < 0.0001:
        return "P < 0.0001"
    return f"P = {p:.3g}"


def welch_p(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return float(stats.ttest_ind(x, y, equal_var=False).pvalue)


def mannwhitney_p(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def set_figure_style() -> None:
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "Arial"
    sns.set(style="ticks", font="Arial")


def box_strip_by_age(
    data: pd.DataFrame,
    y: str,
    output_prefix: Path,
    ylabel: str,
    p_value: float | None = None,
    figsize: tuple[float, float] = (2.8, 4.0),
) -> None:
    palette = {"young": "#4E79A7", "old": "#E15759"}
    set_figure_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=data,
        x="age_group",
        y=y,
        order=["young", "old"],
        color="white",
        showfliers=False,
        width=0.5,
        ax=ax,
    )
    sns.stripplot(
        data=data,
        x="age_group",
        y=y,
        order=["young", "old"],
        hue="age_group",
        palette=palette,
        jitter=0.18,
        size=4.5,
        alpha=0.9,
        ax=ax,
    )
    if ax.legend_:
        ax.legend_.remove()
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(["Young", "Old"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if p_value is not None and np.isfinite(p_value):
        ymax = data[y].max()
        ymin = data[y].min()
        pad = max((ymax - ymin) * 0.25, 1.0)
        yy = ymax + pad * 0.25
        ax.set_ylim(ymin - pad * 0.08, ymax + pad)
        ax.plot([0, 0, 1, 1], [yy, yy + pad * 0.06, yy + pad * 0.06, yy], color="black", lw=1)
        ax.text(0.5, yy + pad * 0.08, format_p(p_value), ha="center", va="bottom", fontstyle="italic")

    fig.tight_layout()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".svg"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
