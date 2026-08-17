"""Shared helpers for public Fig. 2 analysis scripts.

The helper functions in this file are intentionally small and dependency-light.
They provide path handling, AnnData expression extraction, multiple-testing
correction and a few plotting utilities used by the Fig. 2 public scripts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse, stats


GROUP_LABELS = ["low", "mid", "high"]
GROUP_DISPLAY = {
    "low": "DP",
    "mid": "IP",
    "high": "OP",
}


def default_project_root() -> Path:
    """Return the project root from scripts installed in code."""
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_adata(path: Path):
    import scanpy as sc

    return sc.read_h5ad(path)


def obs_to_frame(adata, columns: Sequence[str]) -> pd.DataFrame:
    missing = [col for col in columns if col not in adata.obs.columns]
    if missing:
        raise KeyError(f"Missing required obs columns: {missing}")
    return adata.obs.loc[:, list(columns)].copy()


def get_expression_frame(adata, markers: Sequence[str]) -> pd.DataFrame:
    missing = [marker for marker in markers if marker not in adata.var_names]
    if missing:
        raise KeyError(f"Missing marker(s) in adata.var_names: {missing}")

    marker_idx = [int(np.where(adata.var_names == marker)[0][0]) for marker in markers]
    x = adata.X[:, marker_idx]
    if sparse.issparse(x):
        x = x.toarray()
    return pd.DataFrame(np.asarray(x), index=adata.obs_names, columns=list(markers))


def benjamini_hochberg(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    p_valid = p[valid]
    order = np.argsort(p_valid)
    ranked = p_valid[order]
    n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty_like(p_valid)
    out[order] = adjusted
    q[valid] = out
    return q


def p_to_stars(pvalue: float) -> str:
    if not np.isfinite(pvalue):
        return "ns"
    if pvalue < 1e-4:
        return "****"
    if pvalue < 1e-3:
        return "***"
    if pvalue < 1e-2:
        return "**"
    if pvalue < 5e-2:
        return "*"
    return "ns"


def welch_ttest(a: Sequence[float], b: Sequence[float]) -> float:
    a = pd.Series(a, dtype="float64").dropna().to_numpy()
    b = pd.Series(b, dtype="float64").dropna().to_numpy()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(stats.ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue)


def student_ttest(a: Sequence[float], b: Sequence[float]) -> float:
    a = pd.Series(a, dtype="float64").dropna().to_numpy()
    b = pd.Series(b, dtype="float64").dropna().to_numpy()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(stats.ttest_ind(a, b, nan_policy="omit").pvalue)


def set_editable_svg_fonts() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42


def save_figure(fig, output_base: Path) -> None:
    ensure_dir(output_base.parent)
    fig.savefig(output_base.with_suffix(".svg"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")

