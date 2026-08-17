"""Shared utilities for fixed-15-um / fixed-128-cell dispersion analysis.

The functions implement a reproducible spatial-analysis workflow:
T cells are defined from CD3/CD3e with within-z/ROI GMM annotation, Delaunay
edges longer than 15 um are removed, and components smaller than 128 cells are
classified as diffuse. The scripts importing this module do not modify inputs.
"""

from __future__ import annotations

import gc
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import Delaunay, cKDTree
from sklearn.mixture import GaussianMixture


EDGE_UM = 15.0
COMPONENT_THRESHOLD = 128
GRID_UM = 30.0
NN_SAMPLE_CAP = 100_000
GMM_RANDOM_STATE = 0


def stable_rng(*seed_parts: object) -> np.random.Generator:
    seed = zlib.crc32("|".join(map(str, seed_parts)).encode("utf-8"))
    return np.random.default_rng((seed + GMM_RANDOM_STATE) % (2**32))


def resolve_cd3(var_names: pd.Index) -> str:
    lookup = {str(name).strip().lower(): str(name) for name in var_names}
    for candidate in ("cd3", "cd3e"):
        if candidate in lookup:
            return lookup[candidate]
    raise KeyError("No CD3 or CD3e marker was found in adata.var_names.")


def choose_gmm_positive(values: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    """Identify CD3-positive cells from marker intensity using a GMM."""
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(values)
    result = np.zeros(values.size, dtype=bool)
    meta: dict[str, object] = {
        "method": "failed", "n_components": np.nan, "split_k": np.nan,
        "positive_fraction": 0.0, "separation": np.nan,
        "n_cells": int(values.size), "n_finite": int(finite.sum()),
    }
    if finite.sum() < 10:
        meta["method"] = "too_few_cells"
        return result, meta

    x = values[finite].reshape(-1, 1)
    candidates: list[dict[str, object]] = []
    for n_components in range(2, 6):
        try:
            model = GaussianMixture(n_components=n_components, random_state=42)
            labels = model.fit_predict(x)
            means = model.means_.ravel()
            order = np.argsort(means)
            sorted_means = means[order]
            for split_k in range(1, n_components):
                positive_components = order[split_k:]
                positive = np.isin(labels, positive_components)
                fraction = float(positive.mean())
                if 0.2 <= fraction <= 0.7:
                    candidates.append({
                        "n_components": n_components,
                        "split_k": split_k,
                        "positive": positive,
                        "positive_fraction": fraction,
                        "separation": float(sorted_means[split_k] - sorted_means[split_k - 1]),
                    })
        except Exception:
            continue

    if candidates:
        final = max(candidates, key=lambda item: float(item["separation"]))
        method = f"best_separation_n{final['n_components']}"
    else:
        model = GaussianMixture(n_components=2, random_state=42)
        labels = model.fit_predict(x)
        means = model.means_.ravel()
        final = {
            "n_components": 2,
            "split_k": 1,
            "positive": labels == np.argmax(means),
            "positive_fraction": float((labels == np.argmax(means)).mean()),
            "separation": float(np.max(means) - np.min(means)),
        }
        method = "fallback_n2_high_mean"

    result[np.flatnonzero(finite)] = np.asarray(final["positive"], dtype=bool)
    meta.update({
        "method": method,
        "n_components": int(final["n_components"]),
        "split_k": int(final["split_k"]),
        "positive_fraction": float(result.mean()),
        "separation": float(final["separation"]),
    })
    return result, meta


def load_obs_and_cd3(path: Path) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Read coordinates/metadata and only the CD3 expression vector."""
    source = ad.read_h5ad(path, backed="r")
    required = ["x", "y", "z", "sample_id", "roi_name"]
    missing = [column for column in required if column not in source.obs.columns]
    if missing:
        source.file.close()
        raise KeyError(f"{path.name} lacks required obs columns: {missing}")
    cd3_name = resolve_cd3(source.var_names)
    cd3_index = int(source.var_names.get_loc(cd3_name))
    obs = source.obs[required].copy()
    values = np.empty(source.n_obs, dtype=np.float32)
    for start in range(0, source.n_obs, 1_000_000):
        stop = min(start + 1_000_000, source.n_obs)
        values[start:stop] = np.asarray(source.X[start:stop, cd3_index]).reshape(-1)
    source.file.close()
    obs["_row"] = np.arange(obs.shape[0], dtype=np.int64)
    for column in ("x", "y", "z"):
        obs[column] = pd.to_numeric(obs[column], errors="coerce")
    return obs, values, cd3_name


def annotate_t_cells(obs: pd.DataFrame, cd3: np.ndarray, sample: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Call CD3-positive cells independently within each z/ROI stratum."""
    is_t = np.zeros(obs.shape[0], dtype=bool)
    rows: list[dict[str, object]] = []
    valid = obs.dropna(subset=["x", "y", "z"])
    for key, part in valid.groupby(["sample_id", "z", "roi_name"], observed=True, sort=True):
        indexes = part["_row"].to_numpy(dtype=np.int64)
        mask, meta = choose_gmm_positive(cd3[indexes])
        is_t[indexes] = mask
        rows.append({"sample": sample, "sample_id": key[0], "z": key[1], "roi_name": key[2], **meta})
    return is_t, pd.DataFrame(rows)


def delaunay_component_sizes(coords: np.ndarray) -> tuple[np.ndarray, int]:
    """Return component sizes for a 15-um-filtered Delaunay graph."""
    n_cells = coords.shape[0]
    if n_cells == 0:
        return np.empty(0, dtype=np.int64), 0
    if n_cells < 3:
        return np.ones(n_cells, dtype=np.int64), 0
    try:
        simplices = Delaunay(coords).simplices.astype(np.int64, copy=False)
    except Exception:
        return np.ones(n_cells, dtype=np.int64), 0
    edges = np.concatenate((simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]), axis=0)
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    distances = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    kept = edges[distances <= EDGE_UM]
    if kept.size == 0:
        return np.ones(n_cells, dtype=np.int64), 0
    graph = coo_matrix((np.ones(kept.shape[0], dtype=np.uint8), (kept[:, 0], kept[:, 1])), shape=(n_cells, n_cells))
    n_components, labels = csgraph.connected_components(graph + graph.T, directed=False)
    return np.bincount(labels, minlength=n_components).astype(np.int64), int(kept.shape[0])


def occupied_grid_area(coords: np.ndarray) -> tuple[float, int]:
    if coords.shape[0] == 0:
        return np.nan, 0
    origin = np.nanmin(coords, axis=0)
    grid = np.floor((coords - origin) / GRID_UM).astype(np.int64)
    keys = (grid[:, 0] << 32) | (grid[:, 1] & 0xFFFFFFFF)
    occupied = int(np.unique(keys).size)
    return float(occupied * GRID_UM * GRID_UM), occupied


def nearest_neighbor_stats(coords: np.ndarray, rng: np.random.Generator) -> dict[str, float | int]:
    n_cells = coords.shape[0]
    if n_cells < 2:
        return {"mean": np.nan, "median": np.nan, "q25": np.nan, "q75": np.nan, "sample_n": n_cells}
    query = coords if n_cells <= NN_SAMPLE_CAP else coords[rng.choice(n_cells, NN_SAMPLE_CAP, replace=False)]
    distances, _ = cKDTree(coords).query(query, k=2)
    nn = distances[:, 1]
    return {
        "mean": float(nn.mean()), "median": float(np.median(nn)),
        "q25": float(np.quantile(nn, .25)), "q75": float(np.quantile(nn, .75)),
        "sample_n": int(nn.size),
    }


def free_memory() -> None:
    gc.collect()
