"""Calculate raw fixed-15-um/fixed-128-T-cell dispersion from grouped H5AD files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .dispersion_common import (
    COMPONENT_THRESHOLD,
    EDGE_UM,
    annotate_t_cells,
    delaunay_component_sizes,
    free_memory,
    load_obs_and_cd3,
    nearest_neighbor_stats,
    occupied_grid_area,
    stable_rng,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True,
                   help="Root containing old/*.h5ad and young/*.h5ad")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sample", action="append", default=None,
                   help="Optional sample stem; may be supplied repeatedly")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def discover_samples(data_dir: Path) -> pd.DataFrame:
    rows = []
    for age_group in ("old", "young"):
        folder = data_dir / age_group
        for path in sorted(folder.glob("*.h5ad")):
            sample = path.stem
            prefix = age_group + "_"
            if not sample.startswith(prefix):
                raise ValueError(f"Unexpected filename/group combination: {path}")
            pid = sample[len(prefix):]
            if not pid:
                raise ValueError(f"Cannot resolve pID from {path}")
            rows.append({
                "sample": sample,
                "pID": pid,
                "age_group": age_group,
                "h5ad_path": str(path),
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise FileNotFoundError(f"No H5AD files found below {data_dir}")
    if frame["sample"].duplicated().any():
        raise ValueError("Duplicate sample stems found across group folders")
    return frame.sort_values(["age_group", "pID"]).reset_index(drop=True)


def process_sample(item: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = str(item["sample"])
    obs, cd3, cd3_name = load_obs_and_cd3(Path(str(item["h5ad_path"])))
    is_t, annotation = annotate_t_cells(obs, cd3, sample)
    obs["is_t"] = is_t
    obs = obs.dropna(subset=["x", "y", "z"]).copy()
    rows = []
    for z_value in sorted(obs.z.unique()):
        zobs = obs.loc[obs.z.eq(z_value)]
        coords_all = zobs[["x", "y"]].to_numpy(dtype=float)
        coords_t = zobs.loc[zobs.is_t, ["x", "y"]].to_numpy(dtype=float)
        component_sizes, n_edges = delaunay_component_sizes(coords_t)
        diffuse_t = int(component_sizes[component_sizes < COMPONENT_THRESHOLD].sum())
        grid_area, occupied = occupied_grid_area(coords_all)
        nn_all = nearest_neighbor_stats(coords_all, stable_rng(sample, z_value, "nn_all"))
        nn_t = nearest_neighbor_stats(coords_t, stable_rng(sample, z_value, "nn_t"))
        rows.append({
            "sample": sample,
            "pID": str(item["pID"]),
            "age_group": str(item["age_group"]),
            "z": z_value,
            "t_cell_selector": "in_memory CD3-GMM-positive",
            "cd3_channel": cd3_name,
            "edge_threshold_um": EDGE_UM,
            "component_size_threshold": COMPONENT_THRESHOLD,
            "total_cells": int(coords_all.shape[0]),
            "t_cells": int(coords_t.shape[0]),
            "t_cell_fraction": float(coords_t.shape[0] / coords_all.shape[0]) if coords_all.shape[0] else np.nan,
            "n_edges_kept": n_edges,
            "edges_per_t_cell": float(n_edges / coords_t.shape[0]) if coords_t.shape[0] else np.nan,
            "n_components": int(component_sizes.size),
            "mean_component_size": float(component_sizes.mean()) if component_sizes.size else np.nan,
            "median_component_size": float(np.median(component_sizes)) if component_sizes.size else np.nan,
            "max_component_size": int(component_sizes.max()) if component_sizes.size else 0,
            "diffuse_t_cells": diffuse_t,
            "aggregate_t_cells": int(coords_t.shape[0] - diffuse_t),
            "diffuse_fraction": float(diffuse_t / coords_t.shape[0]) if coords_t.shape[0] else np.nan,
            "n_large_components": int(np.sum(component_sizes >= COMPONENT_THRESHOLD)),
            "grid_area_um2": grid_area,
            "occupied_grid_count": occupied,
            "total_cell_density_per_10000um2": float(coords_all.shape[0] / grid_area * 10000) if grid_area else np.nan,
            "t_cell_density_per_10000um2": float(coords_t.shape[0] / grid_area * 10000) if grid_area else np.nan,
            "mean_nn_all_um": nn_all["mean"],
            "median_nn_all_um": nn_all["median"],
            "q25_nn_all_um": nn_all["q25"],
            "q75_nn_all_um": nn_all["q75"],
            "nn_all_sample_n": nn_all["sample_n"],
            "mean_nn_t_um": nn_t["mean"],
            "median_nn_t_um": nn_t["median"],
            "q25_nn_t_um": nn_t["q25"],
            "q75_nn_t_um": nn_t["q75"],
            "nn_t_sample_n": nn_t["sample_n"],
        })
        print(
            f"  [Z] {sample}, z={z_value}: cells={coords_all.shape[0]:,}, "
            f"T={coords_t.shape[0]:,}, diffuse={diffuse_t:,}",
            flush=True,
        )
        del zobs, coords_all, coords_t, component_sizes
        free_memory()
    return pd.DataFrame(rows), annotation


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = discover_samples(args.data_dir)
    manifest.to_csv(args.out_dir / "calculation_input_manifest.csv", index=False)
    if args.sample:
        requested = set(map(str, args.sample))
        missing = requested.difference(set(manifest["sample"]))
        if missing:
            raise ValueError(f"Requested samples not found: {sorted(missing)}")
        manifest = manifest.loc[manifest["sample"].isin(requested)].copy()

    all_rows, all_annotation = [], []
    checkpoint_dir = args.out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for _, item in manifest.iterrows():
        sample = str(item["sample"])
        raw_path = checkpoint_dir / f"{sample}_raw_by_z.csv"
        ann_path = checkpoint_dir / f"{sample}_cd3_gmm_annotation.csv"
        if raw_path.exists() and ann_path.exists() and not args.force:
            raw = pd.read_csv(raw_path, dtype={"pID": str})
            annotation = pd.read_csv(ann_path)
            print(f"[RESUME] {sample}", flush=True)
        else:
            print(f"[CALCULATE] {sample}", flush=True)
            raw, annotation = process_sample(item)
            raw.to_csv(raw_path, index=False)
            annotation.to_csv(ann_path, index=False)
        all_rows.append(raw)
        all_annotation.append(annotation)

    raw_by_z = pd.concat(all_rows, ignore_index=True)
    annotation = pd.concat(all_annotation, ignore_index=True)
    raw_by_z.to_csv(args.out_dir / "edge15um_fixed128_raw_by_z.csv", index=False)
    annotation.to_csv(args.out_dir / "cd3_gmm_annotation_summary_by_z_roi.csv", index=False)
    print(f"[DONE] {args.out_dir / 'edge15um_fixed128_raw_by_z.csv'}", flush=True)


if __name__ == "__main__":
    main()
