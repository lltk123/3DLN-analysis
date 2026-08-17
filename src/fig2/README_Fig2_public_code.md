# Fig. 2 Public Analysis Code

This folder contains the minimized public scripts used to reproduce the key numerical outputs and plotting-ready data for Fig. 2.

## Inputs

All paths are resolved relative to `--project-root` (default: the parent directory of `code`).

- `data/Adata/young.h5ad`
- `data/Adata/old.h5ad`
- `codex_result/fig1/shape_area_mixing_corrected/fig1c_area_mixing_corrected_results.xlsx`

Required AnnData columns are `label`, `z`, `T_subtypes`, and `T_subtypes_dis`. Marker expression scripts require marker names in `adata.var_names`.

## Scripts

### `fig2abc_marker_expression_pc_distance.py`

Panels: Fig. 2a-c.

Core method:

1. Read young and old AnnData objects.
2. Keep T cells with valid `T_subtypes_dis`.
3. Restrict cells to the paracortical interior (`T_subtypes_dis < -20`).
4. Within young and old samples separately, divide these cells into three quantile bins with `pd.qcut(..., q=3, labels=['low', 'mid', 'high'])`.
5. Map bins to DP, IP and OP.
6. Aggregate marker expression by z-panel and distance bin.
7. Compute old-minus-young marker differences and Welch two-sided t-test P values by marker and bin.

Main outputs:

- `codex_result/fig2/marker_expression/heatmap_old_minus_young_by_group.csv`
- `codex_result/fig2/marker_expression/heatmap_pvalues_by_group.csv`
- `codex_result/fig2/2b_heatmap_diff.xlsx`
- `codex_result/fig2/2b_heatmap_pvalues.xlsx`
- `codex_result/fig2/2c_icos_expression.xlsx`

### `fig2d_t_subtype_op_shift.py`

Panel: Fig. 2d.

Core method:

1. Read T cells from young and old AnnData objects.
2. Restrict cells to `T_subtypes_dis < -20`.
3. Apply sample-specific three-quantile binning to create DP, IP and OP groups.
4. Calculate T-cell subtype fractions within each group and log2 fold change of fraction (old/young).
5. For OP occupancy, calculate z-panel-level log odds of OP occupancy for each subtype and compare old versus young using Welch two-sided t-test.

Main outputs:

- `codex_result/fig2/subtype_qcut_distribution/T_subtype_groupwise_qcut_fraction_log2fc.csv`
- `codex_result/fig2/subtype_qcut_distribution/T_subtype_OP_occupancy_by_zpanel.csv`
- `codex_result/fig2/subtype_qcut_distribution/T_subtype_OP_occupancy_OR_zpanel.csv`

### `fig2eg_area_adjusted_tfh_distance.py`

Panels: Fig. 2e and Fig. 2g.

Core method:

1. Recalculate subtype-level mean distance to the PC boundary from current `adata.obs['T_subtypes_dis']` by subtype and z-panel.
2. Read corrected paracortical area values from the Fig. 1c area-correction workbook.
3. Merge distance and area by sample and z-panel.
4. Standardize distance using the linear size of corrected paracortical area:

   `area_standardized_distance_um = distance_um / sqrt(corrected_paracortex_area) * sqrt(reference_area)`

   where `reference_area` is the mean corrected paracortical area across the merged z-panels.
5. Compare old versus young distance values by subtype using Welch two-sided t-test.

Main outputs:

- `codex_result/fig2/area_adjusted_tfh_distance/current_adata_obs_T_subtypes_distance_by_z_with_area_correction.csv`
- `codex_result/fig2/area_adjusted_tfh_distance/current_adata_all_subtypes_mean_and_area_standardized_distance_summary.csv`
- `codex_result/fig2/area_adjusted_tfh_distance/current_adata_Tfh_cells_area_standardized_distance_by_z.csv`
- `codex_result/fig2/area_adjusted_tfh_distance/corrected_paracortex_area_used_for_distance_standardization.csv`

### `fig2h_border_icos_cd4t_fraction.py`

Panel: Fig. 2h.

Core method:

1. Read T cells annotated as ICOS+ CD4+ T cells (`T_subtypes == 'Tfh cells'` or equivalent labels).
2. For each z-panel, calculate the fraction of these cells with `T_subtypes_dis > -20`.
3. Compare young and old z-panel fractions using the same two-sided Student t-test used in the original Fig2 notebook.

Main outputs:

- `codex_result/fig2/border_icos/border_icos_cd4t_proportion_by_z.csv`
- `codex_result/fig2/border_icos/border_icos_cd4t_statistics.csv`
- `codex_result/fig2/2h_border_icoscd4t_proportion.xlsx`

## Running

Run all Fig. 2 calculations:

```bash
conda run -n <ENVIRONMENT_NAME> python -m src.fig2.run_fig2_public_pipeline --project-root <PROJECT_ROOT>
```

Run selected steps:

```bash
conda run -n <ENVIRONMENT_NAME> python -m src.fig2.run_fig2_public_pipeline --project-root <PROJECT_ROOT> --steps abc d
```

