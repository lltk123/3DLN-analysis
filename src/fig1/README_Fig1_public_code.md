# Public Fig. 1 Analysis Code

## Fig. 1c: zone-area mixing correction

fig1c_area_mixing_correction.py implements the specified zone-mixing-weighted
area correction. It requires two de-identified, per-z input tables: shape
metrics (sample_id, z, zone, area) and zone-mixing metrics (sample_id, z,
zone, mixed_fraction_of_zone_present_grids).

Example:
conda run -n <ENVIRONMENT_NAME> python -m src.fig1.fig1c_area_mixing_correction --shape-path <SHAPE_METRICS_CSV> --mixing-path <ZONE_MIXING_CSV> --output-dir <OUTPUT_DIR>

## Fig. 1h: T-cell dispersion

fig1h_calculate_dispersion_fixed15_128.py analyses de-identified H5AD files
arranged as <DATA_DIR>/old/*.h5ad and <DATA_DIR>/young/*.h5ad. It uses the
bundled dispersion_common.py to call CD3-positive T cells within each
sample/z/ROI stratum, retains Delaunay edges no longer than 15 um, and defines
components with fewer than 128 T cells as diffuse.

conda run -n <ENVIRONMENT_NAME> python -m src.fig1.fig1h_calculate_dispersion_fixed15_128 --data-dir <DATA_DIR> --out-dir <RAW_OUTPUT_DIR>
conda run -n <ENVIRONMENT_NAME> python -m src.fig1.fig1h_adjust_summarize_and_test --calc-dir <RAW_OUTPUT_DIR> --out-dir <RESULTS_DIR>

No input data, sample identifiers, institutional paths, or credentials are
included in this repository.
