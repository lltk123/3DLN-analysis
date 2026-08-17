"""Fig. 3b: Delaunay neighbourhood sum-pooling and XGBoost ROC analysis.

This public script extracts the core workflow from the Fig3_codex analysis:

1. Select external ICOS+ CD4+ T/Tfh cells as centre cells.
2. Keep contextual immune cells (B cell, Macrophages, DC and NK).
3. Build local 3D Delaunay graphs around each centre cell.
4. Sum-pool one-hot cell-type features across 1-, 2- and 3-hop neighbourhoods.
5. Train cross-validated XGBoost classifiers to distinguish young versus old
   centre-cell neighbourhoods.

Inputs
------
data/Adata/young.h5ad
data/Adata/old.h5ad

Outputs
-------
codex_result/fig3/neighborhood/
    young_external_icos_context_cells.csv
    old_external_icos_context_cells.csv
    young_3hop_sum_pool.csv
    old_3hop_sum_pool.csv
    label_encoder_classes.csv
codex_result/fig3/xgboost/
    xgboost_roc_curve_data.csv
    xgboost_marker_importance.csv
    three_hop_component_log2fc.csv
codex_result/fig3/plots/
    fig3b_xgboost_roc_curve.svg/.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from scipy.spatial import Delaunay
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from .fig3_public_utils import default_project_root, ensure_dir, read_adata, require_columns, save_figure, set_editable_svg_fonts


TARGET_ALIASES = ["Tfh cells ICOS+", "Tfh cells", "ICOS+ CD4+ T cell"]
TARGET_LABEL = "Tfh cells ICOS+"
CONTEXT_LABELS = ["B cell", "Macrophages", "DC", "NK"]
MARKERS = ["NK", "Macrophages", "B cell", "DC"]


def sample_frame(adata, external_distance_min: float = 0) -> pd.DataFrame:
    obs = adata.obs
    require_columns(obs, ["x", "y", "z", "label", "T_subtypes", "T_subtypes_dis"], "AnnData obs")
    target = obs.loc[
        obs["T_subtypes"].isin(TARGET_ALIASES),
        ["x", "y", "z", "label", "T_subtypes", "T_subtypes_dis"],
    ].copy()
    target["label"] = TARGET_LABEL
    target["T_subtypes_dis"] = pd.to_numeric(target["T_subtypes_dis"], errors="coerce")
    target = target[target["T_subtypes_dis"] > external_distance_min]

    context = obs.loc[
        obs["label"].isin(CONTEXT_LABELS),
        ["x", "y", "z", "label", "T_subtypes", "T_subtypes_dis"],
    ].copy()
    frame = pd.concat([context, target], ignore_index=True)
    frame = frame.rename(columns={"T_subtypes_dis": "distance"})
    return frame[["x", "y", "z", "label", "distance"]].dropna(subset=["x", "y", "z", "label"]).reset_index(drop=True)


def fit_encoders(frames: list[pd.DataFrame]) -> tuple[LabelEncoder, OneHotEncoder]:
    labels = pd.concat([frame["label"] for frame in frames], ignore_index=True).astype(str)
    label_encoder = LabelEncoder().fit(labels)
    encoded = label_encoder.transform(labels).reshape(-1, 1)
    try:
        onehot_encoder = OneHotEncoder(sparse_output=False).fit(encoded)
    except TypeError:
        onehot_encoder = OneHotEncoder(sparse=False).fit(encoded)
    return label_encoder, onehot_encoder


def encode_frame(frame: pd.DataFrame, label_encoder: LabelEncoder, onehot_encoder: OneHotEncoder) -> pd.DataFrame:
    encoded = label_encoder.transform(frame["label"].astype(str)).reshape(-1, 1)
    matrix = onehot_encoder.transform(encoded)
    return pd.DataFrame(matrix, columns=label_encoder.classes_, index=frame.index)


def local_frame(frame: pd.DataFrame, center_index: int, xy_radius: float = 30, z_radius: float = 50) -> pd.DataFrame:
    center = frame.loc[center_index]
    return frame[
        (frame["x"] < center["x"] + xy_radius)
        & (frame["x"] > center["x"] - xy_radius)
        & (frame["y"] < center["y"] + xy_radius)
        & (frame["y"] > center["y"] - xy_radius)
        & (frame["z"] < center["z"] + z_radius)
        & (frame["z"] > center["z"] - z_radius)
    ]


def create_graph(local: pd.DataFrame, encoded: pd.DataFrame) -> nx.Graph:
    coords = local[["x", "y", "z"]].astype(float).values
    graph = nx.Graph()
    for row_index in local.index:
        graph.add_node(row_index, feature=encoded.loc[row_index].values.astype(float))
    if len(local) < 4:
        return graph
    tri = Delaunay(coords)
    for simplex in tri.simplices:
        # Legacy Fig3 notebook behaviour: only the first triangle-like cycle
        # from each 3D simplex is linked.
        for j in range(3):
            graph.add_edge(local.index[simplex[j]], local.index[simplex[(j + 1) % 3]])
    return graph


def sum_pool(graph: nx.Graph, nodes) -> np.ndarray:
    nodes = [node for node in nodes if node in graph]
    if not nodes:
        first = next(iter(graph.nodes), None)
        return np.array([]) if first is None else np.zeros_like(graph.nodes[first]["feature"], dtype=float)
    return np.sum([graph.nodes[node]["feature"] for node in nodes], axis=0)


def hop_pool(graph: nx.Graph, center_index: int) -> np.ndarray:
    first = set(graph.neighbors(center_index))
    second = set()
    for node in first:
        second.update(graph.neighbors(node))
    third = set()
    for node in second:
        third.update(graph.neighbors(node))
    return np.concatenate([sum_pool(graph, first), sum_pool(graph, first | second), sum_pool(graph, second | third)])


def build_pool_features(frame: pd.DataFrame, encoded: pd.DataFrame, min_pool_sum: float = 10) -> pd.DataFrame:
    rows = []
    target_indices = frame.index[frame["label"] == TARGET_LABEL]
    for center_index in target_indices:
        local = local_frame(frame, center_index)
        if center_index not in local.index or len(local) < 4:
            continue
        try:
            graph = create_graph(local[["x", "y", "z", "label"]], encoded.loc[local.index])
            pooled = hop_pool(graph, center_index)
        except Exception:
            continue
        if pooled.size and pooled.sum() >= min_pool_sum:
            rows.append(pooled)
    classes = list(encoded.columns)
    columns = classes + [f"{label}.1" for label in classes] + [f"{label}.2" for label in classes]
    return pd.DataFrame(rows, columns=columns)


def hop_columns(frame: pd.DataFrame, markers: list[str], hop: int) -> list[str]:
    suffix = "" if hop == 0 else f".{hop}"
    return [f"{marker}{suffix}" for marker in markers if f"{marker}{suffix}" in frame.columns]


def normalized_component_matrix(young: pd.DataFrame, old: pd.DataFrame, hops: list[int]) -> tuple[pd.DataFrame, np.ndarray]:
    y_blocks = []
    o_blocks = []
    for hop in hops:
        cols = hop_columns(young, MARKERS, hop)
        y = young[cols].T
        o = old[cols].T
        y = y.loc[:, (y != 0).any(axis=0)]
        o = o.loc[:, (o != 0).any(axis=0)]
        y = y / y.sum()
        o = o / o.sum()
        y.index = [f"{idx}_hop{hop + 1}" for idx in y.index]
        o.index = [f"{idx}_hop{hop + 1}" for idx in o.index]
        y_blocks.append(y)
        o_blocks.append(o)
    y_all = pd.concat(y_blocks).T.dropna()
    o_all = pd.concat(o_blocks).T.dropna()
    x = pd.concat([y_all, o_all], ignore_index=True)
    y = np.array([0] * len(y_all) + [1] * len(o_all))
    return x, y


def cv_roc(x: pd.DataFrame, y: np.ndarray, params: dict, n_splits: int = 10, seed: int = 42) -> tuple[pd.DataFrame, float, float]:
    x_scaled = StandardScaler().fit_transform(x)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    aucs = []
    for train_idx, test_idx in cv.split(x_scaled, y):
        model = xgb.XGBClassifier(**params)
        model.fit(x_scaled[train_idx], y[train_idx])
        prob = model.predict_proba(x_scaled[test_idx])[:, 1]
        fpr, tpr, _ = roc_curve(y[test_idx], prob)
        aucs.append(auc(fpr, tpr))
        interp = np.interp(mean_fpr, fpr, tpr)
        interp[0] = 0.0
        tprs.append(interp)
    mean_tpr = np.mean(tprs, axis=0)
    sd_tpr = np.std(tprs, axis=0)
    mean_tpr[-1] = 1.0
    roc = pd.DataFrame(
        {
            "FPR": mean_fpr,
            "TPR": mean_tpr,
            "TPR_Lower_95CI": np.maximum(mean_tpr - 1.96 * sd_tpr, 0),
            "TPR_Upper_95CI": np.minimum(mean_tpr + 1.96 * sd_tpr, 1),
        }
    )
    return roc, float(np.mean(aucs)), float(np.std(aucs))


def component_log2fc(young: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for hop in range(3):
        for marker in MARKERS:
            col = marker if hop == 0 else f"{marker}.{hop}"
            if col not in young.columns or col not in old.columns:
                continue
            y = pd.to_numeric(young[col], errors="coerce").dropna()
            o = pd.to_numeric(old[col], errors="coerce").dropna()
            _, pvalue = stats.ttest_ind(y, o)
            rows.append(
                {
                    "marker": marker,
                    "feature": col,
                    "hop": hop + 1,
                    "young_mean": y.mean(),
                    "old_mean": o.mean(),
                    "log2fc_old_vs_young": np.log2(o.mean() / y.mean()),
                    "p_value": pvalue,
                    "neg_log10_p": -np.log10(pvalue) if pvalue > 0 else np.inf,
                }
            )
    return pd.DataFrame(rows)


def feature_importance(x: pd.DataFrame, y: np.ndarray, params: dict) -> pd.DataFrame:
    model = xgb.XGBClassifier(**params)
    model.fit(x, y)
    importance = pd.Series(model.feature_importances_, index=x.columns, name="importance")
    total = importance.sum()
    frame = importance.reset_index().rename(columns={"index": "feature"})
    frame["importance_fraction"] = frame["importance"] / total if total else 0
    frame["hop"] = frame["feature"].str.extract(r"_hop(\d+)$").astype(float)
    frame["marker"] = frame["feature"].str.replace(r"_hop\d+$", "", regex=True).str.replace(r"\.\d+$", "", regex=True)
    return frame.sort_values("importance_fraction", ascending=False)


def plot_roc(roc_df: pd.DataFrame, out_base: Path) -> None:
    set_editable_svg_fonts()
    colors = {"hop-1": "#86b9b7", "hop-2": "#ff8c3a", "hop-3": "#59a14f", "Combined features": "#e15759"}
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    for model, sub in roc_df.groupby("Model", sort=False):
        label = f"{model}\nAUC = {sub['AUC'].iloc[0]:.2f}" if model == "Combined features" else f"{model} AUC = {sub['AUC'].iloc[0]:.2f}"
        ax.plot(sub["FPR"], sub["TPR"], color=colors.get(model, "black"), linewidth=1.5, label=label)
        if model == "Combined features":
            ax.fill_between(sub["FPR"], sub["TPR_Lower_95CI"], sub["TPR_Upper_95CI"], color="gray", alpha=0.18, linewidth=0)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save_figure(fig, out_base)
    plt.close(fig)


def run(project_root: Path) -> None:
    result_dir = ensure_dir(project_root / "codex_result" / "fig3")
    neighborhood_dir = ensure_dir(result_dir / "neighborhood")
    xgb_dir = ensure_dir(result_dir / "xgboost")
    plot_dir = ensure_dir(result_dir / "plots")

    young_adata = read_adata(project_root / "data" / "Adata" / "young.h5ad")
    old_adata = read_adata(project_root / "data" / "Adata" / "old.h5ad")
    young_frame = sample_frame(young_adata)
    old_frame = sample_frame(old_adata)
    label_encoder, onehot_encoder = fit_encoders([young_frame, old_frame])
    young_encoded = encode_frame(young_frame, label_encoder, onehot_encoder)
    old_encoded = encode_frame(old_frame, label_encoder, onehot_encoder)
    young_pool = build_pool_features(young_frame, young_encoded)
    old_pool = build_pool_features(old_frame, old_encoded)

    young_frame.to_csv(neighborhood_dir / "young_external_icos_context_cells.csv", index=False)
    old_frame.to_csv(neighborhood_dir / "old_external_icos_context_cells.csv", index=False)
    young_pool.to_csv(neighborhood_dir / "young_3hop_sum_pool.csv", index=False)
    old_pool.to_csv(neighborhood_dir / "old_3hop_sum_pool.csv", index=False)
    pd.Series(label_encoder.classes_, name="label").to_csv(neighborhood_dir / "label_encoder_classes.csv", index=False)

    params = {"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.3, "max_depth": 5}
    roc_records = []
    for hop in range(3):
        x, y = normalized_component_matrix(young_pool, old_pool, [hop])
        roc, mean_auc, sd_auc = cv_roc(x, y, params)
        roc["Model"] = f"hop-{hop + 1}"
        roc["AUC"] = mean_auc
        roc["AUC_SD"] = sd_auc
        roc_records.append(roc)
    x_mix, y_mix = normalized_component_matrix(young_pool, old_pool, [0, 1, 2])
    roc, mean_auc, sd_auc = cv_roc(x_mix, y_mix, params)
    roc["Model"] = "Combined features"
    roc["AUC"] = mean_auc
    roc["AUC_SD"] = sd_auc
    roc_records.append(roc)
    roc_df = pd.concat(roc_records, ignore_index=True)
    roc_df.to_csv(xgb_dir / "xgboost_roc_curve_data.csv", index=False)
    feature_importance(x_mix, y_mix, params).to_csv(xgb_dir / "xgboost_marker_importance.csv", index=False)
    component_log2fc(young_pool, old_pool).to_csv(xgb_dir / "three_hop_component_log2fc.csv", index=False)
    plot_roc(roc_df, plot_dir / "fig3b_xgboost_roc_curve")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Fig. 3b Delaunay sum-pooling and XGBoost ROC.")
    parser.add_argument("--project-root", type=Path, default=default_project_root())
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()
