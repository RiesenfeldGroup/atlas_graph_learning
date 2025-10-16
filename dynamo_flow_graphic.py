import json
import os

import dynamo as dyn
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import scanpy as sc
from anndata import AnnData
from sklearn.neighbors import NearestNeighbors
from scipy.interpolate import splprep, splev
import matplotlib as mpl
from scipy.spatial import cKDTree
from matplotlib import cm, colors
from sklearn.metrics.pairwise import euclidean_distances
from matplotlib import colormaps
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable

from atlas_general import *


adata_hsc = dyn.sample_data.hematopoiesis()
print(adata_hsc.obs.keys)

# Get total data
X_pca = adata_hsc.obsm["X_pca"]

X_dense = adata_hsc.X.toarray()

print(adata_hsc.uns["cell_type_colors"])

# Ambient iterates
Xs_dyn = np.load("dynamo_integration/flowpoints_long.npy")
Xs_dyn = np.array([X.T for X in Xs_dyn])
print(Xs_dyn.shape)
submatrix = Xs_dyn[0, :50, :]
print(submatrix.shape)
print(submatrix)

xi_lists = np.load("dynamo_atlas_forward_euler/xi_lists_long.npy")
chart_lists = np.load("dynamo_atlas_forward_euler/chart_lists_long.npy")

n_hsc = Xs_dyn.shape[0]

# Atlas iterates
ka = load_atlas("random_dynamo", 5, 30, linear_to_ambient=True)

Xs_atl_pre = []

for j in tqdm(range(n_hsc)):
    X_list = []
    xi_list = xi_lists[j, :, :]
    chart_list = chart_lists[j, :]
    n_iter = len(chart_list)
    for jj in range(n_iter):
        xi = xi_list[jj, :]
        chart = chart_list[jj]
        x = ka.xi_chart_to_ambient(xi, chart)
        X_list.append(x)
    X = np.vstack(X_list)
    Xs_atl_pre.append(X)
Xs_atl = np.stack(Xs_atl_pre)

dyn.pl.streamline_plot(
    adata_hsc,
#    color=["batch", "cell_type", "PF4"],
    color=["cell_type"],
    ncols=4,
    basis="umap",
)


ax = plt.gca()
for child in ax.get_children():
    if isinstance(child, FancyArrowPatch) or \
                isinstance(child, LineCollection):
        child.remove()
ax.set_xlabel("UMAP1", fontsize=20, labelpad=12); ax.set_ylabel("UMAP2", fontsize=20, labelpad=12)
ax.margins(x=0.07, y=0.04)
fig = plt.gcf()

fig.savefig("grape.png", dpi=300)

print(Xs_dyn.shape)
print(Xs_atl.shape)

## Helper for nearest neighbor

def nearest_neighbors_knn(X):
    n_pts, D = X.shape
    k = 8

    dist_mat = euclidean_distances(X, X)

    # Form k-NN graph
    G = nx.Graph()
    for ind in range(n_pts):
        G.add_node(ind)
    for ind in tqdm(range(n_pts)):
        dist_vec = dist_mat[ind, :]
        inds = list(range(n_pts))
        inds.sort(key=lambda x: dist_vec[x])

        for ind_otra in inds[1:(k+1)]:
            dist = dist_vec[ind_otra]
            G.add_edge(ind, ind_otra, weight=dist)

    # Form k-NN distance matrix
    dist_mat_knn_filename = f"dist_mat_hsc_gentle_{k}-nn.npy"
    try:
        dist_mat_knn = np.load(dist_mat_knn_filename)
    except FileNotFoundError:
        dist_mat_knn = np.zeros(dist_mat.shape)
        for ind in tqdm(range(n_pts)):
            dist_dict, _ = nx.single_source_dijkstra(G, ind,
                                                    weight="weight")
            for ind_otra in range(ind+1, n_pts):
                dist = dist_dict[ind_otra]
                dist_mat_knn[ind, ind_otra] = dist
                dist_mat_knn[ind_otra, ind] = dist

        np.save(dist_mat_knn_filename, dist_mat_knn)

    return dist_mat_knn

knearesneighbor = nearest_neighbors_knn(X_pca)

def map_iterates_to_umap(Xs, t_max):
    d = X_ref.shape[1]
    if Xs.shape[2] != d and Xs.shape[1] == d:
        Xs = np.transpose(Xs, (0, 2, 1))
    if Xs.shape[2] != d:
        Xs = Xs[:, :, :d] if Xs.shape[2] > d else np.pad(Xs, ((0,0),(0,0),(0, d - Xs.shape[2])))
    T_use = min(t_max, Xs.shape[1] - 1)
    Q = Xs[:, :T_use + 1, :].reshape(-1, d)
    dist_all, idx_all = nbrs.kneighbors(Q, return_distance=True)
    idx_all = nbrs.kneighbors(Q, return_distance=False)[:, 0].reshape(Xs.shape[0], T_use + 1)
    dist_all = dist_all[:, 0].reshape(Xs.shape[0], T_use + 1)

    return idx_all, T_use, dist_all


time_points = [0, 49, 99, 249, 499]

X_ref = adata_hsc.obsm["X_pca"]
U_ref = adata_hsc.obsm["X_umap"]

nbrs = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(X_ref)

vmin = np.min([map_iterates_to_umap(Xs, t)[2].min() for Xs in (Xs_atl, Xs_dyn) for t in time_points])
vmax = np.max([map_iterates_to_umap(Xs, t)[2].max() for Xs in (Xs_atl, Xs_dyn) for t in time_points])
norm = plt.Normalize(vmin=vmin, vmax=vmax)

fig, axes = plt.subplots(3, len(time_points), figsize=(8*len(time_points), 16), constrained_layout=True)

for c, t_use in enumerate(time_points):
    for r, (Xs, row_label) in enumerate([(Xs_atl, "Atlas iterates"),
                                         (Xs_dyn, "Ambient iterates")]):
        ax = axes[r, c] if len(time_points) > 1 else axes[r]

        ax.scatter(U_ref[:, 0], U_ref[:, 1],
                   s=400, c="#cfcfcf", alpha=0.25, linewidths=0, zorder=1)

        idx_all, T_use, dist_all = map_iterates_to_umap(Xs, t_use)
        idx = idx_all.ravel()
        dist_flat = dist_all.ravel()

        ax.scatter(U_ref[idx, 0], U_ref[idx, 1],
                   s=45, linewidths=0.2, c=dist_flat, edgecolors='black',
                   cmap="inferno_r", norm=norm, zorder=2)

        ax.set_title(f"{row_label}  t={T_use}", fontsize=35)
        ax.set_xlabel("UMAP1", fontsize=35, labelpad=12); ax.set_ylabel("UMAP2", fontsize=35, labelpad=12)
        ax.set_axis_off
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(left=False, right=False, top=False, bottom=False,
                       labelleft=False, labelright=False, labeltop=False, labelbottom=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.tick_params(left=False, right=False, top=False, bottom=False)
            ax.minorticks_off()
            ax.grid(False)
            ax.set_frame_on(False)

ax_label = axes[2, 0]
_ax = dyn.pl.streamline_plot(
    adata_hsc, basis="umap", color="cell_type",
    frontier=True, save_show_or_return="return", ax=ax_label, alpha=0.9
)
try:
    ax_label = _ax[0]
except Exception:
    ax_label = _ax

for child in list(ax_label.get_children()):
    if isinstance(child, (FancyArrowPatch, LineCollection)):
        child.remove()


for child in ax_label.get_children():
    if isinstance(child, Text):
        base_text = child.get_text()
        if ("_" not in base_text) and (len(base_text) != 0):
            child.set_color("white")
            child.set_fontsize(20)
            child.set_path_effects([])  

ax_label.set_title("Cell types (with labels)", fontsize=24)

for j in range(1, len(time_points)):
    axes[2, j].axis("off")


sm = plt.cm.ScalarMappable(cmap="inferno_r", norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes[:2, :].ravel().tolist(), shrink=1.0, aspect=17)
cbar.set_label("Distance to nearest datum (PCA space)", fontsize=30)
cbar.ax.tick_params(which='major', length=8, width=2.0, labelsize=30)

sm = plt.cm.ScalarMappable(cmap="inferno_r", norm=norm)
sm.set_array([])

fig.set_constrained_layout_pads(w_pad=0.35, h_pad=0.5, wspace=0.03, hspace=0.03)
ax_label.margins(x=0.07, y=0.06)
fig.savefig("diffuse_comp_atl_amb_tgrid_draft_distances_prev.png", dpi=300, bbox_inches="tight")
