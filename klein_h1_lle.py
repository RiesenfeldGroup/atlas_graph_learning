# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
# %matplotlib inline

import pickle
from time import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection
import networkx as nx
from sklearn.manifold import LocallyLinearEmbedding
from ripser import ripser
from persim import plot_diagrams
from tqdm import tqdm

from yao_utils import *

# %%
# Load data for fitting PCA transform
X = np.load("data/klein_dist/carlsson_points.npy")

# Subsample points until a little under 4G memory is used
# n_pts = 20000
# n_pts = 10000
# inds_oi = np.random.choice(int(1e6), size=n_pts)
# X = X[inds_oi, :]

# %%
# Perform Isomap
lle = LocallyLinearEmbedding()
start = time()
Y = lle.fit_transform(X)
print(f"Time elapsed: {time() - start}")

# %%
# Randomly select points from the Carlsson training points
# for computing persistent homology
np.random.seed(494)

n_pts = 64*10

n_pts_old, _ = X.shape
to_keep = np.random.choice(n_pts_old, size=n_pts, replace=False)
Y_trim = Y[to_keep, :]

# %%
from ripser import ripser
from persim import plot_diagrams

# Compute persistent homology
rips_dict = ripser(Y_trim, maxdim=2)
dgms = rips_dict["dgms"]

# %%
# Draw persistence diagram
fig = plt.figure(figsize=(3, 3))
gs_grid_len = 15
gs = GridSpec(gs_grid_len, gs_grid_len)
ax = fig.add_subplot(gs[2:-2, 2:-2])
plot_diagrams(dgms, legend=False, ax=ax)

# Set title
ax.set_title("LLE")

# Change axis fontsizes
letters = ["x", "y"]
for let in letters:
    label = getattr(ax, "get_"+let+"label")()
    getattr(ax, "set_"+let+"label")(label, fontsize=12)
    ticks = getattr(ax, "get_"+let+"ticks")()
    getattr(ax, "set_"+let+"ticklabels")([str(tick) for tick in ticks], fontsize=12)

# Draw black outlines around points
path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
    pc.set_edgecolor("k")    

fig.savefig("graphics/klein/homology/h2_lle.jpg")

plt.show()
