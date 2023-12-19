import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection

dists_real = pickle.load(open("data/umap_dist/dists_real.pkl", "rb"))
dists_umap = pickle.load(open("data/umap_dist/dists_umap.pkl", "rb"))

fig = plt.figure(figsize=(3, 3))
gs_len = 10
gs = GridSpec(gs_len, gs_len)
ax = fig.add_subplot(gs[1:-1, 1:-1])
ax.scatter(dists_real, dists_real, color="b")
ax.scatter(dists_real, dists_umap, color="r")
ax.set_xlabel("Actual geodesic dist.", fontsize=12)
ax.set_ylabel("Path dist.", fontsize=12)
ax.set_title("UMAP")

path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
	pc.set_edgecolor("k")

fig.savefig("graphics/dist/umap_dist.jpg")

plt.show()
