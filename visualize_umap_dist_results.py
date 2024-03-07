import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection

dists_real = pickle.load(open("data/umap_dist/dists_real.pkl", "rb"))
dists_umap = pickle.load(open("data/umap_dist/dists_umap.pkl", "rb"))

rats = [dist_umap/dist_real for dist_umap, dist_real in zip(dists_umap, dists_real)]
r_max = np.max(rats)
r_min = np.min(rats)
alpha = r_max / r_min

fig = plt.figure(figsize=(3, 3))
gs_len = 10
gs = GridSpec(gs_len, gs_len)
ax = fig.add_subplot(gs[1:-1, 1:-1])
dists_umap_eff = dists_umap / np.sum(dists_umap)
#ax.scatter(dists_real, dists_real, color="b")
ax.scatter(dists_real, dists_umap_eff, color="r")
ax.set_xlabel("Dist. in manifold", fontsize=12)
ax.set_ylabel("Dist. in representation", fontsize=12, labelpad=20)
ax.set_title("UMAP")

ax.set_yticks([])
ax.text(0.05, 0.9, r"$\alpha="+str(alpha)[:4]+"$",
	transform=ax.transAxes, fontsize=12)

path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
	pc.set_edgecolor("k")

fig.savefig("graphics/dist/umap_dist.jpg")

plt.show()
