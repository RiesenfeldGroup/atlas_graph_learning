import json

from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc


adata = sc.read_h5ad("hmp_processed.h5ad")

"""
sc.pl.tsne(adata, color="clusters")

fig = plt.gcf()
fig.savefig("orig_tsne.png", dpi=300)
plt.close(fig)
"""

clusters = adata.obs["clusters"]
clusters_uniq = np.unique(clusters)
cluster_to_ind = dict((clus, j) for j, clus in enumerate(clusters_uniq))
inds = [cluster_to_ind[val] for val in clusters]

with open("hmp_clusters_uniq.json", "w") as file:
    json.dump(clusters_uniq.tolist(), file, indent=4)

cmap = plt.cm.tab10
n_colors = cmap.N
cmaplist = [cmap(j) for j in range(n_colors)]
colors = [cmaplist[ind] for ind in inds]

Y_tsne = adata.obsm["X_tsne"]

fig = plt.figure(figsize=(10, 10))
gs = GridSpec(1, 5)
ax = fig.add_subplot(gs[:4])

ax.scatter(Y_tsne[:, 0], Y_tsne[:, 1], c=colors,
            s=5)

ax.set_xlabel("t-SNE 1")
ax.set_ylabel("t-SNE 2")

ax_leg = fig.add_subplot(gs[-1])
ax_leg.set_axis_off()
legend_elements = []
for j, clus in enumerate(clusters_uniq):
    color = cmaplist[j]
    legend_elements.append(Patch(facecolor=color,
                                edgecolor=color,
                                label=clus))
ax_leg.legend(handles=legend_elements, loc="center")

with open("hmp_colors.json", "w") as file:
    json.dump(colors, file, indent=4)

with open("hmp_cmaplist.json", "w") as file:
    json.dump(cmaplist, file, indent=4)

fig.savefig("orig_tsne_recolored.png", dpi=300)
plt.close(fig)
#plt.show()
