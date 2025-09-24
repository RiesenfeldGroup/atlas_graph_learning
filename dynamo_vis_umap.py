import json

import dynamo as dyn
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


adata_hsc = dyn.sample_data.hematopoiesis()

Y_umap = adata_hsc.obsm["X_umap"]
cell_types = list(adata_hsc.obs["cell_type"])

cell_types_uniq = np.unique(cell_types)
type_to_ind = dict((cell_type, ind) for \
                    ind, cell_type in enumerate(cell_types_uniq))
inds = [type_to_ind[cell_type] for cell_type in cell_types]

with open("dynamo_cell_types_unique.json", "w") as file:
    json.dump(cell_types_uniq.tolist(), file, indent=4)

cmap = plt.cm.Dark2
n_colors = cmap.N
cmaplist = [cmap(j) for j in range(n_colors)]
colors = [cmaplist[ind] for ind in inds]

fig = plt.figure(figsize=(10, 10))
gs = GridSpec(1, 5)
ax = fig.add_subplot(gs[:4])

ax.scatter(Y_umap[:, 0], Y_umap[:, 1],
            c=colors, s=5)

ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

ax_leg = fig.add_subplot(gs[-1])
ax_leg.set_axis_off()
legend_elements = []
for j, ct in enumerate(cell_types_uniq):
    color = cmaplist[j]
    legend_elements.append(Patch(facecolor=color,
                                edgecolor=color,
                                label=ct))
ax_leg.legend(handles=legend_elements, loc="center")

with open("dynamo_colors.json", "w") as file:
    json.dump(colors, file, indent=4)

with open("dynamo_cmaplist.json", "w") as file:
    json.dump(cmaplist, file, indent=4)

fig.savefig("orig_dynamo_umap_recolored.png", dpi=300)
plt.close(fig)
