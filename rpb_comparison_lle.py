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

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from sklearn.manifold import LocallyLinearEmbedding
from tqdm import tqdm

# %%
# Load data for fitting PCA transform
X = np.load("data/klein_dist/carlsson_points.npy")

# %%
# Perform PCA
lle = LocallyLinearEmbedding()
lle.fit(X)

# %%
# Delete X to save memory
del(X)

# %%
data_dir="data/klein_synthetic"

patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

vecs_pos = []
vecs_neg = []
for j in range(patches_pos.shape[0]):
    vecs_pos.append(patches_pos[j, :, :].reshape(9))
    vecs_neg.append(patches_neg[j, :, :].reshape(9))
Vecs_pos = np.vstack(vecs_pos)
Vecs_neg = np.vstack(vecs_neg)

# %%
Y_pos = lle.transform(Vecs_pos)
Y_neg = lle.transform(Vecs_neg)

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot()

ax.scatter(Y_pos[:, 0], Y_pos[:, 1], color="r")
ax.scatter(Y_neg[:, 0], Y_neg[:, 1], color="k")

ax.set_title("LLE")

fig.savefig("rpb_comparison_lle.png", dpi=300)

plt.show()
