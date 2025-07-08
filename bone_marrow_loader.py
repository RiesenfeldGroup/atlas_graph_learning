import matplotlib.pyplot as plt
import numpy as np
import scvelo as scv
from sklearn.decomposition import PCA


# Load in bone marrow data from Setty et al. 2019
obj = scv.datasets.bonemarrow()
X = obj.X.todense()
n_pts, D = X.shape

# Start with an upper bound on the number of
# PCs needed to account for 85% of the variance
n_components = 30
pca = PCA(n_components=n_components)
pca.fit(X)

evr_cum = np.cumsum(pca.explained_variance_ratio_)

for j in range(n_components):
    print(f"{j}: {evr_cum[j]}")

# From the above, we have 85% of variance captured
# at 27 PCs
n_pcs = 27

# Project data onto top PCs
V = pca.components_[:n_pcs, :]
Y = X @ V.T

np.save("bm_expr_data.npy", X)
np.save("bm_expr_data_proj.npy", Y)
