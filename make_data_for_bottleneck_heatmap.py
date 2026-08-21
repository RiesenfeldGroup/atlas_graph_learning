"""Embed the Carlsson Klein-bottle sample with each baseline, for the bottleneck
heatmap.

Disclosure on the baseline settings
-----------------------------------
The neighbourhood parameters below -- t-SNE `perplexity=5.0` and UMAP
`n_neighbors=5` -- are **not tuned**. They are low relative to the library
defaults (30 and 15 respectively), and low neighbourhood sizes tend to favour
local structure at the expense of the global structure that the bottleneck
distance is measuring. No sweep over these values was run, so the comparison
should be read as "these baselines at these settings" rather than as a
best-effort comparison against a tuned baseline.

`n_components=2` is likewise a deliberate constraint rather than a tuned choice.
The Klein bottle does not embed in R^2 at all, so no setting of any of these
methods can succeed at two components; the comparison exists to show what the
methods do when asked for an embedding dimension equal to the manifold's
intrinsic dimension, which is the situation an analyst is in before they know
the answer.

`n_pts = 20000` subsamples the 10^6-point grid for the four methods that cannot
be run at full size. The effect of that subsampling on the reported distances
has not been measured.
"""

import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding, TSNE
from umap import UMAP

output_dir = "data/dim_reduction_bottleneck/"
if not os.path.isdir(output_dir):
    os.system(f"mkdir {output_dir}")


# Load data for fitting PCA transform
X = np.load("data/klein_dist/carlsson_points.npy")

print("Storing 2D PCA data...")
# Perform PCA
pca = PCA(n_components=2)
Y = pca.fit_transform(X)
# Save output
np.save(output_dir + "pca_2.npy", Y)
# Delete variables
del pca, Y

print("Storing 2D t-SNE data...")
# Perform t-SNE
# perplexity is untuned and below the default of 30; see module docstring.
tsne = TSNE(n_components=2, perplexity=5.0, verbose=0)
Y = tsne.fit_transform(X)
# Save output
np.save(output_dir + "tsne_2.npy", Y)
# Delete variables
del tsne, Y

print("Storing 2D Isomap data...")
# Perform Isomap
isomap = Isomap(n_components=2)
# Subsample points until a little under 4G memory is used
n_pts = 20000
np.random.seed(493)
inds_oi = np.random.choice(int(1e6), size=n_pts)
X_isomap = X[inds_oi, :]
Y = isomap.fit_transform(X_isomap)
# Save output
np.save(output_dir + "isomap_2.npy", Y)
# Delete variables
del isomap, Y

print("Storing 2D LLE data...")
# Perform LLE
lle = LocallyLinearEmbedding(n_components=2)
Y = lle.fit_transform(X)
# Save output
np.save(output_dir + "lle_2.npy", Y)
# Delete variables
del lle, Y

print("Storing 2D UMAP data...")
# Subsample points until a little under 4G memory is used
n_pts = 20000
# n_pts = 10000
np.random.seed(493)
inds_oi = np.random.choice(int(1e6), size=n_pts)
X_umap = X[inds_oi, :]
# Perform UMAP
# n_neighbors is untuned and below the default of 15; see module docstring.
umap = UMAP(n_components=2, n_neighbors=5, verbose=0)
Y = umap.fit_transform(X_umap)
# Save output
np.save(output_dir + "umap_2.npy", Y)
# Delete variables
del umap, Y
