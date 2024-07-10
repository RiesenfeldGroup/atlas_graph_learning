import numpy as np
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP
from ripser import ripser
from persim import plot_diagrams
from tqdm import tqdm

from yao_utils import *

output_dir = "data/dim_red_outputs/"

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

print("Storing 5D PCA data...")
# Perform PCA
pca = PCA(n_components=5)
Y = pca.fit_transform(X)
# Save output
np.save(output_dir + "pca_5.npy", Y)
# Delete variables
del pca, Y

"""
print("Storing 2D t-SNE data...")
# Perform t-SNE
tsne = TSNE(n_components=2, perplexity=5.0, verbose=0)
Y = tsne.fit_transform(X)
# Save output
np.save(output_dir + "tsne_2.npy", Y)
# Delete variables
del tsne, Y

print("Storing 5D t-SNE data...")
# Perform t-SNE
tsne = TSNE(n_components=5, perplexity=5.0, verbose=0,
		method="exact")
Y = tsne.fit_transform(X)
# Save output
np.save(output_dir + "tsne_5.npy", Y)
# Delete variables
del tsne, Y
"""

print("Storing 2D UMAP data...")
# Perform UMAP
umap = UMAP(n_components=2, n_neighbors=5, verbose=0)
Y = umap.fit_transform(X)
# Save output
np.save(output_dir + "umap_2.npy", Y)
# Delete variables
del umap, Y

print("Storing 5D UMAP data...")
# Perform UMAP
umap = UMAP(n_components=5, n_neighbors=5, verbose=0)
Y = umap.fit_transform(X)
# Save output
np.save(output_dir + "umap_5.npy", Y)
# Delete variables
del umap, Y
