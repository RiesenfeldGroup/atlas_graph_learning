# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
from time import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection
from matplotlib.legend import Legend
from ripser import ripser
#from gudhi import SimplexTree
from persim import plot_diagrams
from tqdm import tqdm

from yao_utils import *

data_dir = "data/klein_synthetic"

# Create atlas-graph representation
patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

vecs_pos = []
vecs_neg = []
for j in range(patches_pos.shape[0]):
    vecs_pos.append(patches_pos[j, :, :].reshape(9))
    vecs_neg.append(patches_neg[j, :, :].reshape(9))
Vecs_pos = np.vstack(vecs_pos)
Vecs_neg = np.vstack(vecs_neg)

ka = klein_atlas(Vecs_pos, Vecs_neg, dist=1.0,
            kernel_fun=lambda x: 1.0)

# %%
# Sample points from charts
# THE FOLLOWING IS GOOD FOR GETTING SALIENT H1 features
pts_per_chart = 60

X_pre = []
start = time()
for j_theta in tqdm(range(ka.n_flags)):
    for j_phi in range(ka.n_flags):
        chart = (j_theta, j_phi)
        rad = ka.rad_dict[chart]
        boundary_fun = ka.boundary_fun_dict[chart]
        for j_per in range(pts_per_chart):
            cond = True
            while cond:
                xi = rad * np.random.randn(2)
                f = boundary_fun(xi)
                #if np.linalg.norm(xi) <= rad:
                if f < 0:
                    cond = False
            x = ka.xi_chart_to_ambient(xi, chart)
            X_pre.append(x)
print("Time elapsed: "+str(time() - start))

X = np.vstack(X_pre)

# %%
# Get polar coordinates for points
thetas = []
phis = []

for j in tqdm(range(X.shape[0])):
    x = X[j, :]
    theta, phi = find_closest_theta_phi_brute(x)
    #theta, phi = find_closest_theta_phi(x)
    thetas.append(theta)
    phis.append(phi)

# %%
#rips_dict = ripser(X, maxdim=2)
rips_dict = ripser(X, maxdim=1, do_cocycles=True)

# %%
#plot_diagrams(rips_dict["dgms"])

#plt.show()

for key in rips_dict.keys():
    print(key)
    print(type(rips_dict[key]))
    print("\n")

# %%
dgms = rips_dict["dgms"]
dgms_0 = dgms[0]
dgms_1 = dgms[1]

ccs = rips_dict["cocycles"]
ccs_1 = ccs[1]

lts_1 = []
for birth, death in dgms_1:
    lts_1.append(death - birth)

sorted_inds = list(range(len(lts_1)))
sorted_inds.sort(key=lambda x: lts_1[x],
                reverse=True)

ccs_1_sorted = [ccs_1[ind] for ind in sorted_inds]
dgms_0_sorted = np.array([dgms_0[ind] for ind in sorted_inds])
dgms_1_sorted = np.array([dgms_1[ind] for ind in sorted_inds])
lts_1_sorted = [lts_1[ind] for ind in sorted_inds]

dgms_0_top = dgms_0_sorted[:5]
dgms_1_top = dgms_1_sorted[:5]
ccs_1_top = ccs_1_sorted[:5]

# %%
fig = plt.figure(figsize=(3, 3))
gs_grid_len = 10
gs = GridSpec(gs_grid_len, gs_grid_len)
ax = fig.add_subplot(gs[1:-1, 1:-1])
plot_diagrams(dgms, legend=False)

"""
# Change legend fontsize
ax = plt.gca()
legend = [c for c in ax.get_children() if isinstance(c, Legend)][0]
texts = legend.get_texts()
for text in texts:
    label = text.get_text()
    text.set_text(label)
    text.set_fontsize(12)
"""

# Set title
ax.set_title("Atlas graph of\nKlein bottle")

# Change axis fontsizes
letters = ["x", "y"]
for let in letters:
    label = getattr(ax, "get_"+let+"label")()
    getattr(ax, "set_"+let+"label")(label, fontsize=12)
    ticks = getattr(ax, "get_"+let+"ticks")()
    getattr(ax, "set_"+let+"ticklabels")([str(tick) for tick in ticks], fontsize=12)

# Draw border of dots
path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
    pc.set_edgecolor("k")
    
fig = plt.gcf()
fig.savefig("graphics/klein/homology/h1_atlas.jpg")

plt.show()

# %%
plot_diagrams([dgms_0_top, dgms_1_top])

plt.show()

# %%
print(ccs_1_top)
print(type(ccs_1_top))
print(len(ccs_1_top))
print(type(ccs_1_top[0]))
print(ccs_1_top[0].shape)


# %%
def draw_feature(arr):
    theta_list = []
    phi_list = []
    for row in arr:
        for ind in row:
            theta = thetas[ind]
            phi = phis[ind]
            theta_list.append(theta)
            phi_list.append(phi)
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot()
    ax.scatter(theta_list, phi_list)
    
    plt.show()


# %%
draw_feature(ccs_1_top[0])

# %%
# Sample points from charts
# THE FOLLOWING IS GOOD FOR GETTING SALIENT H2 feature
pts_per_chart = 10

X_pre = []
start = time()
for j_theta in range(ka.n_flags):
    for j_phi in range(ka.n_flags):
        chart = (j_theta, j_phi)
        rad = ka.rad_dict[chart]
        boundary_fun = ka.boundary_fun_dict[chart]
        for j_per in range(pts_per_chart):
            cond = True
            while cond:
                xi = rad * np.random.randn(2)
                f = boundary_fun(xi)
                #if np.linalg.norm(xi) <= rad:
                if f < 0:
                    cond = False
            x = ka.xi_chart_to_ambient(xi, chart)
            X_pre.append(x)
print("Time elapsed: "+str(time() - start))

X = np.vstack(X_pre)

# %%
rips_dict = ripser(X, maxdim=2)
dgms = rips_dict["dgms"]

fig = plt.figure(figsize=(6, 6))
gs_len = 15
gs = GridSpec(gs_len, gs_len)
ax = fig.add_subplot(gs[2:-2, 2:-2])
plot_diagrams(dgms, ax=ax, size=40)
#plot_diagrams(dgms, legend=False, ax=ax)

"""
# Change legend fontsize
ax = plt.gca()
legend = [c for c in ax.get_children() if isinstance(c, Legend)][0]
texts = legend.get_texts()
for text in texts:
    label = text.get_text()
    text.set_text(label)
    text.set_fontsize(12)
"""

# Set title
ax.set_title("Atlas graph", fontsize=18)

# Change axis fontsizes
letters = ["x", "y"]
for let in letters:
    label = getattr(ax, "get_"+let+"label")()
    getattr(ax, "set_"+let+"label")(label, fontsize=16)
    ticks = getattr(ax, "get_"+let+"ticks")()
    getattr(ax, "set_"+let+"ticklabels")([str(tick) for tick in ticks], fontsize=16)

# Draw border of dots
path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
    pc.set_alpha(0.5)
    #pc.set_edgecolor("k")

leg = [child for child in ax.get_children() if isinstance(child, Legend)][0]
for text in leg.get_texts():
    text.set_fontsize(18)

fig.savefig("graphics/klein/homology/h2_atlas.jpg")

plt.show()
