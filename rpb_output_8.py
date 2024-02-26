# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.14.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# +
# %matplotlib inline

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from tqdm import tqdm

from yao_utils import *

# +
data_dir="data/klein_synthetic"
output_dir = "rpb_output_8"

thetas_pos = np.load(data_dir+"/thetas_pos_razor_big.npy")
thetas_neg = np.load(data_dir+"/thetas_neg_razor_big.npy")
phis_pos = np.load(data_dir+"/phis_pos_razor_big.npy")
phis_neg = np.load(data_dir+"/phis_neg_razor_big.npy")

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot()

ax.scatter(thetas_pos, phis_pos, color="r")
ax.scatter(thetas_neg, phis_neg, color="k")

ax.set_xlim(0, np.pi)
ax.set_ylim(0, 2*np.pi)

plt.show()

# +
patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

vecs_pos = []
vecs_neg = []
for j in range(patches_pos.shape[0]):
    vecs_pos.append(patches_pos[j, :, :].reshape(9))
    vecs_neg.append(patches_neg[j, :, :].reshape(9))
Vecs_pos = np.vstack(vecs_pos)
Vecs_neg = np.vstack(vecs_neg)
# -

ka = klein_atlas(Vecs_pos, Vecs_neg, dist=1.0,
                    kernel_fun=lambda x: 1.0,
                    n_flags=8)

output_list = ["xi_pos_list", "chart_pos_list", "xi_prime_pos_list", "xi_neg_list", "chart_neg_list", "xi_prime_neg_list",
               "xi_bou_list", "chart_bou_list", "xi_prime_bou_list", "xi_prime_bou_pos_list", "xi_prime_bou_neg_list"]
xi_pos_list = np.load(output_dir+"/xi_pos_list.npy")
chart_pos_list_pre = np.load(output_dir+"/chart_pos_list.npy")
chart_pos_list = [tuple(chart_pos_list_pre[j, :]) for j in range(chart_pos_list_pre.shape[0])]
xi_prime_pos_list = np.load(output_dir+"/xi_prime_pos_list.npy")
xi_neg_list = np.load(output_dir+"/xi_neg_list.npy")
chart_neg_list_pre = np.load(output_dir+"/chart_neg_list.npy")
chart_neg_list = [tuple(chart_neg_list_pre[j, :]) for j in range(chart_neg_list_pre.shape[0])]
xi_prime_neg_list = np.load(output_dir+"/xi_prime_neg_list.npy")
xi_bou_list = np.load(output_dir+"/xi_bou_list.npy")
chart_bou_list_pre = np.load(output_dir+"/chart_bou_list.npy")
chart_bou_list = [tuple(chart_bou_list_pre[j, :]) for j in range(chart_bou_list_pre.shape[0])]
xi_prime_bou_list = np.load(output_dir+"/xi_prime_bou_list.npy")
xi_prime_bou_pos_list = np.load(output_dir+"/xi_prime_bou_pos_list.npy")
xi_prime_bou_neg_list = np.load(output_dir+"/xi_prime_bou_neg_list.npy")


# +
def make_x_list(xi_list, chart_list):
    x_list = []
    transition_inds = []
    for j, toople in enumerate(zip(xi_list, chart_list)):
        xi, chart = toople
        if j != 0:
            if chart != chart_prev:
                transition_inds.append(j)
        chart_prev = chart
        x_list.append(ka.xi_chart_to_ambient(xi, chart))
    return x_list, transition_inds

def make_theta_phi_lists(x_list):
    theta_list = []
    phi_list = []
    for x in tqdm(x_list):
        theta, phi = find_closest_theta_phi_brute(x)
        theta_list.append(theta)
        phi_list.append(phi)
    return theta_list, phi_list


# +
x_pos_list, transition_pos_inds = make_x_list(xi_pos_list,
                                              chart_pos_list)
theta_pos_list, phi_pos_list = make_theta_phi_lists(x_pos_list)

x_neg_list, transition_neg_inds = make_x_list(xi_neg_list,
                                              chart_neg_list)
theta_neg_list, phi_neg_list = make_theta_phi_lists(x_neg_list)

x_bou_list, transition_bou_list = make_x_list(xi_bou_list,
                                              chart_bou_list)
theta_bou_list, phi_bou_list = make_theta_phi_lists(x_bou_list)

# +
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot()

ax.scatter(thetas_pos, phis_pos, color="r")
ax.scatter(thetas_neg, phis_neg, color="k")

n_iters = 2000

rgb_map = colormaps["viridis"]
for ind in tqdm(range(n_iters)):
    rgb = rgb_map(ind / n_iters)[:-1]
    ax.scatter([theta_pos_list[ind]], [phi_pos_list[ind]], color=rgb)
    ax.scatter([theta_neg_list[ind]], [phi_neg_list[ind]], color=rgb)
    ax.scatter([theta_bou_list[ind]], [phi_bou_list[ind]], color=rgb)

ax.set_xlim(0, np.pi)
ax.set_ylim(0, twopi)

plt.show()
# -

# data_dir = "data/stored_paths/lazarus/"
#
# names = ["xi_pos_list", "chart_pos_list", "xi_prime_pos_list", "xi_neg_list", "chart_neg_list", "xi_prime_neg_list", "xi_bou_list", "chart_bou_list", "xi_prime_bou_list", "xi_prime_bou_pos_list", "xi_prime_bou_neg_list"]
# things = [xi_pos_list, chart_pos_list, xi_prime_pos_list, xi_neg_list, chart_neg_list, xi_prime_neg_list, xi_bou_list, chart_bou_list, xi_prime_bou_list, xi_prime_bou_pos_list, xi_prime_bou_neg_list]
#
# for name, thing in zip(names, things):
#     np.save(data_dir+name+".npy", thing)
