import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm


def mean_distances_from_pt_clouds(X, Ys_list):
    mean_dists = []
    for Y in tqdm(Ys_list):
        dist_mat = euclidean_distances(Y, X)
        mean_dists.append(np.mean(dist_mat, axis=1))
    return mean_dists

def min_distances_from_pt_clouds(X, Ys_list):
    min_dists = []
    for Y in tqdm(Ys_list):
        dist_mat = euclidean_distances(Y, X)
        min_dists.append(np.min(dist_mat, axis=1))
    return min_dists

def mean_distances_from_pt_clouds_rev(X, Ys_list):
    mean_dists = []
    for Y in tqdm(Ys_list):
        dist_mat = euclidean_distances(X, Y)
        mean_dists.append(np.mean(dist_mat, axis=1))
    return mean_dists

def min_distances_from_pt_clouds_rev(X, Ys_list):
    min_dists = []
    for Y in tqdm(Ys_list):
        dist_mat = euclidean_distances(X, Y)
        min_dists.append(np.min(dist_mat, axis=1))
    return min_dists

def violins_from_min_dists_lists(mdl_1, mdl_2, ax_both=None,
                                    ax_diff=None):
    if ax_both is None:
        fig_both = plt.figure(figsize=(10, 5))
        ax_both = fig_both.add_subplot()

    violin_poses_1 = []
    violin_poses_2 = []
#    violin_data_list = []
    for j, toople in enumerate(zip(mdl_1, mdl_2)):
        min_dists_1, min_dists_2 = toople

        violin_poses_1.append(j + 1)
        violin_poses_2.append(j + 1.3)

#        violin_data_list.append(min_dists_1)
#        violin_data_list.append(min_dists_2)

#    ax_both.violinplot(violin_data_list, positions=violin_poses,
#                    showmeans=True)
    ax_both.violinplot(mdl_1, positions=violin_poses_1,
                    showmeans=True)
    ax_both.violinplot(mdl_2, positions=violin_poses_2,
                    showmeans=True)

    if ax_diff is None:
        fig_diff = plt.figure(figsize=(10, 5))
        ax_diff = fig_diff.add_subplot()

    ax_diff.axhline(0, linestyle="dashed", color="k")

    violin_data_list = []
    for toople in zip(mdl_1, mdl_2):
        min_dists_1, min_dists_2 = toople
        dist_diffs = [(dist_2 - dist_1) for dist_1, dist_2 in zip(min_dists_1, min_dists_2)]
        violin_data_list.append(dist_diffs)

    ax_diff.violinplot(violin_data_list, showmeans=True)
