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
#    for Y in tqdm(Ys_list):
#        dist_mat = euclidean_distances(X, Y)
#        mean_dists.append(np.mean(dist_mat, axis=1))
    for j in range(len(Ys_list)):
        Y_cum = np.vstack(Ys_list[:(j+1)])
        dist_mat = euclidean_distances(X, Y_cum)
        mean_dists.append(np.mean(dist_mat, axis=0))
    return mean_dists

def min_distances_from_pt_clouds_rev(X, Ys_list):
    min_dists = []
#    for Y in tqdm(Ys_list):
#        dist_mat = euclidean_distances(X, Y)
#        min_dists.append(np.min(dist_mat, axis=1))
    for j, Y in tqdm(enumerate(Ys_list), total=len(Ys_list)):
        if j == 0:
            dist_mat = euclidean_distances(X, Y)
        else:
            dist_mat_new = euclidean_distances(X, Y)
            dist_mat = np.hstack([dist_mat, dist_mat_new])
        min_dists.append(np.min(dist_mat, axis=1))
    return min_dists

def violins_from_min_dists_lists(mdl_1, mdl_2, ax_both=None,
                                    ax_diff=None):
    if ax_both is None:
        fig_both = plt.figure(figsize=(10, 5))
        ax_both = fig_both.add_subplot()

    violin_poses_1 = []
    violin_poses_2 = []
    for j, toople in enumerate(zip(mdl_1, mdl_2)):
        min_dists_1, min_dists_2 = toople

        violin_poses_1.append(j + 0.85)
        violin_poses_2.append(j + 1.15)

    violin_parts_1 = ax_both.violinplot(mdl_1,
                    positions=violin_poses_1,
                    showmeans=True)
    violin_parts_2 = ax_both.violinplot(mdl_2,
                    positions=violin_poses_2,
                    showmeans=True)

    violin_parts_list = [violin_parts_1, violin_parts_2]
    colors_edge = ["r", "b"]
    errbar_lines = ["cmeans", "cmaxes", "cmins", "cbars"]
    for violin_parts, ce in zip(violin_parts_list,
                                    colors_edge):
        for pc in violin_parts["bodies"]:
            pc.set_facecolor(ce)
            pc.set_alpha(0.5)
            pc.set_edgecolor(ce)
        for errbar_line in errbar_lines:
            violin_parts[errbar_line].set_edgecolor(ce)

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

def violins_from_min_dists_lists_rev(mdl_1, mdl_2, ax_both=None,
                                    ax_diff=None):
    if ax_both is None:
        fig_both = plt.figure(figsize=(10, 5))
        ax_both = fig_both.add_subplot()

    violin_poses_1 = []
    violin_poses_2 = []
    for j, toople in enumerate(zip(mdl_1, mdl_2)):
        min_dists_1, min_dists_2 = toople

        violin_poses_1.append(j + 0.85)
        violin_poses_2.append(j + 1.15)

    violin_parts_1 = ax_both.violinplot(mdl_1,
                    positions=violin_poses_1,
                    showmeans=True)
    violin_parts_2 = ax_both.violinplot(mdl_2,
                    positions=violin_poses_2,
                    showmeans=True)

    violin_parts_list = [violin_parts_1, violin_parts_2]
    colors_edge = ["r", "b"]
    errbar_lines = ["cmeans", "cmaxes", "cmins", "cbars"]
    for violin_parts, ce in zip(violin_parts_list,
                                    colors_edge):
        for pc in violin_parts["bodies"]:
            pc.set_facecolor(ce)
            pc.set_alpha(0.5)
            pc.set_edgecolor(ce)
        for errbar_line in errbar_lines:
            violin_parts[errbar_line].set_edgecolor(ce)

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
