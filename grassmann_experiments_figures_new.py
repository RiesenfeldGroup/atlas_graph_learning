import os
import numpy as np
import matplotlib.pyplot as plt

data_dir = "grassmann_data_new"
fig_dir = "grassmann_graphics_new"

# Clear figure directory
for filename in os.listdir(fig_dir):
    os.remove(fig_dir + "/" + filename)

"""
logps = np.array(list(range(4)))
ps = (10**logps)[::-1]
n_ps = len(ps)
"""

#ps = [1, 5, 10, 30, 70, 100]
#ps = [5, 10, 30]
#ps = [2, 3, 5, 7, 10]
ps = [2, 3, 5, 7]
n_ps = len(ps)

# Data subtypes
subtypes = []
subtypes.append("Xs")
subtypes.append("gifee_log")
subtypes.append("quasi_mat_log")
subtypes.append("quasi_chart_log")
subtypes.append("gifee_times")
subtypes.append("quasi_times")
subtypes.append("gifee_cum")
subtypes.append("quasi_cum")
subtypes.append("quasi_eff_log")
subtypes.append("gifee_dists")
subtypes.append("quasi_dists")
subtypes.append("beacon_log")
subtypes.append("gifee_tru_log")
subtypes.append("gifee_tru_dists")
subtypes.append("gifee_tru_cum")
subtypes.append("gifee_ret_log")
subtypes.append("gifee_ret_dists")
subtypes.append("gifee_ret_cum")

def generate_graphics_new(n, k, ps):
    # Figure object for initial graphics
    fig_iterations = plt.figure(figsize=(5*n_ps, 5))
    fig_time = plt.figure(figsize=(5*n_ps, 5))
    fig_it_time = plt.figure(figsize=(5*n_ps, 5))

    # Prefix for reading in data
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])

    for j, p in enumerate(ps):
        print("p = "+str(p))
        prefix_extra = prefix + str(j) + "_"
        data_dict = {}
        # Read in data
        for subtype in subtypes:
            data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
        # Draw convergence w.r.t. iterations
        ax = fig_iterations.add_subplot(1, n_ps, j+1)
        ax.plot(data_dict["gifee_dists"], c="b")
        ax.plot(data_dict["gifee_tru_dists"], c="g")
        ax.plot(data_dict["gifee_ret_dists"], c="grey")
        ax.plot(data_dict["quasi_dists"], c="r")
        ax.set_title("p = "+str(p))
        ax.set_xlabel("Iteration")
        if j == 0:
            ax.set_ylabel("Grassmann distance from center")
    
        labels = ["GiFEE", "MANOPT", "MANOPT-RET", "ATLAS"]
        ax.legend(labels)

        """
        beacon_log = data_dict["beacon_log"]
        switches = [j for j, flag in enumerate(beacon_log) if flag]
        bar_inds = []
        prev_left = 0
        for switch in switches:
            bar_inds.append((prev_left, switch))
            prev_left = switch
        bar_inds.append((prev_left, 999))

        _, y_hi = ax.get_ylim()

        color_dict = {}
        color_dict[False] = "white"
        color_dict[True] = "orange"
        parity = False
        for lo, hi in bar_inds:
            color = color_dict[parity]
            ax.bar(lo, y_hi, width=(hi - lo), color=color,
                   zorder=-10)
            parity = (not parity)
        """

        """
        beacon_log = data_dict["beacon_log"]
        for kk in range(1000):
            if beacon_log[kk]:
                ax.axvline(kk, color="g")
        """

        # Draw convergence w.r.t. time
        ax = fig_time.add_subplot(1, n_ps, j+1)
        ax.plot(data_dict["gifee_cum"], data_dict["gifee_dists"], c="b")
        ax.plot(data_dict["gifee_tru_cum"], data_dict["gifee_tru_dists"], c="g")
        ax.plot(data_dict["gifee_ret_cum"], data_dict["gifee_ret_dists"], c="grey")
        ax.plot(data_dict["quasi_cum"], data_dict["quasi_dists"], c="r")
        ax.set_title("p = "+str(p))
        ax.set_xlabel("Time (s)")
        if j == 0:
            ax.set_ylabel("Grassmann distance from center")
        ax.legend(labels)

        # Draw relationship between iterations and time
        ax = fig_it_time.add_subplot(1, n_ps, j+1)
        ax.plot(data_dict["gifee_cum"], c="b")
        ax.plot(data_dict["gifee_tru_cum"], c="g")
        ax.plot(data_dict["gifee_ret_cum"], c="grey")
        ax.plot(data_dict["quasi_cum"], c="r")
        ax.set_title("p = "+str(p))
        ax.set_xlabel("Iteration")
        if j == 0:
            ax.set_ylabel("Time (s)")
        ax.legend(labels)

    fig_iterations.suptitle("Sampling by Geodesic Power-Scaling")
    fig_iterations.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_power_scaling_iterations.png")

    fig_time.suptitle("Sampling by Geodesic Power-Scaling")
    fig_time.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_power_scaling_time.png")

    fig_it_time.suptitle("Sampling by Geodesic Power-Scaling")
    fig_it_time.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_power_scaling_it_time.png")

    plt.close(fig_iterations)
    plt.close(fig_time)
    plt.close(fig_it_time)

def generate_graphics_newer(n, k, rads):
    # Set n_props as len(rads)
    n_props = len(rads)

    # Figure object for initial graphics
    fig_iterations = plt.figure(figsize=(5*n_props, 5))
    fig_time = plt.figure(figsize=(5*n_props, 5))

    # Prefix for reading in data
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])

    for j, rad in enumerate(rads):
        print("r = "+str(rad))
        prefix_extra = prefix + str(j) + "_"
        data_dict = {}
        # Read in data
        for subtype in subtypes:
            data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
        # Draw convergence w.r.t. iterations
        ax = fig_iterations.add_subplot(1, n_props, j+1)
        ax.plot(data_dict["gifee_dists"], c="b")
        ax.plot(data_dict["quasi_dists"], c="r")
        ax.set_title("r = "+str(rad))
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Grassmann distance from center")
    
        labels = ["MANOPT", "ATLAS"]
        ax.legend(labels)

        # Draw convergence w.r.t. time
        ax = fig_time.add_subplot(1, n_props, j+1)
        ax.plot(data_dict["gifee_cum"], data_dict["gifee_dists"], c="b")
        ax.plot(data_dict["quasi_cum"], data_dict["quasi_dists"], c="r")
        ax.set_title("r = "+str(rad))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Grassmann distance from center")

        ax.legend(labels)

    fig_iterations.suptitle("Rejection Sampling by Grassmann Balls")
    fig_iterations.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_grassmann_balls_iterations.png")

    fig_time.suptitle("Rejection Sampling by Grassmann Balls")
    fig_time.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_grassmann_balls_time.png")

    plt.close(fig_iterations)
    plt.close(fig_time)

def generate_diffs_new(n, k, ps):
    # Figure object for initial graphics
    fig_iterations = plt.figure(figsize=(5*n_ps, 5))

    # Prefix for reading in data
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])

    for j, p in enumerate(ps):
        print("p = "+str(p))
        prefix_extra = prefix + str(j) + "_"
        data_dict = {}
        # Read in data
        for subtype in subtypes:
            data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
        # Draw convergence w.r.t. iterations
        ax = fig_iterations.add_subplot(1, n_ps, j+1)
        ax.plot(data_dict["gifee_dists"] - data_dict["quasi_dists"], c="g")
        ax.set_title("p = "+str(p))
        ax.set_xlabel("Iteration")
        if j == 0:
            ax.set_ylabel("MANOPT distance from center minus\nATLAS distance from center")

    fig_iterations.suptitle("Sampling by Geodesic Power-Scaling")
    fig_iterations.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_power_scaling_dists.png")

    plt.close(fig_iterations)

def generate_diffs_newer(n, k, rads):
    # Set n_props as len(rads)
    n_props = len(rads)

    # Figure object for initial graphics
    fig_iterations = plt.figure(figsize=(5*n_props, 5))

    # Prefix for reading in data
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])

    for j, rad in enumerate(rads):
        print("r = "+str(rad))
        prefix_extra = prefix + str(j) + "_"
        data_dict = {}
        # Read in data
        for subtype in subtypes:
            data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
        # Draw convergence w.r.t. iterations
        ax = fig_iterations.add_subplot(1, n_props, j+1)
        ax.plot(data_dict["gifee_dists"] - data_dict["quasi_dists"], c="g")
        ax.set_title("r = "+str(rad))
        ax.set_xlabel("Iteration")
        ax.set_ylabel("MANOPT distance from center minus\nATLAS distance from center")
    
        labels = ["MANOPT", "ATLAS"]
        ax.legend(labels)

    fig_iterations.suptitle("Rejection Sampling by Grassmann Balls")
    fig_iterations.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_grassmann_balls_dists.png")

    plt.close(fig_iterations)

# Experiments involving geodesic power scaling
generate_graphics_new(10, 2, ps)
generate_graphics_new(30, 5, ps)
generate_graphics_new(100, 5, ps)
generate_graphics_new(100, 10, ps)
generate_graphics_new(300, 5, ps)
generate_graphics_new(300, 10, ps)
generate_graphics_new(1000, 5, ps)
generate_graphics_new(1000, 10, ps)

generate_diffs_new(10, 2, ps)
generate_diffs_new(30, 5, ps)
generate_diffs_new(100, 5, ps)
generate_diffs_new(100, 10, ps)
generate_diffs_new(300, 5, ps)
generate_diffs_new(300, 10, ps)
generate_diffs_new(1000, 5, ps)
generate_diffs_new(1000, 10, ps)

# Experiments involving uniform sampling from Grassmann balls
n = 8
k = 3
dist_max = np.pi / 2 * np.sqrt(k)

n_props = 8
props = np.linspace(0.5, 0.7, n_props)
rads = [prop*dist_max for prop in props]
n_props = 5
rads = rads[:5]

#generate_graphics_newer(8, 3, rads)

#generate_diffs_newer(8, 3, rads)
