import os
import numpy as np
import matplotlib.pyplot as plt

data_dir = "grassmann_data_newer"
fig_dir = "grassmann_graphics_newer"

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
subtypes.append("gifee_dists_empirical")
subtypes.append("gifee_tru_dists_empirical")
subtypes.append("gifee_ret_dists_empirical")
subtypes.append("quasi_dists_empirical")
subtypes.append("gifee_cum_empirical")
subtypes.append("gifee_tru_cum_empirical")
subtypes.append("gifee_ret_cum_empirical")
subtypes.append("quasi_cum_empirical")

def generate_graphics_newer(n, k, ps):
    # Figure object for initial graphics
    fig_iterations = plt.figure(figsize=(5*n_ps, 5))
    fig_time = plt.figure(figsize=(5*n_ps, 5))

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
        ax.plot(data_dict["gifee_dists_empirical"], c="b")
        ax.plot(data_dict["gifee_tru_dists_empirical"], c="g")
        ax.plot(data_dict["gifee_ret_dists_empirical"], c="grey")
        ax.plot(data_dict["quasi_dists_empirical"], c="r")
        ax.set_title("p = "+str(p))
        ax.set_xlabel("Iteration")
        if j == 0:
            ax.set_ylabel("Grassmann distance from center")
    
        labels = ["GiFEE", "MANOPT", "MANOPT-RET", "ATLAS"]
        ax.legend(labels)
        # Draw convergence w.r.t. time
        ax = fig_time.add_subplot(1, n_ps, j+1)
        ax.plot(data_dict["gifee_cum_empirical"], data_dict["gifee_dists_empirical"], c="b")
        ax.plot(data_dict["gifee_tru_cum_empirical"], data_dict["gifee_tru_dists_empirical"], c="g")
        ax.plot(data_dict["gifee_ret_cum_empirical"], data_dict["gifee_ret_dists_empirical"], c="grey")
        ax.plot(data_dict["quasi_cum_empirical"], data_dict["quasi_dists_empirical"], c="r")
        ax.set_title("p = "+str(p))
        ax.set_xlabel("Time (s)")
        if j == 0:
            ax.set_ylabel("Grassmann distance from center")


        ax.legend(labels)

    fig_iterations.suptitle("Sampling by Geodesic Power-Scaling (Empirical)")
    fig_iterations.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_power_scaling_iterations_empirical.png")

    fig_time.suptitle("Sampling by Geodesic Power-Scaling (Empirical)")
    fig_time.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_power_scaling_time_empirical.png")

    plt.close(fig_iterations)
    plt.close(fig_time)

# Experiments involving geodesic power scaling
generate_graphics_newer(10, 2, ps)
generate_graphics_newer(30, 5, ps)
generate_graphics_newer(100, 5, ps)
generate_graphics_newer(100, 10, ps)
generate_graphics_newer(300, 5, ps)
generate_graphics_newer(300, 10, ps)
generate_graphics_newer(1000, 5, ps)
generate_graphics_newer(1000, 10, ps)
