import os
import numpy as np
import matplotlib.pyplot as plt

data_dir = "grassmann_data_pairwise"
fig_dir = "grassmann_graphics_pairwise"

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
ps = [2, 3, 5, 7, 10]
n_ps = len(ps)

# Data subtypes
subtypes = []

subtypes.append("gifee_dists_empirical")
subtypes.append("gifee_tru_dists_empirical")
subtypes.append("gifee_ret_dists_empirical")
subtypes.append("quasi_dists_empirical")

def generate_graphics_pairwise(n, k, ps):
    # Prefix for reading in data
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])
    for j, p in enumerate(ps):
        fig = plt.figure(figsize=(10, 10))
        print("p = "+str(p))
        prefix_extra = prefix + str(j) + "_"
        data_dict = {}
        # Read in data
        for jj in range(4):
            for kk in range(4):
                if kk > jj:
                    data_dict[(jj, kk)] = np.load(prefix_extra+"pairwise_"+str(jj)+"-"+str(kk)+".npy")
        # Draw pairwise distances over iterations
        fig.suptitle("Pairwise Grassmann distances, p = "+str(p),
                     fontsize=12)
        # Create Axes objects
        axs = {}
        for jj in range(4):
            for kk in range(4):
                axs[(jj, kk)] = fig.add_subplot(4, 4, 4*jj+kk+1)
        # Label rows and columns with method
        labels = ["GiFEE", "MANOPT", "MANOPT-RET", "ATLAS"]
        colors = ["b", "g", "grey", "r"]
        for jj in range(4):
            ax = axs[(0, jj)]
            ax.set_title(labels[jj], color=colors[jj])
            ax = axs[(jj, 0)]
            ax.set_ylabel(labels[jj], color=colors[jj],
                          fontsize=12)
        # Bleach yticklabels
        for jj in range(4):
            for kk in range(1, 4):
                ax = axs[(jj, kk)]
                ax.set_yticklabels(["" for _ in ax.get_yticks()])
        # Bleach ticks
        for jj in range(4):
            for kk in range(4):
                ax = axs[(jj, kk)]
                ax.tick_params(length=0)
        # Plot curves
        for jj in range(4):
            for kk in range(4):
                if kk > jj:
                    ax_hi = axs[(jj, kk)]
                    ax_lo = axs[(kk, jj)]
                    for ax in [ax_hi, ax_lo]:
                        ax.plot(data_dict[(jj, kk)])
        # Label x-axes with iterations
        for jj in range(4):
            ax = axs[(3, jj)]
            ax.set_xlabel("Iteration")
            for kk in range(3):
                ax = axs[(kk, jj)]
                #ax.set_xticks([])
                ax.set_xticklabels(["" for _ in ax.get_xticks()])
        # Bleach diagonal axes
        sides = ["top", "bottom", "left", "right"]
        for jj in range(4):
            ax = axs[(jj, jj)]
            for side in sides:
                ax.spines[side].set_color("white")
        # Set gridlines
        for jj in range(4):
            for kk in range(4):
                if jj != kk:
                    ax = axs[(jj, kk)]
                    ax.grid(True)
        # Set xlims
        for jj in range(4):
                for kk in range(4):
                    ax = axs[(jj, kk)]
                    ax.set_xlim(0, 1000)
        # Set ylims
        for jj in range(4):
            ylim_max = 0.0
            for kk in range(4):
                if kk != jj:
                    ax = axs[(jj, kk)]
                    ylim_cand = ax.get_ylim()[1]
                    ylim_max = np.max([ylim_max, ylim_cand])
            for kk in range(4):
                ax = axs[(jj, kk)]
                ax.set_ylim(0, ylim_max)
        # Save figure
        fig.savefig(fig_dir+"/n"+str(n)+"_k"+str(k)+"_p"+str(p)+"_pairwise.png")
        plt.close(fig)

# Experiments involving geodesic power scaling
generate_graphics_pairwise(10, 2, ps)
generate_graphics_pairwise(30, 5, ps)
generate_graphics_pairwise(100, 5, ps)
generate_graphics_pairwise(100, 10, ps)
generate_graphics_pairwise(300, 5, ps)
generate_graphics_pairwise(300, 10, ps)
generate_graphics_pairwise(1000, 5, ps)
generate_graphics_pairwise(1000, 10, ps)
