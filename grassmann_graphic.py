from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


n_iters = 1000
data_dir = "grassmann_data"

# Data subtypes
subtypes = []
subtypes.append("gifee_cum")
subtypes.append("quasi_cum")
subtypes.append("gifee_dists")
subtypes.append("quasi_dists")
subtypes.append("gifee_tru_dists")
subtypes.append("gifee_tru_cum")
subtypes.append("gifee_ret_dists")
subtypes.append("gifee_ret_cum")


fw = 6
fh = 4
fig = plt.figure(figsize=(fw, fh))

gs_scale = 30
gw = gs_scale * fw
gh = gs_scale * fh
gs_outer = 6
gs_third = gw // 3
gs_half = gh // 2

gs = GridSpec(gh, gw)

gs_list = []

gs_list.append(gs[gs_outer:(gs_half - gs_outer), gs_outer:(gs_third - gs_outer)])
gs_list.append(gs[gs_outer:(gs_half - gs_outer), (gs_third + gs_outer):(2*gs_third - gs_outer)])
gs_list.append(gs[gs_outer:(gs_half - gs_outer), (2*gs_third + gs_outer):-gs_outer])

gs_list.append(gs[(gs_half + gs_outer):-gs_outer, gs_outer:(gs_third - gs_outer)])
gs_list.append(gs[(gs_half + gs_outer):-gs_outer, (gs_third + gs_outer):(2*gs_third - gs_outer)])
gs_list.append(gs[(gs_half + gs_outer):-gs_outer, (2*gs_third + gs_outer):-gs_outer])

nk_pairs_cropped = [(30, 5), (100, 5), (300, 10)]
ps_cropped = [2, 3]

fs_title = 12
fs_label = 10
fs_tick = 8

prefixes = []
for pair in nk_pairs_cropped:
	prefixes.append(data_dir + "/" + "-".join([str(item) for item in pair]))

for j, pair in enumerate(nk_pairs_cropped):
	n, k = pair
	prefix = prefixes[j]
	# Cache maximum Grassmann distance
	dist_max = np.pi / 2 * np.sqrt(k)
	for jj, p in enumerate(ps_cropped):
		prefix_extra = prefix + str(jj) + "_"
		# Read in data
		data_dict = {}
		for subtype in subtypes:
			data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
		# Draw convergence w.r.t. iterations
		gs = GridSpec(gh, gw)
		ax = fig.add_subplot(gs_list[3*jj + j])

		ax.plot(data_dict["gifee_cum"], data_dict["gifee_dists"], c="b")
		ax.plot(data_dict["gifee_tru_cum"], data_dict["gifee_tru_dists"], c="g")
		ax.plot(data_dict["gifee_ret_cum"], data_dict["gifee_ret_dists"], c="grey")
		ax.plot(data_dict["quasi_cum"], data_dict["quasi_dists"], c="r")

		x_lo, x_hi = ax.get_xlim()
		x_hi = x_hi / 2
		ax.set_xlim(0, x_hi)


		ax.set_yscale("log")

		if j == 0:
			ax.set_yscale("log")
			ax.set_ylabel(rf"$p = {p}$" + "\nGrassmann dist.")
		else:
			ax.set_yticks([])

		if jj == 0:
			ax.set_ylim(10**(-1.7), 1)
			ax.set_title(rf"$n = {n}, k = {k}$", fontsize=fs_title)
		else:
			ax.set_ylim(1e-2, 1)
			ax.set_xlabel("time (sec.)", fontsize=fs_label)

fig.savefig("grassmann_experiment_aistats.png", dpi=300)
plt.close(fig)

fig_leg = plt.figure(figsize=(8, 1))
ax = fig_leg.add_subplot()
custom_lines = [Line2D([0], [0], color="b", lw=4),
			Line2D([0], [0], color="g", lw=4),
			Line2D([0], [0], color="grey", lw=4),
			Line2D([0], [0], color="r", lw=4)]
ax.spines[:].set_visible(False)
ax.set_xticks([])
ax.set_yticks([])
labels = ["GiFEE", "MANOPT", "MANOPT-RET", "ATLAS"]
ax.legend(custom_lines, labels,
			ncols=4,
			loc="center",
			frameon=False)

fig_leg.savefig("legend.png", dpi=300)
plt.close(fig_leg)
