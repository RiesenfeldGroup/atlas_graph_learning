import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Use LaTeX
plt.rcParams.update({"text.usetex": True})

ps = [2, 3, 5, 7]
ps_cropped = [2, 3]
nk_pairs = [(10, 2), (30, 5), (100, 5), (100, 10),
		(300, 5), (300, 10), (1000, 5), (1000, 10)]
nk_pairs_cropped = [(30, 5), (100, 5), (300, 10)]


n_ps = len(ps)
n_ps_cropped = len(ps_cropped)
n_pairs = len(nk_pairs)
n_pairs_cropped = len(nk_pairs_cropped)

labels = ["oPCA", "GiFEE", "MANOPT", "MANOPT-RET", "ATLAS"]

# Style parameters
fontsize_col = 32
fontsize_row = 32
fs_yt = 24

def draw_table(data, row_labels, col_labels, label_str):
	plt.figure(figsize=(10, 2))
	cell_text = []
	n_rows, n_cols = data.shape
	for j in range(n_rows):
		cell_row = []
		for k in range(n_cols):
			cell_row.append('%0.2f' % data[j, k])
		cell_text.append(cell_row)
	handle = plt.table(cellText=cell_text,
			rowLabels=row_labels,
			colLabels=col_labels,
			loc="center",
			rowLoc="center",
			colLoc="center",
			cellLoc="center")
	handle.axes.spines[:].set_visible(False)
	handle.axes.set_xticks([])
	handle.axes.set_yticks([])
	handle.axes.text(0.5, 0.8, label_str, ha="center",
				fontsize=14)
	return handle.figure

def generate_graphics_new():
	n_iters = 1000
	data_dir = "grassmann_data_new"
	fig_dir = "grassmann_graphics_nuevo"

	# Clear figure directory
	for filename in os.listdir(fig_dir):
		os.remove(fig_dir + "/" + filename)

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
	subtypes.append("opca_log")
	subtypes.append("opca_dists")
	subtypes.append("opca_cum")

	fig_iterations = plt.figure(figsize=(5*n_pairs, 5*n_ps))
	fig_time = plt.figure(figsize=(5*n_pairs, 5*n_ps))
	fig_it_time = plt.figure(figsize=(5*n_pairs, 5*n_ps))

	# Prefixes for reading in data
	prefixes = []
	for pair in nk_pairs:
		prefixes.append(data_dir + "/" + "-".join([str(item) for item in pair]))

	# Save parameter values for table
	data_d = np.zeros((n_ps, n_pairs))
	data_t = np.zeros((n_ps, n_pairs))

	# Iterate over all possible (n,k)-p pairs
	for j, pair in enumerate(nk_pairs):
		n, k = pair
		prefix = prefixes[j]
		# Cache maximum Grassmann distance
		dist_max = np.pi / 2 * np.sqrt(k)
		for jj, p in enumerate(ps):
			prefix_extra = prefix + str(jj) + "_"
			# Read in data
			data_dict = {}
			for subtype in subtypes:
				data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
			# Draw convergence w.r.t iterations
			ax = fig_iterations.add_subplot(n_ps, n_pairs, jj*n_pairs + j + 1)
			ax.plot(data_dict["opca_dists"], c="purple")
			ax.plot(data_dict["gifee_dists"], c="b")
			ax.plot(data_dict["gifee_tru_dists"], c="g")
			ax.plot(data_dict["gifee_ret_dists"], c="grey")
			ax.plot(data_dict["quasi_dists"], c="r")
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			data_d[jj, j] = y_hi
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj != (n_ps - 1):
				ax.set_xticks([])
			else:
				ax.set_xticks([0, n_iters])
				ax.set_xticklabels([r"$0$", r"$"+str(n_iters)+"$"],
					fontsize=fs_yt)
				ax.set_xlabel("Iteration", fontsize=fontsize_col)

			# Draw convergence w.r.t. time
			ax = fig_time.add_subplot(n_ps, n_pairs, jj*n_pairs + j + 1)
			ax.plot(data_dict["opca_cum"], data_dict["opca_dists"], c="purple")
			ax.plot(data_dict["gifee_cum"], data_dict["gifee_dists"], c="b")
			ax.plot(data_dict["gifee_tru_cum"], data_dict["gifee_tru_dists"], c="g")
			ax.plot(data_dict["gifee_ret_cum"], data_dict["gifee_ret_dists"], c="grey")
			ax.plot(data_dict["quasi_cum"], data_dict["quasi_dists"], c="r")
			_, x_hi = ax.get_xlim()
			ax.set_xticks([0, x_hi])
			data_t[jj, j] = x_hi
			#ax.set_xticklabels([r"$0$", r"$t_{n, k, p}$"],
			#	fontsize=fs_yt)
			ax.set_xticklabels([r"$0$", r"$t$"],
				fontsize=fs_yt)
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}^\prime$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj == (n_ps - 1):
				ax.set_xlabel("Time", fontsize=fontsize_col)
			#ax.set_title("p = "+str(p))
			#ax.set_xlabel("Time (s)")

			# Draw relationship between iterations and time
			ax = fig_it_time.add_subplot(n_ps, n_pairs, jj*n_pairs + j + 1)
			ax.plot(data_dict["opca_cum"], c="purple")
			ax.plot(data_dict["gifee_cum"], c="b")
			ax.plot(data_dict["gifee_tru_cum"], c="g")
			ax.plot(data_dict["gifee_ret_cum"], c="grey")
			ax.plot(data_dict["quasi_cum"], c="r")
			ax.set_xticks([0, n_iters])
			ax.set_xticklabels([r"$0$", r"$"+str(n_iters)+"$"],
				fontsize=fs_yt)
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			ax.set_yticklabels([r"$0$", r"$t$"], fontsize=fs_yt)
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nTime",
					fontsize=fontsize_row)
			if jj == (n_ps - 1):
				ax.set_xlabel("Iteration", fontsize=fontsize_col)
			#ax.set_title("p = "+str(p))
			#ax.set_xlabel("Iteration")

	#plt.show()
	figs = [fig_iterations, fig_time, fig_it_time]
	fig_labels = ["iterations", "time", "it_time"]
	for fig, fig_label in zip(figs, fig_labels):
		fig.savefig(fig_dir+"/"+fig_label+".jpg")

	# Make independent legend
	fig_leg = plt.figure(figsize=(10, 1))
	ax = fig_leg.add_subplot()
	custom_lines = [Line2D([0], [0], color="purple", lw=4),
			Line2D([0], [0], color="b", lw=4),
			Line2D([0], [0], color="g", lw=4),
			Line2D([0], [0], color="grey", lw=4),
			Line2D([0], [0], color="r", lw=4)]
	ax.spines[:].set_visible(False)
	ax.set_xticks([])
	ax.set_yticks([])
	ax.legend(custom_lines, labels,
			#bbox_to_anchor=(0, 0, 1, 1),
			ncols=5,
			loc="center")

	# Make table
	row_labels = [("p = "+str(p)) for p in ps]
	col_labels = [("(n, k) = "+str(pair)) for pair in nk_pairs]
	fig_tab_d = draw_table(data_d, row_labels, col_labels, r"$\delta$ for population Fr\'echet experiments")
	fig_tab_t = draw_table(data_t, row_labels, col_labels, r"$t$ for population Fr\'echet experiments (in seconds)")
	fig_tab_d.savefig(fig_dir+"/delta_table.jpg")
	fig_tab_t.savefig(fig_dir+"/time_table.jpg")

	fig_leg.savefig(fig_dir+"/legend.jpg", transparent=True)

def generate_graphics_newer():
	n_iters = 100
	data_dir = "grassmann_data_newer"
	fig_dir = "grassmann_graphics_nuevo"

	"""
	# Clear figure directory
	for filename in os.listdir(fig_dir):
		os.remove(fig_dir + "/" + filename)
	"""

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
	subtypes.append("opca_dists_empirical")
	subtypes.append("opca_cum_empirical")

	fig_iterations = plt.figure(figsize=(5*n_pairs, 5*n_ps))
	fig_time = plt.figure(figsize=(5*n_pairs, 5*n_ps))

	# Prefixes for reading in data
	prefixes = []
	for pair in nk_pairs:
		prefixes.append(data_dir + "/" + "-".join([str(item) for item in pair]))

	# Save parameter values for table
	data_d = np.zeros((n_ps, n_pairs))
	data_t = np.zeros((n_ps, n_pairs))

	# Iterate over all possible (n,k)-p pairs
	for j, pair in enumerate(nk_pairs):
		n, k = pair
		prefix = prefixes[j]
		# Cache maximum Grassmann distance
		dist_max = np.pi / 2 * np.sqrt(k)
		for jj, p in enumerate(ps):
			prefix_extra = prefix + str(jj) + "_"
			# Read in data
			data_dict = {}
			for subtype in subtypes:
				data_dict[subtype] = np.load(prefix_extra+subtype+".npy")
			# Draw convergence w.r.t iterations
			ax = fig_iterations.add_subplot(n_ps, n_pairs, jj*n_pairs + j + 1)
			ax.plot(data_dict["opca_dists_empirical"], c="purple")
			ax.plot(data_dict["gifee_dists_empirical"], c="b")
			ax.plot(data_dict["gifee_tru_dists_empirical"], c="g")
			ax.plot(data_dict["gifee_ret_dists_empirical"], c="grey")
			ax.plot(data_dict["quasi_dists_empirical"], c="r")
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			data_d[jj, j] = y_hi
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj != (n_ps - 1):
				ax.set_xticks([])
			else:
				ax.set_xticks([0, n_iters])
				ax.set_xticklabels([r"$0$", r"$"+str(n_iters)+"$"],
					fontsize=fs_yt)
				ax.set_xlabel("Iteration", fontsize=fontsize_col)

			# Draw convergence w.r.t. time
			ax = fig_time.add_subplot(n_ps, n_pairs, jj*n_pairs + j + 1)
			ax.plot(data_dict["opca_cum_empirical"], data_dict["opca_dists_empirical"], c="purple")
			ax.plot(data_dict["gifee_cum_empirical"], data_dict["gifee_dists_empirical"], c="b")
			ax.plot(data_dict["gifee_tru_cum_empirical"], data_dict["gifee_tru_dists_empirical"], c="g")
			ax.plot(data_dict["gifee_ret_cum_empirical"], data_dict["gifee_ret_dists_empirical"], c="grey")
			ax.plot(data_dict["quasi_cum_empirical"], data_dict["quasi_dists_empirical"], c="r")
			_, x_hi = ax.get_xlim()
			ax.set_xticks([0, x_hi])
			data_t[jj, j] = x_hi
			#ax.set_xticklabels([r"$0$", r"$t_{n, k, p}$"],
			#	fontsize=fs_yt)
			ax.set_xticklabels([r"$0$", r"$t$"],
				fontsize=fs_yt)
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}^\prime$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj == (n_ps - 1):
				ax.set_xlabel("Time", fontsize=fontsize_col)
			#ax.set_title("p = "+str(p))
			#ax.set_xlabel("Time (s)")
	# Make table
	row_labels = [("p = "+str(p)) for p in ps]
	col_labels = [("(n, k) = "+str(pair)) for pair in nk_pairs]
	fig_tab_d = draw_table(data_d, row_labels, col_labels, r"$\delta$ for empirical Fr\'echet experiments")
	fig_tab_t = draw_table(data_t, row_labels, col_labels, r"$t$ for empirical Fr\'echet experiments (in seconds)")
	fig_tab_d.savefig(fig_dir+"/delta_table_empirical.jpg")
	fig_tab_t.savefig(fig_dir+"/time_table_empirical.jpg")


	figs = [fig_iterations, fig_time]
	fig_labels = ["iterations", "time"]
	for fig, fig_label in zip(figs, fig_labels):
		fig.savefig(fig_dir+"/"+fig_label+"_empirical.jpg")

def generate_graphics_new_cropped():
	n_iters = 1000
	data_dir = "grassmann_data_new"
	fig_dir = "grassmann_graphics_nuevo"

	# Clear figure directory
	for filename in os.listdir(fig_dir):
		os.remove(fig_dir + "/" + filename)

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
	subtypes.append("opca_log")
	subtypes.append("opca_dists")
	subtypes.append("opca_cum")

	fig_iterations = plt.figure(figsize=(5*n_pairs_cropped, 5*n_ps_cropped))
	fig_time = plt.figure(figsize=(5*n_pairs_cropped, 5*n_ps_cropped))
	fig_it_time = plt.figure(figsize=(5*n_pairs_cropped, 5*n_ps_cropped))

	# Prefixes for reading in data
	prefixes = []
	for pair in nk_pairs_cropped:
		prefixes.append(data_dir + "/" + "-".join([str(item) for item in pair]))

	# Save parameter values for table
	data_d = np.zeros((n_ps_cropped, n_pairs_cropped))
	data_t = np.zeros((n_ps_cropped, n_pairs_cropped))

	# Iterate over all possible (n,k)-p pairs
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
			# Draw convergence w.r.t iterations
			ax = fig_iterations.add_subplot(n_ps_cropped, n_pairs_cropped, jj*n_pairs_cropped + j + 1)
			ax.plot(data_dict["opca_dists"], c="purple")
			ax.plot(data_dict["gifee_dists"], c="b")
			ax.plot(data_dict["gifee_tru_dists"], c="g")
			ax.plot(data_dict["gifee_ret_dists"], c="grey")
			ax.plot(data_dict["quasi_dists"], c="r")
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			data_d[jj, j] = y_hi
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj != (n_ps_cropped - 1):
				ax.set_xticks([])
			else:
				ax.set_xticks([0, n_iters])
				ax.set_xticklabels([r"$0$", r"$"+str(n_iters)+"$"],
					fontsize=fs_yt)
				ax.set_xlabel("Iteration", fontsize=fontsize_col)

			# Draw convergence w.r.t. time
			ax = fig_time.add_subplot(n_ps_cropped, n_pairs_cropped, jj*n_pairs_cropped + j + 1)
			ax.plot(data_dict["opca_cum"], data_dict["opca_dists"], c="purple")
			ax.plot(data_dict["gifee_cum"], data_dict["gifee_dists"], c="b")
			ax.plot(data_dict["gifee_tru_cum"], data_dict["gifee_tru_dists"], c="g")
			ax.plot(data_dict["gifee_ret_cum"], data_dict["gifee_ret_dists"], c="grey")
			ax.plot(data_dict["quasi_cum"], data_dict["quasi_dists"], c="r")
			_, x_hi = ax.get_xlim()
			ax.set_xticks([0, x_hi])
			data_t[jj, j] = x_hi
			#ax.set_xticklabels([r"$0$", r"$t_{n, k, p}$"],
			#	fontsize=fs_yt)
			#ax.set_xticklabels([r"$0$", r"$t$"],
			ax.set_xticklabels(["0", "%.2f" % x_hi],
				fontsize=fs_yt)
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}^\prime$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj == (n_ps_cropped - 1):
				ax.set_xlabel("Time (seconds)", fontsize=fontsize_col)
			#ax.set_title("p = "+str(p))
			#ax.set_xlabel("Time (s)")

			# Draw relationship between iterations and time
			ax = fig_it_time.add_subplot(n_ps_cropped, n_pairs_cropped, jj*n_pairs_cropped + j + 1)
			ax.plot(data_dict["opca_cum"], c="purple")
			ax.plot(data_dict["gifee_cum"], c="b")
			ax.plot(data_dict["gifee_tru_cum"], c="g")
			ax.plot(data_dict["gifee_ret_cum"], c="grey")
			ax.plot(data_dict["quasi_cum"], c="r")
			ax.set_xticks([0, n_iters])
			ax.set_xticklabels([r"$0$", r"$"+str(n_iters)+"$"],
				fontsize=fs_yt)
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			ax.set_yticklabels([r"$0$", r"$t$"], fontsize=fs_yt)
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nTime",
					fontsize=fontsize_row)
			if jj == (n_ps_cropped - 1):
				ax.set_xlabel("Iteration", fontsize=fontsize_col)
			#ax.set_title("p = "+str(p))
			#ax.set_xlabel("Iteration")

	#plt.show()
	figs = [fig_iterations, fig_time, fig_it_time]
	fig_labels = ["iterations", "time", "it_time"]
	for fig, fig_label in zip(figs, fig_labels):
		fig.savefig(fig_dir+"/"+fig_label+"_cropped.jpg")

	# Make independent legend
	fig_leg = plt.figure(figsize=(10, 1))
	ax = fig_leg.add_subplot()
	custom_lines = [Line2D([0], [0], color="purple", lw=4),
			Line2D([0], [0], color="b", lw=4),
			Line2D([0], [0], color="g", lw=4),
			Line2D([0], [0], color="grey", lw=4),
			Line2D([0], [0], color="r", lw=4)]
	ax.spines[:].set_visible(False)
	ax.set_xticks([])
	ax.set_yticks([])
	ax.legend(custom_lines, labels,
			#bbox_to_anchor=(0, 0, 1, 1),
			ncols=5,
			loc="center")

	# Make table
	row_labels = [("p = "+str(p)) for p in ps_cropped]
	col_labels = [("(n, k) = "+str(pair)) for pair in nk_pairs_cropped]
	fig_tab_d = draw_table(data_d, row_labels, col_labels, r"$\delta$ for population Fr\'echet experiments")
	fig_tab_t = draw_table(data_t, row_labels, col_labels, r"$t$ for population Fr\'echet experiments (in seconds)")
	fig_tab_d.savefig(fig_dir+"/delta_table_cropped.jpg")
	fig_tab_t.savefig(fig_dir+"/time_table_cropped.jpg")

	fig_leg.savefig(fig_dir+"/legend.jpg", transparent=True)

def generate_graphics_newer_cropped():
	n_iters = 100
	data_dir = "grassmann_data_newer"
	fig_dir = "grassmann_graphics_nuevo"

	"""
	# Clear figure directory
	for filename in os.listdir(fig_dir):
		os.remove(fig_dir + "/" + filename)
	"""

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
	subtypes.append("opca_dists_empirical")
	subtypes.append("opca_cum_empirical")

	fig_iterations = plt.figure(figsize=(5*n_pairs_cropped, 5*n_ps_cropped))
	fig_time = plt.figure(figsize=(5*n_pairs_cropped, 5*n_ps_cropped))

	# Prefixes for reading in data
	prefixes = []
	for pair in nk_pairs_cropped:
		prefixes.append(data_dir + "/" + "-".join([str(item) for item in pair]))

	# Save parameter values for table
	data_d = np.zeros((n_ps_cropped, n_pairs_cropped))
	data_t = np.zeros((n_ps_cropped, n_pairs_cropped))

	# Iterate over all possible (n,k)-p pairs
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
			# Draw convergence w.r.t iterations
			ax = fig_iterations.add_subplot(n_ps_cropped, n_pairs_cropped, jj*n_pairs_cropped + j + 1)
			ax.plot(data_dict["opca_dists_empirical"], c="purple")
			ax.plot(data_dict["gifee_dists_empirical"], c="b")
			ax.plot(data_dict["gifee_tru_dists_empirical"], c="g")
			ax.plot(data_dict["gifee_ret_dists_empirical"], c="grey")
			ax.plot(data_dict["quasi_dists_empirical"], c="r")
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			data_d[jj, j] = y_hi
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj != (n_ps_cropped - 1):
				ax.set_xticks([])
			else:
				ax.set_xticks([0, n_iters])
				ax.set_xticklabels([r"$0$", r"$"+str(n_iters)+"$"],
					fontsize=fs_yt)
				ax.set_xlabel("Iteration", fontsize=fontsize_col)

			# Draw convergence w.r.t. time
			ax = fig_time.add_subplot(n_ps_cropped, n_pairs_cropped, jj*n_pairs_cropped + j + 1)
			ax.plot(data_dict["opca_cum_empirical"], data_dict["opca_dists_empirical"], c="purple")
			ax.plot(data_dict["gifee_cum_empirical"], data_dict["gifee_dists_empirical"], c="b")
			ax.plot(data_dict["gifee_tru_cum_empirical"], data_dict["gifee_tru_dists_empirical"], c="g")
			ax.plot(data_dict["gifee_ret_cum_empirical"], data_dict["gifee_ret_dists_empirical"], c="grey")
			ax.plot(data_dict["quasi_cum_empirical"], data_dict["quasi_dists_empirical"], c="r")
			_, x_hi = ax.get_xlim()
			ax.set_xticks([0, x_hi])
			data_t[jj, j] = x_hi
			#ax.set_xticklabels([r"$0$", r"$t_{n, k, p}$"],
			#	fontsize=fs_yt)
			ax.set_xticklabels([r"$0$", r"$t$"],
				fontsize=fs_yt)
			_, y_hi = ax.get_ylim()
			ax.set_yticks([0, y_hi])
			#ax.set_yticklabels([r"$0$", r"$c_{n,k,p}^\prime$"],
			#	fontsize=fs_yt)
			ax.set_yticklabels([r"$0$", r"$\delta$"],
				fontsize=fs_yt)
			ax.set_yscale("log")
			if jj == 0:
				ax.set_title(r"$n = "+str(n)+"$, $k = "+str(k)+"$",
					fontsize=fontsize_col)
			if j == 0:
				ax.set_ylabel(r"$p = "+str(p)+"$\nGrassmann Distance",
					fontsize=fontsize_row)
			if jj == (n_ps_cropped - 1):
				ax.set_xlabel("Time", fontsize=fontsize_col)
			#ax.set_title("p = "+str(p))
			#ax.set_xlabel("Time (s)")
	# Make table
	row_labels = [("p = "+str(p)) for p in ps_cropped]
	col_labels = [("(n, k) = "+str(pair)) for pair in nk_pairs_cropped]
	fig_tab_d = draw_table(data_d, row_labels, col_labels, r"$\delta$ for empirical Fr\'echet experiments")
	fig_tab_t = draw_table(data_t, row_labels, col_labels, r"$t$ for empirical Fr\'echet experiments (in seconds)")
	fig_tab_d.savefig(fig_dir+"/delta_table_empirical_cropped.jpg")
	fig_tab_t.savefig(fig_dir+"/time_table_empirical_cropped.jpg")


	figs = [fig_iterations, fig_time]
	fig_labels = ["iterations", "time"]
	for fig, fig_label in zip(figs, fig_labels):
		fig.savefig(fig_dir+"/"+fig_label+"_empirical_cropped.jpg")

#generate_graphics_new()
#generate_graphics_newer()
generate_graphics_new_cropped()
generate_graphics_newer_cropped()
