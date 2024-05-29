import sys
import profile

import numpy as np

from yao_utils import klein_atlas, k9_fun

n_flags = int(sys.argv[1])

data_dir="data/klein_synthetic"

thetas_pos = np.load(data_dir+"/thetas_pos_razor_big.npy")
thetas_neg = np.load(data_dir+"/thetas_neg_razor_big.npy")
phis_pos = np.load(data_dir+"/phis_pos_razor_big.npy")
phis_neg = np.load(data_dir+"/phis_neg_razor_big.npy")

patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

vecs_pos = []
vecs_neg = []
for j in range(patches_pos.shape[0]):
	vecs_pos.append(patches_pos[j, :, :].reshape(9))
	vecs_neg.append(patches_neg[j, :, :].reshape(9))
Vecs_pos = np.vstack(vecs_pos)
Vecs_neg = np.vstack(vecs_neg)

n_iters = 2000
dist_max = 2.0

neg_start_amb = k9_fun(0, np.pi).reshape(9)

def construct_ag_and_run_rpb(n_flags):
	ka = klein_atlas(Vecs_pos, Vecs_neg, dist=1.0,
			kernel_fun=lambda x: 1.0,
			n_flags=n_flags)

	chart_neg_init = tuple(ka.assign_charts(neg_start_amb.reshape(1, 9))[0])
	center = ka.center_dict[chart_neg_init]
	L = ka.L_dict[chart_neg_init]
	xi_neg_init = L.T @ (neg_start_amb - center)

	print(neg_start_amb)
	print(ka.xi_chart_to_ambient(xi_neg_init, chart_neg_init))

	output = ka.riemannian_principal_boundary_mod(chart_init_pos=(0, 0),
					chart_init_neg=chart_neg_init,
					xi_init_neg=xi_neg_init,
					n_iters=n_iters,
					dist_max=dist_max)

	output_strs = "xi_pos_list, chart_pos_list, xi_prime_pos_list, xi_neg_list, chart_neg_list, xi_prime_neg_list, xi_bou_list, chart_bou_list, xi_prime_bou_list, xi_prime_bou_pos_list, xi_prime_bou_neg_list".split(", ")
	output_dir = "rpb_output_"+str(n_flags)

	for object, name in zip(output, output_strs):
		np.save(output_dir+"/"+name+".npy", object)

data_dir = "rpb_output_"+str(n_flags)
profile.run("construct_ag_and_run_rpb(n_flags)", filename=data_dir+"/"+str(n_flags)+".prof")
