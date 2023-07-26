import sys
import profile
import numpy as np

from atlas_grassmann import *

data_dir = "data/grass_data"

str_n = sys.argv[1]
str_k = sys.argv[2]
str_p = sys.argv[3]
impp = sys.argv[4]

def random_point(n, k):
	# Randomly sample point for normalizing rows
	X_pre = np.random.normal(size=(n, k))
	# Normalize rows
	X = X_pre / np.linalg.norm(X_pre, axis=1)[:, np.newaxis]

	return X

def GiFEE_experiment_pre(n, k, p, impp, n_iters=1000,
			seed=42):
	# Set random seed
	np.random.seed(seed)
	# Get initial point
	X_0 = random_point(n, k)
	# Initialize class
	if impp == "quasi":
		Imp = PseudoGiFEE_atlas(X_0)
	elif impp == "manopt_tru_ret":
		Imp = GiFEE_manopt_ret(X_0)
	elif impp == "manopt_tru":
		Imp = GiFEE_manopt_tru(X_0)
	elif impp == "gifee":
		Imp = GiFEE_manopt(X_0)
	elif impp == "opca":
		Imp = liang_class(X_0)
	else:
		raise KeyError(impp)
	# Sample points
	Xs = sample_by_power_trans_dist_transform(X_0, p, n_iters)
	return Imp, Xs

def GiFEE_experiment(Imp, Xs):
	# Perform experiment
	for X in Xs:
		Imp.observe_and_update(X)

n = int(str_n)
k = int(str_k)
p = int(str_p)

if n > 1000:
	if impp in ["quasi", "manopt_tru_ret", "opca"]:
		Imp, Xs = GiFEE_experiment_pre(n, k, p, impp)
		profile.run("GiFEE_experiment(Imp, Xs)", filename=data_dir+"/"+"-".join([str_n, str_k, str_p, impp])+".prof")
else:
	Imp, Xs = GiFEE_experiment_pre(n, k, p, impp)
	profile.run("GiFEE_experiment(Imp, Xs)", filename=data_dir+"/"+"-".join([str_n, str_k, str_p, impp])+".prof")
